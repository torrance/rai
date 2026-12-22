"""Zotero items with no attachment are held as bibliographic records."""

from __future__ import annotations

import json

import anyio
import pytest
from typer.testing import CliRunner

import rai.cards as cards
import rai.ingest as ingest
from rai.brief import build_brief
from rai.cards import (
    card_json_path,
    card_path,
    has_card,
    no_card_message,
    remove_cards_without_a_card,
    stale_card_details,
)
from rai.check import _check
from rai.cli import _print_report, app
from rai.config import ZoteroSettings
from rai.corpus_map import _inventory
from rai.ingest import IngestReport, ingest_zotero
from rai.memory import CommitmentsStore
from rai.notes import read_notes
from rai.server import make_server
from rai.status import compute
from rai.store import METADATA_ONLY, Store, is_metadata_only
from rai.zotero import NO_ATTACHMENT, ZoteroItem

runner = CliRunner()


class FakeZotero:
    items_list: list[ZoteroItem] = []
    notes: dict[str, list[dict]] = {}
    annotations_map: dict[str, list[dict]] = {}

    def __init__(self, settings: ZoteroSettings) -> None:
        pass

    def items(self, **kwargs):
        return list(FakeZotero.items_list)

    def annotations(self, attachment_key):
        return list(FakeZotero.annotations_map.get(attachment_key, []))

    def child_notes(self, item_key):
        return list(FakeZotero.notes.get(item_key, []))


def item(**overrides) -> ZoteroItem:
    values = {
        "key": "BBB",
        "title": "The Making of the English Working Class",
        "authors": ["E. P. Thompson"],
        "year": "1963",
        "kind": "book",
        "doi": "",
        "url": "",
        "tags": [],
        "collections": [],
        "cite_key": "thompson1963",
        "file": None,
        "file_note": NO_ATTACHMENT,
        "attachment_key": "",
    }
    values.update(overrides)
    return ZoteroItem(**values)


def setup(project, monkeypatch, items, notes=None):
    FakeZotero.items_list = list(items)
    FakeZotero.notes = notes or {}
    FakeZotero.annotations_map = {}
    monkeypatch.setattr(ingest, "Zotero", FakeZotero)
    project.zotero.collection = "Review"
    return project


def run(project):
    return ingest_zotero(project, say=lambda _: None)


def call(server, name, **arguments):
    result = anyio.run(lambda: server.call_tool(name, arguments))
    return json.loads(result.content[0].text)


def text_call(server, name, **arguments):
    return anyio.run(lambda: server.call_tool(name, arguments)).content[0].text


def test_no_attachment_is_metadata_only(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    report = run(project)
    assert report.metadata_only == ["thompson1963"]


def test_zotero_ingest_prints_section_and_item_progress(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    messages: list[str] = []
    report = ingest_zotero(project, say=messages.append)
    assert report.metadata_only == ["thompson1963"]
    assert messages[0].startswith("Ingesting Zotero sources (")
    assert "collection 'Review'" in messages[0]
    assert "  [1/1] thompson1963: held without text" in messages
    store = Store(project)
    source = store.source("thompson1963")
    assert source["status"] == METADATA_ONLY
    assert is_metadata_only(source)
    assert store.blocks(source["id"]) == []
    chunks = store.conn.execute(
        "SELECT count(*) FROM chunks WHERE source_id=?", (source["id"],)
    ).fetchone()[0]
    assert chunks == 0
    assert any(row["cite_key"] == "thompson1963" for row in store.sources())
    store.close()

    again = run(project)
    assert "thompson1963" in again.unchanged
    assert again.metadata_only == ["thompson1963"]


def test_metadata_only_sources_store_their_isbns_as_identifiers(project, monkeypatch):
    setup(project, monkeypatch, [item(isbns=["9780972819640"])])
    report = run(project)
    assert report.metadata_only == ["thompson1963"]
    store = Store(project)
    source = store.source("thompson1963")
    assert "isbn:9780972819640" in store.source_identifiers()[source["id"]]
    store.conn.execute(
        "DELETE FROM source_identifiers WHERE source_id=?", (source["id"],)
    )
    store.conn.commit()
    assert source["id"] not in store.source_identifiers()
    store.close()

    again = run(project)
    assert "thompson1963" in again.unchanged
    store = Store(project)
    source = store.source("thompson1963")
    assert "isbn:9780972819640" in store.source_identifiers()[source["id"]]
    store.close()


def test_missing_file_attachment_is_skipped_and_keeps_the_text(
    project, fake_ollama, monkeypatch, tmp_path
):
    book = tmp_path / "book.md"
    book.write_text("# Book\n\nText.\n")
    setup(project, monkeypatch, [item(file=book, file_note="")])
    run(project)
    store = Store(project)
    before = store.source("thompson1963")
    assert before["status"] == "ok" and store.blocks(before["id"])

    FakeZotero.items_list = [
        item(file=None, file_note="attachment file not found on disk")
    ]
    report = run(project)
    assert ("thompson1963", "attachment file not found on disk") in report.skipped
    after = store.source("thompson1963")
    assert not is_metadata_only(after)
    assert store.blocks(after["id"])
    store.close()


def test_set_reading_status_works_for_a_metadata_only_source(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    run(project)
    server = make_server(project)
    result = call(
        server,
        "set_reading_status",
        work="thompson1963",
        status="read",
        writer_utterance="I've read Thompson",
    )
    assert "error" not in result["data"]
    assert (
        CommitmentsStore(project).reading_statuses()["thompson1963"]["status"] == "read"
    )


def test_child_notes_are_kept_for_a_metadata_only_source(project, monkeypatch):
    notes = {
        "BBB": [
            {
                "key": "NOTE1",
                "itemType": "note",
                "note": "<p>My print notes</p>",
            }
        ]
    }
    setup(project, monkeypatch, [item()], notes=notes)
    report = run(project)
    assert report.annotations == 1
    store = Store(project)
    rows = store.annotations()
    store.close()
    assert any("My print notes" in row["comment"] for row in rows)
    result = call(make_server(project), "read_annotations", cite_key="thompson1963")
    assert "My print notes" in json.dumps(result["data"])


def test_metadata_only_sources_get_no_card_and_explain_why(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    run(project)
    store = Store(project)
    source = store.source("thompson1963")
    assert not has_card(source)
    assert stale_card_details(project, store) == []
    assert "held without text" in no_card_message("thompson1963", source)
    with pytest.raises(ValueError, match="held without text"):
        cards.build_card(project, store, source)
    store.close()

    server = make_server(project)
    assert "held without text" in text_call(
        server, "read_card", cite_key="thompson1963"
    )
    assert "held without text" in text_call(
        server, "refresh_card", cite_key="thompson1963"
    )


def test_reading_tools_refuse_metadata_only_sources(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    run(project)
    server = make_server(project)
    for name, arguments in (
        ("read_location", {"source": "thompson1963", "location": "p. 1"}),
        ("verify_quote", {"source": "thompson1963", "quote": "a quotation"}),
        ("deep_read", {"target": "thompson1963"}),
    ):
        result = call(server, name, **arguments)
        assert "held without text" in result["data"]["error"]
        assert any("held without text" in warning for warning in result["warnings"])


def test_search_warns_when_only_metadata_only_sources_are_named(
    project, fake_ollama, monkeypatch
):
    setup(project, monkeypatch, [item()])
    run(project)
    server = make_server(project)
    result = call(
        server, "search_passages", query="working class", sources=["thompson1963"]
    )
    assert any("held without text" in warning for warning in result["warnings"])


def test_attaching_a_file_turns_metadata_only_into_a_full_text_source(
    project, fake_ollama, monkeypatch, tmp_path
):
    setup(project, monkeypatch, [item()])
    run(project)
    book = tmp_path / "book.md"
    book.write_text("# Book\n\nText.\n")
    FakeZotero.items_list = [item(file=book, file_note="")]
    report = run(project)
    assert report.metadata_only == []
    store = Store(project)
    source = store.source("thompson1963")
    assert source["status"] == "ok" and not is_metadata_only(source)
    assert store.blocks(source["id"])
    assert has_card(source)
    assert "thompson1963" in [
        row["cite_key"] for row, _ in stale_card_details(project, store)
    ]
    store.close()


def test_removing_an_attachment_converts_the_source_and_removes_its_card(
    project, fake_ollama, monkeypatch, tmp_path
):
    book = tmp_path / "book.md"
    book.write_text("# Book\n\nText.\n")
    setup(project, monkeypatch, [item(file=book, file_note="")])
    run(project)
    card_json_path(project, "thompson1963").parent.mkdir(parents=True, exist_ok=True)
    card_json_path(project, "thompson1963").write_text("{}")
    card_path(project, "thompson1963").write_text("# old card")
    FakeZotero.items_list = [item(file=None, file_note=NO_ATTACHMENT)]
    report = run(project)
    assert (
        "thompson1963",
        METADATA_ONLY,
        "attachment removed in Zotero; text dropped",
    ) in report.flagged
    assert "thompson1963" in report.metadata_only
    store = Store(project)
    source = store.source("thompson1963")
    assert is_metadata_only(source)
    assert "thompson1963" in remove_cards_without_a_card(project, store)
    assert not card_json_path(project, "thompson1963").exists()
    store.close()


def test_sources_view_and_briefing_name_held_works(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    run(project)
    sources = read_notes(project, "sources")
    assert "no text" in sources
    assert "1 held without text" in sources
    assert compute(project).metadata_only == 1
    brief = build_brief(project)
    assert "<held_without_text" in brief
    assert "1 work held without text" in brief


def test_corpus_inventory_excludes_held_works(
    project, fake_ollama, monkeypatch, tmp_path
):
    book = tmp_path / "book.md"
    book.write_text("# Book\n\nText.\n")
    setup(
        project,
        monkeypatch,
        [
            item(),
            item(
                key="CCC",
                title="Other",
                authors=["Other Author"],
                cite_key="other2020",
                file=book,
                file_note="",
            ),
        ],
    )
    run(project)
    store = Store(project)
    inventory = _inventory(store)
    store.close()
    assert inventory.startswith("1 source:")
    assert "2 sources" not in inventory


def test_dry_run_labels_metadata_only_items(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    report = ingest_zotero(project, dry_run=True, say=lambda _: None)
    assert "[metadata only]" in report.planned[0]


def test_a_metadata_only_source_is_a_known_draft_citation(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    run(project)
    project.state_dir.mkdir(parents=True, exist_ok=True)
    (project.state_dir / "citations.json").write_text(
        json.dumps({"thompson1963": {"drafts/intro.md": 1}})
    )
    assert "thompson1963" not in compute(project).unknown_citations


def test_check_refuses_to_check_a_metadata_only_source(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    run(project)
    store = Store(project)
    result = _check(store, "reports/x.md", "thompson1963", "", "a quotation")
    store.close()
    assert result.status == "cannot check"
    assert result.detail == "held without text"

    report = project.reports_dir / "x.md"
    report.write_text('"A quotation here" [@thompson1963, p. 1]\n')
    out = runner.invoke(app, ["--project", str(project.root), "check", str(report)])
    assert out.exit_code == 1
    assert "cannot check" in out.output and "held without text" in out.output


def test_refresh_removes_a_held_sources_card_with_the_right_reason(
    project, fake_ollama, monkeypatch
):
    setup(project, monkeypatch, [item()])
    run(project)
    card_json_path(project, "thompson1963").parent.mkdir(parents=True, exist_ok=True)
    card_json_path(project, "thompson1963").write_text("{}")
    card_path(project, "thompson1963").write_text("# old card")
    result = runner.invoke(
        app, ["--project", str(project.root), "refresh", "--no-ingest"]
    )
    assert result.exit_code == 0, result.output
    assert "removed the card (held without text)" in result.output
    assert "your own writing now" not in result.output


def test_print_report_lists_held_sources_and_truncates(capsys):
    report = IngestReport(metadata_only=[f"k{i}" for i in range(12)])
    _print_report(report, False)
    out = capsys.readouterr().out
    assert "12 held without text" in out
    assert "k9, …" in out
    assert "k10" not in out


def test_print_report_shows_annotation_problems(capsys):
    report = IngestReport(annotation_problems=["writer2024: Zotero went away"])
    _print_report(report, False)
    out = capsys.readouterr().out
    assert "annotation warning: writer2024: Zotero went away" in out


def test_zotero_dry_run_does_not_claim_ingestion(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    messages: list[str] = []
    report = ingest_zotero(project, dry_run=True, say=messages.append)
    assert report.planned
    assert not any("Ingesting" in message for message in messages)


def test_inspect_and_status_name_held_sources(project, monkeypatch):
    setup(project, monkeypatch, [item()])
    run(project)
    inspected = runner.invoke(
        app, ["--project", str(project.root), "inspect", "thompson1963"]
    )
    assert "held without text" in inspected.output
    status = runner.invoke(app, ["--project", str(project.root), "status"])
    assert "sources indexed (1 held without text)" in status.output


def test_search_warns_for_metadata_only_source_even_when_mixed_with_full_text(
    project, fake_ollama, monkeypatch, tmp_path
):
    book = tmp_path / "book.md"
    book.write_text("# Book\n\nText.\n")
    setup(
        project,
        monkeypatch,
        [
            item(),
            item(
                key="CCC",
                title="Other",
                authors=["Other Author"],
                cite_key="other2020",
                file=book,
                file_note="",
            ),
        ],
    )
    run(project)
    result = call(
        make_server(project),
        "search_passages",
        query="text",
        sources=["thompson1963", "other2020"],
    )
    warnings = [w for w in result["warnings"] if "held without text" in w]
    assert len(warnings) == 1
    assert "thompson1963" in warnings[0]
    assert "other2020" not in warnings[0]


def test_is_metadata_only_handles_missing_and_empty_status():
    assert not is_metadata_only({})
    assert not is_metadata_only({"status": None})
    assert is_metadata_only({"status": METADATA_ONLY})
