"""The writer's Zotero highlights, comments and notes as their reading trail."""

from __future__ import annotations

import json

import anyio

import rai.ingest as ingest
from rai.brief import build_brief
from rai.config import ZoteroSettings
from rai.ingest import ingest_zotero
from rai.memory import CommitmentsStore
from rai.notes import read_notes
from rai.server import make_server
from rai.store import Store
from rai.zotero import ZoteroError, ZoteroItem

from .conftest import SAMPLE


class FakeZotero:
    """Stands in for the local API: one item, one attachment, some annotations."""

    annotation_list: list[dict] = []
    note_list: list[dict] = []
    fail = False
    fetched: list[str] = []
    path = None

    def __init__(self, settings: ZoteroSettings) -> None:
        pass

    def items(self, **kwargs):
        return [
            ZoteroItem(
                key="AAA",
                title="Riders",
                authors=["A. Writer"],
                year="2024",
                kind="book",
                doi="",
                url="",
                tags=[],
                collections=[],
                cite_key="writer2024",
                file=FakeZotero.path,
                attachment_key="ATT1",
            )
        ]

    def annotations(self, attachment_key):
        FakeZotero.fetched.append(attachment_key)
        if FakeZotero.fail:
            raise ZoteroError("Zotero went away")
        return list(FakeZotero.annotation_list)

    def child_notes(self, item_key):
        FakeZotero.fetched.append(item_key)
        return list(FakeZotero.note_list)


HIGHLIGHT = {
    "key": "AN1",
    "itemType": "annotation",
    "annotationType": "highlight",
    "annotationText": "flexibility is largely illusory",
    "annotationComment": "Yes, but only for full-timers.",
    "annotationColor": "#ffd400",
    "dateModified": "2026-11-01T10:00:00Z",
    "tags": [{"tag": "key"}],
}
MARGIN = {
    "key": "AN2",
    "itemType": "annotation",
    "annotationType": "note",
    "annotationComment": "Compare with Hahnel here.",
    "annotationPageLabel": "3",
}
INK = {"key": "AN3", "itemType": "annotation", "annotationType": "ink"}
NOTE = {
    "key": "NOTE1",
    "itemType": "note",
    "note": "<p>Reading notes:</p><p>Strong on <b>deactivation</b>.</p>",
}


def setup(
    project, monkeypatch, tmp_path, annotations=(HIGHLIGHT, MARGIN, INK), notes=(NOTE,)
):
    book = tmp_path / "riders.md"
    book.write_text(SAMPLE)
    FakeZotero.path = book
    FakeZotero.annotation_list = list(annotations)
    FakeZotero.note_list = list(notes)
    FakeZotero.fail = False
    FakeZotero.fetched = []
    monkeypatch.setattr(ingest, "Zotero", FakeZotero)
    project.zotero.collection = "Review"
    return project


def run(project):
    return ingest_zotero(project, say=lambda _: None)


def call(server, name, **arguments):
    result = anyio.run(lambda: server.call_tool(name, arguments))
    return json.loads(result.content[0].text)


def test_annotations_are_stored_with_resolved_locations(
    project, fake_ollama, monkeypatch, tmp_path
):
    setup(project, monkeypatch, tmp_path)
    report = run(project)
    assert report.annotations == 3 and report.annotation_problems == []
    store = Store(project)
    rows = {r["zotero_key"]: r for r in store.annotations()}
    store.close()
    assert set(rows) == {"AN1", "AN2", "NOTE1"}  # the empty ink mark is skipped
    hl = rows["AN1"]
    assert hl["kind"] == "highlight" and hl["cite_key"] == "writer2024"
    assert hl["text"] == "flexibility is largely illusory"
    assert hl["comment"] == "Yes, but only for full-timers."
    assert hl["loc"] and hl["block_seq"] is not None
    assert json.loads(hl["tags"]) == ["key"]
    assert rows["AN2"]["loc"] == "p. 3" and rows["AN2"]["kind"] == "note"
    child = rows["NOTE1"]
    assert child["kind"] == "child_note" and "Strong on" in child["comment"]
    assert "<p>" not in child["comment"] and "deactivation" in child["comment"]


def test_new_annotations_appear_and_deleted_ones_disappear_on_reingest(
    project, fake_ollama, monkeypatch, tmp_path
):
    setup(project, monkeypatch, tmp_path)
    run(project)
    FakeZotero.annotation_list = [HIGHLIGHT]
    FakeZotero.note_list = []
    report = run(project)
    assert report.unchanged == ["writer2024"] and report.annotations == 1
    store = Store(project)
    assert [r["zotero_key"] for r in store.annotations()] == ["AN1"]
    fts = store.conn.execute(
        "SELECT count(*) FROM writer_annotations_fts WHERE writer_annotations_fts "
        "MATCH 'Hahnel'"
    ).fetchone()[0]
    assert fts == 0  # the search index forgot the deleted comment too
    store.close()


def test_the_reading_trail_is_served_as_the_writers(
    project, fake_ollama, monkeypatch, tmp_path
):
    setup(project, monkeypatch, tmp_path)
    run(project)
    server = make_server(project)
    res = call(server, "read_annotations", cite_key="writer2024")
    assert res["provenance"]["origin"] == "writer_record"
    assert res["provenance"]["voice"] == "writer"
    assert "source's wording" in res["provenance"]["warning"]
    assert res["data"]["total"] == 3
    by_loc = {a["comment"]: a for a in res["data"]["annotations"]}
    assert by_loc["Yes, but only for full-timers."]["text"].startswith("flexibility")
    missing = call(server, "read_annotations", cite_key="nobody")
    assert "No source" in missing["data"]["error"]

    text = read_notes(project, "annotations", source="writer2024")
    assert "their comment: Compare with Hahnel here." in text
    assert 'highlighted: "flexibility is largely illusory"' in text
    assert "No source" in read_notes(project, "annotations", source="nobody")


def test_search_hits_note_the_writers_annotations(
    project, fake_ollama, monkeypatch, tmp_path
):
    setup(project, monkeypatch, tmp_path)
    run(project)
    hits = call(
        make_server(project),
        "search_passages",
        query="flexibility largely illusory full-time riders",
    )["data"]
    marked = [h for h in hits if h.get("writer_annotated")]
    assert marked and "Yes, but only for full-timers." in marked[0]["writer_comments"]


def test_annotations_are_evidence_not_a_reading_status(
    project, fake_ollama, monkeypatch, tmp_path
):
    setup(project, monkeypatch, tmp_path)
    run(project)
    brief = build_brief(project)
    assert "Zotero annotations (writer's own): 3 in 1 sources" in brief
    assert "1 annotated sources have no declared reading status" in brief
    assert CommitmentsStore(project).reading_statuses() == {}
    CommitmentsStore(project).set_reading_status("writer2024", "read")
    assert "0 annotated sources have no declared reading status" in build_brief(project)


def test_annotations_can_be_switched_off(project, fake_ollama, monkeypatch, tmp_path):
    setup(project, monkeypatch, tmp_path)
    project.zotero.annotations = False
    report = run(project)
    assert report.annotations == 0 and FakeZotero.fetched == []
    assert "No Zotero annotations" in read_notes(project, "annotations")


def test_a_zotero_failure_reading_annotations_does_not_stop_ingest(
    project, fake_ollama, monkeypatch, tmp_path
):
    setup(project, monkeypatch, tmp_path)
    FakeZotero.fail = True
    report = run(project)
    assert report.added == ["writer2024"]
    assert report.annotations == 0
    assert report.annotation_problems == ["writer2024: Zotero went away"]


def test_unchanged_highlights_are_not_looked_up_again(
    project, fake_ollama, monkeypatch, tmp_path
):
    import rai.verify as verify_module

    setup(project, monkeypatch, tmp_path, annotations=(HIGHLIGHT, MARGIN))
    calls: list[str] = []
    real = verify_module.verify_quote

    def counting(store, source, quote, loc=None):
        calls.append(quote)
        return real(store, source, quote, loc)

    monkeypatch.setattr(verify_module, "verify_quote", counting)
    run(project)
    assert calls == ["flexibility is largely illusory"]

    def located():
        return {
            r["zotero_key"]: (r["loc"], r["block_seq"])
            for r in Store(project).annotations()
        }

    first = located()
    assert first["AN1"][0] and first["AN1"][1] is not None

    # Same annotations, same modification dates: nothing is searched for again,
    # and the stored locations are kept.
    calls.clear()
    run(project)
    assert calls == []
    assert located() == first

    # An edited highlight is resolved again.
    edited = {
        **HIGHLIGHT,
        "dateModified": "2026-11-09T10:00:00Z",
        "annotationComment": "Changed my mind.",
    }
    FakeZotero.annotation_list = [edited, MARGIN]
    run(project)
    assert calls == ["flexibility is largely illusory"]
    rows = {r["zotero_key"]: r for r in Store(project).annotations()}
    assert rows["AN1"]["comment"] == "Changed my mind."


def test_a_changed_book_resolves_its_highlights_afresh(
    project, fake_ollama, monkeypatch, tmp_path
):
    import rai.verify as verify_module

    setup(project, monkeypatch, tmp_path, annotations=(HIGHLIGHT,))
    run(project)
    calls: list[str] = []
    real = verify_module.verify_quote
    monkeypatch.setattr(
        verify_module,
        "verify_quote",
        lambda store, source, quote, loc=None: (
            calls.append(quote) or real(store, source, quote, loc)
        ),
    )
    # The book changes, so the source is replaced and its annotations with it.
    FakeZotero.path.write_text(SAMPLE + "\n\nA new closing paragraph about riders.\n")
    run(project)
    assert calls == ["flexibility is largely illusory"]
    keys = {r["zotero_key"] for r in Store(project).annotations()}
    assert keys == {"AN1", "NOTE1"}
