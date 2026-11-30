"""Knowledge nodes: Plane 2 ledger, views, hybrid search, health and MCP tools."""

from __future__ import annotations

import json

import anyio
from typer.testing import CliRunner

from rai import memory
from rai.brief import build_brief
from rai.check import check_note_quotes
from rai.cli import app
from rai.ingest import ingest_local
from rai.memory import (
    CommitmentsStore,
    KnowledgeStore,
    NodeKind,
    NodeLifecycle,
    _normalise_citations,
    knowledge_index_problem,
    search_knowledge,
    sync_knowledge_index,
)
from rai.notes import read_note, read_notes
from rai.server import make_server
from rai.status import compute
from rai.store import Store

from .conftest import SAMPLE

runner = CliRunner()


def _ingest(project):
    (project.sources_local_dir / "riders.md").write_text(SAMPLE)
    (project.sources_local_dir / "riders.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: writer2024\n"
    )
    return ingest_local(project, say=lambda _: None)


def note(project, **overrides):
    values = {
        "title": "Abolish markets or constrain them?",
        "abstract": "Hahnel treats markets as corrosive; Wright treats them as "
        "constrainable.",
        "body": "The crux is whether market power can be separated from exchange.",
        "sources": ["writer2024"],
    }
    return KnowledgeStore(project).create_node(**{**values, **overrides})


# KnowledgeStore CRUD ---------------------------------------------------------
def test_notes_get_stable_ids_and_required_fields(project):
    assert note(project)["id"] == "K1"
    assert note(project)["id"] == "K2"
    ks = KnowledgeStore(project)
    assert "title" in ks.create_node(title="", abstract="abstract")["error"]
    assert "abstract" in ks.create_node(title="title", abstract=" ")["error"]
    assert "K1" in read_notes(project, "notes")


def test_a_long_abstract_is_a_warning_not_an_error(project):
    result = note(project, abstract="word " * 60)
    assert result["ok"] and any("about 50" in w for w in result["warnings"])


def test_revise_keeps_history_and_a_full_record(project):
    note(project)
    ks = KnowledgeStore(project)
    result = ks.revise_node("k1", abstract="A revised gist.", body="A longer body.")
    assert result["ok"]
    current = ks.node("K1")
    assert current is not None
    assert current.abstract == "A revised gist."
    assert current.body == "A longer body."
    assert current.title == "Abolish markets or constrain them?"
    history = ks.node_history("K1")
    assert [h["event"] for h in history] == ["create", "revise"]
    assert "abstract" in history[1]["changed"] and "body" in history[1]["changed"]


def test_archived_notes_are_not_reactivated(project):
    note(project)
    ks = KnowledgeStore(project)
    assert ks.archive_node("K1", "no longer needed")["ok"]
    assert ks.archive_node("K1")["already"] is True
    assert ks.node("K1").lifecycle == NodeLifecycle.ARCHIVED
    assert ks.list_nodes() == []
    assert [n.id for n in ks.list_nodes(lifecycle="archived")] == ["K1"]
    assert "cannot be revised" in ks.revise_node("K1", body="x")["error"]
    assert "No knowledge node" in ks.archive_node("K9")["error"]


def test_links_are_checked_against_existing_nodes(project):
    note(project)
    ks = KnowledgeStore(project)
    linked = note(project, title="Second", links={"nodes": ["K1"], "decisions": ["D4"]})
    assert linked["ok"]
    assert ks.node("K2").links == {"nodes": ["K1"], "decisions": ["D4"]}
    bad = note(project, title="Third", links={"nodes": ["K99"]})
    assert "No knowledge node" in bad["error"]
    assert (
        "No knowledge node"
        in ks.revise_node("K1", links={"nodes": ["K1"]})["error"]
    )


def test_an_episode_can_point_at_nodes(project):
    note(project)
    ks = KnowledgeStore(project)
    result = ks.record_episode("discussed", [], "", note_ids=["k1"])
    assert result["ok"]
    assert ks.episodes()[0]["notes"] == ["K1"]


def test_link_ids_are_normalised_but_question_labels_are_kept(project):
    note(
        project,
        links={"questions": ["q4", "q1: platform discipline"], "decisions": ["d4"]},
    )
    links = KnowledgeStore(project).node("K1").links
    assert links["questions"] == ["Q4", "q1: platform discipline"]
    assert links["decisions"] == ["D4"]


def test_source_key_identity_follows_cite_key_renames_automatically(
    project, fake_ollama
):
    _ingest(project)
    note(
        project,
        sources=["writer2024"],
        citations=[
            {
                "cite_key": "writer2024",
                "location": "para 3",
                "quote": "flexibility is largely illusory",
            }
        ],
    )
    ks = KnowledgeStore(project)
    raw = ks.node("K1")
    assert raw.source_keys == ["local:sources-local/riders.md"]
    assert raw.sources == ["writer2024"]

    store = Store(project)
    store.conn.execute("UPDATE sources SET cite_key='writer2024new'")
    store.conn.commit()
    store.close()

    renamed = ks.node("K1")
    assert renamed.sources == ["writer2024new"]
    assert renamed.citations[0].cite_key == "writer2024new"
    # No spurious rename event polluted history:
    assert [h["event"] for h in ks.node_history("K1")] == ["create"]


# Evidence --------------------------------------------------------------------
def test_evidence_quotes_are_verified_when_a_node_is_saved(project, fake_ollama):
    _ingest(project)
    result = note(
        project,
        citations=[
            {
                "cite_key": "writer2024",
                "location": "para 3",
                "quote": "flexibility is largely illusory",
            },
            {
                "cite_key": "writer2024",
                "location": "para 12",
                "quote": "flexibility is largely illusory",
            },
            {
                "cite_key": "writer2024",
                "location": "para 1",
                "quote": "nothing like this appears anywhere",
            },
            {
                "cite_key": "C1",
                "location": "abstract",
                "quote": "candidate words",
            },
        ],
    )
    assert result["ok"]
    cits = KnowledgeStore(project).node("K1").citations
    assert cits[0].match_note == "exact" and cits[0].verified
    assert cits[1].match_note == "elsewhere" and cits[1].loc == "para 3"
    assert cits[2].match_note == "unverified" and cits[2].quote == ""
    assert cits[3].match_note == "unverified"
    assert any("dropped the quotation" in w for w in result["warnings"])
    assert any("not in the library" in w for w in result["warnings"])


def test_a_fuzzy_quote_found_elsewhere_keeps_the_source_wording(project, fake_ollama):
    _ingest(project)
    note(
        project,
        citations=[
            {
                "cite_key": "writer2024",
                "location": "p. 99",
                "quote": (
                    "The authors argue that flexibility is largely ilusory "
                    "for full-time riders."
                ),
            }
        ],
    )
    entry = KnowledgeStore(project).node("K1").citations[0]
    assert entry.match_note == "elsewhere"
    assert "largely illusory" in entry.quote
    assert entry.loc != "p. 99"


def test_revising_rechecks_evidence_after_a_source_is_ingested(project, fake_ollama):
    ks = KnowledgeStore(project)
    note(
        project,
        citations=[
            {
                "cite_key": "writer2024",
                "location": "para 3",
                "quote": "flexibility is largely illusory",
            }
        ],
    )
    assert ks.node("K1").citations[0].match_note == "unverified"
    _ingest(project)
    revised = ks.revise_node("K1", body="A revised body.")
    assert revised["ok"]
    assert ks.node("K1").citations[0].match_note == "exact"


def test_check_and_status_see_node_evidence(project, fake_ollama):
    _ingest(project)
    note(
        project,
        citations=[
            {
                "cite_key": "writer2024",
                "location": "para 3",
                "quote": "flexibility is largely illusory",
            }
        ],
    )
    note(
        project,
        title="Missing source",
        citations=[
            {
                "cite_key": "gone2020",
                "location": "p. 2",
                "quote": "a quotation with no home",
            }
        ],
    )
    checks = check_note_quotes(project, Store(project))
    assert sorted(c.status for c in checks) == ["exact", "unverified"]
    status = compute(project)
    assert status.active_notes == 2 and status.deleted_notes == 0
    assert status.notes_citing_missing_sources == ["K2"]
    assert status.notes_with_unverified_evidence == ["K2"]


def test_the_survey_marks_unverified_evidence(project, fake_ollama):
    _ingest(project)
    note(
        project,
        citations=[
            {
                "cite_key": "gone2020",
                "location": "p. 2",
                "quote": "a quotation with no home",
            }
        ],
    )
    assert "Evidence: 1 (1 unverified)" in read_notes(project, "notes")
    assert compute(project).notes_with_unverified_evidence == ["K1"]
    KnowledgeStore(project).archive_node("K1")
    assert compute(project).notes_with_unverified_evidence == []


def test_location_only_evidence_is_a_pointer_not_an_unverified_quote(project):
    note(project, citations=[{"cite_key": "writer2024", "location": "p. 2"}])
    entry = KnowledgeStore(project).node("K1").citations[0]
    assert entry.quote == "" and entry.match_note == ""
    assert compute(project).notes_with_unverified_evidence == []
    survey = read_notes(project, "notes")
    assert "Evidence: 1" in survey and "unverified" not in survey
    assert "(unverified)" not in read_note(project, "K1")


def test_reading_status_is_writer_only(project):
    assert "No writer reading status recorded" in read_notes(project, "reading")
    CommitmentsStore(project).set_reading_status("x", "read")
    text = read_notes(project, "reading")
    assert text.startswith(
        "Writer's reading status (the assistant has no reading status)"
    )
    assert "x: read" in text


def test_an_old_corpus_map_gets_a_provenance_line_on_read(project):
    project.corpus_dir.mkdir(parents=True, exist_ok=True)
    (project.corpus_dir / "map.md").write_text(
        "# Corpus map\n\n## Overview\nOld assessment.\n"
    )
    text = read_notes(project, "corpus_map")
    assert text.startswith("> Provenance:")
    assert "not a record of what the writer has read" in text


def test_citation_match_states_are_canonicalised():
    entries = _normalise_citations(
        [
            {"cite_key": "a", "location": "p. 1"},
            {"cite_key": "b", "location": "p. 2", "quote": "words"},
            {"cite_key": "c", "location": "p. 3", "quote": "q", "match_note": "Exact"},
            {"cite_key": "d", "location": "p. 4", "match_note": "unverified"},
            {"cite_key": "e", "location": "p. 5", "quote": "q", "match_note": "yes"},
        ],
        {},
    )
    assert [entry.match_note for entry in entries] == [
        "",
        "unverified",
        "exact",
        "unverified",
        "unverified",
    ]


# Views and the briefing ------------------------------------------------------
def test_the_survey_and_full_node_views(project):
    note(project)
    survey = read_notes(project, "notes")
    assert "K1 (concept_note)  Abolish markets or constrain them?" in survey
    assert "Hahnel treats markets as corrosive" in survey
    assert "Sources: writer2024" in survey
    assert "Evidence:" not in survey
    full = read_note(project, "K1")
    assert "Abstract:" in full and "Body:" in full and "Created:" in full
    assert "No note" in read_note(project, "K9")
    assert "needs note_id" in read_notes(project, "note")


def test_the_briefing_carries_only_a_count_and_pointer(project):
    brief = build_brief(project)
    assert "<working_memory " in brief
    assert "No working notes yet" in brief
    note(project)
    text = build_brief(project)
    assert "- 1 active" in text
    assert 'read_notes(&quot;notes&quot;)' in text or 'read_notes("notes")' in text
    assert "Abolish markets" not in text
    KnowledgeStore(project).archive_node("K1")
    assert "- 0 active, 1 archived/superseded" in build_brief(project)


def test_rai_show_notes_and_history(project):
    note(project)
    KnowledgeStore(project).revise_node("K1", abstract="A revised gist.")
    out = runner.invoke(app, ["--project", str(project.root), "show", "notes"]).output
    assert "K1" in out and "A revised gist." in out
    full = runner.invoke(
        app, ["--project", str(project.root), "show", "note", "K1"]
    ).output
    assert "Title:" in full and "Revised:" in full
    history = runner.invoke(
        app,
        ["--project", str(project.root), "show", "note", "K1", "--history"],
    ).output
    assert "create" in history and "revise" in history
    KnowledgeStore(project).archive_node("K1")
    hidden = runner.invoke(
        app, ["--project", str(project.root), "show", "note", "K1"]
    ).output
    assert "is archived" in hidden
    shown = runner.invoke(
        app,
        [
            "--project",
            str(project.root),
            "show",
            "note",
            "K1",
            "--include-deleted",
        ],
    ).output
    assert "Title:" in shown
    deleted = runner.invoke(
        app,
        ["--project", str(project.root), "show", "notes", "--status", "deleted"],
    ).output
    assert "K1 (concept_note) [archived]" in deleted


# Search ----------------------------------------------------------------------
def test_hybrid_knowledge_search_prefers_active_nodes(project, fake_ollama):
    note(project, title="Markets", abstract="Markets and exchange.")
    note(
        project,
        title="Planning",
        abstract="Participatory planning.",
        body="Deliberation and consent.",
    )
    hits = search_knowledge(project, "markets", limit=5)
    assert hits and hits[0]["id"] == "K1"
    assert hits[0]["title"] == "Markets"
    KnowledgeStore(project).archive_node("K1")
    assert [h["id"] for h in search_knowledge(project, "markets")] == []
    archived = search_knowledge(project, "markets", include_inactive=True)
    assert [h["id"] for h in archived] == ["K1"]


def test_knowledge_search_indexes_the_body_by_keyword(project, fake_ollama):
    note(project, title="Alpha", abstract="A short gist.", body="quixotic detail")
    hits = search_knowledge(project, "quixotic")
    assert hits and hits[0]["id"] == "K1"


def test_the_knowledge_index_rebuilds_from_the_ledger(project, fake_ollama):
    note(project, title="Markets", abstract="Markets and exchange.")
    sync_knowledge_index(project)
    store = Store(project)
    store.conn.execute("DELETE FROM knowledge_nodes")
    store.conn.execute("DELETE FROM knowledge_nodes_fts")
    store.conn.commit()
    store.close()
    assert search_knowledge(project, "markets")
    store = Store(project)
    assert knowledge_index_problem(project, store) == ""
    store.close()


def test_status_reports_a_missing_knowledge_index(project):
    note(project)
    status = compute(project)
    assert "0 of 1 nodes" in status.note_index_problem


def test_a_changed_embedding_setting_rebuilds_the_knowledge_index(project, fake_ollama):
    note(project, title="Markets", abstract="Markets and exchange.")
    sync_knowledge_index(project)
    store = Store(project)
    store.set_meta("kn_embed_ref", "ollama/some-old-model")
    store.conn.commit()
    store.close()
    assert "was built with" in compute(project).note_index_problem
    sync_knowledge_index(project)
    assert compute(project).note_index_problem == ""


def test_archived_nodes_do_not_crowd_active_nodes_out_of_the_pools(
    project, fake_ollama
):
    ks = KnowledgeStore(project)
    for _ in range(55):
        ks.create_node(title="Old markets note", abstract="Markets and exchange.")
    active = ks.create_node(title="Live markets note", abstract="Markets and exchange.")
    for number in range(1, 56):
        ks.archive_node(f"K{number}")
    sync_knowledge_index(project, rebuild=True)
    hits = search_knowledge(project, "markets", limit=5)
    assert [h["id"] for h in hits] == [active["id"]]


def test_search_survives_an_embedding_outage(project, monkeypatch):
    ks = KnowledgeStore(project)
    saved = ks.create_node(
        title="Offline",
        abstract="A gist recorded while embeddings are down.",
        body="quixotic detail",
    )

    def down(*args, **kwargs):
        raise RuntimeError("embedding service offline")

    monkeypatch.setattr(memory, "embed_texts", down)
    monkeypatch.setattr(memory, "embed_query", down)
    result = sync_knowledge_index(project)
    assert result["warning"]
    assert "missing vectors" in compute(project).note_index_problem
    hits = search_knowledge(project, "quixotic")
    assert [h["id"] for h in hits] == [saved["id"]]


def test_search_uses_the_numpy_fallback_without_sqlite_vec(
    project, fake_ollama, monkeypatch
):
    note(project, title="Markets", abstract="Markets and exchange.")
    monkeypatch.setattr("rai.store._load_vec", lambda conn: False)
    hits = search_knowledge(project, "markets")
    assert hits and hits[0]["id"] == "K1"


# The MCP tools ---------------------------------------------------------------
def call(server, name, **arguments):
    return anyio.run(lambda: server.call_tool(name, arguments))


def payload(result):
    return json.loads(result.content[0].text)


def test_note_tools_round_trip_through_the_server(project, fake_ollama):
    server = make_server(project)
    saved = call(
        server,
        "save_note",
        title="Markets",
        abstract="Markets and exchange.",
        body="A longer body.",
        sources=["writer2024"],
        kind=NodeKind.TENSION.value,
    )
    saved_env = payload(saved)
    assert saved_env["provenance"]["origin"] == "agent_memory"
    assert saved_env["data"]["id"] == "K1"
    assert "K1" in str(call(server, "read_notes", what="notes"))
    search_env = payload(call(server, "search_notes", query="markets"))
    assert search_env["provenance"]["origin"] == "agent_memory"
    assert search_env["data"][0]["id"] == "K1"
    revised = payload(
        call(server, "revise_note", note_id="K1", abstract="A revised gist.")
    )
    assert revised["data"]["id"] == "K1"
    assert "A revised gist." in str(call(server, "read_note", note_id="K1"))
    archived = payload(
        call(server, "set_note_status", note_id="K1", status="archived")
    )
    assert archived["data"]["lifecycle"] == "archived"
    assert "is archived" in str(call(server, "read_note", note_id="K1"))
    assert "Title:" in str(
        call(server, "read_note", note_id="K1", include_deleted=True)
    )
    reactivate = call(server, "set_note_status", note_id="K1", status="active")
    assert "cannot be reactivated" in str(reactivate)


def test_save_notes_batch_reports_each_entry(project, fake_ollama):
    server = make_server(project)
    result = call(
        server,
        "save_notes",
        notes=[
            {"title": "One", "abstract": "First gist."},
            {"title": "Two", "abstract": "Second gist."},
            {"title": "Missing abstract"},
        ],
    )
    envelope = payload(result)
    assert envelope["provenance"]["origin"] == "agent_memory"
    assert envelope["data"]["saved"] == 2
    assert envelope["data"]["errors"] == 1
    assert [n.id for n in KnowledgeStore(project).list_nodes()] == ["K2", "K1"]


def test_save_notes_explains_a_misplaced_required_field(project, fake_ollama):
    server = make_server(project)
    result = call(
        server,
        "save_notes",
        notes=[
            {"title": "Nested", "links": {"abstract": "A gist in the wrong place."}},
        ],
    )
    text = str(result)
    assert "sibling" in text
    assert "links.abstract" in text
    assert "Received keys" in text
    assert KnowledgeStore(project).list_nodes() == []
    nested_title = call(
        server,
        "save_notes",
        notes=[{"abstract": "A gist.", "links": {"title": "Nested"}}],
    )
    assert "links.title" in str(nested_title)


def test_save_notes_rejects_null_and_non_string_required_fields(project, fake_ollama):
    server = make_server(project)
    result = call(
        server,
        "save_notes",
        notes=[
            {"title": None, "abstract": "A gist."},
            {"title": "Looks valid", "abstract": 0},
            {"title": "Real", "abstract": "A real gist."},
        ],
    )
    data = payload(result)["data"]
    assert data["saved"] == 1 and data["errors"] == 2
    assert [n.title for n in KnowledgeStore(project).list_nodes()] == ["Real"]


def test_saving_a_note_refreshes_the_brief_count(project, fake_ollama):
    server = make_server(project)
    call(server, "save_note", title="One", abstract="First gist.")
    assert "- 1 active" in project.brief_path.read_text()
