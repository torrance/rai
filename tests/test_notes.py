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
    assert "No knowledge node" in ks.revise_node("K1", links={"nodes": ["K1"]})["error"]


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
        "Writer's reading status (the agents have no reading status)"
    )
    assert "x: read" in text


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


def test_the_briefing_lists_notes_and_points_to_the_rest(project):
    brief = build_brief(project)
    assert "<working_memory " in brief
    assert "No working notes yet" in brief
    note(project)
    text = build_brief(project)
    assert "1 durable note, 0 session summaries" in text
    assert 'read_notes("notes")' in text
    assert "Abolish markets or constrain them?" in text  # the note itself
    assert 'id="K1"' in text and 'author="agent"' in text
    KnowledgeStore(project).archive_node("K1")
    assert "0 durable notes, 0 session summaries, 1 archived/superseded" in (
        build_brief(project)
    )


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
    archived = payload(call(server, "set_note_status", note_id="K1", status="archived"))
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
    text = project.brief_path.read_text()
    assert "1 durable note" in text and "First gist." in text


# Episodes and durable notes ------------------------------------------------------
def _episode(project, title="", when="", **kwargs):
    ks = KnowledgeStore(project)
    res = ks.record_episode(
        kwargs.pop("discussed", "Talked."),
        kwargs.pop("understandings", []),
        kwargs.pop("left_off", "Stopped."),
        title=title,
        **kwargs,
    )
    if when:  # backdate by rewriting the event timestamp
        lines = project.knowledge_path.read_text().splitlines()
        import json as _json

        last = _json.loads(lines[-1])
        last["ts"] = f"{when}T09:00:00+00:00"
        lines[-1] = _json.dumps(last)
        project.knowledge_path.write_text("\n".join(lines) + "\n")
    return res


def test_the_notes_survey_shows_durable_notes_not_session_summaries(project):
    from rai.notes import read_notes

    note(project, title="Concept A")
    note(project, title="Concept B")
    for n in range(25):
        _episode(project, left_off=f"Stopped {n}.")

    survey = read_notes(project, "notes", limit=50)
    assert "Concept A" in survey and "Concept B" in survey
    assert "Session " not in survey
    episodes = read_notes(project, "notes", kind="episode", limit=50)
    assert "Concept A" not in episodes and "Session " in episodes
    assert "Session " in read_notes(project, "notes", status="all", limit=50)
    assert "Concept A" in read_notes(project, "notes", kind="concept_note")


def test_only_session_summaries_point_to_the_sessions_view(project):
    from rai.notes import read_notes

    _episode(project)
    text = read_notes(project, "notes")
    assert "No durable notes yet. 1 session summary exist" in text
    assert 'read_notes("sessions")' in text


def test_a_session_can_be_given_a_title(project):
    from rai.notes import read_notes

    _episode(project, title="Deactivation and rider autonomy")
    assert KnowledgeStore(project).episodes()[0]["title"] == (
        "Deactivation and rider autonomy"
    )
    assert "Title: Deactivation and rider autonomy" in read_notes(project, "sessions")


def test_old_sessions_roll_up_by_month_without_losing_anything(project):
    from datetime import date

    from rai.notes import read_notes

    note(project, title="Concept A")
    _episode(
        project,
        "Oct one",
        "2026-10-03",
        left_off="Left off alpha.",
        understandings=["Insight one."],
        reports=["reports/a.md"],
    )
    _episode(
        project,
        "Oct two",
        "2026-10-20",
        left_off="Left off beta.",
        understandings=["Insight two."],
        note_ids=["K1"],
    )
    _episode(project, "Oct three", "2026-10-28", left_off="Left off gamma.")
    _episode(project, "Sept lone", "2026-09-05", left_off="Left off delta.")
    _episode(project, "Recent one", "2026-11-28", left_off="Left off epsilon.")
    _episode(project, "Recent two", "2026-11-29", left_off="Left off zeta.")

    ks = KnowledgeStore(project)
    rolled = ks.rollup_episodes(30, today=date(2026, 12, 1))
    assert [(r["month"], r["superseded"]) for r in rolled] == [
        ("October 2026", ["K2", "K3", "K4"])
    ]
    new = ks.node(rolled[0]["id"])
    assert new.title == "Sessions in October 2026"
    assert new.supersedes == ["K2", "K3", "K4"]
    for text in (
        "Left off alpha.",
        "Left off beta.",
        "Left off gamma.",
        "Insight one.",
        "Insight two.",
        "Oct one",
        "Oct two",
        "2026-10-03",
    ):
        assert text in new.body, text
    assert new.links["nodes"] == ["K1"]
    # The lone September session, and recent ones, are untouched.
    active = {e["id"] for e in ks.episodes()}
    assert {"K5", "K6", "K7"} <= active and "K2" not in active
    # The roll-up is never "the last session", and the originals stay readable.
    assert ks.episodes()[0]["id"] == "K7"
    assert ks.node("K2").lifecycle.value == "superseded"
    assert "Left off alpha." in read_notes(
        project, "note", note_id="K2", include_deleted=True
    )
    assert "roll-up, 2026-10" in read_notes(project, "sessions", limit=10)
    # Nothing left to roll up; and a later straggler folds into the same month.
    assert ks.rollup_episodes(30, today=date(2026, 12, 1)) == []
    _episode(project, "Oct late", "2026-10-30", left_off="Left off eta.")
    again = ks.rollup_episodes(30, today=date(2026, 12, 1))
    assert len(again) == 1
    assert "Left off eta." in ks.node(again[0]["id"]).body
    assert "Left off alpha." in ks.node(again[0]["id"]).body


def test_rollup_command_reports_what_it_did(project):
    from typer.testing import CliRunner

    from rai.cli import app

    runner = CliRunner()
    args = ["--project", str(project.root), "tend", "--rollup-episodes"]
    assert "No month has two or more" in runner.invoke(app, args).output
    _episode(project, "One", "2026-01-03")
    _episode(project, "Two", "2026-01-04")
    out = runner.invoke(app, [*args, "--older-than", "30"])
    assert out.exit_code == 0
    assert "Rolled up 2 entries in January 2026 into K3." in out.output


# The briefing carries content ---------------------------------------------------
def test_the_template_thesis_is_not_presented_as_the_writers(project):
    text = build_brief(project)
    assert "has no thesis yet (it still has the template text)" in text
    assert "One paragraph: what you intend to argue" not in text
    project.project_md.write_text("# T\n\n## Thesis\nRiders are not free.\n")
    text = build_brief(project)
    assert "Riders are not free." in text
    import re as _re

    assert _re.search(r'<writer_thesis [^>]*origin="writer_prose"', text)


def test_the_briefing_lists_every_open_question_with_its_id(project):
    project.project_md.write_text(
        "# T\n\n## Thesis\nT.\n\n## Open questions\n"
        "- [q-autonomy] How free are riders?\n- Who is deactivated?\n"
    )
    text = build_brief(project)
    assert '<question id="q-autonomy">\nHow free are riders?\n</question>' in text
    assert '<question id="Q2">\nWho is deactivated?\n</question>' in text
    assert "<open_questions " in text and 'origin="writer_prose"' in text


def test_notes_are_ranked_by_a_combined_score(project):
    project.project_md.write_text(
        "# T\n\n## Open questions\n- [q-pay] How is pay set?\n"
    )
    note(project, title="Plain old", kind="concept_note")
    note(project, title="Linked", kind="concept_note", links={"questions": ["q-pay"]})
    note(project, title="Plain newest", kind="concept_note")
    note(project, title="A tension", kind="tension")
    text = build_brief(project)
    # Linked to a question (2) beats an open issue (1.5); then the newer plain note.
    titles = ("Linked", "A tension", "Plain newest", "Plain old")
    order = [text.index(t) for t in titles]
    assert order == sorted(order)


def test_a_fresh_note_is_not_crowded_out_by_open_threads(project):
    for i in range(10):
        note(project, title=f"Thread {i}", kind="thread")
    note(project, title="Fresh concept note", kind="concept_note")
    text = build_brief(project)
    assert "Fresh concept note" in text
    # Nothing else is waiting, so the cap does not leave the slots empty: the note
    # and seven threads fill the eight places.
    assert text.count("<note ") == 8
    assert sum(1 for i in range(10) if f"Thread {i}" in text) == 7


def test_open_issues_are_capped_while_other_notes_are_waiting(project):
    for i in range(10):
        note(project, title=f"Thread {i}", kind="thread")
    for i in range(10):
        note(project, title=f"Concept {i}", kind="concept_note")
    text = build_brief(project)
    assert text.count("<note ") == 8
    assert sum(1 for i in range(10) if f"Thread {i}" in text) <= 3
    assert "Concept 9" in text  # the newest note


def test_the_newest_note_is_kept_when_threads_fill_the_rest(project):
    _episode(project, title="Session", left_off="Done.")
    for i in range(10):
        note(project, title=f"Thread {i}", kind="thread")
    note(project, title="Saved after the session", kind="concept_note")
    text = build_brief(project)
    assert "Saved after the session" in text and text.count("<note ") == 8


def test_the_newest_note_shows_even_when_older_ones_score_higher(project):
    project.project_md.write_text(
        "# T\n\n## Open questions\n- [q-pay] How is pay set?\n"
    )
    for i in range(10):
        note(project, title=f"Linked {i}", links={"questions": ["q-pay"]})
    _episode(project, title="Session", left_off="Done.")
    note(project, title="Saved this session")  # unlinked, so it scores lowest
    text = build_brief(project)
    assert "Saved this session" in text
    assert text.count("<note ") == 8


def test_a_note_citing_a_changed_draft_outranks_an_older_unlinked_note(
    project, monkeypatch
):
    from rai.brief import ContextCompiler

    note(project, title="Old plain", sources=[])
    note(project, title="Cites smith", sources=["smith2020"])
    note(project, title="Newer plain", sources=[])
    note(project, title="Newest plain", sources=[])
    monkeypatch.setattr(
        ContextCompiler, "_changed_cite_keys", lambda self, since: {"smith2020"}
    )
    text = build_brief(project)
    assert text.index("Cites smith") < text.index("Newest plain")
    assert text.index("Cites smith") < text.index("Newer plain")
    assert text.index("Cites smith") < text.index("Old plain")


def test_a_rebuild_with_no_change_is_byte_identical(project):
    project.project_md.write_text(
        "# T\n\n## Open questions\n- [q-pay] How is pay set?\n"
    )
    for i in range(12):
        kind = "thread" if i % 3 == 0 else "concept_note"
        note(project, title=f"Note {i}", kind=kind)
    _episode(project, title="Session", left_off="Done.")
    assert build_brief(project) == build_brief(project)


def test_a_large_memory_fits_the_budget_and_never_drops_the_questions(project):
    from rai.config import estimate_tokens

    project.project_md.write_text(
        "# T\n\n## Thesis\nT.\n\n## Open questions\n"
        + "".join(f"- [q-{i}] Question number {i}?\n" for i in range(6))
    )
    for i in range(50):
        gist = f"A fairly long gist number {i}. " * 6
        note(project, title=f"Note {i}", abstract=gist)
    for i in range(30):
        _episode(project, title=f"Session {i}", left_off=f"Left off {i}.")
    text = build_brief(project)
    assert estimate_tokens(text) <= 3000
    assert text.count("<note ") <= 8
    assert "Session 7" not in text.split("<last_episode")[0]
    for i in range(6):
        assert f'id="q-{i}"' in text
    assert "50 durable notes, 30 session summaries" in text


def test_unresolved_objections_come_first_when_the_draft_has_changed(project):
    cs = CommitmentsStore(project)
    (project.drafts_dir / "a.md").write_text("# A\n\nOne.\n")
    (project.drafts_dir / "b.md").write_text("# B\n\nTwo.\n")
    cs.raise_objections("drafts/a.md", [{"paras": "1", "summary": "Quiet one"}])
    cs.raise_objections("drafts/b.md", [{"paras": "1", "summary": "Loud one"}])
    cs.raise_objections("drafts/a.md", [{"paras": "2", "summary": "Dismissed one"}])
    cs.resolve_objection("O3", "dismissed")
    (project.drafts_dir / "b.md").write_text("# B\n\nTwo, changed.\n")
    text = build_brief(project)
    assert "<unresolved_objections " in text
    assert text.index("Loud one") < text.index("Quiet one")
    assert "Dismissed one" not in text
    assert 'draft_changed="yes"' in text


def test_the_brief_says_its_long_warning_once_not_on_every_block(project):
    text = build_brief(project)
    assert text.count("Lossy machine orientation summary") == 0
    assert text.count("warning=") == 0
    assert text.count('<how_to_read origin="harness">') == 1


def test_rai_open_rebuilds_the_briefing_and_reports_what_changed(
    project, monkeypatch, tmp_path
):
    import rai.cli as cli

    monkeypatch.chdir(tmp_path)
    started: list = []
    monkeypatch.setattr(cli, "_opencode_info", lambda: (True, 2, "2.0.0"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/opencode")
    monkeypatch.setattr(cli.os, "execv", lambda binary, args: started.append(binary))
    project.brief_path.parent.mkdir(parents=True, exist_ok=True)
    project.brief_path.write_text("STALE BRIEF")
    out = runner.invoke(app, ["--project", str(project.root), "open"])
    assert out.exit_code == 0 and started == ["/bin/opencode"]
    assert "<session_briefing" in project.brief_path.read_text()
    assert "No earlier session has been wrapped." in out.output
    assert "0 tending proposal(s) and 0 question(s) wait." in out.output

    _episode(project, left_off="Stopped.")
    from rai.brief import since_last_session

    first = since_last_session(project)[0]
    assert first.startswith("Since 20") and "0 source(s) ingested" in first


# Related notes where the work happens -------------------------------------------
def _ingest_two(project):
    _ingest(project)
    other = project.sources_local_dir / "other.md"
    other.write_text(SAMPLE.replace("Platform work", "Warehouse work"))
    (project.sources_local_dir / "other.md.yaml").write_text("cite_key: other2020\n")
    from rai.ingest import ingest_local as _ingest_local

    _ingest_local(project, say=lambda _: None)


def test_search_hits_name_the_notes_that_already_discuss_their_source(
    project, fake_ollama
):
    from rai.memory import notes_by_source

    _ingest_two(project)
    note(project, title="Old", sources=["writer2024"])
    note(project, title="Other source", sources=["other2020"])
    note(project, title="Newer", sources=["writer2024"])
    note(project, title="Newest", sources=["writer2024"])
    note(project, title="Newest still", sources=["writer2024", "other2020"])
    KnowledgeStore(project).record_episode("d", [], "l")  # cites nothing
    ks = KnowledgeStore(project)
    ks.archive_node("K3")

    by_source = notes_by_source(project)
    assert by_source["writer2024"][0] == "K5"  # most recently revised first
    assert "K3" not in by_source["writer2024"]  # archived
    assert not any("K6" in ids for ids in by_source.values())  # episodes excluded

    server = make_server(project)
    hits = payload(
        call(
            server,
            "search_passages",
            query="flexibility illusory riders",
            sources=["writer2024"],
            limit=3,
        )
    )["data"]
    assert hits and all(len(h["related_notes"]) <= 3 for h in hits)
    assert hits[0]["related_notes"] == by_source["writer2024"][:3]
    other = payload(
        call(
            server,
            "search_passages",
            query="flexibility",
            sources=["other2020"],
            limit=1,
        )
    )["data"]
    assert other[0]["related_notes"] == ["K5", "K2"]


def test_read_card_and_deep_read_mention_related_notes(
    project, fake_ollama, monkeypatch
):
    import rai.deep_read as dr
    from rai.cards import read_card

    _ingest(project)
    note(
        project,
        title="Mine",
        sources=["writer2024"],
        author="writer",
        writer_utterance="my idea",
        confirmed_by_writer=True,
    )
    note(project, title="Theirs", sources=["writer2024"])
    text = read_card(project, "writer2024")
    assert "Working notes that discuss this source: K2, K1 (yours)" in text
    assert "agent synthesis unless marked yours" in text
    assert "Working notes that discuss" not in read_card(project, "nobody2000")

    monkeypatch.setattr(
        dr,
        "chat_json",
        lambda *a, **k: {
            "summary": "s",
            "claims": [],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        },
    )
    res = dr.deep_read(project, target="writer2024", question="Anything?")
    assert res.data.related_notes == ["K2", "K1"]


def test_the_body_of_a_note_is_embedded_not_just_its_gist(project, fake_ollama):
    import numpy as np

    from rai.memory import EMBED_BODY_CHARS, _node_embed_text
    from tests.conftest import fake_vectors

    note(
        project,
        title="Alpha",
        abstract="A short gist.",
        body="quixotic detail " + "x" * 2000,
    )
    node = KnowledgeStore(project).node("K1")
    embedded = _node_embed_text(node)
    assert "quixotic" in embedded and len(node.body) > EMBED_BODY_CHARS
    assert embedded.endswith(node.body[:EMBED_BODY_CHARS])

    sync_knowledge_index(project)
    store = Store(project)
    blob = store.conn.execute(
        "SELECT embedding FROM knowledge_nodes WHERE node_id='K1'"
    ).fetchone()[0]
    store.close()
    vector = np.frombuffer(blob, dtype=np.float32)
    query = fake_vectors(["quixotic"])[0]
    assert float(vector @ query) > 0  # nothing but the body mentions it

    # Editing the body re-embeds the note on the next sync.
    KnowledgeStore(project).revise_node("K1", body="entirely different words")
    sync_knowledge_index(project)
    store = Store(project)
    blob = store.conn.execute(
        "SELECT embedding FROM knowledge_nodes WHERE node_id='K1'"
    ).fetchone()[0]
    store.close()
    assert float(np.frombuffer(blob, dtype=np.float32) @ query) == 0.0


def test_rolling_up_sessions_keeps_whose_idea_each_understanding_was(project):
    from datetime import date

    ks = KnowledgeStore(project)
    _episode(
        project,
        "One",
        "2026-10-03",
        left_off="a",
        understandings=[
            {"text": "Autonomy is rationed", "author": "writer"},
            {"text": "Deactivation is the stick", "author": "agent"},
        ],
    )
    _episode(
        project,
        "Two",
        "2026-10-20",
        left_off="b",
        understandings=[
            {"text": "Autonomy is rationed", "author": "writer"},
            "A plain string",
        ],
    )
    rolled = ks.rollup_episodes(30, today=date(2026, 12, 1))[0]
    ep = next(e for e in ks.episodes() if e["id"] == rolled["id"])
    assert [(u["text"], u["author"]) for u in ep["understandings_by"]] == [
        ("Autonomy is rationed", "writer"),  # the repeat is not duplicated
        ("Deactivation is the stick", "agent"),
        ("A plain string", "unknown"),
    ]
    body = ks.node(rolled["id"]).body
    assert "- (writer) Autonomy is rationed" in body
    assert "- (agent) Deactivation is the stick" in body
    assert "- A plain string" in body

    # A late session joins the same month, and the attribution survives again.
    _episode(
        project,
        "Three",
        "2026-10-30",
        left_off="c",
        understandings=[{"text": "Ratings gate shifts", "author": "writer"}],
    )
    again = ks.rollup_episodes(30, today=date(2026, 12, 1))[0]
    ep = next(e for e in ks.episodes() if e["id"] == again["id"])
    assert [(u["text"], u["author"]) for u in ep["understandings_by"]] == [
        ("Autonomy is rationed", "writer"),
        ("Deactivation is the stick", "agent"),
        ("A plain string", "unknown"),
        ("Ratings gate shifts", "writer"),
    ]


def test_the_briefing_is_identical_when_nothing_changed(project, fake_ollama):
    """OpenCode re-reads it every turn, so a rebuild that changes nothing must leave
    the prompt byte-for-byte the same, or prompt caching is lost on every turn: it
    may hold nothing time-dependent or per-call."""
    import time

    ks = KnowledgeStore(project)
    ks.create_node(title="A note", abstract="A gist.")
    ks.record_episode("We talked.", [{"text": "An idea", "author": "writer"}], "Left.")
    CommitmentsStore(project).record_decision("Keep it", writer_utterance="keep it")
    first = build_brief(project)
    time.sleep(1.2)  # long enough for any timestamp or "N seconds ago" to differ
    second = build_brief(project)
    assert first == second
    assert project.brief_path.read_text() == second
