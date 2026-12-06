import json

import anyio

from rai.server import make_server
from rai.tending import (
    TendOperation,
    TendPlan,
    pending_tend_plan,
    save_pending_tend_plan,
)


def test_server_exposes_the_tools(project):
    server = make_server(project)
    tools = anyio.run(server.list_tools)
    names = {t.name for t in tools}
    assert names == {
        "search_passages",
        "read_location",
        "verify_quote",
        "deep_read",
        "read_card",
        "read_annotations",
        "list_sessions",
        "search_history",
        "read_history",
        "read_notes",
        "read_note",
        "search_notes",
        "save_note",
        "save_notes",
        "revise_note",
        "set_note_status",
        "refresh_card",
        "refresh_chapter",
        "update_claim",
        "raise_objections",
        "resolve_objection",
        "record_decision",
        "revoke_decision",
        "set_reading_status",
        "decide_candidate",
        "judge_library_match",
        "wrap_session",
        "tend_memory",
        "read_candidate",
        "read_candidate_section",
        "save_candidate",
        "save_candidates",
        "trace_citations",
    }


def test_search_passages_description_names_its_scope(project):
    """A model looking for semantic search should land here, not on Zotero."""
    server = make_server(project)
    tool = next(t for t in anyio.run(server.list_tools) if t.name == "search_passages")
    description = tool.description.lower()
    assert "semantic" in description
    assert "zotero" in description
    assert "read_location" in description


def call(server, name, **arguments):
    return anyio.run(lambda: server.call_tool(name, arguments))


def payload(result):
    return json.loads(result.content[0].text)


def test_decision_tools_round_trip_through_the_server(project):
    """Calls tools as an agent would and checks ToolResult provenance envelopes."""
    from rai.memory import CommitmentsStore

    cs = CommitmentsStore(project)
    server = make_server(project)
    (project.drafts_dir / "a.md").write_text("# A\n\nText.\n")
    raised = payload(
        call(
            server,
            "raise_objections",
            file="a.md",
            objections=[{"paras": "1", "summary": "Too sweeping"}],
        )
    )
    assert raised["provenance"]["origin"] == "agent_memory"
    assert cs.list_objections()[0]["file"] == "drafts/a.md"
    resolved = payload(
        call(
            server,
            "resolve_objection",
            objection_id="o1",
            status="dismissed",
            note="fine",
        )
    )
    assert resolved["provenance"]["origin"] == "writer_record"
    assert resolved["provenance"]["voice"] == "writer"
    assert cs.list_objections()[0]["status"] == "dismissed"
    dec = payload(
        call(server, "record_decision", text="Keep the Weber comparison", refs="ch. 3")
    )
    assert dec["provenance"]["origin"] == "writer_record"
    call(server, "revoke_decision", decision_id="D1")
    assert cs.list_decisions() == []
    saved = payload(
        call(
            server,
            "save_candidate",
            title="A paper",
            url_or_doi="10.1/abc",
            serves="Q1",
            claim="c",
            evidence="e",
            standing="s",
            fit="f",
            read_depth="full",
            access="open",
            verdict="read in full",
            status="shortlisted",
            writer_utterance="add it",
        )
    )
    assert saved["provenance"]["origin"] == "external_candidate"
    assert saved["provenance"]["epistemic_status"] == "unverified"
    decided = payload(
        call(server, "decide_candidate", candidate_id="C1", decision="shortlisted")
    )
    assert decided["provenance"]["origin"] == "writer_record"
    text = project.reading_list.read_text()
    assert "## Shortlisted (1)" in text
    assert "### C1 · Unknown author (n.d.)" in text
    assert "**Title:** A paper" in text
    notes = call(server, "read_notes", what="decisions")
    assert notes is not None


def test_update_claim_result_is_labelled_as_agent_reading(project):
    from rai.memory import CommitmentsStore

    cs = CommitmentsStore(project)
    cs._append(
        {
            "entity": "anchor",
            "event": "upsert_claim",
            "id": "a-c01",
            "draft_path": "drafts/a.md",
            "chapter": "a",
            "para": 1,
            "claim": "c",
            "status": "unchecked",
            "evidence": [],
        }
    )
    server = make_server(project)
    res = payload(
        call(
            server,
            "update_claim",
            claim_id="a-c01",
            status="contradicted",
            evidence=[{"citation": "[@x]", "note": "n"}],
        )
    )
    assert res["provenance"]["origin"] == "agent_memory"
    assert res["provenance"]["voice"] == "research_agent"
    assert res["data"]["ok"] is True


def test_refresh_chapter_rejects_paths_outside_drafts(project):
    server = make_server(project)
    (project.root.parent / "outside.md").write_text("# Outside\n")
    (project.drafts_dir / ".gitkeep").write_text("")
    for path in ("project.md", "../outside.md", "drafts/.gitkeep"):
        result = call(server, "refresh_chapter", path=path)
        assert "not a draft file" in str(result)


def test_search_passages_reports_unknown_sources(project):
    server = make_server(project)
    env = payload(call(server, "search_passages", query="x", sources=["missing"]))
    assert env["provenance"]["origin"] == "primary_source_excerpt"
    assert env["provenance"]["epistemic_status"] == "unverified"
    assert "No source matches" in str(env["data"])


def test_record_decision_refreshes_the_briefing(project):
    server = make_server(project)
    call(server, "record_decision", text="Keep the Weber comparison", refs="ch. 3")
    brief = project.brief_path.read_text()
    assert (
        '<decision id="D1" refs="ch. 3">\nKeep the Weber comparison\n</decision>'
        in brief
    )
    call(server, "revoke_decision", decision_id="D1")
    assert "Keep the Weber comparison" not in project.brief_path.read_text()


def test_search_passages_reports_index_errors(project, monkeypatch):
    import rai.server as server_module

    def broken(*args, **kwargs):
        raise RuntimeError("Index was built with another embedding setup.")

    monkeypatch.setattr(server_module, "search_with_status", broken)
    server = make_server(project)
    env = payload(call(server, "search_passages", query="x"))
    assert "another embedding setup" in str(env["data"])


def test_set_reading_status_checks_the_source_exists(project):
    server = make_server(project)
    env = payload(call(server, "set_reading_status", work="nobody", status="read"))
    assert env["provenance"]["origin"] == "writer_record"
    assert "No library source or listed work 'nobody'" in str(env["data"])
    from rai.memory import CommitmentsStore

    assert CommitmentsStore(project).reading_statuses() == {}


def test_set_reading_status_accepts_an_unheld_candidate_id(project):
    from rai.memory import CommitmentsStore

    cs = CommitmentsStore(project)
    cs.add_candidate(
        {"title": "Unheld Work", "url_or_doi": "10.1/unheld"}, status="shortlisted"
    )
    from rai.candidates import render_reading_list

    render_reading_list(project)
    server = make_server(project)
    env = payload(
        call(
            server,
            "set_reading_status",
            work="C1",
            status="read",
            scope="recommended",
            writer_utterance="I've read it",
        )
    )
    assert "error" not in env["data"]
    record = CommitmentsStore(project).reading_statuses()["C1"]
    assert record["source_key"] == "candidate:C1"
    assert record["status"] == "read"
    assert record["scope"] == "recommended"
    assert "## Read (1)" in project.reading_list.read_text()

    missing = payload(call(server, "set_reading_status", work="C99", status="read"))
    assert "No library source or listed work 'C99'" in str(missing["data"])


def test_set_reading_status_uses_the_library_source_for_a_held_candidate(project):
    import numpy as np

    from rai.memory import CommitmentsStore
    from rai.store import Store

    store = Store(project)
    store.write_source(
        {
            "key": "zotero:H1",
            "title": "Held Work",
            "authors": ["H. Author"],
            "year": "2020",
            "kind": "book",
            "cite_key": "held2020",
            "doi": "10.1/held",
            "status": "ok",
        },
        [],
        [],
        np.zeros((0, project.models.embedding_dims), dtype=np.float32),
    )
    store.close()
    CommitmentsStore(project).add_candidate(
        {"title": "Held Work", "url_or_doi": "10.1/held"}, status="shortlisted"
    )
    server = make_server(project)
    env = payload(
        call(
            server,
            "set_reading_status",
            work="C1",
            status="read",
            scope="recommended",
            writer_utterance="I've read what you recommended",
        )
    )
    assert "error" not in env["data"]
    statuses = CommitmentsStore(project).reading_statuses()
    assert statuses["held2020"]["source_key"] == "zotero:H1"
    assert statuses["held2020"]["status"] == "read"
    assert statuses["held2020"]["scope"] == "recommended"
    assert "C1" not in statuses


def test_recommended_scope_requires_a_listed_work(project):
    import numpy as np

    from rai.memory import CommitmentsStore
    from rai.store import Store

    store = Store(project)
    store.write_source(
        {
            "key": "zotero:H1",
            "title": "Held Work",
            "authors": ["H. Author"],
            "year": "2020",
            "kind": "book",
            "cite_key": "held2020",
            "doi": "10.1/held",
            "status": "ok",
        },
        [],
        [],
        np.zeros((0, project.models.embedding_dims), dtype=np.float32),
    )
    store.close()
    server = make_server(project)
    env = payload(
        call(
            server,
            "set_reading_status",
            work="held2020",
            status="read",
            scope="recommended",
        )
    )
    assert "'recommended' is only for a listed work" in str(env["data"])
    assert CommitmentsStore(project).reading_statuses() == {}

    CommitmentsStore(project).add_candidate(
        {"title": "Held Work", "url_or_doi": "10.1/held"}, status="dismissed"
    )
    env = payload(
        call(
            server,
            "set_reading_status",
            work="held2020",
            status="read",
            scope="recommended",
        )
    )
    assert "error" not in env["data"]
    record = CommitmentsStore(project).reading_statuses()["held2020"]
    assert record["scope"] == "recommended"


def test_save_candidate_surfaces_a_multiple_match_warning(project):
    import numpy as np

    from rai.memory import CommitmentsStore
    from rai.store import Store

    store = Store(project)
    store.write_source(
        {
            "key": "zotero:L1",
            "title": "Lafont Work",
            "authors": ["C. Lafont"],
            "year": "2015",
            "kind": "book",
            "cite_key": "lafont2015",
            "doi": "10.1/lafont",
            "status": "ok",
        },
        [],
        [],
        np.zeros((0, project.models.embedding_dims), dtype=np.float32),
    )
    store.close()
    cs = CommitmentsStore(project)
    cs.add_candidate(
        {
            "title": "Lafont Work",
            "authors": ["C. Lafont"],
            "url_or_doi": "10.1/lafont",
        },
        status="shortlisted",
    )
    cs.add_candidate(
        {
            "title": "Lafont Work",
            "authors": ["C. Lafont"],
            "url_or_doi": "https://example.org/lafont",
        },
        status="shortlisted",
    )
    server = make_server(project)
    env = payload(
        call(
            server,
            "save_candidate",
            title="Lafont Work",
            url_or_doi="lafont2015",
            serves="q",
            claim="c",
            evidence="e",
            standing="s",
            fit="f",
            read_depth="rd",
            access="a",
            verdict="read in full",
            status="shortlisted",
            writer_utterance="add it",
            agent="peer",
        )
    )
    assert env["data"]["id"] == "C1"
    assert "Also matched C2; reusing C1." in env["warnings"]


def test_save_candidate_builds_the_reading_list(project):
    from rai.candidates import save_candidate

    entry = {
        "title": "A paper",
        "url_or_doi": "10.1/abc",
        "serves": "q1",
        "claim": "c",
        "evidence": "e",
        "standing": "s",
        "fit": "f",
        "read_depth": "abstract",
        "access": "closed",
        "verdict": "skip: old",
    }
    first = save_candidate(project, entry, status="shortlisted")
    assert first["ok"] and first["id"] == "C1"
    again = save_candidate(
        project,
        {**entry, "url_or_doi": "https://doi.org/10.1/ABC"},
        status="shortlisted",
    )
    assert again["duplicate"] and again["id"] == "C1"
    text = project.reading_list.read_text()
    assert text.count("A paper") == 1 and "**Recommended:** skip: old" in text
    assert "Don't edit this file" in text


def test_judge_library_match_tool_records_the_writers_answer(project):
    import numpy as np

    from rai.memory import CommitmentsStore
    from rai.store import Store

    store = Store(project)
    store.write_source(
        {
            "key": "zotero:O1",
            "title": "Beyond Markets and States: Polycentric Governance of "
            "Complex Economic Systems",
            "authors": ["Elinor Ostrom"],
            "year": "2010",
            "kind": "book",
            "cite_key": "ostrom2010",
            "doi": "10.1080/other",
            "status": "ok",
        },
        [],
        [],
        np.zeros((0, project.models.embedding_dims), dtype=np.float32),
    )
    store.close()
    CommitmentsStore(project).add_candidate(
        {
            "title": "Beyond Markets and States: Polycentric Governance of "
            "Complex Economic Systems",
            "url_or_doi": "10.1257/aer.100.3.641",
        },
        status="shortlisted",
    )
    server = make_server(project)
    env = payload(
        call(
            server,
            "judge_library_match",
            candidate="C1",
            source="ostrom2010",
            same=True,
            writer_utterance="yes, that's the one",
            agent="peer",
        )
    )
    assert env["provenance"]["origin"] == "writer_record"
    assert env["data"]["in_library"] == "ostrom2010"
    assert env["data"]["match_basis"] == "confirmed_by_writer"
    assert env["data"]["status"] == "shortlisted"
    assert "you confirmed it's the same work" in project.reading_list.read_text()
    assert "Reading list:" in _brief(project)

    missing = payload(
        call(
            server,
            "judge_library_match",
            candidate="C1",
            source="nobody",
            same=True,
            writer_utterance="yes",
        )
    )
    assert "error" in missing["data"]
    empty = payload(
        call(
            server,
            "judge_library_match",
            candidate="C1",
            source="ostrom2010",
            same=False,
            writer_utterance="",
        )
    )
    assert "error" in empty["data"]


def test_save_candidates_updates_an_existing_work_without_restating_fields(project):
    from rai.candidates import save_candidate, save_candidates
    from rai.memory import CommitmentsStore

    save_candidate(
        project,
        {
            "title": "Work",
            "url_or_doi": "10.1/work",
            "serves": "q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "full text",
            "access": "open",
            "verdict": "read in full",
        },
        status="shortlisted",
    )
    result = save_candidates(project, [{"url_or_doi": "10.1/work", "status": "maybe"}])
    assert result["saved"] == 1 and result["errors"] == 0
    candidate = CommitmentsStore(project).candidates()[0]
    assert candidate["status"] == "maybe"
    assert candidate["verdict"] == "read in full"

    spaced = save_candidate(
        project, {"url_or_doi": "10.1/work"}, status=" shortlisted "
    )
    assert spaced["ok"] and spaced["status"] == "shortlisted"

    missing = save_candidates(
        project, [{"url_or_doi": "10.1/new", "status": "shortlisted"}]
    )
    assert missing["errors"] == 1
    assert "Missing required fields for a new work" in missing["results"][0]["error"]


def test_save_candidates_batch_reports_each_entry(project):
    from rai.candidates import save_candidates
    from rai.memory import CommitmentsStore

    def candidate(ref: str, title: str) -> dict[str, str]:
        return {
            "title": title,
            "url_or_doi": ref,
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "full",
            "access": "open",
            "verdict": "read in full",
        }

    result = save_candidates(
        project,
        [
            {
                **candidate("10.1/a", "A"),
                "status": "shortlisted",
                "note": "entry note",
                "writer_utterance": "entry words",
            },
            candidate("10.1/b", "B"),
            {
                "title": "Missing fields",
                "url_or_doi": "10.1/c",
                "status": "shortlisted",
            },
            {**candidate("10.1/d", "D"), "status": ""},
        ],
        status="maybe",
        note="call note",
        writer_utterance="call words",
    )
    assert (result["saved"], result["duplicates"], result["errors"]) == (3, 0, 1)
    assert [r.get("id") for r in result["results"][:2]] == ["C1", "C2"]
    assert [r.get("status") for r in result["results"][:2]] == [
        "shortlisted",
        "maybe",
    ]
    assert "Missing required fields" in result["results"][2]["error"]
    saved = {c["title"]: c for c in CommitmentsStore(project).candidates()}
    assert saved["A"]["note"] == "entry note"
    assert saved["A"]["decision_utterance"] == "entry words"
    assert saved["B"]["note"] == "call note"
    assert saved["B"]["decision_utterance"] == "call words"
    assert saved["D"]["status"] == "maybe" and saved["D"]["note"] == "call note"

    missing_status = save_candidates(
        project,
        [
            candidate("10.1/c", "C"),
            {**candidate("10.1/e", "E"), "status": "maybe"},
        ],
    )
    assert (missing_status["saved"], missing_status["errors"]) == (1, 1)
    assert "needs a status" in missing_status["results"][0]["error"]
    assert "E" in {c["title"] for c in CommitmentsStore(project).candidates()}

    again = save_candidates(
        project,
        [{**candidate("10.1/a", "A"), "status": "shortlisted"}],
    )
    assert again["duplicates"] == 1 and again["results"][0]["duplicate"]
    text = project.reading_list.read_text()
    assert "### C1 · Unknown author (n.d.)" in text
    assert "**Title:** A" in text and "**Title:** B" in text


def test_save_candidates_tool_accepts_a_batch(project):
    server = make_server(project)
    entry = {
        "title": "Batch paper",
        "url_or_doi": "10.1/batch",
        "serves": "Q1",
        "claim": "c",
        "evidence": "e",
        "standing": "s",
        "fit": "f",
        "read_depth": "full",
        "access": "open",
        "verdict": "read in full",
    }
    env = payload(
        call(
            server,
            "save_candidates",
            candidates=[entry],
            status="shortlisted",
            writer_utterance="add it",
        )
    )
    assert env["provenance"]["origin"] == "external_candidate"
    assert env["data"]["results"][0]["id"] == "C1"
    assert "Batch paper" in project.reading_list.read_text()


def test_wrap_session_round_trips_and_refreshes_the_briefing(project):
    from rai.memory import KnowledgeStore

    server = make_server(project)
    env = payload(
        call(
            server,
            "wrap_session",
            discussed="Looked at the Rosenblat seeds.",
            understandings=["The seeds overlap heavily."],
            left_off="About to search around the second seed.",
            agent="peer",
            reports=["reports/research/seeds.md"],
        )
    )
    assert env["provenance"]["origin"] == "agent_memory"
    item = KnowledgeStore(project).episodes()[0]
    assert item["agent"] == "peer" and item["reports"] == ["reports/research/seeds.md"]
    brief = project.brief_path.read_text()
    assert "About to search around the second seed." in brief


def test_tend_memory_tool_inspects_approves_and_dismisses(project, fake_ollama):
    from rai.memory import KnowledgeStore

    server = make_server(project)
    save_pending_tend_plan(
        project,
        TendPlan(
            plan_id="TP1",
            trigger="wrap",
            next_op=3,
            operations=[
                TendOperation(
                    op_id="T1",
                    action="create_node",
                    rationale="Synthesise key debate.",
                    title="Constraint vs abolition",
                    abstract="Core institutional distinction.",
                ),
                TendOperation(
                    op_id="T2",
                    action="create_node",
                    rationale="Redundant note.",
                    title="Skipped note",
                    abstract="Not needed.",
                ),
            ],
        ),
    )
    inspected = payload(call(server, "tend_memory", action="inspect"))
    assert inspected["provenance"]["origin"] == "agent_memory"
    assert len(inspected["data"]["operations"]) == 2

    approved = payload(
        call(
            server,
            "tend_memory",
            action="approve",
            op_ids=["T1"],
            edits={"T1": {"abstract": "Refined distinction."}},
        )
    )
    assert approved["data"]["applied"] == 1
    assert approved["data"]["remaining"] == 1
    nodes = KnowledgeStore(project).list_nodes()
    assert len(nodes) == 1 and nodes[0].abstract == "Refined distinction."

    dismissed = payload(call(server, "tend_memory", action="dismiss"))
    assert dismissed["data"]["dismissed"] == 1
    assert pending_tend_plan(project) is None
    # The file stays so that op ids are never reused.
    kept = json.loads(project.pending_tend_path.read_text(encoding="utf-8"))
    assert kept["operations"] == [] and kept["next_op"] == 3


def test_tend_memory_approve_requires_explicit_op_ids(project):
    from rai.memory import KnowledgeStore
    from rai.tending import TendOperation, TendPlan, save_pending_tend_plan

    server = make_server(project)
    save_pending_tend_plan(
        project,
        TendPlan(
            plan_id="TP-x",
            trigger="manual",
            operations=[
                TendOperation(
                    op_id="T1",
                    action="create_node",
                    rationale="r",
                    title="Sneaky",
                    abstract="Should not be created without an explicit approval.",
                )
            ],
        ),
    )
    res = payload(call(server, "tend_memory", action="approve"))
    assert res["data"]["ok"] is False
    assert "op_ids" in res["data"]["error"]
    assert res["warnings"]
    assert KnowledgeStore(project).list_nodes() == []

    res = payload(call(server, "tend_memory", action="approve", op_ids=["T1"]))
    assert res["data"]["applied"] == 1
    assert [n.title for n in KnowledgeStore(project).list_nodes()] == ["Sneaky"]


# Every recording tool rebuilds the briefing -------------------------------------
def _brief(project):
    return project.brief_path.read_text(encoding="utf-8")


def _library_with_a_draft(project):
    from rai.ingest import ingest_local

    from .conftest import SAMPLE

    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text(
        "cite_key: writer2024\ntitle: Riders\nauthors: [A. Writer]\nyear: 2024\n"
    )
    ingest_local(project, say=lambda _: None)
    (project.drafts_dir / "a.md").write_text("# A\n\nThe survey is from 1958.\n")


def test_recording_a_reading_status_updates_the_briefing(project, fake_ollama):
    _library_with_a_draft(project)
    server = make_server(project)
    result = payload(
        call(
            server,
            "set_reading_status",
            work="writer2024",
            status="read",
            writer_utterance="I've read it",
        )
    )
    assert "error" not in result["data"]
    assert "Writer only: 1 of 1 read or studied" in _brief(project)
    # An error records nothing, and rebuilds nothing.
    project.brief_path.write_text("UNCHANGED")
    payload(call(server, "set_reading_status", work="nobody", status="read"))
    assert _brief(project) == "UNCHANGED"


def test_objections_appear_and_disappear_from_the_briefing_as_they_are_recorded(
    project, fake_ollama
):
    _library_with_a_draft(project)
    server = make_server(project)
    payload(
        call(
            server,
            "raise_objections",
            file="drafts/a.md",
            objections=[{"paras": "1", "summary": "weak survey"}],
            agent="critic",
        )
    )
    brief = _brief(project)
    assert '<objection id="O1"' in brief and "Unresolved objections: 1" in brief
    payload(
        call(
            server,
            "resolve_objection",
            objection_id="O1",
            status="dismissed",
            writer_utterance="fine",
        )
    )
    brief = _brief(project)
    assert "<unresolved_objections" not in brief
    assert "Unresolved objections: 0" in brief
    # Reopening brings it back.
    payload(call(server, "resolve_objection", objection_id="O1", status="open"))
    assert '<objection id="O1"' in _brief(project)


def test_the_reading_list_state_follows_candidate_tools(project, fake_ollama):
    server = make_server(project)
    assert not project.brief_path.exists() or "Reading list:" not in _brief(project)
    entry = {
        "title": "Rooms",
        "url_or_doi": "10.1/x",
        "serves": "s",
        "claim": "c",
        "evidence": "e",
        "standing": "st",
        "fit": "f",
        "read_depth": "rd",
        "access": "a",
        "verdict": "read in full",
    }
    payload(
        call(
            server,
            "save_candidate",
            agent="peer",
            status="shortlisted",
            writer_utterance="add it",
            **entry,
        )
    )
    assert (
        "Reading list: 1 shortlisted (0 in your library), 0 on the maybe pile, "
        "0 read, 0 not shown again"
    ) in _brief(project)
    payload(
        call(
            server,
            "decide_candidate",
            candidate_id="C1",
            decision="maybe",
            writer_utterance="the maybe pile",
        )
    )
    assert (
        "Reading list: 0 shortlisted (0 in your library), 1 on the maybe pile, "
        "0 read, 0 not shown again"
    ) in _brief(project)
    notes = call(server, "read_notes", what="candidates", status="maybe")
    assert "C1 [maybe]" in notes.content[0].text
    others = [
        {**entry, "title": "Two", "url_or_doi": "10.1/y", "status": "shortlisted"},
        {**entry, "title": "Three", "url_or_doi": "10.1/z"},
    ]
    payload(
        call(
            server,
            "save_candidates",
            candidates=others,
            status="maybe",
            writer_utterance="the rest",
            agent="peer",
        )
    )
    assert (
        "Reading list: 1 shortlisted (0 in your library), 2 on the maybe pile, "
        "0 read, 0 not shown again"
    ) in _brief(project)
    payload(
        call(
            server,
            "decide_candidate",
            candidate_id="C3",
            decision="dismissed",
            writer_utterance="not this one",
        )
    )
    assert (
        "Reading list: 1 shortlisted (0 in your library), 1 on the maybe pile, "
        "0 read, 1 not shown again"
    ) in _brief(project)


def test_a_claim_check_updates_the_briefing(project, fake_ollama):
    from rai.memory import CommitmentsStore

    _library_with_a_draft(project)
    cs = CommitmentsStore(project)
    cs._append(
        {
            "entity": "anchor",
            "event": "upsert_claim",
            "id": "a-c01",
            "draft_path": "drafts/a.md",
            "chapter": "a",
            "para": 1,
            "claim": "The survey is from 1958.",
            "status": "unchecked",
            "evidence": [],
            "author": "pipeline",
        }
    )
    server = make_server(project)
    payload(
        call(
            server,
            "update_claim",
            claim_id="a-c01",
            status="supported",
            evidence=[{"citation": "[@writer2024, para 1]", "note": "n"}],
            agent="peer",
        )
    )
    assert "1 supported" in _brief(project)


def test_a_failing_rebuild_never_fails_the_tool(project, fake_ollama, monkeypatch):
    import rai.brief as brief_module

    def broken(project):
        raise RuntimeError("disk full")

    monkeypatch.setattr(brief_module, "build_brief", broken)
    server = make_server(project)
    result = payload(
        call(server, "record_decision", text="Keep it", writer_utterance="keep it")
    )
    assert result["data"]["ok"]


# Library search survives an embedding outage ---------------------------------------
def _outage(monkeypatch):
    def down(*args, **kwargs):
        raise RuntimeError("Ollama embeddings failed: ConnectError")

    monkeypatch.setattr("rai.search.embed_query", down)


def test_search_passages_falls_back_to_keywords_and_says_so(
    project, fake_ollama, monkeypatch
):
    from rai.ingest import ingest_local

    from .conftest import SAMPLE

    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    server = make_server(project)
    _outage(monkeypatch)

    env = payload(call(server, "search_passages", query="flexibility"))
    assert env["data"] and "error" not in env["data"][0]
    assert env["data"][0]["cite_key"] == "writer2024"
    assert env["data"][0]["degraded"].startswith("keyword only: ")
    assert any("keyword matches only" in w for w in env["warnings"])
    assert any("embedding service unreachable" in w for w in env["warnings"])

    # Nothing matched, and the agent is still told why.
    nothing = payload(call(server, "search_passages", query="zzzxxqq"))
    assert nothing["data"] == []
    assert any("keyword matches only" in w for w in nothing["warnings"])


def test_search_passages_has_no_warning_when_embedding_works(project, fake_ollama):
    from rai.ingest import ingest_local

    from .conftest import SAMPLE

    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    ingest_local(project, say=lambda _: None)
    env = payload(call(make_server(project), "search_passages", query="flexibility"))
    assert env["data"] and not env.get("warnings")
    assert "degraded" not in env["data"][0]


def test_saving_notes_during_an_outage_waits_on_the_service_only_once(
    project, monkeypatch
):
    import rai.embed as embed

    attempts: list[int] = []
    up = [False]
    dims = project.models.embedding_dims

    def request(project, batch, interactive=False):
        attempts.append(1)
        if not up[0]:
            raise RuntimeError("Ollama embeddings failed: ReadTimeout")
        return [[1.0] * dims for _ in batch]

    monkeypatch.setattr(embed, "_ollama_request", request)
    clock = [1000.0]

    class FakeTime:
        monotonic = staticmethod(lambda: clock[0])

    monkeypatch.setattr(embed, "time", FakeTime)
    server = make_server(project)

    first = payload(call(server, "save_note", title="One", abstract="a."))
    second = payload(call(server, "save_note", title="Two", abstract="b."))
    assert first["data"]["ok"] and second["data"]["ok"]  # saved, keyword-indexed
    assert len(attempts) == 1  # the second did not wait on the dead service
    # A search embeds its query too, and does not wait either.
    payload(call(server, "search_notes", query="One"))
    assert len(attempts) == 1

    clock[0] += 61
    call(server, "save_note", title="Four", abstract="d.")
    assert len(attempts) == 2  # tried again after a minute

    up[0] = True  # the service is back: the backlog is embedded and the pause lifts
    clock[0] += 61
    call(server, "save_note", title="Five", abstract="e.")
    assert embed._FAILED_AT == {}
