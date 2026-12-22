import json
import re
from pathlib import Path

import anyio
import pytest

import rai.server as server_module
from rai.output import (
    AGENT_MAX_BYTES,
    AGENT_MAX_TOKENS,
    MAX_TOOL_OUTPUT_BYTES,
    tool_result_bytes,
)
from rai.provenance import ToolResult, history_provenance
from rai.server import INSTRUCTIONS, _bounded_json_result, make_server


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
        "refresh_card",
        "raise_objections",
        "resolve_objection",
        "record_decision",
        "revoke_decision",
        "set_reading_status",
        "decide_candidate",
        "judge_library_match",
        "read_candidate",
        "read_candidate_section",
        "save_candidate",
        "save_candidates",
        "trace_citations",
    }


def test_wrap_result_warns_when_a_tool_misses_the_budget():
    wrapped = server_module._wrap_result(history_provenance(), {"text": "x" * 50_000})
    assert wrapped["warnings"]
    assert "tool budget" in wrapped["warnings"][-1]


def test_bounded_json_result_trims_turns_and_names_the_next_one():
    provenance = history_provenance()
    result = {
        "turns": [{"ref": f"S1 T{turn}", "text": "x" * 2_000} for turn in range(1, 100)]
    }
    bounded, warnings = _bounded_json_result(
        result,
        ("turns",),
        "Ask for a narrower range.",
        provenance=provenance,
    )
    assert bounded["truncated"] is True
    assert (
        bounded["next_from_turn"] == int(bounded["turns"][-1]["ref"].split("T")[1]) + 1
    )
    wrapped = ToolResult(provenance=provenance, data=bounded, warnings=list(warnings))
    assert tool_result_bytes(wrapped) <= MAX_TOOL_OUTPUT_BYTES
    assert warnings and "narrower range" in warnings[0]


@pytest.mark.parametrize("key", ["hits", "sessions", "annotations"])
def test_bounded_json_result_measures_every_wrapped_list_view(key):
    provenance = history_provenance()
    result = {key: [{"text": "x" * 2_000} for _ in range(60)]}
    bounded, warnings = _bounded_json_result(
        result,
        (key,),
        "Ask for a smaller limit.",
        provenance=provenance,
    )
    assert bounded["truncated"] is True
    assert bounded[key] and len(bounded[key]) < 60
    wrapped = ToolResult(provenance=provenance, data=bounded, warnings=list(warnings))
    assert tool_result_bytes(wrapped) <= MAX_TOOL_OUTPUT_BYTES


def test_bounded_json_result_keeps_one_oversized_turn_resumable():
    provenance = history_provenance()
    result = {"turns": [{"ref": "S1 T7", "text": "x" * 100_000}]}
    bounded, warnings = _bounded_json_result(
        result,
        ("turns",),
        "Ask for a narrower range.",
        provenance=provenance,
    )
    assert bounded["truncated"] is True
    assert bounded["turns"] == []
    assert bounded["next_from_turn"] == 7
    wrapped = ToolResult(provenance=provenance, data=bounded, warnings=list(warnings))
    assert tool_result_bytes(wrapped) <= MAX_TOOL_OUTPUT_BYTES


def test_read_notes_pages_a_huge_view(project, monkeypatch):
    server = make_server(project)
    monkeypatch.setattr(
        server_module.notes_view,
        "read_notes",
        lambda *args, **kwargs: "x" * 100_000,
    )
    result = call(server, "read_notes", what="decisions")
    text = result.content[0].text
    assert len(text.encode("utf-8")) <= AGENT_MAX_BYTES
    assert "characters remain" in text
    assert "char_offset=" in text


def _follow_pages(call_page, first_page):
    """Follow page footers via call_page(offset); return joined page bodies."""
    pages = []
    text = first_page
    while True:
        marker = text.rfind("\n\n[... ")
        if marker < 0:
            pages.append(text)
            return pages
        pages.append(text[:marker])
        match = re.search(r"char_offset=(\d+)", text[marker:])
        assert match is not None
        text = call_page(int(match.group(1)))


def test_read_notes_paging_round_trip(project, monkeypatch):
    server = make_server(project)
    original = "\n".join(f"line {n} " + "word " * 30 for n in range(400))
    monkeypatch.setattr(
        server_module.notes_view, "read_notes", lambda *a, **k: original
    )

    def call_page(offset):
        return (
            call(server, "read_notes", what="decisions", char_offset=offset)
            .content[0]
            .text
        )

    first = call_page(0)
    assert len(first.encode("utf-8")) <= AGENT_MAX_BYTES
    assert "".join(_follow_pages(call_page, first)) == original
    # Non-default arguments are repeated in the footer verbatim.
    voiced = (
        call(server, "read_notes", what="objections", status="open", limit=5)
        .content[0]
        .text
    )
    assert "status='open'" in voiced and "limit=5" in voiced
    # A past-end offset returns the empty page.
    assert (
        call(server, "read_notes", what="decisions", char_offset=999_999)
        .content[0]
        .text
        == ""
    )


def test_read_card_paging_round_trip(project, monkeypatch):
    server = make_server(project)
    original = "\n".join(f"card line {n} " + "word " * 30 for n in range(400))
    monkeypatch.setattr(server_module, "_read_card", lambda *a, **k: original)

    def call_page(offset):
        return (
            call(server, "read_card", cite_key="big2024", char_offset=offset)
            .content[0]
            .text
        )

    first = call_page(0)
    assert len(first.encode("utf-8")) <= AGENT_MAX_BYTES
    assert "char_offset=" in first
    assert "".join(_follow_pages(call_page, first)) == original
    general = (
        call(server, "read_card", cite_key="big2024", part="general").content[0].text
    )
    assert "part='general'" in general


def test_read_candidate_section_no_match_fits_the_wrapped_budget(project, monkeypatch):
    server = make_server(project)
    headings = [f"{n}: " + "x" * 250 for n in range(300)]
    data = server_module.cand._bound_candidate_result(
        {
            "error": "No section matching " + "z" * 1_000,
            "headings": headings,
            "headings_total": len(headings),
        },
        max_bytes=MAX_TOOL_OUTPUT_BYTES,
    )
    monkeypatch.setattr(
        server_module.cand,
        "read_candidate_section",
        lambda *args, **kwargs: data,
    )
    result = payload(
        call(
            server,
            "read_candidate_section",
            candidate_id="cid",
            heading="missing",
        )
    )
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= (
        MAX_TOOL_OUTPUT_BYTES
    )
    assert result["data"]["truncated"] is True


def test_read_notes_signature_includes_candidate(project):
    server = make_server(project)
    tool = next(t for t in anyio.run(server.list_tools) if t.name == "read_notes")
    assert "candidate" in tool.input_schema["properties"]
    assert "limit" in tool.input_schema["properties"]


def test_server_text_says_maps_are_a_models_reading(project):
    flat = " ".join(INSTRUCTIONS.split())
    assert "Cards, maps, digests and summaries are a model's reading or summary" in flat
    assert "not the writer's own map or knowledge. They are orientation only." in flat
    server = make_server(project)
    tool = next(t for t in anyio.run(server.list_tools) if t.name == "read_notes")
    description = " ".join(tool.description.split())
    assert "corpus_map is written by a model" in description
    assert (
        "Do not attribute its themes, gaps, coverage or categories to the writer."
        in description
    )


def test_server_docstrings_say_assessments_are_the_agents():
    source = Path(server_module.__file__).read_text(encoding="utf-8")
    flat = " ".join(source.split())
    assert flat.count("The assessment fields (`serves`, `claim`, `evidence`,") == 2
    assert (
        'Write "the working categories I proposed", not "the writer\'s categories".'
        in flat
    )
    assert "The `status` and `note` are the writer's recorded decision" in flat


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
    assert '<decision id="D1" refs="ch. 3" date="' in brief
    assert "Keep the Weber comparison" in brief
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


def test_search_passages_offset_pages_and_warns(project, fake_ollama):
    from rai.ingest import ingest_local

    filler = "\n\n".join(
        f"Paragraph {n} about quokkas. " + "quokka marsupial island " * 200
        for n in range(60)
    )
    (project.sources_local_dir / "quokka.md").write_text(filler)
    (project.sources_local_dir / "quokka.md.yaml").write_text(
        "title: Quokkas\nauthors: [A. Writer]\nyear: 2024\ncite_key: quokka2024\n"
    )
    ingest_local(project, say=lambda _: None)
    server = make_server(project)
    page1 = payload(call(server, "search_passages", query="quokka", limit=10))
    assert len(page1["data"]) == 10
    assert any(
        "More hits may exist" in w and "offset=10" in w
        for w in page1.get("warnings") or []
    )
    page2 = payload(
        call(server, "search_passages", query="quokka", limit=10, offset=10)
    )

    def keys(hits):
        return [(h["cite_key"], h["location"]) for h in hits]

    from rai.search import search_with_status as domain_search
    from rai.store import Store

    store = Store(project)
    full, _, _ = domain_search(store, "quokka", limit=20)
    store.close()
    assert keys(page1["data"] + page2["data"]) == keys(full[:20])
    assert not (set(keys(page1["data"])) & set(keys(page2["data"])))
    empty = payload(
        call(server, "search_passages", query="quokka", limit=10, offset=100)
    )
    assert empty["data"] == []
    assert not any("More hits" in w for w in empty.get("warnings") or [])


def test_search_passages_clips_oversized_snippets(project, monkeypatch):
    hit = {
        "citation": "[@x, p. 1]",
        "source_id": 999_999,
        "cite_key": "x",
        "title": "T",
        "authors": [],
        "year": "",
        "location": "p. 1",
        "first_block": 0,
        "last_block": 0,
        "heading_path": "",
        "snippet": "x" * 3_000,
    }
    monkeypatch.setattr(
        server_module, "search_with_status", lambda *a, **k: ([hit], "", "")
    )
    env = payload(call(make_server(project), "search_passages", query="q"))
    assert len(env["data"][0]["snippet"]) == 2_000


def test_search_passages_no_warning_beyond_offset_clamp(project, monkeypatch):
    base_hit = {
        "citation": "[@x, p. 1]",
        "source_id": 999_999,
        "cite_key": "x",
        "title": "T",
        "authors": [],
        "year": "",
        "location": "p. 1",
        "first_block": 0,
        "last_block": 0,
        "heading_path": "",
        "snippet": "x",
    }
    seen = {}

    def fake_search(*args, **kwargs):
        seen.update(kwargs)
        return ([dict(base_hit) for _ in range(10)], "", "")

    monkeypatch.setattr(server_module, "search_with_status", fake_search)
    server = make_server(project)
    at_boundary = payload(
        call(server, "search_passages", query="q", limit=10, offset=190)
    )
    assert any("offset=200" in w for w in at_boundary.get("warnings") or [])
    past = payload(call(server, "search_passages", query="q", limit=10, offset=195))
    assert not any("More hits" in w for w in past.get("warnings") or [])
    clamped = payload(call(server, "search_passages", query="q", limit=10, offset=250))
    assert seen["offset"] == 200
    assert not any("More hits" in w for w in clamped.get("warnings") or [])


def test_read_location_defaults_and_toc_tokens(project, monkeypatch):
    server = make_server(project)
    tool = next(t for t in anyio.run(server.list_tools) if t.name == "read_location")
    assert tool.input_schema["properties"]["max_tokens"]["default"] == 2500
    assert tool.input_schema["properties"]["radius"]["default"] == 0
    deep_tool = next(t for t in anyio.run(server.list_tools) if t.name == "deep_read")
    assert deep_tool.input_schema["properties"]["passage_only"]["default"] is False
    assert deep_tool.input_schema["properties"]["max_passages"]["default"] == 0
    seen = {}

    def fake_read(store_, source, location, radius, tokens, **kwargs):
        seen.update(tokens=tokens, kwargs=kwargs)
        return {"text": "x", "truncated": False}

    monkeypatch.setattr(server_module, "_read_location", fake_read)
    payload(call(server, "read_location", source="x", location="toc", max_tokens=10))
    assert seen["tokens"] == AGENT_MAX_TOKENS
    assert seen["kwargs"]["max_bytes"] == AGENT_MAX_BYTES
    payload(
        call(server, "read_location", source="x", location="p. 1", max_tokens=99999)
    )
    assert seen["tokens"] == AGENT_MAX_TOKENS
    payload(call(server, "read_location", source="x", location="p. 1", max_tokens=0))
    assert seen["tokens"] == 1


def test_read_candidate_wrappers_clamp_to_agent_tokens(project, monkeypatch):
    seen = {}

    def fake_candidate(proj, ref, tokens=None, **kwargs):
        seen.update(tokens=tokens, kwargs=kwargs)
        return {"candidate_id": "C1"}

    monkeypatch.setattr(server_module.cand, "read_candidate", fake_candidate)
    payload(
        call(
            make_server(project),
            "read_candidate",
            doi_or_url="10.1/x",
            max_tokens=99999,
        )
    )
    assert seen["tokens"] == AGENT_MAX_TOKENS
    assert seen["kwargs"]["max_bytes"] == AGENT_MAX_BYTES

    def fake_section(proj, cid, heading, **kwargs):
        seen.update(kwargs)
        return {"text": "hi"}

    monkeypatch.setattr(server_module.cand, "read_candidate_section", fake_section)
    payload(
        call(
            make_server(project),
            "read_candidate_section",
            candidate_id="C1",
            heading="Alpha",
            offset=5,
        )
    )
    assert seen["max_tokens"] == AGENT_MAX_TOKENS
    assert seen["offset"] == 5
    assert seen["max_bytes"] == AGENT_MAX_BYTES


def test_read_history_server_next_and_max_turns(project, monkeypatch):
    from rai import history_index

    seen = {}

    def fake_read(proj, session_, **kwargs):
        seen.update(kwargs)
        return {
            "turns": [{"ref": f"S1 T{n}", "text": "hi"} for n in range(1, 21)],
            "total_turns": 45,
            "last_turn": 45,
            "truncated": True,
            "next_from_turn": 21,
        }

    monkeypatch.setattr(history_index, "read_history", fake_read)
    env = payload(call(make_server(project), "read_history", session="S1"))
    assert seen["max_turns"] == 20
    assert env["data"]["next"] == (
        "read_history(session='S1', from_turn=21, to_turn=40)"
    )


def test_read_history_lone_oversized_turn_pages_instead_of_skipping(
    project, monkeypatch
):
    from rai import history_index

    def fake_read(proj, session_, **kwargs):
        return {
            "turns": [{"ref": "S1 T7", "text": "x" * 30_000}],
            "total_turns": 9,
            "last_turn": 9,
        }

    monkeypatch.setattr(history_index, "read_history", fake_read)
    server = make_server(project)
    env = payload(call(server, "read_history", session="S1", from_turn=7, to_turn=7))
    data = env["data"]
    assert data["turns"][0]["text"]
    assert data["turns"][0]["text_truncated"] is True
    assert data["next_char_offset"] > 0
    assert f"char_offset={data['next_char_offset']}" in data["next"]
    assert not any("was skipped" in w for w in env.get("warnings") or [])
    # Following the char cursor pages the rest of the turn exactly.
    following = payload(
        call(
            server,
            "read_history",
            session="S1",
            from_turn=7,
            to_turn=7,
            char_offset=data["next_char_offset"],
        )
    )
    joined = data["turns"][0]["text"] + following["data"]["turns"][0]["text"]
    assert joined == "x" * 30_000
    assert "next_char_offset" not in following["data"]


def test_read_history_escape_dense_single_turn_pages_exactly(project, monkeypatch):
    from rai import history_index

    original = 'a"b\n' * 6_000

    def fake_read(proj, session_, **kwargs):
        return {
            "turns": [{"ref": "S1 T7", "text": original}],
            "total_turns": 9,
            "last_turn": 9,
        }

    monkeypatch.setattr(history_index, "read_history", fake_read)
    server = make_server(project)
    pages, offset = [], 0
    for _ in range(20):
        args = {"session": "S1", "from_turn": 7, "to_turn": 7}
        if offset:
            args["char_offset"] = offset
        env = payload(call(server, "read_history", **args))
        assert tool_result_bytes(ToolResult(**env)) <= AGENT_MAX_BYTES
        pages.append(env["data"]["turns"][0]["text"])
        if "next_char_offset" not in env["data"]:
            break
        offset = env["data"]["next_char_offset"]
    assert len(pages) > 1
    assert "".join(pages) == original


def test_read_history_domain_empty_page_keeps_its_cursor(project, monkeypatch):
    from rai import history_index

    def fake_read(proj, session_, **kwargs):
        return {
            "turns": [],
            "total_turns": 45,
            "last_turn": 45,
            "truncated": True,
            "next_from_turn": 41,
        }

    monkeypatch.setattr(history_index, "read_history", fake_read)
    env = payload(call(make_server(project), "read_history", session="S1"))
    assert env["data"]["next_from_turn"] == 41
    assert "from_turn=41" in env["data"]["next"]
    assert not any("skipped" in w for w in env.get("warnings") or [])


def test_list_sessions_clamps_and_marks_truncated(project, monkeypatch):
    from rai import history_index

    seen = {}

    def fake_list(proj, **kwargs):
        seen.update(kwargs)
        return {
            "sessions": [{"session": f"S{n}", "title": "t"} for n in range(50)],
            "total": 100,
        }

    monkeypatch.setattr(history_index, "list_sessions", fake_list)
    env = payload(call(make_server(project), "list_sessions", limit=100))
    assert seen["limit"] == 50
    assert env["data"]["truncated"] is True
    assert len(env["data"]["sessions"]) == 50


def test_search_history_clamps_limit(project, monkeypatch):
    from rai import history_index

    seen = {}

    def fake_search(proj, query, **kwargs):
        seen.update(kwargs)
        return {"hits": [], "sessions": [], "warnings": []}

    monkeypatch.setattr(history_index, "search_history", fake_search)
    payload(call(make_server(project), "search_history", query="x", limit=99))
    assert seen["limit"] == 10


def _seed_long_turn_session(project, monkeypatch):
    """45 turns; T3 (writer) and T30 (peer) are far larger than one page."""
    from datetime import UTC, datetime

    from rai.history import ingest_sessions

    from .test_history import export, fake_open_code, ms, peer, session, text, user

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    messages = []
    for n in range(1, 46):
        t = ms(created) + n * 1000
        if n == 3:
            body = "\n".join(f"writer line {i} " + "w" * 60 for i in range(500))
            messages.append(user(body, t))
        elif n == 30:
            body = "\n".join(f"peer line {i} " + "p" * 60 for i in range(800))
            messages.append(peer(text(body), t=t))
        else:
            messages.append(user(f"Short thought {n}.", t))
    fake_open_code(
        monkeypatch,
        [session("ses_a", created, created)],
        {"ses_a": export(*messages, sid="ses_a")},
    )
    ingest_sessions(project)


def test_read_history_long_turns_are_previews_in_ranges(project, monkeypatch):
    _seed_long_turn_session(project, monkeypatch)
    server = make_server(project)
    seen, start = [], 1
    for _ in range(10):
        env = payload(
            call(
                server,
                "read_history",
                session="S1",
                from_turn=start,
                to_turn=start + 19,
            )
        )
        data = env["data"]
        assert data["turns"], "a page must never come back empty"
        assert tool_result_bytes(ToolResult(**env)) <= AGENT_MAX_BYTES
        seen += [t["ref"] for t in data["turns"]]
        for turn in data["turns"]:
            if turn["ref"] in ("S1 T3", "S1 T30"):
                assert turn["text_truncated"] is True
                assert turn["text_chars"] > 20_000
                assert "from_turn=" in turn["text"] and "to_turn=" in turn["text"]
        if not data.get("next_from_turn"):
            break
        start = data["next_from_turn"]
    assert seen == [f"S1 T{n}" for n in range(1, 46)]


def test_read_history_single_turn_pages_exactly(project, monkeypatch):
    _seed_long_turn_session(project, monkeypatch)
    from rai.history import read_turns

    original = next(t.text for t in read_turns(project, "S1") if t.turn == 30)
    server = make_server(project)
    pages, offset = [], 0
    for _ in range(10):
        args = {"session": "S1", "from_turn": 30, "to_turn": 30}
        if offset:
            args["char_offset"] = offset
        env = payload(call(server, "read_history", **args))
        data = env["data"]
        assert tool_result_bytes(ToolResult(**env)) <= AGENT_MAX_BYTES
        pages.append(data["turns"][0]["text"])
        if "next_char_offset" not in data:
            break
        assert data["next"].startswith("read_history(session='S1', from_turn=30")
        assert f"char_offset={data['next_char_offset']}" in data["next"]
        offset = data["next_char_offset"]
    assert len(pages) > 1
    assert "".join(pages) == original


def test_read_history_char_offset_needs_a_single_turn(project, monkeypatch):
    _seed_long_turn_session(project, monkeypatch)
    env = payload(
        call(
            make_server(project),
            "read_history",
            session="S1",
            from_turn=1,
            to_turn=5,
            char_offset=10,
        )
    )
    assert "char_offset applies only" in env["data"]["error"]


def test_read_history_single_tool_turn_with_huge_payload_fits(project, monkeypatch):
    from datetime import UTC, datetime

    from rai.history import ingest_sessions

    from .test_history import export, fake_open_code, ms, peer, session, tool, user

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    big = "x" * 60_000
    messages = [
        user("Look this up.", ms(created) + 1000),
        peer(
            tool(
                "rai_search_passages",
                {"query": big},
                big,
                ms(created) + 2000,
                error=big,
            ),
            t=ms(created) + 2000,
        ),
    ]
    fake_open_code(
        monkeypatch,
        [session("ses_a", created, created)],
        {"ses_a": export(*messages, sid="ses_a")},
    )
    ingest_sessions(project)
    server = make_server(project)
    env = payload(
        call(
            server,
            "read_history",
            session="S1",
            from_turn=2,
            to_turn=2,
            include_tool_output=True,
        )
    )
    assert env["data"]["turns"], "must not be empty"
    assert tool_result_bytes(ToolResult(**env)) <= AGENT_MAX_BYTES
    tool_view = env["data"]["turns"][0]["tool"]
    assert tool_view["tool_output_truncated"] is True


@pytest.mark.parametrize("original", ["\x00\x1b" * 20_000, '"\\\n' * 15_000])
def test_read_history_high_escape_inflation_pages_in_few_calls(
    project, monkeypatch, original
):
    from rai import history_index

    monkeypatch.setattr(
        history_index,
        "read_history",
        lambda proj, s, **kw: {
            "turns": [{"ref": "S1 T7", "speaker": "peer", "text": original}],
            "total_turns": 9,
            "last_turn": 9,
        },
    )
    server = make_server(project)
    pages, offset = [], 0
    for _ in range(40):
        args = {"session": "S1", "from_turn": 7, "to_turn": 7}
        if offset:
            args["char_offset"] = offset
        env = payload(call(server, "read_history", **args))
        assert tool_result_bytes(ToolResult(**env)) <= AGENT_MAX_BYTES
        pages.append(env["data"]["turns"][0]["text"])
        if "next_char_offset" not in env["data"]:
            break
        offset = env["data"]["next_char_offset"]
    assert "".join(pages) == original
    assert (
        len(pages) <= 25
    )  # pages stay large; they must not collapse to a few characters


def test_read_history_writer_turns_get_a_larger_preview(project, monkeypatch):
    from rai import history_index
    from rai.server import HISTORY_PREVIEW_BYTES, HISTORY_PREVIEW_BYTES_WRITER

    body = "x" * (HISTORY_PREVIEW_BYTES + 1_000)
    assert len(body) < HISTORY_PREVIEW_BYTES_WRITER
    monkeypatch.setattr(
        history_index,
        "read_history",
        lambda proj, s, **kw: {
            "turns": [
                {"ref": "S1 T1", "speaker": "writer", "text": body},
                {"ref": "S1 T2", "speaker": "peer", "text": body},
            ],
            "total_turns": 2,
            "last_turn": 2,
        },
    )
    env = payload(
        call(make_server(project), "read_history", session="S1", from_turn=1, to_turn=2)
    )
    writer, peer = env["data"]["turns"]
    assert "text_truncated" not in writer and writer["text"] == body
    assert peer["text_truncated"] is True and peer["text_chars"] == len(body)


def test_read_history_digest_page_previews_long_turns(project, monkeypatch):
    from rai import history_index

    monkeypatch.setattr(
        history_index,
        "read_history",
        lambda proj, s, **kw: {
            "digest": None,
            "turns": [
                {"ref": f"S1 T{n}", "speaker": "peer", "text": "y" * 20_000}
                for n in (1, 2)
            ],
            "total_turns": 2,
            "last_turn": 2,
        },
    )
    env = payload(call(make_server(project), "read_history", session="S1"))
    assert all(t["text_truncated"] for t in env["data"]["turns"])
    assert tool_result_bytes(ToolResult(**env)) <= AGENT_MAX_BYTES


def test_read_history_last_resort_skip_never_points_the_agent_at_the_cli(
    project, monkeypatch
):
    from rai import history_index

    # A field the shaping does not bound makes the sole turn unfittable.
    monkeypatch.setattr(
        history_index,
        "read_history",
        lambda proj, s, **kw: {
            "turns": [
                {"ref": "S1 T7", "speaker": "peer", "text": "hi", "odd": "x" * 30_000}
            ],
            "total_turns": 9,
            "last_turn": 9,
        },
    )
    env = payload(
        call(make_server(project), "read_history", session="S1", from_turn=7, to_turn=7)
    )
    assert env["data"]["turns"] == []
    assert env["data"]["next_from_turn"] == 8
    assert "from_turn=8" in env["data"]["next"]
    warnings = " ".join(env.get("warnings") or [])
    assert "Turn 7" in warnings and "skipped" in warnings
    assert "rai history show" not in warnings


def test_read_location_notice_is_promoted_to_warnings(project, monkeypatch):
    server = make_server(project)

    def fake_read(store_, source, location, radius, tokens, **kwargs):
        return {
            "text": "x",
            "truncated": False,
            "coverage": {"mode": "location", "clamped": True},
            "notice": "Requested range clamped.",
        }

    from .test_deep_read import _ingest_sample

    _ingest_sample(project)
    monkeypatch.setattr(server_module, "_read_location", fake_read)
    env = payload(call(server, "read_location", source="writer2024", location="para 1"))
    assert any("clamped" in w for w in env["warnings"])


def test_read_location_truncated_notice_is_promoted_and_bounded(project, monkeypatch):
    server = make_server(project)

    def fake_read(store_, source, location, radius, tokens, **kwargs):
        return {
            "text": "x",
            "truncated": True,
            "coverage": {"mode": "location", "truncated": True},
            "notice": "Read only Chapter 1, paras 1-20 of 50; see next/resume_at.",
        }

    from .test_deep_read import _ingest_sample

    _ingest_sample(project)
    monkeypatch.setattr(server_module, "_read_location", fake_read)
    env = payload(
        call(server, "read_location", source="writer2024", location="Chapter 1")
    )
    assert env["data"]["notice"].startswith("Read only")
    assert any("Read only" in w for w in env["warnings"])
    assert len(json.dumps(env, ensure_ascii=False).encode("utf-8")) <= AGENT_MAX_BYTES


def test_deep_read_tool_description_explains_claim_flags(project):
    server = make_server(project)
    tools = anyio.run(server.list_tools)
    desc = next(t for t in tools if t.name == "deep_read").description
    assert "location_resolves" in desc
    assert "evidence_verified" in desc
    assert "verified=True" in desc
    assert "ignoring" in desc and "case" in desc and "whitespace" in desc


def test_read_location_tool_description_explains_coverage_and_conditions(project):
    server = make_server(project)
    tools = anyio.run(server.list_tools)
    desc = " ".join(
        next(t for t in tools if t.name == "read_location").description.split()
    )
    assert "radius=0" in desc
    assert "coverage" in desc and "total_paras" in desc
    assert "remains within the resolved section" in desc
    assert "when a next range exists" in desc
    assert "clip-consumed" in desc


def test_deep_read_and_refresh_card_return_actionable_llm_error(
    project, fake_ollama, monkeypatch
):
    from rai.llm import LLMError

    from .test_deep_read import _ingest_sample

    _ingest_sample(project)
    server = make_server(project)
    err = LLMError("The reading model foo/bar returned 400: unsupported_model")

    def boom_deep_read(*_args, **_kwargs):
        raise err

    def boom_build_card(*_args, **_kwargs):
        raise err

    monkeypatch.setattr(server_module, "_deep_read", boom_deep_read)
    monkeypatch.setattr(server_module, "build_card", boom_build_card)

    deep_env = payload(call(server, "deep_read", target="writer2024"))
    assert deep_env["data"]["ok"] is False
    assert deep_env["data"]["target"] == "writer2024"
    assert "400: unsupported_model" in deep_env["data"]["error"]
    assert any("400: unsupported_model" in w for w in deep_env["warnings"])

    refresh_res = call(server, "refresh_card", cite_key="writer2024")
    assert refresh_res.is_error is False
    refresh_text = refresh_res.content[0].text
    assert refresh_text.startswith("Could not rebuild card for writer2024:")
    assert "400: unsupported_model" in refresh_text
