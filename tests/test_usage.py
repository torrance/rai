"""The tool-usage log, and what `rai status` makes of it."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import anyio
from typer.testing import CliRunner

import rai.usage as usage
from rai.cli import app
from rai.memory import CommitmentsStore
from rai.server import make_server

runner = CliRunner()


def call(server, name, **arguments):
    return anyio.run(lambda: server.call_tool(name, arguments))


def lines(project):
    return [
        json.loads(x) for x in usage.log_path(project).read_text().splitlines()
    ]


def test_every_tool_call_leaves_a_line_without_its_arguments(project, fake_ollama):
    server = make_server(project)
    call(server, "save_note", title="Private title", abstract="Private gist.")
    call(server, "read_notes", what="notes")
    call(server, "read_notes", what="decisions")
    call(server, "search_notes", query="a secret query")
    entries = lines(project)
    assert [e["tool"] for e in entries] == [
        "save_note",
        "read_notes",
        "read_notes",
        "search_notes",
    ]
    assert [e.get("what") for e in entries] == [None, "notes", "decisions", None]
    assert len({e["process"] for e in entries}) == 1
    assert all(e["ts"].endswith("+00:00") for e in entries)
    raw = usage.log_path(project).read_text()
    assert "Private" not in raw and "secret" not in raw
    assert ".rai/logs" in project.rel(usage.log_path(project)).replace("\\", "/")


def test_a_logging_problem_never_stops_a_tool(
    project, fake_ollama, monkeypatch, tmp_path
):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    monkeypatch.setattr(usage, "log_path", lambda p: blocker / "logs" / "tools.jsonl")
    server = make_server(project)
    result = call(server, "save_note", title="Still works", abstract="a.")
    assert json.loads(result.content[0].text)["data"]["ok"] is True


def write_log(project, rows):
    path = usage.log_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")


def test_the_summary_counts_memory_reads_per_session_and_ignores_old_calls(project):
    now = datetime(2026, 12, 1, tzinfo=UTC)
    recent = (now - timedelta(days=2)).isoformat()
    old = (now - timedelta(days=90)).isoformat()
    write_log(
        project,
        [
            {"ts": recent, "tool": "read_note", "process": "a"},
            {"ts": recent, "tool": "search_notes", "process": "a"},
            {"ts": recent, "tool": "read_notes", "process": "a", "what": "notes"},
            {"ts": recent, "tool": "read_notes", "process": "a", "what": "claims"},
            {"ts": recent, "tool": "search_passages", "process": "b"},
            {"ts": recent, "tool": "read_note", "process": "c"},
            {"ts": old, "tool": "read_note", "process": "old"},
        ],
    )
    s = usage.usage_summary(project, now=now)
    assert s["calls"] == 6 and s["sessions"] == 3
    assert s["memory_reads"] == 4 and s["sessions_that_read_memory"] == 2
    text = "\n".join(usage.format_usage(s))
    assert "6 tool calls in 3 session(s)" in text
    assert "notes read or searched 4 times (1.3 per session; 2 session(s)" in text


def test_the_summary_counts_notes_created_revised_and_consolidated_by_month(project):
    path = project.knowledge_path
    path.parent.mkdir(parents=True, exist_ok=True)

    def event(ts, **kw):
        base = {"kind": "concept_note", "title": "t", "abstract": "a.", "body": "",
                "source_keys": [], "citations": [], "links": {}}
        return json.dumps({"ts": ts, **base, **kw}) + "\n"

    path.write_text(
        event("2026-10-02T00:00:00+00:00", event="create", id="K1")
        + event("2026-10-09T00:00:00+00:00", event="create", id="K2")
        + event("2026-10-10T00:00:00+00:00", event="revise", id="K1")
        + event("2026-11-01T00:00:00+00:00", event="create", id="K3",
                supersedes=["K1", "K2"])
        + event("2026-11-02T00:00:00+00:00", event="create", id="K4", kind="episode")
    )
    s = usage.usage_summary(project)
    assert s["by_month"] == {
        "2026-10": {"created": 2, "revised": 1},
        "2026-11": {"created": 1, "consolidated": 1},  # the episode is not a note
    }
    text = "\n".join(usage.format_usage(s))
    assert "2026-10: 2 note(s) created, 1 revised, 0 consolidated" in text
    assert "2026-11: 1 note(s) created, 0 revised, 1 consolidated" in text


def test_the_summary_says_how_well_checked_claims_are_backed(project):
    cs = CommitmentsStore(project)
    for n in range(1, 4):
        cs._append({
            "entity": "anchor", "event": "upsert_claim", "id": f"a-c0{n}",
            "draft_path": "drafts/a.md", "chapter": "a", "para": n,
            "claim": f"claim {n}", "status": "unchecked", "evidence": [],
        })
    cs.update_claim("a-c01", "supported", [{"citation": "[@x, p. 1]", "note": "n"}])
    cs.update_claim("a-c02", "partly supported", [])
    s = usage.usage_summary(project)
    counts = (s["claims_total"], s["claims_checked"], s["claims_with_evidence"])
    assert counts == (3, 2, 1)
    assert "Claims: 2 of 3 checked, 50% of those with evidence cited." in "\n".join(
        usage.format_usage(s)
    )


def test_status_shows_the_usage_summary_and_stays_quiet_with_nothing_to_say(
    project, fake_ollama
):
    args = ["--project", str(project.root), "status"]
    quiet = runner.invoke(app, args).output
    assert "tool calls" not in quiet and "created," not in quiet
    server = make_server(project)
    call(server, "save_note", title="One", abstract="a.")
    call(server, "read_note", note_id="K1")
    out = runner.invoke(app, args).output
    assert "2 tool calls in 1 session(s)" in out
    assert "notes read or searched 1 times" in out
    assert "1 note(s) created, 0 revised, 0 consolidated" in out
