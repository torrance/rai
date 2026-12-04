"""The tool-usage log, and what `rai status` makes of it."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import anyio
from typer.testing import CliRunner

import rai.opencode_sessions as oc
import rai.usage as usage
from rai.cli import app
from rai.memory import CommitmentsStore
from rai.server import make_server

runner = CliRunner()


def call(server, name, **arguments):
    return anyio.run(lambda: server.call_tool(name, arguments))


def lines(project):
    return [json.loads(x) for x in usage.log_path(project).read_text().splitlines()]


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


NOW = datetime(2026, 12, 1, tzinfo=UTC)


def at(days_ago=0, hours=0, minutes=0, seconds=0):
    """A timestamp, as the log writes it."""
    when = (
        NOW
        - timedelta(days=days_ago)
        + timedelta(hours=hours, minutes=minutes, seconds=seconds)
    )
    return when.replace(microsecond=0).isoformat()


def info(sid, created, updated):
    return oc.SessionInfo(sid, sid, created, updated, None)


def fake_sessions(monkeypatch, sessions):
    monkeypatch.setattr(usage, "project_sessions", lambda project: sessions)


def refuse_sessions(monkeypatch):
    def unavailable(project):
        raise oc.OpenCodeUnavailable("no opencode")

    monkeypatch.setattr(usage, "project_sessions", unavailable)


def test_calls_are_attributed_to_the_opencode_session_whose_window_holds_them(
    project, monkeypatch
):
    day = NOW - timedelta(days=2)
    session_a = info("ses_a", day.replace(hour=10), day.replace(hour=10, minute=30))
    session_b = info("ses_b", day.replace(hour=14), day.replace(hour=14, minute=20))
    fake_sessions(monkeypatch, [session_b, session_a])
    write_log(
        project,
        [
            # One server process made all of these, for two different sessions.
            {"ts": at(2, hours=10, minutes=5), "tool": "read_note", "process": "p"},
            {"ts": at(2, hours=10, minutes=6), "tool": "search_notes", "process": "p"},
            {
                "ts": at(2, hours=10, minutes=31),
                "tool": "read_notes",
                "process": "p",
                "what": "notes",
            },  # 1 min after A's last update
            {
                "ts": at(2, hours=14, minutes=1),
                "tool": "search_passages",
                "process": "p",
            },
            {"ts": at(2, hours=14, minutes=2), "tool": "read_note", "process": "p"},
            # Between the two sessions, and long before either.
            {"ts": at(2, hours=12), "tool": "read_note", "process": "p"},
            {"ts": at(5), "tool": "read_note", "process": "p"},
            # Outside the 30 days: ignored altogether.
            {"ts": at(90), "tool": "read_note", "process": "p"},
        ],
    )
    s = usage.usage_summary(project, now=NOW)
    assert s["sessions_estimated"] is False
    assert s["calls"] == 7 and s["sessions"] == 2
    assert s["unattributed_calls"] == 2
    assert s["memory_reads"] == 6 and s["memory_reads_attributed"] == 4
    assert s["sessions_that_read_memory"] == 2
    text = "\n".join(usage.format_usage(s))
    assert "7 tool calls in 2 session(s)" in text
    assert "notes read or searched 6 times (2.0 per session; 2 session(s)" in text
    assert "2 call(s) fall outside any OpenCode session" in text
    assert "estimated" not in text


def test_where_windows_overlap_the_latest_created_session_wins(project, monkeypatch):
    start = NOW - timedelta(days=1)
    fake_sessions(
        monkeypatch,
        [
            info("early", start, start + timedelta(hours=2)),
            info("late", start + timedelta(hours=1), start + timedelta(hours=3)),
        ],
    )
    when = (start + timedelta(hours=1, minutes=30)).isoformat()
    write_log(project, [{"ts": when, "tool": "read_note", "process": "p"}])
    s = usage.usage_summary(project, now=NOW)
    assert (s["sessions"], s["unattributed_calls"]) == (1, 0)
    assert usage._attribute(project, [{"ts": when}])[0] == ["late"]


def test_the_server_process_is_not_a_session(project, monkeypatch):
    # Two processes, one session: still one session.
    start = NOW - timedelta(hours=3)
    fake_sessions(monkeypatch, [info("only", start, start + timedelta(hours=2))])
    ts = (start + timedelta(minutes=10)).isoformat()
    write_log(
        project,
        [
            {"ts": ts, "tool": "read_note", "process": "a"},
            {"ts": ts, "tool": "read_note", "process": "b"},
        ],
    )
    assert usage.usage_summary(project, now=NOW)["sessions"] == 1


def test_without_opencode_a_long_gap_starts_a_new_estimated_session(
    project, monkeypatch
):
    refuse_sessions(monkeypatch)
    write_log(
        project,
        [
            {"ts": at(1, minutes=0), "tool": "read_note", "process": "p"},
            {"ts": at(1, minutes=20), "tool": "read_note", "process": "p"},
            {"ts": at(1, minutes=50), "tool": "save_note", "process": "p"},  # 30 min
            {"ts": at(1, minutes=82), "tool": "read_note", "process": "p"},  # 32 min
            {"ts": at(1, minutes=83), "tool": "read_note", "process": "p"},
        ],
    )
    s = usage.usage_summary(project, now=NOW)
    assert s["sessions_estimated"] is True and s["sessions"] == 2
    assert s["unattributed_calls"] == 0
    assert s["memory_reads"] == 4 and s["sessions_that_read_memory"] == 2
    assert "sessions estimated from gaps in activity" in "\n".join(
        usage.format_usage(s)
    )
    labels = usage._attribute(
        project, [{"ts": at(1, minutes=0)}, {"ts": at(1, minutes=31, seconds=1)}]
    )
    assert labels == (["estimated-1", "estimated-2"], True)
    # A 31-minute gap starts one; exactly 30 does not.
    assert usage._attribute(project, [{"ts": at(1)}, {"ts": at(1, minutes=30)}])[0] == [
        "estimated-1",
        "estimated-1",
    ]


def test_an_unreadable_timestamp_is_unattributed_not_a_crash(project, monkeypatch):
    refuse_sessions(monkeypatch)
    labels, _ = usage._attribute(project, [{"ts": "garbage"}, {"ts": at(1)}])
    assert labels == ["unattributed", "estimated-1"]


def test_the_summary_is_never_built_on_the_briefing_path():
    import inspect

    import rai.brief as brief_module
    import rai.status as status_module

    for module in (brief_module, status_module):
        assert "usage_summary" not in inspect.getsource(module)
    import rai.cli as cli_module

    assert inspect.getsource(cli_module).count("usage_summary(") == 1


def test_the_summary_counts_notes_created_revised_and_consolidated_by_month(project):
    path = project.knowledge_path
    path.parent.mkdir(parents=True, exist_ok=True)

    def event(ts, **kw):
        base = {
            "kind": "concept_note",
            "title": "t",
            "abstract": "a.",
            "body": "",
            "source_keys": [],
            "citations": [],
            "links": {},
        }
        return json.dumps({"ts": ts, **base, **kw}) + "\n"

    path.write_text(
        event("2026-10-02T00:00:00+00:00", event="create", id="K1")
        + event("2026-10-09T00:00:00+00:00", event="create", id="K2")
        + event("2026-10-10T00:00:00+00:00", event="revise", id="K1")
        + event(
            "2026-11-01T00:00:00+00:00",
            event="create",
            id="K3",
            supersedes=["K1", "K2"],
        )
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
        cs._append(
            {
                "entity": "anchor",
                "event": "upsert_claim",
                "id": f"a-c0{n}",
                "draft_path": "drafts/a.md",
                "chapter": "a",
                "para": n,
                "claim": f"claim {n}",
                "status": "unchecked",
                "evidence": [],
            }
        )
    cs.update_claim("a-c01", "supported", [{"citation": "[@x, p. 1]", "note": "n"}])
    cs.update_claim("a-c02", "partly supported", [])
    s = usage.usage_summary(project)
    counts = (s["claims_total"], s["claims_checked"], s["claims_with_evidence"])
    assert counts == (3, 2, 1)
    assert "Claims: 2 of 3 checked, 50% of those with evidence cited." in "\n".join(
        usage.format_usage(s)
    )


def test_status_shows_the_usage_summary_and_stays_quiet_with_nothing_to_say(
    project, fake_ollama, monkeypatch
):
    refuse_sessions(monkeypatch)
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
