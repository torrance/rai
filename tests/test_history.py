"""Conversation history: parsing, storage, search and background digests."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

import rai.history as history
import rai.history_digest as history_digest
import rai.history_index as history_index
from rai.history import (
    HistoryTurn,
    _append_jsonl,
    forget_session,
    ingest_sessions,
    parse_export,
    read_turns,
    reparse_session,
    session_index,
    sessions_path,
    turn_path,
)
from rai.history_index import (
    list_sessions,
    read_history,
    reembed_history,
    search_history,
)
from rai.opencode_sessions import SessionInfo
from rai.output import MAX_TOOL_OUTPUT_BYTES

_REAL_SPAWN_BACKGROUND = history_digest.spawn_background


def export(*messages, sid="ses_a"):
    return {"info": {"id": sid}, "messages": list(messages)}


def user(text, t):
    return {"type": "user", "text": text, "time": {"created": t}}


def peer(*items, t, agent="peer"):
    return {
        "type": "assistant",
        "agent": agent,
        "content": list(items),
        "time": {"created": t},
    }


def text(value):
    return {"type": "text", "text": value}


def reasoning(value):
    return {"type": "reasoning", "text": value}


def session(sid, created, updated, title=""):
    return SessionInfo(
        id=sid, title=title, created=created, updated=updated, directory=None
    )


def ms(value):
    return int(value.timestamp() * 1000)


def fake_open_code(monkeypatch, sessions, exports):
    monkeypatch.setattr(history, "project_sessions", lambda project: list(sessions))
    monkeypatch.setattr(history, "export_session", lambda project, sid: exports[sid])


def tool(
    name,
    args,
    result="",
    t=0,
    *,
    status="completed",
    error=None,
    metadata=None,
):
    state = {
        "status": status,
        "input": args,
        "content": [{"type": "text", "text": result}],
        "metadata": metadata if metadata is not None else {"truncated": False},
    }
    if error is not None:
        state["error"] = error
    return {
        "type": "tool",
        "name": name,
        "state": state,
        "time": {"created": t},
    }


def test_parse_export_numbers_turns_and_keeps_speakers():
    data = export(
        user("I think chapter 2 should centre on deactivation.", 1764580000000),
        peer(
            reasoning("The writer is stating a preference."),
            text("Let me record that."),
            tool(
                "rai_record_decision",
                {"text": "Centre chapter 2 on deactivation"},
                '{"ok": true, "id": "D4"}',
            ),
            text("Recorded as D4."),
            t=1764580005000,
        ),
    )

    turns = parse_export(data)

    assert [t.speaker for t in turns] == ["writer", "peer", "tool", "peer"]
    assert [t.turn for t in turns] == [1, 2, 3, 4]
    assert turns[0].text == "I think chapter 2 should centre on deactivation."
    assert turns[1].text == "Let me record that."
    assert turns[3].text == "Recorded as D4."
    assert turns[2].tool is not None
    assert turns[2].tool["name"] == "rai_record_decision"
    assert turns[2].tool["called_by"] == "peer"
    assert turns[2].tool["args"] == '{"text": "Centre chapter 2 on deactivation"}'
    assert turns[2].tool["result"] == '{"ok": true, "id": "D4"}'
    assert "rai_record_decision" in turns[2].text
    assert "D4" in turns[2].text
    assert all(t.ts and not t.ts_estimated for t in turns)


def test_tool_record_keeps_status_error_and_received_sizes(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool(
                "read",
                {"path": "a.md"},
                "",
                status="error",
                error="note_id: Missing key",
                metadata={"truncated": True},
            ),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})

    ingest_sessions(project)

    record = read_turns(project, "S1")[1].tool
    assert record["status"] == "error"
    assert record["error"] == "note_id: Missing key"
    assert record["error_chars"] == len("note_id: Missing key")
    assert record["error_clipped"] is False
    assert record["args"] == '{"path": "a.md"}'
    assert record["args_chars"] == len(record["args"])
    assert record["args_clipped"] is False
    assert record["result"] == ""
    assert record["result_chars"] == 0
    assert record["truncated_by_opencode"] is True
    assert "v" not in record
    assert "fingerprint" not in record

    shown = read_history(project, "S1", from_turn=2, to_turn=2)
    view = shown["turns"][0]["tool"]
    assert view["status"] == "error"
    assert "error" not in view
    assert view["error_chars"] == len("note_id: Missing key")
    assert view["truncated_by_opencode"] is True
    assert shown["turns"][0]["text"].startswith("[failed]")
    full = read_history(project, "S1", from_turn=2, to_turn=2, include_tool_output=True)
    assert full["turns"][0]["tool"]["error"] == "note_id: Missing key"


def test_failed_tool_uses_its_content_as_the_error(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "Missing key", status="error"),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    record = read_turns(project, "S1")[1].tool
    assert record["error"] == "Missing key"
    assert record["error_chars"] == len("Missing key")
    assert record["result"] == ""
    assert record["result_chars"] == 0
    shown = read_history(project, "S1", from_turn=2, to_turn=2)
    assert "error" not in shown["turns"][0]["tool"]
    assert "[failed]" in shown["turns"][0]["text"]
    full = read_history(project, "S1", from_turn=2, to_turn=2, include_tool_output=True)
    assert full["turns"][0]["tool"]["error"] == "Missing key"


def test_failed_marker_survives_long_arguments(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool(
                "read",
                {"query": "x" * 400},
                "",
                status="error",
                error="boom",
            ),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    shown = read_history(project, "S1", from_turn=2, to_turn=2)
    assert shown["turns"][0]["text"].startswith("[failed]")
    assert "[failed]" in history_digest.render_transcript(read_turns(project, "S1"))


def test_multiple_failed_tools_stay_compact(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read two sources.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "", status="error", error="first"),
            tool("read", {"path": "b.md"}, "", status="error", error="second"),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    result = read_history(project, "S1", include_tool_output=True)
    assert "one tool turn" in result["warning"]
    for turn in result["turns"]:
        if turn["speaker"] == "tool":
            assert "error" not in turn["tool"]
            assert turn["text"].startswith("[failed]")


def test_tool_record_clips_at_the_limits(project, monkeypatch):
    monkeypatch.setattr(history, "TOOL_ARGS_CHARS", 20)
    monkeypatch.setattr(history, "TOOL_RESULT_CHARS", 30)
    monkeypatch.setattr(history, "TOOL_ERROR_CHARS", 10)
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    args = {"body": "a" * 50}
    result = "b" * 50
    error = "c" * 50
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool("read", args, result, status="error", error=error),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})

    ingest_sessions(project)

    record = read_turns(project, "S1")[1].tool
    assert record["args_clipped"] is True
    assert record["args_chars"] > 20
    assert record["args"].endswith(f"[clipped: {record['args_chars']} chars]")
    assert record["result_clipped"] is True
    assert record["result_chars"] == 50
    assert record["result"].endswith("[clipped: 50 chars]")
    assert record["error_clipped"] is True
    assert record["error_chars"] == 50
    assert record["error"].endswith("[clipped: 50 chars]")


def test_tool_view_clips_a_large_payload_and_says_so():
    view = history_index._tool_view(
        {
            "name": "read",
            "called_by": "assistant",
            "args": "a" * 20_000,
            "result": "b" * 50_000,
        },
        full=True,
        session="S1",
        turn=2,
    )
    assert view["tool_output_truncated"] is True
    limit = MAX_TOOL_OUTPUT_BYTES // 5
    for key in ("args", "result"):
        assert len(view[key].encode("utf-8")) <= limit
        assert "truncated" in view[key]


def test_read_history_exposes_tool_payload_only_when_requested(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "The source text."),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    compact = read_history(project, "S1", from_turn=2, to_turn=2)
    record = compact["turns"][0]["tool"]
    assert record["name"] == "read"
    assert record["called_by"] == "peer"
    assert record["status"] == "completed"
    assert record["args_chars"] > 0
    assert "args" not in record
    assert "result" not in record
    assert "include_tool_output=True" in record["read"]
    assert "v" not in record
    assert "fingerprint" not in record

    full = read_history(project, "S1", from_turn=2, to_turn=2, include_tool_output=True)
    record = full["turns"][0]["tool"]
    assert json.loads(record["args"]) == {"path": "a.md"}
    assert record["result"] == "The source text."
    assert "error" not in record
    assert "read" not in record

    no_range = read_history(project, "S1", include_tool_output=True)
    assert no_range["turns"][1]["tool"]["result"] == "The source text."


def test_read_history_limits_tool_payloads_to_one_tool_turn(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read two sources.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "First source."),
            tool("read", {"path": "b.md"}, "Second source."),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    both = read_history(project, "S1", from_turn=1, to_turn=3, include_tool_output=True)
    assert len(both["turns"]) == 3
    assert all("args" not in turn.get("tool", {}) for turn in both["turns"])
    assert "one tool turn" in both["warning"]
    assert all(len(turn["text"]) <= 300 for turn in both["turns"])

    no_range = read_history(project, "S1", include_tool_output=True)
    assert all("args" not in turn.get("tool", {}) for turn in no_range["turns"])
    assert "one tool turn" in no_range["warning"]

    one = read_history(project, "S1", from_turn=2, to_turn=2, include_tool_output=True)
    assert one["turns"][0]["tool"]["result"] == "First source."
    assert "warning" not in one


def test_read_history_pagination_keeps_the_tool_flag(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    messages = [
        user(f"Thought {number}.", ms(created) + number * 1000)
        for number in range(1, 51)
    ]
    data = export(*messages, sid="ses_a")
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    result = read_history(
        project, "S1", from_turn=1, to_turn=100, include_tool_output=True
    )

    assert "from_turn=41" in result["warning"]
    assert "include_tool_output=True" in result["warning"]


def test_tool_payload_change_beyond_the_preview_is_detected(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    result = "x" * 500 + "original" + "y" * 500
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, result),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    info = session("ses_a", created, created)
    fake_open_code(monkeypatch, [info], {"ses_a": data})
    ingest_sessions(project)

    data["messages"][1]["content"][0]["state"]["content"][0]["text"] = result.replace(
        "original", "changed"
    )
    info.updated = created + timedelta(minutes=1)
    report = ingest_sessions(project)

    assert report.mismatched == ["S1"]


def test_tool_caller_change_is_detected(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "The source."),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    info = session("ses_a", created, created)
    fake_open_code(monkeypatch, [info], {"ses_a": data})
    ingest_sessions(project)

    data["messages"][1]["agent"] = "critic"
    info.updated = created + timedelta(minutes=1)
    report = ingest_sessions(project)

    assert report.mismatched == ["S1"]


def test_reingesting_an_unchanged_tool_turn_is_idempotent(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "The source."),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    info = session("ses_a", created, created)
    fake_open_code(monkeypatch, [info], {"ses_a": data})
    ingest_sessions(project)
    before = turn_path(project, "S1").read_text(encoding="utf-8")

    info.updated = created + timedelta(minutes=1)
    report = ingest_sessions(project)

    assert report.new_turns == 0
    assert report.mismatched == []
    assert turn_path(project, "S1").read_text(encoding="utf-8") == before


def test_forget_removes_the_stored_tool_payload(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    secret = "The secret tool result."
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, secret),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    info = session("ses_a", created, created)
    fake_open_code(monkeypatch, [info], {"ses_a": data})
    ingest_sessions(project)

    forget_session(project, "S1", [2], "private")
    info.updated = created + timedelta(minutes=1)
    ingest_sessions(project)

    assert secret not in turn_path(project, "S1").read_text(encoding="utf-8")
    shown = read_history(
        project, "S1", from_turn=2, to_turn=2, include_tool_output=True
    )
    assert "tool" not in shown["turns"][0]


def test_records_made_reads_beyond_the_old_preview():
    turn = HistoryTurn(
        turn=1,
        ts="",
        speaker="tool",
        text="",
        tool={
            "name": "rai_record_decision",
            "called_by": "peer",
            "status": "completed",
            "args": "",
            "result": json.dumps({"data": {"id": "D999", "padding": "x" * 5000}}),
        },
    )

    assert history_digest.records_made([turn]) == [{"id": "D999", "turn": "T1"}]


def test_records_made_ignores_source_failed_and_mutating_tools():
    source = HistoryTurn(
        turn=1,
        ts="",
        speaker="tool",
        text="",
        tool={
            "name": "rai_read_location",
            "status": "completed",
            "result": json.dumps({"data": {"id": "D4"}}),
        },
    )
    failed = HistoryTurn(
        turn=2,
        ts="",
        speaker="tool",
        text="",
        tool={
            "name": "rai_record_decision",
            "status": "error",
            "result": json.dumps({"data": {"id": "D5"}}),
        },
    )
    logically_failed = HistoryTurn(
        turn=3,
        ts="",
        speaker="tool",
        text="",
        tool={
            "name": "rai_save_candidate",
            "status": "completed",
            "result": json.dumps({"data": {"ok": False, "id": "C7"}}),
        },
    )
    mutator = HistoryTurn(
        turn=4,
        ts="",
        speaker="tool",
        text="",
        tool={
            "name": "rai_revoke_decision",
            "status": "completed",
            "result": json.dumps({"data": {"ok": True, "id": "D6"}}),
        },
    )

    assert (
        history_digest.records_made([source, failed, logically_failed, mutator]) == []
    )


def test_records_made_reads_ids_from_a_clipped_result():
    turn = HistoryTurn(
        turn=1,
        ts="",
        speaker="tool",
        text="",
        tool={
            "name": "rai_save_candidates",
            "status": "completed",
            "result": '{"data": [{"id": "C99"} [clipped: 9000 chars]',
        },
    )

    assert history_digest.records_made([turn]) == [{"id": "C99", "turn": "T1"}]


def test_history_sync_reports_old_tool_records(project, monkeypatch):
    from typer.testing import CliRunner

    from rai.cli import app

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "The source."),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    assert history.stale_tool_sessions(project) == []

    turns = read_turns(project, "S1")
    turns[1].tool = {
        "name": "read",
        "called_by": "peer",
        "args": '{"path": "a.md"}',
        "result": "The source.",
    }
    turn_path(project, "S1").write_text(
        "".join(json.dumps(turn.to_json()) + "\n" for turn in turns),
        encoding="utf-8",
    )

    assert history.stale_tool_sessions(project) == ["S1"]
    result = CliRunner().invoke(
        app, ["--project", str(project.root), "history", "sync"]
    )
    assert result.exit_code == 0
    assert "old tool records" in result.output


def test_digest_marks_a_failed_tool_turn():
    record = history._tool_record(
        tool("read", {"path": "a.md"}, "", status="error", error="Missing key"),
        "peer",
    )
    turn = HistoryTurn(
        turn=1,
        ts="2026-01-01T09:00:00+00:00",
        speaker="tool",
        text=history._tool_line(record),
        tool=record,
    )

    assert "[failed" in history_digest.render_transcript([turn])


def test_digest_aborts_if_a_turn_is_forgotten_while_summarising(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("First writer thought.", ms(created)),
        user("Second writer thought.", ms(created) + 1000),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    raw = {
        "title": "A session",
        "summary": "The writer thought.",
        "topics": [],
        "sources": [],
        "writer_positions": [],
        "agent_proposals": [],
        "open_threads": [],
        "left_off": "",
    }

    def forget_then_reply(*args, **kwargs):
        forgotten = forget_session(project, "S1", [1], "private")
        assert forgotten["warning"] == ""
        return raw

    monkeypatch.setattr(history_digest, "chat_json", forget_then_reply)

    with pytest.raises(ValueError, match="changed while it was being digested"):
        history_digest.digest_session(project, "S1")


def test_digest_aborts_if_a_tool_payload_changes_while_summarising(
    project, monkeypatch
):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "First result."),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    raw = {
        "title": "A session",
        "summary": "The writer thought.",
        "topics": [],
        "sources": [],
        "writer_positions": [],
        "agent_proposals": [],
        "open_threads": [],
        "left_off": "",
    }

    def change_then_reply(*args, **kwargs):
        turns = read_turns(project, "S1")
        turns[1].tool["result"] = "Changed result."
        turn_path(project, "S1").write_text(
            "".join(json.dumps(turn.to_json()) + "\n" for turn in turns),
            encoding="utf-8",
        )
        return raw

    monkeypatch.setattr(history_digest, "chat_json", change_then_reply)

    with pytest.raises(ValueError, match="changed while it was being digested"):
        history_digest.digest_session(project, "S1")


def test_tool_search_points_at_the_stored_payload(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Use the unique tool.", ms(created)),
        peer(
            tool("unique_tool", {"query": "marker"}, "Stored result."),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    result = search_history(project, "unique_tool", mode="exact", speaker="tool")

    assert result["hits"]
    assert "from_turn=2, to_turn=2" in result["hits"][0]["read"]
    assert "include_tool_output=True" in result["hits"][0]["read"]
    assert search_history(project, "unique_tool", mode="exact")["hits"] == []


def test_failed_tool_search_shows_the_failure(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Use the unique tool.", ms(created)),
        peer(
            tool("unique_tool", {"query": "marker"}, "", status="error", error="boom"),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    result = search_history(project, "unique_tool", mode="exact", speaker="tool")

    assert result["hits"]
    assert result["hits"][0]["text"].startswith("[failed]")
    assert "boom" in result["hits"][0]["text"]


def test_tool_turns_are_never_embedded(project, fake_ollama, monkeypatch):
    from rai.store import Store

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("The writer's thought.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "The source."),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    store = Store(project)
    try:
        history_index.sync_history_index(project, store, embed=True)
    finally:
        store.close()

    store = Store(project)
    try:
        rows = list(
            store.conn.execute(
                "SELECT speaker, embedding FROM history_turns WHERE session='S1'"
            )
        )
    finally:
        store.close()

    assert any(
        row["speaker"] == "writer" and row["embedding"] is not None for row in rows
    )
    assert all(row["embedding"] is None for row in rows if row["speaker"] == "tool")


def test_cli_history_show_can_print_tool_output(project, monkeypatch):
    from typer.testing import CliRunner

    from rai.cli import app

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read the source.", ms(created)),
        peer(
            tool(
                "read",
                {"path": "a.md"},
                "The source text.",
                metadata={"truncated": True},
            ),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    result = CliRunner().invoke(
        app,
        [
            "--project",
            str(project.root),
            "history",
            "show",
            "S1",
            "--turns",
            "2",
            "--tool-output",
        ],
    )

    assert result.exit_code == 0
    assert "args:" in result.output
    assert "result: The source text." in result.output
    assert "args_chars:" in result.output
    assert "OpenCode truncated this result" in result.output


def test_cli_history_show_suppresses_multiple_tool_payloads(project, monkeypatch):
    from typer.testing import CliRunner

    from rai.cli import app

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Read two sources.", ms(created)),
        peer(
            tool("read", {"path": "a.md"}, "", status="error", error="first"),
            tool("read", {"path": "b.md"}, "", status="error", error="second"),
            t=ms(created) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    result = CliRunner().invoke(
        app,
        [
            "--project",
            str(project.root),
            "history",
            "show",
            "S1",
            "--turns",
            "1-3",
            "--tool-output",
        ],
    )

    assert result.exit_code == 0
    assert "one tool turn" in result.output
    assert "args:" not in result.output
    assert "error:" not in result.output
    assert "[failed]" in result.output


def test_ingest_is_append_only_and_idempotent(project, monkeypatch):
    older = datetime(2026, 1, 1, 9, tzinfo=UTC)
    newer = datetime(2026, 1, 2, 9, tzinfo=UTC)
    newest = datetime(2026, 1, 3, 9, tzinfo=UTC)
    first = session("ses_older", older, older)
    second = session("ses_newer", newer, newer)
    third = session("ses_newest", newest, newest)
    exports = {
        "ses_older": export(
            user("The older thought.", ms(older)),
            peer(text("The older reply."), t=ms(older) + 5000),
            sid="ses_older",
        ),
        "ses_newer": export(
            user("The newer thought.", ms(newer)),
            sid="ses_newer",
        ),
        "ses_newest": export(
            user("The newest thought.", ms(newest)),
            sid="ses_newest",
        ),
    }
    fake_open_code(monkeypatch, [third, second, first], exports)

    partial = ingest_sessions(project, limit=1)

    assert partial.new_sessions == 1 and partial.new_turns == 1
    index = session_index(project)
    assert index["S1"]["opencode_id"] == "ses_older"
    assert index["S2"]["opencode_id"] == "ses_newer"
    assert index["S3"]["opencode_id"] == "ses_newest"
    assert read_turns(project, "S1") == []
    assert read_turns(project, "S2") == []
    assert len(read_turns(project, "S3")) == 1

    report = ingest_sessions(project)

    assert report.new_sessions == 2
    assert report.new_turns == 3
    index = session_index(project)
    assert index["S1"]["opencode_id"] == "ses_older"
    assert index["S2"]["opencode_id"] == "ses_newer"
    assert index["S3"]["opencode_id"] == "ses_newest"
    before = {
        handle: turn_path(project, handle).read_text(encoding="utf-8")
        for handle in index
    }
    before_index = sessions_path(project).read_text(encoding="utf-8")

    again = ingest_sessions(project)

    assert again.new_sessions == 0 and again.new_turns == 0
    assert sessions_path(project).read_text(encoding="utf-8") == before_index
    assert {
        handle: turn_path(project, handle).read_text(encoding="utf-8")
        for handle in index
    } == before

    exports["ses_older"]["messages"] += [
        user("A later thought.", ms(older) + 10000),
        peer(text("A later reply."), t=ms(older) + 15000),
    ]
    first.updated = older + timedelta(minutes=1)
    extended = ingest_sessions(project)

    assert extended.new_sessions == 0
    assert extended.new_turns == 2
    assert len(read_turns(project, "S1")) == 4
    assert session_index(project)["S1"]["opencode_id"] == "ses_older"
    assert session_index(project)["S2"]["opencode_id"] == "ses_newer"
    assert session_index(project)["S3"]["opencode_id"] == "ses_newest"


def test_ingest_refuses_a_changed_prefix(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    info = session("ses_a", created, created)
    data = export(
        user("The writer's first thought.", ms(created)),
        peer(text("A reply."), t=ms(created) + 5000),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [info], {"ses_a": data})
    ingest_sessions(project)
    before = turn_path(project, "S1").read_text(encoding="utf-8")

    data["messages"][0]["text"] = "A different first thought."
    info.updated = created + timedelta(minutes=1)
    report = ingest_sessions(project)

    assert report.mismatched == ["S1"]
    assert turn_path(project, "S1").read_text(encoding="utf-8") == before


def test_sessions_without_writer_turns_are_skipped(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    info = session("ses_agent", created, created)
    data = export(peer(text("Only an agent spoke."), t=ms(created)), sid="ses_agent")
    fake_open_code(monkeypatch, [info], {"ses_agent": data})

    report = ingest_sessions(project)

    assert report.new_sessions == 0 and report.new_turns == 0
    assert session_index(project) == {}
    assert not sessions_path(project).exists()
    assert not turn_path(project, "S1").exists()


def test_exact_search_labels_speaker_and_date(project, fake_ollama, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("Centre chapter 2 on deactivation.", ms(created)),
        peer(
            text("Recording that."),
            tool(
                "rai_record_decision",
                {"text": "Centre chapter 2 on deactivation"},
                '{"ok": true, "id": "D4"}',
            ),
            t=ms(created) + 5000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)

    result = search_history(project, "Centre chapter 2 on deactivation", mode="exact")

    assert result["hits"]
    hit = result["hits"][0]
    assert hit["ref"] == "S1 T1"
    assert hit["date"] == "2026-01-01"
    assert hit["speaker"] == "writer"
    assert hit["said_by"] == history_index.SAID_BY["writer"]
    assert hit["read"].startswith("read_history(session='S1'")
    assert all(other["speaker"] != "tool" for other in result["hits"])
    spaced = search_history(
        project, "  Centre chapter 2 on deactivation  ", mode="exact"
    )
    assert spaced["hits"] and spaced["hits"][0]["ref"] == "S1 T1"

    peer_only = search_history(
        project, "Centre chapter 2 on deactivation", mode="exact", speaker="peer"
    )
    assert peer_only["hits"] == []


def test_hybrid_search_survives_without_embeddings(project, fake_ollama, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(user("The riders described deactivation.", ms(created)), sid="ses_a")
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    monkeypatch.setattr(
        history_index,
        "embed_query",
        lambda project, query: (_ for _ in ()).throw(RuntimeError("no ollama")),
    )

    result = search_history(project, "deactivation")

    assert result["hits"]
    assert result["hits"][0]["matched_by"] == "words"
    assert history_index.SEARCH_DEGRADED in result["warnings"]


def test_filtered_semantic_search_finds_turns_beyond_the_vector_pool(
    project, fake_ollama, monkeypatch
):
    from rai.store import Store

    store = Store(project)
    try:
        if not store.has_vec:
            pytest.skip("sqlite-vec is not available")
    finally:
        store.close()
    monkeypatch.setattr(history_index, "POOL", 2)
    monkeypatch.setattr(history_index, "VEC_K_MAX", 4)
    monkeypatch.setattr(history_index, "_keyword_hits", lambda *args, **kwargs: [])

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    infos = []
    exports = {}
    for number in range(1, 31):
        sid = f"ses_{number:02d}"
        when = created + timedelta(minutes=number)
        body = "Deactivation is discussed here."
        if number == 30:
            body += " " + " ".join(
                f"unrelated{n}" for n in ("apples", "oranges", "pears", "plums")
            )
        infos.append(session(sid, when, when))
        exports[sid] = export(user(body, ms(when)), sid=sid)
    fake_open_code(monkeypatch, infos, exports)
    ingest_sessions(project)
    store = Store(project)
    try:
        history_index.sync_history_index(project, store, embed=True)
    finally:
        store.close()

    result = search_history(project, "deactivation", mode="semantic", session="S30")

    assert [hit["ref"] for hit in result["hits"]] == ["S30 T1"]


def test_reembed_rebuilds_history_vectors_and_marks_the_map_stale(
    project, fake_ollama, monkeypatch
):
    from rai.store import Store

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(user("The riders described deactivation.", ms(created)), sid="ses_a")
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    store = Store(project)
    try:
        history_index.sync_history_index(project, store, embed=True)
    finally:
        store.close()

    project.models.embedding_dims = 8
    monkeypatch.setattr(
        "rai.embed.embed_texts",
        lambda p, texts: np.zeros((len(texts), 8), dtype=np.float32),
    )
    monkeypatch.setattr(
        "rai.history_index.embed_query",
        lambda p, query: np.zeros(8, dtype=np.float32),
    )

    before = search_history(project, "deactivation")
    assert any("rai reembed" in warning for warning in before["warnings"])
    assert before["hits"] and all(
        hit["matched_by"] == "words" for hit in before["hits"]
    )

    reembed_history(project)

    store = Store(project)
    try:
        assert store.get_meta("hist_embed_dims") == "8"
    finally:
        store.close()
    after = search_history(project, "deactivation")
    assert not any("rai reembed" in warning for warning in after["warnings"])


def test_status_reports_missing_history_vectors(project, fake_ollama, monkeypatch):
    from typer.testing import CliRunner

    from rai.cli import app
    from rai.store import Store

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    info = session("ses_a", created, created)
    data = export(user("The riders described deactivation.", ms(created)), sid="ses_a")
    fake_open_code(monkeypatch, [info], {"ses_a": data})
    ingest_sessions(project)
    store = Store(project)
    try:
        history_index.sync_history_index(project, store, embed=True)
    finally:
        store.close()

    project.models.embedding_dims = 8
    data["messages"].append(
        user("A later thought about deactivation.", ms(created) + 2000)
    )
    info.updated = created + timedelta(minutes=1)
    ingest_sessions(project)

    state = history_index.history_index_state(project)
    assert "rai reembed" in state["mismatch"]
    assert state["missing"] == 1

    monkeypatch.setattr(
        history_index,
        "history_index_state",
        lambda project: {
            "missing": 1,
            "mismatch": "Vectors were made with an old model. Run `rai reembed`.",
        },
    )
    result = CliRunner().invoke(app, ["--project", str(project.root), "status"])
    assert result.exit_code == 0
    assert "meaning-based search is off" in result.output
    assert "missing vectors for 1 turn part(s)" in result.output


def test_later_matches_point_to_newer_turns(project, fake_ollama, monkeypatch):
    older = datetime(2026, 1, 1, 9, tzinfo=UTC)
    newer = datetime(2026, 1, 2, 9, tzinfo=UTC)
    exports = {
        "ses_older": export(
            user("Deactivation is the main threat.", ms(older)), sid="ses_older"
        ),
        "ses_newer": export(
            user("Deactivation came up again today.", ms(newer)), sid="ses_newer"
        ),
    }
    fake_open_code(
        monkeypatch,
        [session("ses_older", older, older), session("ses_newer", newer, newer)],
        exports,
    )
    ingest_sessions(project)

    result = search_history(project, "Deactivation", mode="exact")
    hits = {hit["ref"]: hit for hit in result["hits"]}

    assert "S1 T1" in hits and "S2 T1" in hits
    assert "S2 T1" in hits["S1 T1"]["later_matches"]


def test_read_history_caps_the_window(project, fake_ollama, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    messages = [
        user(f"Thought number {number}.", ms(created) + number * 1000)
        for number in range(1, 101)
    ]
    data = export(*messages, sid="ses_a")
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    directory = project.state_dir / "history_digests"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "S1.json").write_text(
        json.dumps({"covers_through_turn": 90, "digest": {"title": "Stale"}}),
        encoding="utf-8",
    )

    pending = read_history(project, "S1")
    assert pending["digest"] is None
    assert "No digest covers this session yet" in pending["digest_note"]
    assert "from_turn=91" in pending["digest_note"]

    (directory / "S1.json").write_text(
        json.dumps({"covers_through_turn": 100, "digest": {"title": "Stale"}}),
        encoding="utf-8",
    )
    covered = read_history(project, "S1")
    assert covered["digest"]["title"] == "Stale"
    assert covered["digest_note"] == history_index.DIGEST_NOTE

    result = read_history(project, "S1", from_turn=1, to_turn=100)

    assert len(result["turns"]) == 40
    assert result["turns"][0]["ref"] == "S1 T1"
    assert result["turns"][-1]["ref"] == "S1 T40"
    assert result["total_turns"] == 100 and result["last_turn"] == 100
    assert "warning" in result
    assert "from_turn=41" in result["warning"]


def test_read_history_max_turns_pages_without_overlap(
    project, fake_ollama, monkeypatch
):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    messages = [
        user(f"Thought number {number}.", ms(created) + number * 1000)
        for number in range(1, 46)
    ]
    fake_open_code(
        monkeypatch,
        [session("ses_a", created, created)],
        {"ses_a": export(*messages, sid="ses_a")},
    )
    ingest_sessions(project)
    directory = project.state_dir / "history_digests"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "S1.json").write_text(
        json.dumps({"covers_through_turn": 45, "digest": {"title": "All"}}),
        encoding="utf-8",
    )

    def walk(first):
        refs = []
        result = first
        while True:
            refs.extend(turn["ref"] for turn in result["turns"])
            if not result.get("next_from_turn"):
                assert not result.get("truncated")
                return refs
            start = result["next_from_turn"]
            result = read_history(
                project,
                "S1",
                from_turn=start,
                to_turn=min(start + 19, result["last_turn"]),
                max_turns=20,
            )
            assert len(refs) <= 45

    expected = [f"S1 T{n}" for n in range(1, 46)]
    digest_first = read_history(project, "S1", max_turns=20)
    assert digest_first["truncated"] is True
    assert digest_first["next_from_turn"] == 21
    assert walk(digest_first) == expected

    explicit = read_history(project, "S1", from_turn=1, to_turn=45, max_turns=20)
    assert explicit["truncated"] is True and explicit["next_from_turn"] == 21
    assert "Next:" not in explicit.get("warning", "")
    assert walk(explicit) == expected

    # An exact-cap range the agent asked for is not truncated, though the
    # cursor still points at the first following turn.
    exact_cap = read_history(project, "S1", from_turn=21, to_turn=40, max_turns=20)
    assert exact_cap["next_from_turn"] == 41
    assert "truncated" not in exact_cap

    # CLI-default form (no max_turns) keeps the prose Next: warning.
    default = read_history(project, "S1", from_turn=1, to_turn=100)
    assert "Next: read_history" in default["warning"]
    assert default["next_from_turn"] == 41

    # With a turn number missing mid-range, an exact-cap span yields fewer
    # than cap turns; paging must still reach the tail exactly once.
    path = turn_path(project, "S1")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:24] + lines[25:]) + "\n", encoding="utf-8")
    expected_gap = [f"S1 T{n}" for n in range(1, 46) if n != 25]
    assert walk(read_history(project, "S1", max_turns=20)) == expected_gap


def test_sync_index_updates_timestamps_without_reembedding(
    project, fake_ollama, monkeypatch
):
    from rai.store import Store

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(user("The riders described deactivation.", ms(created)), sid="ses_a")
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    store = Store(project)
    try:
        history_index.sync_history_index(project, store, embed=True)
    finally:
        store.close()

    turns = read_turns(project, "S1")
    turns[0].ts = "2026-02-02T10:00:00+00:00"
    turn_path(project, "S1").write_text(
        "".join(json.dumps(turn.to_json()) + "\n" for turn in turns),
        encoding="utf-8",
    )
    store = Store(project)
    try:
        history_index.sync_history_index(project, store, embed=False)
        row = store.conn.execute(
            "SELECT ts, embedding FROM history_turns WHERE session='S1'"
        ).fetchone()
    finally:
        store.close()

    assert row["ts"].startswith("2026-02-02")
    assert row["embedding"] is not None


def test_read_history_keeps_the_real_last_turn_after_a_gap(
    project, fake_ollama, monkeypatch
):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    messages = [
        user(f"Thought number {number}.", ms(created) + number * 1000)
        for number in range(1, 101)
    ]
    fake_open_code(
        monkeypatch,
        [session("ses_a", created, created)],
        {"ses_a": export(*messages, sid="ses_a")},
    )
    ingest_sessions(project)
    path = turn_path(project, "S1")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:49] + lines[50:]) + "\n", encoding="utf-8")

    whole = read_history(project, "S1")
    assert whole["total_turns"] == 99 and whole["last_turn"] == 100
    middle = read_history(project, "S1", from_turn=41, to_turn=200)
    assert "to_turn=100" in middle["warning"]
    page = read_history(project, "S1", from_turn=61, to_turn=200)
    assert page["last_turn"] == 100
    assert page["turns"][-1]["ref"] == "S1 T100"


def test_digest_validation_drops_unverifiable_claims(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(
        user("I'll drop the Weber comparison from chapter 2.", ms(created)),
        peer(
            text("The Weber comparison is still useful."),
            t=ms(created) + 1000,
        ),
        user("Yes, drop it.", ms(created) + 2000),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    raw = {
        "title": "Weber and chapter 2",
        "summary": "The writer decided to drop the comparison.",
        "topics": [{"label": "Weber", "turns": "T999"}],
        "sources": [],
        "writer_positions": [
            {
                "gist": "not verbatim",
                "quote": "I will drop the Weber comparison",
                "turn": "T1",
                "firmness": "decided",
            },
            {
                "gist": "agent's words",
                "quote": "The Weber comparison is still useful.",
                "turn": "T2",
                "firmness": "decided",
            },
            {
                "gist": "drop the comparison",
                "quote": "I'll drop the Weber comparison from chapter 2.",
                "turn": "T1",
                "firmness": "decided",
            },
        ],
        "agent_proposals": [
            {"gist": "not an agent turn", "turn": "T1", "writer_response": "accepted"}
        ],
        "open_threads": [],
        "left_off": "Stopped after dropping the comparison.",
    }
    monkeypatch.setattr(history_digest, "chat_json", lambda *args, **kwargs: raw)

    history_digest.digest_session(project, "S1")

    stored = json.loads(
        (project.state_dir / "history_digests" / "S1.json").read_text(encoding="utf-8")
    )
    assert stored["covers_through_turn"] == 3
    assert stored["prompt_version"]
    assert stored["digest"]["topics"] == []
    assert stored["digest"]["agent_proposals"] == []
    assert [p["gist"] for p in stored["digest"]["writer_positions"]] == [
        "drop the comparison"
    ]


def test_search_marks_a_non_covering_digest_pending(project, fake_ollama, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(user("The riders described deactivation.", ms(created)), sid="ses_a")
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    directory = project.state_dir / "history_digests"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "S1.json").write_text(
        json.dumps(
            {
                "covers_through_turn": 0,
                "digest": {
                    "title": "Deactivation notes",
                    "summary": "An earlier summary.",
                },
            }
        ),
        encoding="utf-8",
    )

    result = search_history(project, "Deactivation", mode="exact")

    session_hit = next(item for item in result["sessions"] if item["session"] == "S1")
    assert session_hit["digest"] == "pending"
    assert session_hit["summary"] == ""
    assert session_hit["digest_note"] == history_index.NO_DIGEST_NOTE
    assert "note" not in session_hit

    (directory / "S1.json").write_text(
        json.dumps(
            {
                "covers_through_turn": 1,
                "digest": {
                    "title": "Deactivation notes",
                    "summary": "A current summary.",
                },
            }
        ),
        encoding="utf-8",
    )
    covered = search_history(project, "Deactivation", mode="exact")
    session_hit = next(item for item in covered["sessions"] if item["session"] == "S1")
    assert session_hit["digest"] == "yes"
    assert session_hit["summary"] == "A current summary."
    assert session_hit["digest_note"] == history_index.DIGEST_NOTE
    assert "note" not in session_hit


def test_only_quiet_sessions_need_a_digest(project, monkeypatch):
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)
    created = now - timedelta(hours=2)
    data = export(
        user("First writer thought.", ms(created)),
        user("Second writer thought.", ms(created) + 1000),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    monkeypatch.setattr(history_digest, "_now", lambda: now)

    def set_time(when):
        turns = read_turns(project, "S1")
        for turn in turns:
            turn.ts = when.isoformat()
        turn_path(project, "S1").write_text(
            "".join(json.dumps(turn.to_json()) + "\n" for turn in turns),
            encoding="utf-8",
        )

    set_time(now - timedelta(minutes=5))
    assert history_digest.digest_candidates(project) == []
    assert [
        item["session"]
        for item in history_digest.digest_candidates(project, quiet=timedelta(0))
    ] == ["S1"]

    set_time(now - timedelta(minutes=20))
    assert [item["session"] for item in history_digest.digest_candidates(project)] == [
        "S1"
    ]

    raw = {
        "title": "A quiet session",
        "summary": "The writer thought aloud.",
        "topics": [],
        "sources": [],
        "writer_positions": [],
        "agent_proposals": [],
        "open_threads": [],
        "left_off": "",
    }
    monkeypatch.setattr(history_digest, "chat_json", lambda *args, **kwargs: raw)
    history_digest.digest_session(project, "S1")
    assert history_digest.digest_candidates(project) == []

    from rai.config import model_identity

    digest_file = project.state_dir / "history_digests" / "S1.json"
    stored = json.loads(digest_file.read_text(encoding="utf-8"))
    assert stored["model"] == model_identity(project.models.summarising)

    # A bare Ollama name and the provider-qualified spelling are one model.
    project.models.summarising = "ollama/qwen3:8b"
    stored = json.loads(digest_file.read_text(encoding="utf-8"))
    stored["model"] = "qwen3:8b"
    digest_file.write_text(json.dumps(stored), encoding="utf-8")
    assert history_digest.digest_candidates(project) == []

    # Otherwise current but written by another model: candidate, model_stale.
    stored["model"] = "opencode-go/some-other-model"
    digest_file.write_text(json.dumps(stored), encoding="utf-8")
    candidate = history_digest.digest_candidates(project)[0]
    assert candidate["session"] == "S1" and candidate["model_stale"] is True
    stored["model"] = "qwen3:8b"
    digest_file.write_text(json.dumps(stored), encoding="utf-8")
    assert history_digest.digest_candidates(project) == []

    # Prompt-changed, invalid-body and missing digests are not model-stale.
    stored = json.loads(digest_file.read_text(encoding="utf-8"))
    prompt_version = stored["prompt_version"]
    stored["prompt_version"] = "0:old"
    digest_file.write_text(json.dumps(stored), encoding="utf-8")
    assert history_digest.digest_candidates(project)[0]["model_stale"] is False
    stored = json.loads(digest_file.read_text(encoding="utf-8"))
    stored["prompt_version"] = prompt_version
    stored["digest"]["title"] = ""
    digest_file.write_text(json.dumps(stored), encoding="utf-8")
    assert history_digest.digest_candidates(project)[0]["model_stale"] is False
    digest_file.unlink()
    assert history_digest.digest_candidates(project)[0]["model_stale"] is False
    history_digest.digest_session(project, "S1")
    assert history_digest.digest_candidates(project) == []

    # Genuinely behind AND model-changed: behind wins (not deferrable).
    stored = json.loads(digest_file.read_text(encoding="utf-8"))
    stored["model"] = "opencode-go/some-other-model"
    digest_file.write_text(json.dumps(stored), encoding="utf-8")
    assert history_digest.digest_candidates(project)[0]["model_stale"] is True

    _append_jsonl(
        turn_path(project, "S1"),
        [
            HistoryTurn(
                turn=3,
                ts=(now - timedelta(minutes=20)).isoformat(),
                speaker="writer",
                text="A third thought after the digest.",
            ).to_json()
        ],
    )
    assert [item["session"] for item in history_digest.digest_candidates(project)] == [
        "S1"
    ]
    # Behind by new turns wins over model-stale: not deferrable.
    assert history_digest.digest_candidates(project)[0]["model_stale"] is False


def test_background_run_skips_when_locked(project):
    with history_digest.try_lock(project) as locked:
        assert locked
        result = history_digest.run_background(project)

    assert result == {"skipped": "another run is in progress"}


def test_background_run_defers_model_stale_before_the_cap(project, monkeypatch):
    from types import SimpleNamespace

    import rai.brief
    import rai.history
    import rai.history_index

    monkeypatch.setattr(
        rai.history,
        "ingest_sessions",
        lambda project: SimpleNamespace(unavailable="", mismatched=[]),
    )
    monkeypatch.setattr(rai.history_index, "sync_history_index", lambda *a, **k: {})
    monkeypatch.setattr(rai.history_index, "sync_links", lambda project: (0, ""))
    monkeypatch.setattr(rai.brief, "build_brief", lambda project: "")
    written: list[str] = []
    monkeypatch.setattr(
        history_digest,
        "digest_candidates",
        lambda project, quiet: [
            {"session": "S_old", "model_stale": True},
            {"session": "S_new", "model_stale": False},
        ],
    )
    monkeypatch.setattr(
        history_digest, "digest_session", lambda project, handle: written.append(handle)
    )
    result = history_digest.run_background(
        project, max_digests=1, defer_model_only=True
    )
    # Filter-before-cap: the one slot goes to the changed-content digest.
    assert written == ["S_new"]
    assert (
        result["digested"] == 1 and result["deferred"] == 1 and result["failed"] == []
    )

    # Without deferral the model-stale candidate is digested first as usual.
    written.clear()
    result = history_digest.run_background(project, max_digests=1)
    assert written == ["S_old"]
    assert (
        result["digested"] == 1 and result["deferred"] == 0 and result["failed"] == []
    )


def test_status_partitions_waiting_digests_by_model(project, monkeypatch):
    from typer.testing import CliRunner

    import rai.status
    from rai.cli import app
    from rai.status import Status

    monkeypatch.setattr(
        rai.status,
        "compute",
        lambda project: Status(
            stale_cards=["k"],
            stale_reasons={"card:k": ["card model changed"]},
        ),
    )
    monkeypatch.setattr(
        "rai.history_digest.digest_candidates",
        lambda project, quiet=None: [
            {"session": "S1", "model_stale": False},
            {"session": "S2", "model_stale": True},
        ],
    )
    result = CliRunner().invoke(app, ["--project", str(project.root), "status"])
    assert result.exit_code == 0, result.output
    assert "1 waiting for a digest, 1 deferred" in result.output
    assert "`rai refresh --all-stale`" in result.output
    assert "run `rai refresh` for changed content" in result.output


def test_history_digest_cli_defers_model_stale_by_default(project, monkeypatch):
    from typer.testing import CliRunner

    import rai.history_digest
    from rai.cli import app

    candidates = [
        {"session": "S_old", "chars": 10, "turns": 2, "model_stale": True},
        {"session": "S_new", "chars": 20, "turns": 3, "model_stale": False},
    ]
    monkeypatch.setattr(
        rai.history_digest, "digest_candidates", lambda project, quiet=None: candidates
    )
    root = str(project.root)
    out = CliRunner().invoke(app, ["--project", root, "history", "digest", "--dry-run"])
    assert out.exit_code == 0, out.output
    assert "S_new" in out.output and "S_old" not in out.output
    assert "1 session(s) deferred" in out.output

    out = CliRunner().invoke(
        app,
        ["--project", root, "history", "digest", "--dry-run", "--all-stale"],
    )
    assert "S_old" in out.output and "S_new" in out.output
    assert "deferred" not in out.output

    seen: dict = {}

    def fake_run(project, **kwargs):
        seen.update(kwargs)
        return {"skipped": "", "digested": 0, "deferred": 2, "failed": []}

    monkeypatch.setattr(rai.history_digest, "run_background", fake_run)
    out = CliRunner().invoke(app, ["--project", root, "history", "digest"])
    assert out.exit_code == 0, out.output
    assert seen["defer_model_only"] is True
    assert "2 digest(s) deferred" in out.output
    assert "--all-stale" in out.output

    out = CliRunner().invoke(
        app, ["--project", root, "history", "digest", "--all-stale"]
    )
    assert seen["defer_model_only"] is False


def test_brief_shows_recent_sessions_and_dated_decisions(project, monkeypatch):
    from rai.audit import audit
    from rai.brief import build_brief
    from rai.history_index import link_for, sync_links
    from rai.memory import CommitmentsStore
    from rai.notes import read_notes
    from rai.store import now

    created = (datetime.now(UTC) - timedelta(days=2)).replace(
        hour=9, minute=0, second=0, microsecond=0
    )
    utterance = "I'll drop the Weber comparison from chapter 2."
    second = "Maybe the survey should stay after all."
    data = export(
        user(utterance, ms(created)),
        user("A passing thought.", ms(created) + 1000),
        user("Another passing thought.", ms(created) + 2000),
        user("One more.", ms(created) + 3000),
        user("And another.", ms(created) + 4000),
        user("I've read the whole book.", ms(created) + 5000),
        user("Still thinking.", ms(created) + 6000),
        user("A later thought.", ms(created) + 7000),
        user("One more aside.", ms(created) + 8000),
        user(second, ms(created) + 9000),
        sid="ses_a",
    )
    newer_created = (created + timedelta(days=1)).replace(hour=23, minute=59, second=30)
    newer_last = newer_created + timedelta(minutes=1)
    newer = export(
        user("A thought in the newer session.", ms(newer_created)),
        peer(
            text("Recording that."),
            tool(
                "rai_record_decision",
                {"text": "Record the writer's thought"},
                '{"ok": true, "id": "D1"}',
            ),
            t=ms(newer_created) + 60_000,
        ),
        user("Another thought there.", ms(newer_last)),
        sid="ses_b",
    )
    fake_open_code(
        monkeypatch,
        [
            session("ses_a", created, created),
            session("ses_b", newer_created, newer_created, title="The newer session"),
        ],
        {"ses_a": data, "ses_b": newer},
    )
    ingest_sessions(project)
    monkeypatch.setattr("rai.memory.now", lambda: created.isoformat())
    decisions = CommitmentsStore(project)
    decisions.record_decision(
        "Drop the Weber comparison", writer_utterance=utterance, agent="peer"
    )
    decisions.set_reading_status(
        "book2020", "read", writer_utterance="I've read the whole book."
    )
    linked, link_warning = sync_links(project)
    assert linked == 2
    assert link_warning == ""
    assert link_for(project, "D1") == "S1 T1"
    assert link_for(project, "reading:book2020") == "S1 T6"
    assert "(said in S1 T1)" in read_notes(project, "decisions")
    reading_rows = [
        row for row in audit(project).writer_records if row.kind == "reading"
    ]
    assert reading_rows and reading_rows[0].said_in == "S1 T6"

    digest = {
        "session": "S1",
        "opencode_id": "ses_a",
        "covers_through_turn": 10,
        "prompt_version": "test",
        "model": "test",
        "generated_at": now(),
        "digest": {
            "title": "Deactivation",
            "summary": "The writer dropped the Weber comparison.",
            "topics": [],
            "sources": [],
            "writer_positions": [
                {
                    "gist": "drop Weber",
                    "quote": utterance,
                    "turn": "T1",
                    "firmness": "decided",
                },
                {
                    "gist": "keep survey",
                    "quote": second,
                    "turn": "T10",
                    "firmness": "decided",
                },
            ],
            "agent_proposals": [],
            "open_threads": [],
            "left_off": "Next: revise chapter 2.",
        },
    }
    directory = project.state_dir / "history_digests"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "S1.json").write_text(json.dumps(digest), encoding="utf-8")

    brief = build_brief(project)

    recent = brief[brief.index("<recent_sessions ") : brief.index("</recent_sessions>")]
    assert recent.index('id="S2"') < recent.index('id="S1"')
    assert re.search(r'<session [^>]*id="S2"[^>]*digest="pending"', recent)
    newer_tag = re.search(r'<session [^>]*id="S2"[^>]*>', recent).group(0)
    assert f'date="{newer_last.date().isoformat()}"' in newer_tag
    assert f'date="{newer_created.date().isoformat()}"' not in newer_tag
    assert "read_history(session='S2'" in recent
    assert "Deactivation" in recent and "Next: revise chapter 2." in recent
    assert re.search(r'<decision id="D1"[^>]*\bdate="\d{4}-\d{2}-\d{2}"', brief)
    assert 'said_in="S1 T1"' in brief
    assert "<possibly_unrecorded" not in brief
    for gone in ("working_memory", "pending_tend_plan", "last_episode"):
        assert f"<{gone}" not in brief

    listed = {item["session"]: item for item in list_sessions(project)["sessions"]}
    assert listed["S2"]["digest"] == "pending"
    assert listed["S2"]["title"] == "The newer session"
    assert listed["S2"]["summary"] == ""

    newer_digest = {
        "session": "S2",
        "opencode_id": "ses_b",
        "covers_through_turn": 4,
        "prompt_version": "test",
        "model": "test",
        "generated_at": now(),
        "digest": {
            "title": "The newer session",
            "summary": "The writer thought aloud.",
            "topics": [],
            "sources": [],
            "writer_positions": [
                {
                    "gist": "an unrecorded decision",
                    "quote": "A thought in the newer session.",
                    "turn": "T1",
                    "firmness": "decided",
                }
            ],
            "agent_proposals": [],
            "open_threads": [],
            "left_off": "",
        },
    }
    (directory / "S2.json").write_text(json.dumps(newer_digest), encoding="utf-8")
    with_possible = build_brief(project)
    assert "<possibly_unrecorded" in with_possible
    assert "S2 T1" in with_possible
    assert f"S2, {newer_last.date().isoformat()}" in with_possible
    assert f"S2, {newer_created.date().isoformat()}" not in with_possible
    listed = {item["session"]: item for item in list_sessions(project)["sessions"]}
    assert listed["S2"]["digest"] == "yes"
    assert listed["S2"]["summary"] == "The writer thought aloud."

    newer_digest["digest"]["records_made"] = [{"id": "D1", "turn": "T3"}]
    (directory / "S2.json").write_text(json.dumps(newer_digest), encoding="utf-8")
    recorded = build_brief(project)
    assert "<possibly_unrecorded" not in recorded


def test_reembed_reports_history_embedding_failures(project, monkeypatch):
    from rai.reembed import reembed

    monkeypatch.setattr(
        history_index,
        "sync_history_index",
        lambda *args, **kwargs: {"warning": "index warning"},
    )

    def fail_embed(*args, **kwargs):
        raise RuntimeError("embedding down")

    monkeypatch.setattr(history_index, "_embed_all_rows", fail_embed)
    said: list[str] = []

    result = reembed(project, say=said.append)

    assert len(result["warnings"]) == 2
    assert result["warnings"][0] == "index warning"
    assert "embedding down" in result["warnings"][1]
    assert any("Re-embedded 0 history turn parts" in line for line in said)
    assert any("history embeddings failed" in line for line in said)
    assert result["history_turns"] == 0 and result["history_digests"] == 0


def test_background_run_reports_stage_failures_instead_of_success(project, monkeypatch):
    from types import SimpleNamespace

    import rai.brief
    import rai.history
    import rai.history_index

    monkeypatch.setattr(
        rai.history,
        "ingest_sessions",
        lambda project: SimpleNamespace(
            unavailable="OpenCode unavailable", mismatched=[]
        ),
    )
    monkeypatch.setattr(
        rai.history_index,
        "sync_history_index",
        lambda *a, **k: {"warning": "embedding down"},
    )
    monkeypatch.setattr(
        rai.history_index,
        "sync_links",
        lambda project: (_ for _ in ()).throw(RuntimeError("links failed")),
    )
    monkeypatch.setattr(
        rai.brief,
        "build_brief",
        lambda project: (_ for _ in ()).throw(RuntimeError("brief failed")),
    )
    monkeypatch.setattr(history_digest, "digest_candidates", lambda *a, **k: [])
    messages: list[str] = []
    result = history_digest.run_background(
        project, say=lambda message: messages.append(message)
    )
    assert result["digested"] == 0
    assert any("history import failed: OpenCode unavailable" in m for m in messages)
    assert any("history embeddings failed: embedding down" in m for m in messages)
    assert any("history links failed: links failed" in m for m in messages)
    assert any("briefing rebuild failed: brief failed" in m for m in messages)
    assert not any("briefing rebuilt" in m for m in messages)


def test_background_digest_discovery_failure_has_no_duplicate_completion(
    project, monkeypatch
):
    from types import SimpleNamespace

    import rai.brief
    import rai.history
    import rai.history_index

    monkeypatch.setattr(
        rai.history,
        "ingest_sessions",
        lambda project: SimpleNamespace(
            unavailable="", mismatched=[], new_sessions=0, new_turns=0
        ),
    )
    monkeypatch.setattr(rai.history_index, "sync_history_index", lambda *a, **k: {})
    monkeypatch.setattr(rai.history_index, "sync_links", lambda project: (0, ""))
    monkeypatch.setattr(rai.brief, "build_brief", lambda project: "")
    monkeypatch.setattr(
        history_digest,
        "digest_candidates",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("listing failed")),
    )
    messages: list[str] = []
    history_digest.run_background(project, say=lambda message: messages.append(message))
    failure = [m for m in messages if "history digests unavailable:" in m]
    assert failure == ["  history digests unavailable: listing failed"]


def test_background_run_reports_link_warning_instead_of_success(project, monkeypatch):
    from types import SimpleNamespace

    import rai.brief
    import rai.history
    import rai.history_index

    monkeypatch.setattr(
        rai.history,
        "ingest_sessions",
        lambda project: SimpleNamespace(
            unavailable="", mismatched=[], new_sessions=0, new_turns=0
        ),
    )
    monkeypatch.setattr(rai.history_index, "sync_history_index", lambda *a, **k: {})
    monkeypatch.setattr(
        rai.history_index,
        "sync_links",
        lambda project: (0, "History links were not rebuilt: bad session"),
    )
    monkeypatch.setattr(rai.brief, "build_brief", lambda project: "")
    monkeypatch.setattr(history_digest, "digest_candidates", lambda *a, **k: [])
    messages: list[str] = []
    history_digest.run_background(project, say=lambda message: messages.append(message))
    assert any(
        "history links failed: History links were not rebuilt: bad session" in m
        for m in messages
    )
    assert not any("history links updated" in m for m in messages)


def test_reembed_cli_exits_nonzero_on_a_history_warning(project, monkeypatch):
    from typer.testing import CliRunner

    import rai.reembed as reembed_module
    from rai.cli import app

    monkeypatch.setattr(
        reembed_module,
        "reembed",
        lambda project, say: {
            "chunks": 0,
            "history_turns": 0,
            "history_digests": 0,
            "warnings": ["embedding down"],
        },
    )

    result = CliRunner().invoke(app, ["--project", str(project.root), "reembed"])

    assert result.exit_code == 1
    assert "embedding down" in result.output


def test_forget_warns_when_links_cannot_be_rebuilt(project, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(user("A thought to forget.", ms(created)), sid="ses_a")
    fake_open_code(monkeypatch, [session("ses_a", created, created)], {"ses_a": data})
    ingest_sessions(project)
    monkeypatch.setattr(
        history_index, "history_sessions", lambda project: ([], ["unreadable"])
    )

    result = forget_session(project, "S1", [1], "private")

    assert "History links were not rebuilt" in result["warning"]
    assert "rai history sync --reparse" in result["warning"]


def test_forget_blanks_turns_and_survives_reingest(project, fake_ollama, monkeypatch):
    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    secret = "The secret phrase is deactivation by algorithm."
    info = session("ses_a", created, created)
    data = export(
        user(secret, ms(created)),
        user("A second thought.", ms(created) + 1000),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [info], {"ses_a": data})
    ingest_sessions(project)
    assert search_history(project, "secret phrase", mode="exact")["hits"]
    directory = project.state_dir / "history_digests"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "S1.json").write_text("{}", encoding="utf-8")
    from rai.brief import build_brief
    from rai.history_index import link_for, sync_links
    from rai.memory import CommitmentsStore

    monkeypatch.setattr("rai.memory.now", lambda: created.isoformat())
    CommitmentsStore(project).record_decision(
        "Keep the deactivation analysis", writer_utterance=secret
    )
    linked, link_warning = sync_links(project)
    assert linked == 1
    assert link_warning == ""
    assert link_for(project, "D1") == "S1 T1"
    assert 'said_in="S1 T1"' in build_brief(project)

    forgotten = forget_session(project, "S1", [1], "private")
    assert forgotten["warning"] == ""

    assert link_for(project, "D1") == ""
    assert 'said_in="S1 T1"' not in build_brief(project)

    events = [
        json.loads(line)
        for line in (project.ledger_dir / "history" / "forgotten.jsonl")
        .read_text(encoding="utf-8")
        .split("\n")
        if line.strip()
    ]
    assert events[-1]["turns"] == [1]
    stored = read_turns(project, "S1")
    assert stored[0].forgotten and stored[0].text == "" and stored[0].tool is None
    assert secret not in turn_path(project, "S1").read_text(encoding="utf-8")
    assert search_history(project, "secret phrase", mode="exact")["hits"] == []
    shown = read_history(project, "S1", from_turn=1, to_turn=2)
    assert shown["turns"][0]["text"] == "[forgotten at the writer's request]"
    assert not (directory / "S1.json").exists()

    info.updated = created + timedelta(minutes=1)
    ingest_sessions(project)
    assert read_turns(project, "S1")[0].text == ""
    reparse_session(project, "S1")
    reparsed = read_turns(project, "S1")
    assert reparsed[0].text == ""
    assert reparsed[1].text == "A second thought."


def test_records_made_non_json_requires_word_boundaries():
    from rai.history import HistoryTurn
    from rai.history_digest import records_made

    turns = [
        HistoryTurn(
            turn=1,
            ts="2026-01-01T00:00:00+00:00",
            speaker="tool",
            text="",
            tool={
                "name": "rai_record_decision",
                "status": "completed",
                "result": "DOC2 CD123 saved D4 [clipped: 99 chars]",
            },
        )
    ]
    assert records_made(turns) == [{"id": "D4", "turn": "T1"}]


def test_reembed_history_keeps_existing_vectors_when_embedding_fails(
    project, fake_ollama, monkeypatch
):
    from rai.store import Store

    created = datetime(2026, 1, 1, 9, tzinfo=UTC)
    data = export(user("An idea worth preserving.", ms(created)), sid="ses_keep")
    fake_open_code(
        monkeypatch, [session("ses_keep", created, created)], {"ses_keep": data}
    )
    ingest_sessions(project)
    store = Store(project)
    try:
        history_index.sync_history_index(project, store, embed=True)
        before_blob = store.conn.execute(
            "SELECT embedding FROM history_turns WHERE speaker != 'tool' LIMIT 1"
        ).fetchone()[0]
        assert before_blob is not None
        before_meta = (
            store.get_meta("hist_embed_ref"),
            store.get_meta("hist_embed_dims"),
            store.get_meta("hist_embed_doc_template"),
        )
    finally:
        store.close()

    def boom(proj, texts):
        raise RuntimeError("ollama offline")

    project.models.embedding = "ollama/new-model"
    project.models.embedding_dims = 8
    monkeypatch.setattr("rai.embed.embed_texts", boom)

    result = history_index.reembed_history(project)
    assert result["history_turns"] == 0
    assert result["history_digests"] == 0
    assert any("ollama offline" in w for w in result["warnings"])

    store = Store(project)
    try:
        after_blob = store.conn.execute(
            "SELECT embedding FROM history_turns WHERE speaker != 'tool' LIMIT 1"
        ).fetchone()[0]
        assert after_blob == before_blob
        assert (
            store.get_meta("hist_embed_ref"),
            store.get_meta("hist_embed_dims"),
            store.get_meta("hist_embed_doc_template"),
        ) == before_meta
    finally:
        store.close()


def test_reembed_history_on_empty_index_updates_metadata(project):
    from rai.store import Store

    project.models.embedding = "ollama/empty-model"
    project.models.embedding_dims = 12
    project.models.document_template = "doc: {text}"

    result = history_index.reembed_history(project)
    assert result == {"history_turns": 0, "history_digests": 0, "warnings": []}

    store = Store(project)
    try:
        assert store.get_meta("hist_embed_ref") == "ollama/empty-model"
        assert store.get_meta("hist_embed_dims") == "12"
        assert store.get_meta("hist_embed_doc_template") == "doc: {text}"
    finally:
        store.close()


def test_spawn_background_closes_stdout_file_in_parent(project, monkeypatch):
    seen = {}

    def fake_popen(cmd, **kwargs):
        seen["stdout"] = kwargs["stdout"]
        assert not kwargs["stdout"].closed

    monkeypatch.setattr(history_digest.subprocess, "Popen", fake_popen)
    _REAL_SPAWN_BACKGROUND(project)
    assert seen["stdout"].closed


def test_run_background_aborts_batch_on_fatal_batch_llm_error(project, monkeypatch):
    from types import SimpleNamespace

    import rai.brief
    import rai.history
    import rai.history_index
    from rai.llm import LLMError

    monkeypatch.setattr(
        rai.history,
        "ingest_sessions",
        lambda project: SimpleNamespace(
            unavailable="", mismatched=[], new_sessions=0, new_turns=0
        ),
    )
    monkeypatch.setattr(rai.history_index, "sync_history_index", lambda *a, **k: {})
    monkeypatch.setattr(rai.history_index, "sync_links", lambda project: (0, ""))
    monkeypatch.setattr(rai.brief, "build_brief", lambda project: "")
    monkeypatch.setattr(
        history_digest,
        "digest_candidates",
        lambda project, quiet: [
            {"session": "S1", "model_stale": False},
            {"session": "S2", "model_stale": False},
            {"session": "S3", "model_stale": False},
        ],
    )
    attempts: list[str] = []

    def fail_fatal(proj, handle):
        attempts.append(handle)
        raise LLMError("429 FreeUsageLimitError", fatal_batch=True)

    monkeypatch.setattr(history_digest, "digest_session", fail_fatal)
    messages: list[str] = []
    result = history_digest.run_background(project, say=messages.append)
    assert attempts == ["S1"]
    assert result["digested"] == 0
    assert len(result["failed"]) == 1 and "S1:" in result["failed"][0]
    assert any("skipped 2 remaining digests" in m for m in messages)


def test_validate_digest_normalizes_agent_proposal_turns_and_drops_bad_response():
    from rai.history import HistoryTurn

    turns = [
        HistoryTurn(
            turn=1, ts="2026-01-01T00:00:00+00:00", speaker="writer", text="Hi"
        ),
        HistoryTurn(
            turn=2, ts="2026-01-01T00:01:00+00:00", speaker="peer", text="Proposal"
        ),
        HistoryTurn(
            turn=3, ts="2026-01-01T00:02:00+00:00", speaker="writer", text="Yes"
        ),
    ]
    raw = {
        "title": "Title",
        "summary": "Summary",
        "left_off": "Done",
        "agent_proposals": [
            {
                "gist": "valid response",
                "turn": "2",
                "writer_response": "accepted",
                "response_turn": "3",
            },
            {
                "gist": "invalid response",
                "turn": "T2",
                "writer_response": "deferred",
                "response_turn": "T99",
            },
        ],
    }
    validated = history_digest.validate_digest(raw, turns)
    assert validated["agent_proposals"] == [
        {
            "gist": "valid response",
            "turn": "T2",
            "writer_response": "accepted",
            "response_turn": "T3",
        },
        {
            "gist": "invalid response",
            "turn": "T2",
            "writer_response": "deferred",
        },
    ]


def test_writerless_session_does_not_burn_handle_and_counts_when_writer_speaks(
    project, monkeypatch
):
    t0 = datetime(2026, 1, 1, 9, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=5)
    t2 = t1 + timedelta(minutes=5)
    empty_info = session("ses_empty", t0, t0)
    exports = {
        "ses_empty": export(peer(text("Hello, writer."), t=ms(t0)), sid="ses_empty"),
    }
    sessions_list = [empty_info]
    fake_open_code(monkeypatch, sessions_list, exports)

    r1 = ingest_sessions(project)
    assert r1.new_sessions == 0 and r1.new_turns == 0
    assert not sessions_path(project).exists()
    assert session_index(project) == {}

    # Later the writer speaks in ses_empty (updated advances) and a new session
    # is created after it. ses_empty gets S1 and counts as new_sessions += 1.
    exports["ses_empty"]["messages"].append(user("Now I speak.", ms(t1)))
    empty_info.updated = t1
    later_info = session("ses_later", t2, t2)
    exports["ses_later"] = export(user("Second session.", ms(t2)), sid="ses_later")
    sessions_list.append(later_info)

    r2 = ingest_sessions(project)
    assert r2.new_sessions == 2
    assert r2.new_turns == 3
    index = session_index(project)
    assert index["S1"]["opencode_id"] == "ses_empty"
    assert index["S2"]["opencode_id"] == "ses_later"


def test_writerless_session_never_steals_s1_from_subsequent_real_session(
    project, monkeypatch
):
    t0 = datetime(2026, 1, 1, 9, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=5)
    empty_info = session("ses_empty", t0, t0)
    real_info = session("ses_real", t1, t1)
    exports = {
        "ses_empty": {"messages": []},
        "ses_real": export(user("First real thought.", ms(t1)), sid="ses_real"),
    }
    fake_open_code(monkeypatch, [empty_info, real_info], exports)

    r1 = ingest_sessions(project)
    assert r1.new_sessions == 1 and r1.new_turns == 1
    index = session_index(project)
    assert list(index) == ["S1"]
    assert index["S1"]["opencode_id"] == "ses_real"


def test_limited_ingest_preserves_chronological_handles_and_skips_writerless(
    project, monkeypatch
):
    t0 = datetime(2026, 1, 1, 9, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=5)
    t2 = t1 + timedelta(minutes=5)
    empty_info = session("ses_empty", t0, t0)
    older_info = session("ses_older", t1, t1)
    newer_info = session("ses_newer", t2, t2)
    exports = {
        "ses_empty": export(peer(text("Only agent."), t=ms(t0)), sid="ses_empty"),
        "ses_older": export(user("Older real thought.", ms(t1)), sid="ses_older"),
        "ses_newer": export(user("Newer real thought.", ms(t2)), sid="ses_newer"),
    }
    fake_open_code(monkeypatch, [newer_info, older_info, empty_info], exports)

    partial = ingest_sessions(project, limit=1)
    assert partial.new_sessions == 1 and partial.new_turns == 1
    index = session_index(project)
    assert list(index) == ["S1", "S2"]
    assert index["S1"]["opencode_id"] == "ses_older"
    assert index["S2"]["opencode_id"] == "ses_newer"
    assert read_turns(project, "S1") == []
    assert len(read_turns(project, "S2")) == 1

    full = ingest_sessions(project)
    assert full.new_sessions == 1 and full.new_turns == 1
    index = session_index(project)
    assert list(index) == ["S1", "S2"]
    assert len(read_turns(project, "S1")) == 1
    assert len(read_turns(project, "S2")) == 1


def test_reparse_session_refreshes_ingest_cache(project, monkeypatch):
    t0 = datetime(2026, 1, 1, 9, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=5)
    info = session("ses_a", t0, t0)
    data = export(
        user("Check this.", ms(t0)),
        peer(
            text("Checking."),
            tool(
                "read_location", args={"source": "k"}, result="Initial", t=ms(t0) + 1000
            ),
            t=ms(t0) + 1000,
        ),
        sid="ses_a",
    )
    fake_open_code(monkeypatch, [info], {"ses_a": data})
    ingest_sessions(project)

    # OpenCode session advances with an updated tool output on an earlier turn.
    data["messages"][1]["content"][1] = tool(
        "read_location",
        args={"source": "k"},
        result="Completed output",
        t=ms(t0) + 1000,
    )
    info.updated = t1

    reparse_session(project, "S1")
    turns = read_turns(project, "S1")
    assert turns[2].tool["result"] == "Completed output"
    cache = json.loads(
        (project.state_dir / "history_ingest.json").read_text(encoding="utf-8")
    )
    assert cache["ses_a"] == t1.isoformat()

    export_calls: list[str] = []
    real_export = history.export_session

    def spy_export(proj, sid):
        export_calls.append(sid)
        return real_export(proj, sid)

    monkeypatch.setattr(history, "export_session", spy_export)
    report = ingest_sessions(project)
    assert export_calls == []
    assert report.new_sessions == 0 and report.new_turns == 0
    assert report.mismatched == []
