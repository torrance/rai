"""Conversation history: parsing, storage, search and background digests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import rai.history as history
from rai.history import (
    ingest_sessions,
    parse_export,
    read_turns,
    session_index,
    turn_path,
)
from rai.opencode_sessions import SessionInfo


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


def tool(name, args, result, t=0):
    return {
        "type": "tool",
        "name": name,
        "state": {
            "status": "completed",
            "input": args,
            "content": [{"type": "text", "text": result}],
        },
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


def test_ingest_is_append_only_and_idempotent(project, monkeypatch):
    older = datetime(2026, 1, 1, 9, tzinfo=UTC)
    newer = datetime(2026, 1, 2, 9, tzinfo=UTC)
    first = session("ses_older", older, older)
    second = session("ses_newer", newer, newer)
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
    }
    fake_open_code(monkeypatch, [second, first], exports)

    report = ingest_sessions(project)

    assert report.new_sessions == 2
    assert report.new_turns == 3
    index = session_index(project)
    assert index["S1"]["opencode_id"] == "ses_older"
    assert index["S2"]["opencode_id"] == "ses_newer"
    before = {
        handle: turn_path(project, handle).read_text(encoding="utf-8")
        for handle in index
    }

    again = ingest_sessions(project)

    assert again.new_sessions == 0 and again.new_turns == 0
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
    assert not turn_path(project, "S1").exists()
