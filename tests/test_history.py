"""Conversation history: parsing, storage, search and background digests."""

from __future__ import annotations

from rai.history import parse_export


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
