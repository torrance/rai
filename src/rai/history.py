"""Conversation history: every past session of this project, word for word.

The history is the record; digests and links built from it are derived. Turns are
read only through `opencode session export` (see opencode_sessions.py).

What a real export looks like on OpenCode 2.3.2 (checked against a session with
Peer, tool calls and an agent switch):

- The top level is ``{"info": {...}, "messages": [...]}``.
- A message has ``type``: ``user``, ``assistant``, ``idle``, ``system``,
  ``agent-switched`` or ``model-switched``. Only user and assistant messages are
  conversation.
- Times are epoch milliseconds under ``message["time"]["created"]``. A tool call
  also carries ``item["time"]["created"]``, but the message's time is enough.
- An assistant message has ``agent`` (for example ``"peer"``). An
  ``agent-switched`` message has ``agent`` naming the new agent.
- An assistant message's ``content`` items are ``reasoning`` (private reasoning:
  skipped), ``text`` (``{"type": "text", "text": "..."}``) and ``tool`` (a
  ``name`` plus ``state``). A tool's arguments are ``state["input"]`` and its
  result is ``state["content"]``, a list of text items (an errored call may have
  no content). Older shapes with ``input``/``args``/``arguments`` and
  ``output``/``result`` are still accepted defensively.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from .opencode_sessions import _parse_time

AGENTS = {"peer", "critic"}
TOOL_ARGS_CHARS = 2000
TOOL_RESULT_CHARS = 4000


@dataclass
class HistoryTurn:
    turn: int
    ts: str  # ISO 8601, UTC
    speaker: str  # writer | peer | critic | agent | tool
    text: str
    ts_estimated: bool = False
    tool: dict[str, Any] | None = None
    forgotten: bool = False
    v: int = 1

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _clip(text: str, limit: int) -> str:
    return (
        text if len(text) <= limit else text[:limit] + f" [clipped: {len(text)} chars]"
    )


def _message_time(m: dict[str, Any]) -> datetime | None:
    time = m.get("time")
    for value in (
        time.get("created") if isinstance(time, dict) else time,
        m.get("created"),
        m.get("timestamp"),
    ):
        parsed = _parse_time(value)
        if parsed is not None:
            return parsed
    return None


def _agent_of(m: dict[str, Any], current: str) -> str:
    unknown = False
    for key in ("agent", "mode"):
        value = str(m.get(key) or "").strip().lower()
        if value in AGENTS:
            return value
        if value:
            unknown = True
    return "agent" if unknown else current


def _json_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def parse_export(
    data: dict[str, Any], session_created: datetime | None = None
) -> list[HistoryTurn]:
    """The turns of one exported session, in order.

    Consecutive text items of an assistant message become one agent turn; each
    tool call becomes its own `tool` turn, in the order they appear. Private
    reasoning items are skipped.
    """
    turns: list[HistoryTurn] = []
    current_agent = "agent"
    last_time = session_created

    def add(
        speaker: str,
        text: str,
        when: datetime | None,
        tool: dict[str, Any] | None = None,
    ) -> None:
        text = text.strip()
        if not text and tool is None:
            return
        estimated = when is None
        stamp = when or last_time
        turns.append(
            HistoryTurn(
                turn=len(turns) + 1,
                ts=stamp.isoformat() if stamp else "",
                speaker=speaker,
                text=text,
                ts_estimated=estimated,
                tool=tool,
            )
        )

    for m in data.get("messages") or []:
        if not isinstance(m, dict):
            continue
        kind = m.get("type")
        when = _message_time(m)
        if kind == "agent-switched":
            current_agent = _agent_of(m, current_agent)
            continue
        if kind == "user":
            text = m.get("text")
            if not isinstance(text, str):
                inner = m.get("data")
                text = inner.get("text") if isinstance(inner, dict) else ""
            add("writer", str(text or ""), when)
        elif kind == "assistant":
            speaker = _agent_of(m, current_agent)
            buffer: list[str] = []
            for item in m.get("content") or []:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "reasoning":
                    continue
                if isinstance(item.get("text"), str) and not item.get("name"):
                    buffer.append(item["text"])
                elif item.get("name"):
                    add(speaker, "\n".join(buffer), when)
                    buffer = []
                    tool = _tool_record(item, speaker)
                    add("tool", _tool_line(tool), when, tool)
            add(speaker, "\n".join(buffer), when)
        else:
            continue  # idle, system, model-switched, ...
        if when is not None:
            last_time = when
    return turns


def _tool_record(item: dict[str, Any], called_by: str) -> dict[str, Any]:
    state = item.get("state") if isinstance(item.get("state"), dict) else {}
    args = (
        item.get("input")
        or item.get("args")
        or item.get("arguments")
        or state.get("input")
    )
    result = item.get("output") or item.get("result") or state.get("output")
    if result is None and isinstance(state.get("content"), list):
        result = "\n".join(
            str(part.get("text") or "")
            for part in state["content"]
            if isinstance(part, dict) and part.get("text")
        )
    return {
        "name": str(item["name"]),
        "called_by": called_by,
        "args": _clip(_json_text(args), TOOL_ARGS_CHARS),
        "result": _clip(_json_text(result), TOOL_RESULT_CHARS),
    }


def _tool_line(tool: dict[str, Any]) -> str:
    """A one-line rendering for search and digests."""
    args = " ".join(tool["args"].split())[:300]
    result = " ".join(tool["result"].split())[:300]
    return f"{tool['name']}({args}) -> {result}".strip()
