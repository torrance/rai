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
import logging
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Project
from .memory import ledger_lock
from .opencode_sessions import SessionInfo, _parse_time
from .store import now

log = logging.getLogger("rai.history")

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


class HistoryMismatch(RuntimeError):
    """The stored turns are not a prefix of the export."""

    def __init__(self, handle: str) -> None:
        self.handle = handle
        super().__init__(
            f"The stored turns of {handle} are not a prefix of its export. "
            f"Run `rai history sync --reparse {handle}` to rebuild it."
        )


def history_dir(project: Project) -> Path:
    return project.ledger_dir / "history"


def sessions_path(project: Project) -> Path:
    return history_dir(project) / "sessions.jsonl"


def turn_path(project: Project, handle: str) -> Path:
    if not re.fullmatch(r"S\d+", handle):
        raise ValueError(f"Invalid session handle {handle!r}.")
    return history_dir(project) / f"{handle}.jsonl"


def _lock(project: Project) -> Iterator[None]:
    # The lock lives in .rai/locks/ only when the path's parent is the ledger.
    return ledger_lock(history_dir(project))


def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Append records verbatim: the history owns its own timestamps."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    with path.open("a+b") as fh:
        # A crash can leave the last line without its newline; never glue a new
        # record onto it.
        fh.seek(0, 2)
        if fh.tell():
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                fh.write(b"\n")
        fh.write(text.encode("utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            log.warning("Ignoring unreadable line %s of %s", number, path)
            continue
        if isinstance(value, dict):
            out.append(value)
        else:
            log.warning("Ignoring non-object line %s of %s", number, path)
    return out


def session_index(project: Project) -> dict[str, dict[str, Any]]:
    """The session index, replayed from ``sessions.jsonl``: handle -> record."""
    index: dict[str, dict[str, Any]] = {}
    for event in _read_jsonl(sessions_path(project)):
        handle = str(event.get("handle") or "")
        if event.get("event") == "add" and handle:
            index[handle] = event
    return index


def handle_for(project: Project, opencode_id: str) -> str | None:
    for handle, record in session_index(project).items():
        if record.get("opencode_id") == opencode_id:
            return handle
    return None


def _assign_handle(project: Project, info: SessionInfo) -> str:
    """Give a new session the next ``S<n>``; reuse its handle if it has one.

    The lock makes the lookup and the append one step, so two ingest runs cannot
    give the same OpenCode session two handles.
    """
    with _lock(project):
        index = session_index(project)
        for handle, record in index.items():
            if record.get("opencode_id") == info.id:
                return handle
        numbers = [int(h[1:]) for h in index if re.fullmatch(r"S\d+", h)]
        # A turn file without a readable index line still owns its handle: never
        # reuse it for a different session.
        for path in history_dir(project).glob("S*.jsonl"):
            if re.fullmatch(r"S\d+", path.stem):
                numbers.append(int(path.stem[1:]))
        handle = f"S{max(numbers, default=0) + 1}"
        _append_jsonl(
            sessions_path(project),
            [
                {
                    "event": "add",
                    "handle": handle,
                    "opencode_id": info.id,
                    "created": info.created.isoformat() if info.created else "",
                    "title": info.title,
                    "ts": now(),
                }
            ],
        )
        return handle


def read_turns(project: Project, handle: str) -> list[HistoryTurn]:
    turns: list[HistoryTurn] = []
    for record in _read_jsonl(turn_path(project, handle)):
        try:
            turns.append(
                HistoryTurn(
                    turn=int(record["turn"]),
                    ts=str(record.get("ts") or ""),
                    speaker=str(record.get("speaker") or ""),
                    text=str(record.get("text") or ""),
                    ts_estimated=bool(record.get("ts_estimated", False)),
                    tool=record.get("tool")
                    if isinstance(record.get("tool"), dict)
                    else None,
                    forgotten=bool(record.get("forgotten", False)),
                    v=int(record.get("v", 1)),
                )
            )
        except (KeyError, TypeError, ValueError):
            log.warning("Ignoring an unreadable turn in %s", turn_path(project, handle))
            continue
    return turns


def _same_turn(a: HistoryTurn, b: HistoryTurn) -> bool:
    return a.speaker == b.speaker and (a.forgotten or a.text == b.text)


def append_turns(project: Project, handle: str, parsed: list[HistoryTurn]) -> int:
    """Append the turns past what is stored. Returns how many were added.

    The export is the whole session every time, so only turns past the stored
    count are new. If the stored turns are not a prefix of the export (OpenCode
    changed the transcript, or the parser changed), nothing is written: raise
    HistoryMismatch and let the caller report it.
    """
    with _lock(project):
        stored = read_turns(project, handle)
        if len(parsed) < len(stored) or not all(
            _same_turn(s, p) for s, p in zip(stored, parsed, strict=False)
        ):
            raise HistoryMismatch(handle)
        new = parsed[len(stored) :]
        if new:
            _append_jsonl(turn_path(project, handle), [t.to_json() for t in new])
        return len(new)
