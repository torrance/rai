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
  ``name`` plus ``state``). A tool's arguments are ``state["input"]``, its result
  is ``state["content"]`` (a list of text items), and ``state["status"]`` says
  whether it completed or failed; a failed call carries ``state["error"]``.
  ``state["metadata"]["truncated"]`` says OpenCode itself cut a very large
  result before rai saw it.
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Project
from .memory import ledger_lock
from .opencode_sessions import (
    OpenCodeUnavailable,
    SessionInfo,
    _parse_time,
    export_session,
    project_sessions,
)
from .store import now

log = logging.getLogger("rai.history")

AGENTS = {"peer", "critic"}
TOOL_ARGS_CHARS = 24_000
TOOL_RESULT_CHARS = 64_000
TOOL_ERROR_CHARS = 8_000
DIGEST_DIR = "history_digests"
TOOL_RECORD_FIELDS = frozenset(
    {
        "name",
        "called_by",
        "status",
        "args",
        "args_chars",
        "args_clipped",
        "result",
        "result_chars",
        "result_clipped",
        "error",
        "error_chars",
        "error_clipped",
        "truncated_by_opencode",
    }
)


def digest_path(project: Project, handle: str) -> Path:
    return project.state_dir / DIGEST_DIR / f"{handle}.json"


def read_digest(project: Project, handle: str) -> dict[str, Any] | None:
    try:
        data = json.loads(digest_path(project, handle).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def digest_body(data: Any) -> dict[str, Any] | None:
    """The digest fields, accepting a wrapped or bare digest object."""
    if not isinstance(data, dict):
        return None
    digest = data.get("digest")
    return digest if isinstance(digest, dict) else data


@dataclass
class HistoryTurn:
    turn: int
    ts: str  # ISO 8601, UTC
    speaker: str  # writer | peer | critic | agent | tool
    text: str
    ts_estimated: bool = False
    tool: dict[str, Any] | None = None
    forgotten: bool = False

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


def _clip_field(value: Any, limit: int) -> tuple[str, int, bool]:
    """The stored text, the length received, and whether it was clipped."""
    text = _json_text(value)
    return _clip(text, limit), len(text), len(text) > limit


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
        if stamp is not None:
            stamp = stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp
            stamp = stamp.astimezone(UTC)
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
    args = state.get("input")
    result = ""
    if isinstance(state.get("content"), list):
        result = "\n".join(
            str(part.get("text") or "")
            for part in state["content"]
            if isinstance(part, dict) and part.get("text")
        )
    status = str(state.get("status") or "").strip()
    error = state.get("error")
    if status == "error" and not error and result:
        error = result
        result = ""
    metadata = state.get("metadata")
    truncated = (
        bool(metadata.get("truncated", False)) if isinstance(metadata, dict) else False
    )
    stored_args, args_chars, args_clipped = _clip_field(args, TOOL_ARGS_CHARS)
    stored_result, result_chars, result_clipped = _clip_field(result, TOOL_RESULT_CHARS)
    stored_error, error_chars, error_clipped = _clip_field(error, TOOL_ERROR_CHARS)
    return {
        "name": str(item["name"]),
        "called_by": called_by,
        "status": status,
        "args": stored_args,
        "args_chars": args_chars,
        "args_clipped": args_clipped,
        "result": stored_result,
        "result_chars": result_chars,
        "result_clipped": result_clipped,
        "error": stored_error,
        "error_chars": error_chars,
        "error_clipped": error_clipped,
        "truncated_by_opencode": truncated,
    }


def _tool_line(tool: dict[str, Any]) -> str:
    """A one-line rendering for search and digests."""
    args = " ".join(str(tool.get("args") or "").split())[:300]
    if str(tool.get("status") or "") == "error":
        error = " ".join(str(tool.get("error") or "").split())[:300]
        line = f"[failed] {tool.get('name', '')}({args})"
        if error:
            line += f": {error}"
        return line.strip()
    result = " ".join(str(tool.get("result") or "").split())[:300]
    return f"{tool.get('name', '')}({args}) -> {result}".strip()


def _tool_changed(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    """Whether two stored tool records differ."""
    return a != b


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


def atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` so readers never see a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp = Path(fh.name)
            fh.write(text)
        tmp.replace(path)
    except BaseException:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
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


def _ensure_handles(project: Project, infos: list[SessionInfo]) -> dict[str, str]:
    """Handles for these sessions, assigning new ones in the order given.

    One lock and one index read for the whole batch, so a first ingest can assign
    handles to every session in creation order before its limit is applied.
    """
    if not infos:
        return {}
    with _lock(project):
        index = session_index(project)
        by_id = {
            str(record.get("opencode_id")): handle
            for handle, record in index.items()
            if record.get("opencode_id")
        }
        numbers = [int(h[1:]) for h in index if re.fullmatch(r"S\d+", h)]
        # A turn file without a readable index line still owns its handle: never
        # reuse it for a different session.
        for path in history_dir(project).glob("S*.jsonl"):
            if re.fullmatch(r"S\d+", path.stem):
                numbers.append(int(path.stem[1:]))
        next_number = max(numbers, default=0) + 1
        events: list[dict[str, Any]] = []
        handles: dict[str, str] = {}
        for info in infos:
            handle = by_id.get(info.id)
            if handle is None:
                handle = f"S{next_number}"
                next_number += 1
                by_id[info.id] = handle
                events.append(
                    {
                        "event": "add",
                        "handle": handle,
                        "opencode_id": info.id,
                        "created": info.created.isoformat() if info.created else "",
                        "title": info.title,
                        "ts": now(),
                    }
                )
            handles[info.id] = handle
        _append_jsonl(sessions_path(project), events)
        return handles


def digest_covers(digest: Any, last_turn: int) -> bool:
    """Whether a digest was written after the session's last turn."""
    if not isinstance(digest, dict):
        return False
    try:
        return int(digest.get("covers_through_turn") or 0) >= int(last_turn)
    except (ArithmeticError, TypeError, ValueError):
        return False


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
                )
            )
        except (KeyError, TypeError, ValueError):
            log.warning("Ignoring an unreadable turn in %s", turn_path(project, handle))
            continue
    return turns


def stale_tool_sessions(project: Project) -> list[str]:
    """Sessions with a tool record from before the current format."""
    try:
        handles = session_index(project)
    except (OSError, ValueError):
        return []
    stale: list[str] = []
    for handle in handles:
        try:
            turns = read_turns(project, handle)
        except (OSError, ValueError):
            continue
        if any(
            isinstance(turn.tool, dict) and not TOOL_RECORD_FIELDS <= turn.tool.keys()
            for turn in turns
        ):
            stale.append(handle)
    return sorted(stale)


def _same_turn(a: HistoryTurn, b: HistoryTurn) -> bool:
    return a.speaker == b.speaker and (
        a.forgotten or (a.text == b.text and not _tool_changed(a.tool, b.tool))
    )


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


def _write_turns(path: Path, turns: list[HistoryTurn]) -> None:
    """Replace a turn file atomically; only `--reparse` and forgetting do this."""
    text = "".join(json.dumps(t.to_json(), ensure_ascii=False) + "\n" for t in turns)
    atomic_write_text(path, text)


def forgotten_sessions(project: Project) -> set[str]:
    return {
        str(event["session"])
        for event in _read_jsonl(history_dir(project) / "forgotten.jsonl")
        if event.get("session")
    }


def forgotten_turns(project: Project, handle: str) -> set[int] | None:
    """Turns blanked by `rai history forget`; ``None`` means the whole session."""
    turns: set[int] = set()
    through: int | None = None
    for event in _read_jsonl(history_dir(project) / "forgotten.jsonl"):
        if str(event.get("session") or "") != handle:
            continue
        value = event.get("turns")
        if value == "all":
            bound = event.get("through")
            if bound is None:
                return None
            try:
                through = max(through or 0, int(bound))
            except (TypeError, ValueError):
                return None
        if isinstance(value, list):
            for number in value:
                try:
                    turns.add(int(number))
                except (TypeError, ValueError):
                    continue
    if through is not None:
        turns.update(range(1, through + 1))
    return turns


def _blank_turns(turns: list[HistoryTurn], gone: set[int] | None) -> tuple[bool, int]:
    """Blank the named turns; return (changed, how many)."""
    changed = False
    count = 0
    for turn in turns:
        if gone is not None and turn.turn not in gone:
            continue
        if not turn.forgotten or turn.text or turn.tool is not None:
            changed = True
        turn.text = ""
        turn.tool = None
        turn.forgotten = True
        count += 1
    return changed, count


def _turn_line_count(path: Path) -> int:
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except OSError:
        return 0
    return sum(1 for line in lines if line.strip())


@dataclass
class IngestReport:
    new_sessions: int = 0
    new_turns: int = 0
    mismatched: list[str] = field(default_factory=list)
    unavailable: str = ""


def _ingest_cache_path(project: Project) -> Path:
    return project.state_dir / "history_ingest.json"


def _load_ingest_cache(project: Project) -> dict[str, str]:
    try:
        data = json.loads(_ingest_cache_path(project).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("Ignoring the unreadable history ingest cache: %s", exc)
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): str(value) for key, value in data.items()}


def _save_ingest_cache(project: Project, cache: dict[str, str]) -> None:
    atomic_write_text(
        _ingest_cache_path(project),
        json.dumps(cache, indent=2, sort_keys=True) + "\n",
    )


def _updated_stamp(info: SessionInfo) -> str:
    return info.updated.isoformat() if info.updated else ""


def _unchanged(cache: dict[str, str], info: SessionInfo) -> bool:
    stamp = _updated_stamp(info)
    return bool(stamp) and cache.get(info.id) == stamp


def _updated_key(info: SessionInfo) -> float:
    return info.updated.timestamp() if info.updated else float("-inf")


def _created_key(info: SessionInfo) -> float:
    if info.created:
        return info.created.timestamp()
    return info.updated.timestamp() if info.updated else float("inf")


def _has_writer_turn(turns: list[HistoryTurn]) -> bool:
    return any(t.speaker == "writer" and t.text.strip() for t in turns)


def ingest_sessions(project: Project, *, limit: int | None = None) -> IngestReport:
    """Bring changed OpenCode sessions into the history. Never raises.

    Sessions are exported only when their `updated` time differs from the cache.
    Handles follow the order sessions were created, so they remain stable even
    when a run processes only the most recently updated ones. Sessions without
    a writer turn are cached without assigning an ``S<n>`` handle.
    """
    report = IngestReport()
    try:
        sessions = project_sessions(project)
    except OpenCodeUnavailable as exc:
        report.unavailable = str(exc)
        return report
    except OSError as exc:
        report.unavailable = f"Could not read OpenCode sessions: {exc}"
        return report

    cache = _load_ingest_cache(project)
    index = session_index(project)
    known_with_turns = {
        str(record.get("opencode_id"))
        for handle, record in index.items()
        if record.get("opencode_id") and turn_path(project, handle).exists()
    }
    changed = [s for s in sessions if not _unchanged(cache, s)]
    selected = (
        sorted(changed, key=_updated_key, reverse=True)[: max(0, int(limit))]
        if limit is not None
        else list(changed)
    )
    selected.sort(key=_created_key)

    dirty = False
    handles: dict[str, str] = {}
    exported: dict[str, list[HistoryTurn]] = {}
    if selected:
        selected_ids = {s.id for s in selected}
        existing_handles = {
            str(r.get("opencode_id")): h
            for h, r in index.items()
            if r.get("opencode_id")
        }
        cutoff = _created_key(selected[-1])
        candidates_for_handles = [
            s
            for s in sorted(changed, key=_created_key)
            if s.id in selected_ids
            or (s.id not in existing_handles and _created_key(s) <= cutoff)
        ]
        need_handles: list[SessionInfo] = []
        for s in candidates_for_handles:
            try:
                data = export_session(project, s.id)
            except (OpenCodeUnavailable, OSError) as exc:
                log.warning("Could not export session %s: %s", s.id, exc)
                if not report.unavailable:
                    report.unavailable = str(exc)
                continue
            parsed = parse_export(data, s.created)
            exported[s.id] = parsed
            if not _has_writer_turn(parsed):
                cache[s.id] = _updated_stamp(s)
                dirty = True
                continue
            need_handles.append(s)

        if need_handles:
            try:
                handles = _ensure_handles(project, need_handles)
            except (OSError, ValueError) as exc:
                log.warning("Could not assign session handles: %s", exc)
                report.unavailable = f"Could not write the history: {exc}"

    for info in selected:
        if info.id not in exported:
            continue
        parsed = exported[info.id]
        if not _has_writer_turn(parsed):
            continue
        stamp = _updated_stamp(info)
        handle = handles.get(info.id)
        if handle is None:
            log.warning("No handle was assigned to session %s", info.id)
            continue
        try:
            if handle in forgotten_sessions(project):
                gone = forgotten_turns(project, handle)
                with _lock(project):
                    stored = read_turns(project, handle)
                    path = turn_path(project, handle)
                    if len(stored) != _turn_line_count(path):
                        log.warning(
                            "Not healing %s: the turn file has unreadable lines", handle
                        )
                        if handle not in report.mismatched:
                            report.mismatched.append(handle)
                        continue
                    healed, _ = _blank_turns(stored, gone)
                    if healed:
                        _write_turns(path, stored)
                    _blank_turns(parsed, gone)
            added = append_turns(project, handle, parsed)
        except HistoryMismatch:
            log.warning("Session %s no longer matches its stored turns", handle)
            if handle and handle not in report.mismatched:
                report.mismatched.append(handle)
            continue
        except (OSError, ValueError) as exc:
            log.warning("Could not store session %s: %s", info.id, exc)
            report.unavailable = f"Could not write the history: {exc}"
            continue
        if info.id not in known_with_turns and added > 0:
            report.new_sessions += 1
        known_with_turns.add(info.id)
        report.new_turns += added
        cache[info.id] = stamp
        dirty = True

    if dirty:
        try:
            _save_ingest_cache(project, cache)
        except OSError as exc:
            log.warning("Could not save the history ingest cache: %s", exc)
    try:
        from .history_index import sync_history_index

        sync_history_index(project, embed=False)
    except Exception as exc:  # noqa: BLE001 - ingestion must never raise
        log.warning("Could not update the history search index: %s", exc)
    return report


def _refresh_derived_after_change(project: Project, action: str) -> list[str]:
    """Rebuild the derived index and links after a history rewrite."""
    warnings: list[str] = []
    try:
        from .history_index import sync_history_index

        result = sync_history_index(project, embed=False)
        if result.get("warning"):
            warning = str(result["warning"])
            warnings.append(warning)
            log.warning("%s: %s", action, warning)
    except Exception as exc:  # noqa: BLE001 - the turns are already written
        message = f"The history search index could not be updated: {exc}"
        warnings.append(message)
        log.warning("%s: %s", action, message)
    try:
        from .history_index import sync_links

        _, link_warning = sync_links(project)
        if link_warning:
            message = (
                f"{link_warning} Repair the unreadable session with "
                "`rai history sync --reparse SESSION`, then retry."
            )
            warnings.append(message)
            log.warning("%s: %s", action, message)
    except Exception as exc:  # noqa: BLE001 - the turns are already written
        message = f"History links could not be updated: {exc}"
        warnings.append(message)
        log.warning("%s: %s", action, message)
    return warnings


def _rebuild_brief_after_change(project: Project, action: str) -> None:
    try:
        from .brief import build_brief

        build_brief(project)
    except Exception as exc:  # noqa: BLE001 - the turns are already written
        log.warning("%s: could not rebuild the briefing: %s", action, exc)


def reparse_session(project: Project, handle: str) -> int:
    """Rebuild one session's turn file from its export, re-applying tombstones."""
    handle = handle.strip().upper()
    record = session_index(project).get(handle)
    if record is None:
        raise KeyError(handle)
    opencode_id = str(record.get("opencode_id") or "")
    if not opencode_id:
        raise KeyError(handle)
    # Hold the lock across export and write: a concurrent ingest may have
    # appended a newer turn, and a concurrent forget must not slip between the
    # tombstone read and the rewrite.
    with _lock(project):
        gone = forgotten_turns(project, handle)
        data = export_session(project, opencode_id)
        parsed = parse_export(data, _parse_time(record.get("created")))
        for turn in parsed:
            if gone is None or turn.turn in gone:
                turn.text = ""
                turn.tool = None
                turn.forgotten = True
        _write_turns(turn_path(project, handle), parsed)
        try:
            found = next(
                (s for s in project_sessions(project) if s.id == opencode_id),
                None,
            )
        except (OpenCodeUnavailable, OSError):
            found = None
        if found is not None:
            cache = _load_ingest_cache(project)
            cache[opencode_id] = _updated_stamp(found)
            _save_ingest_cache(project, cache)
        digest_path(project, handle).unlink(missing_ok=True)
        _refresh_derived_after_change(project, "reparsing")
    _rebuild_brief_after_change(project, "reparsing")
    return len(parsed)


def forget_session(
    project: Project,
    handle: str,
    turns: list[int] | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Blank named turns (or all of them) in the history and its digest."""
    handle = handle.strip().upper()
    with _lock(project):
        record = session_index(project).get(handle)
        if record is None:
            raise KeyError(handle)
        path = turn_path(project, handle)
        stored = read_turns(project, handle)
        if len(stored) != _turn_line_count(path):
            raise ValueError(
                f"{handle} has unreadable turns; run `rai history sync --reparse "
                f"{handle}` before forgetting."
            )
        selected = None if turns is None else {int(number) for number in turns}
        if selected is not None:
            selected &= {turn.turn for turn in stored}
            if not selected:
                raise ValueError(f"No such turns in {handle}.")
        through = max((turn.turn for turn in stored), default=0)
        event: dict[str, Any] = {
            "session": handle,
            "turns": "all" if selected is None else sorted(selected),
            "ts": now(),
            "reason": str(reason or "").strip(),
        }
        if selected is None:
            event["through"] = through
        _append_jsonl(history_dir(project) / "forgotten.jsonl", [event])
        gone = None if selected is None else selected
        _, count = _blank_turns(stored, gone)
        _write_turns(path, stored)
        digest_path(project, handle).unlink(missing_ok=True)

        warnings = _refresh_derived_after_change(project, "forgetting")
    _rebuild_brief_after_change(project, "forgetting")
    return {"removed": count, "warning": "; ".join(warnings)}


def _last_turn_ts(path: Path) -> str:
    """The timestamp of the last readable turn, without reading the whole file."""
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            end = fh.tell()
            if not end:
                return ""
            fh.seek(max(0, end - 65536))
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    for line in reversed(tail.split("\n")):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("ts"):
            return str(record["ts"])
    # A single turn longer than the tail: fall back to the whole file.
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except (OSError, ValueError):
        return ""
    for line in reversed(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("ts"):
            return str(record["ts"])
    return ""


def latest_session_end(project: Project) -> str:
    """The ISO time of the last turn of the most recently active session."""
    try:
        handles = session_index(project)
    except (OSError, ValueError):
        return ""
    latest: datetime | None = None
    for handle in handles:
        try:
            stamp = _last_turn_ts(turn_path(project, handle))
        except ValueError:
            continue
        when = _parse_time(stamp)
        if when is not None and (latest is None or when > latest):
            latest = when
    return latest.isoformat() if latest else ""
