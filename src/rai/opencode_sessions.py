"""A small wrapper around OpenCode's session commands.

rai learns about OpenCode's sessions only through `opencode session list` and
`opencode session export`, never by reading OpenCode's own database, whose schema
is internal and versioned. Everything here is defensive about the parts of the
output that are not pinned down (see DESIGN.md): times may be epoch seconds,
epoch milliseconds or ISO strings; text and tool items are told apart by their
keys, not their `type`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import Project

if TYPE_CHECKING:
    from .wrap_recover import Turn

WRAP_TOOLS = {"rai_wrap_session", "wrap_session"}
# How far back to look for sessions that ended without /wrap.
RECENT = timedelta(days=30)
# A session this slight (one line, a smoke test) is not worth recovering.
SUBSTANTIAL_TURNS = 2
SUBSTANTIAL_CHARS = 200
CACHE_NAME = "opencode_sessions.json"


class OpenCodeUnavailable(RuntimeError):
    """OpenCode could not be run, or did not give an answer we can read."""


@dataclass
class SessionInfo:
    id: str
    title: str
    created: datetime | None  # UTC
    updated: datetime | None  # UTC
    directory: Path | None


def _find_binary() -> str | None:
    return shutil.which("opencode")


def _run(project: Project, *args: str, timeout: float) -> str:
    binary = _find_binary()
    if binary is None:
        raise OpenCodeUnavailable("`opencode` is not on PATH.")
    try:
        result = subprocess.run(
            [binary, *args],
            cwd=project.root,
            # OpenCode reads $PWD, not the real working directory.
            env={**os.environ, "PWD": str(project.root)},
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise OpenCodeUnavailable(
            f"`opencode {' '.join(args)}` did not finish within {timeout:g} s."
        ) from exc
    except OSError as exc:
        raise OpenCodeUnavailable(f"Could not run `opencode`: {exc}") from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip()[-400:]
        raise OpenCodeUnavailable(
            f"`opencode {' '.join(args)}` failed (exit {result.returncode}): {tail}"
        )
    return result.stdout


def _parse_json(text: str) -> Any:
    """The JSON value starting at the first `{` or `[` (anything before it, such as
    a notice, is ignored)."""
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise OpenCodeUnavailable("`opencode` printed no JSON.")
    try:
        value, _ = json.JSONDecoder().raw_decode(text[min(starts) :])
    except json.JSONDecodeError as exc:
        raise OpenCodeUnavailable(f"`opencode` printed unreadable JSON: {exc}") from exc
    return value


def _parse_time(value: Any) -> datetime | None:
    """Epoch seconds, epoch milliseconds or an ISO-8601 string, as UTC."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        seconds = value / 1000 if value > 1e11 else value
        try:
            return datetime.fromtimestamp(seconds, UTC)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


def _as_list(data: Any) -> list[Any]:
    """A top-level list, or a dict holding one."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                return value
    return []


def list_sessions(project: Project, *, timeout: float = 20) -> list[SessionInfo]:
    out = _run(project, "session", "list", "--format", "json", timeout=timeout)
    sessions = []
    for item in _as_list(_parse_json(out)):
        if not isinstance(item, dict) or not item.get("id"):
            continue
        directory = item.get("directory")
        sessions.append(
            SessionInfo(
                id=str(item["id"]),
                title=str(item.get("title") or ""),
                created=_parse_time(item.get("created")),
                updated=_parse_time(item.get("updated")),
                directory=Path(str(directory)) if directory else None,
            )
        )
    return sessions


def export_session(project: Project, session_id: str, *, timeout: float = 60) -> dict:
    out = _run(project, "session", "export", session_id, timeout=timeout)
    data = _parse_json(out)
    if not isinstance(data, dict):
        raise OpenCodeUnavailable("`opencode session export` did not print an object.")
    return data


def project_sessions(project: Project) -> list[SessionInfo]:
    """This project's sessions, most recently updated first."""
    here = project.root.resolve()
    mine = []
    for s in list_sessions(project):
        try:
            if s.directory is not None and s.directory.resolve() == here:
                mine.append(s)
        except OSError:
            continue
    floor = datetime.min.replace(tzinfo=UTC)
    return sorted(mine, key=lambda s: s.updated or floor, reverse=True)


def current_session_id(project: Project) -> str:
    """The session most likely to be calling: this project's most recently updated.

    Neither the agent nor the MCP server knows its own session id, so this is an
    inference. It never raises: "" means it could not be found.
    """
    try:
        sessions = project_sessions(project)
    except (OpenCodeUnavailable, OSError):
        return ""
    return sessions[0].id if sessions else ""


def export_turns(data: dict) -> list[Turn]:
    """An exported session as the turns the recovery step reads."""
    from .wrap_recover import Turn

    turns: list[Turn] = []
    for m in data.get("messages") or []:
        if not isinstance(m, dict):
            continue
        kind = m.get("type")
        if kind == "user":
            text = m.get("text")
            if not isinstance(text, str):
                inner = m.get("data")
                text = inner.get("text") if isinstance(inner, dict) else ""
            who, text = "writer", str(text or "").strip()
        elif kind == "assistant":
            parts: list[str] = []
            for item in m.get("content") or []:
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                if item.get("name"):
                    parts.append(f"[tool call: {item['name']}]")
            who, text = "agent", "\n".join(p for p in parts if p).strip()
        else:
            continue  # agent-switched, idle, system, ...
        if text:
            turns.append(Turn(len(turns) + 1, who, text))
    return turns


def called_wrap(data: dict) -> bool:
    """Whether the session ran /wrap (an assistant called wrap_session)."""
    for m in data.get("messages") or []:
        if isinstance(m, dict) and m.get("type") == "assistant":
            for item in m.get("content") or []:
                if isinstance(item, dict) and item.get("name") in WRAP_TOOLS:
                    return True
    return False


# A session's calls can land a little before its recorded creation and after its
# last update, so an episode is matched to a session by this window.
LINK_BEFORE = timedelta(seconds=60)
LINK_AFTER = timedelta(seconds=120)


def link_unrecorded_episodes(project: Project) -> int:
    """Give episodes recorded without a session the OpenCode session they came from,
    matched by time. Returns how many were linked.

    A wrap cannot know its session (see DESIGN.md), so the link is made afterwards,
    from outside any tool call: the session whose window holds the episode's
    creation time, the most recently created if several do. A session already
    linked to another episode is not reused, unless that episode is superseded by
    this one (a re-wrap). Raises OpenCodeUnavailable if the session list cannot be
    had; with nothing to link it does not ask OpenCode at all.
    """
    from .memory import KnowledgeStore

    ks = KnowledgeStore(project)
    cutoff = datetime.now(UTC) - RECENT
    episodes = ks.episodes(include_superseded=True)
    owners: dict[str, set[str]] = {}
    for e in episodes:
        if e["session"]:
            owners.setdefault(e["session"], set()).add(e["id"])
    todo = []
    for e in episodes:
        made = _parse_time(e["created_at"])
        if (
            not e["session"]
            and not e["rollup"]
            and e["lifecycle"] != "archived"
            and made is not None
            and made >= cutoff
        ):
            todo.append((made, e))
    if not todo:
        return 0
    sessions = [
        s for s in project_sessions(project) if s.created is not None and s.updated
    ]
    linked = 0
    for made, e in sorted(todo, key=lambda item: item[0]):
        fits = [
            s
            for s in sessions
            if s.created - LINK_BEFORE <= made <= s.updated + LINK_AFTER
            and owners.get(s.id, set()) <= set(e["supersedes"])
        ]
        if not fits:
            continue
        best = max(fits, key=lambda s: s.created)
        if ks.link_session(e["id"], best.id, inferred=True).get("ok"):
            owners.setdefault(best.id, set()).add(e["id"])
            linked += 1
    return linked


def _cache_path(project: Project) -> Path:
    return project.state_dir / CACHE_NAME


def _load_cache(project: Project) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(_cache_path(project).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_cache(project: Project, cache: dict[str, dict[str, Any]]) -> None:
    path = _cache_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def recorded_sessions(project: Project) -> set[str]:
    """Session ids already on an episode, active or superseded."""
    from .memory import KnowledgeStore

    return {
        e["session"]
        for e in KnowledgeStore(project).episodes(include_superseded=True)
        if e["session"]
    }


def verdict(export: dict) -> tuple[bool, bool]:
    """(ran /wrap, worth recovering) for an exported session."""
    mine = [t for t in export_turns(export) if t.who == "writer"]
    substantial = (
        len(mine) >= SUBSTANTIAL_TURNS
        or sum(len(t.text) for t in mine) >= SUBSTANTIAL_CHARS
    )
    return called_wrap(export), substantial


def _recent_unrecorded(
    project: Project, now: datetime | None
) -> list[SessionInfo]:
    cutoff = (now or datetime.now(UTC)) - RECENT
    done = recorded_sessions(project)
    return [
        s
        for s in project_sessions(project)
        if s.updated is not None and s.updated >= cutoff and s.id not in done
    ]


def _stamp(s: SessionInfo) -> str:
    return s.updated.isoformat() if s.updated else ""


def unwrapped_sessions(
    project: Project, *, limit: int = 10, now: datetime | None = None
) -> list[SessionInfo]:
    """Recent sessions of this project that ended without /wrap and were not slight.

    Looks at the `limit` most recent sessions not already recorded on an episode.
    Each is exported once and the verdict cached in `.rai/opencode_sessions.json`; it
    is exported again only if its `updated` time changes. Raises
    OpenCodeUnavailable if the session list cannot be had; a session that cannot be
    exported is skipped.
    """
    # A session that was wrapped is linked to its episode, so it is not reported.
    try:
        link_unrecorded_episodes(project)
    except (OpenCodeUnavailable, OSError):
        pass
    cache = _load_cache(project)
    out: list[SessionInfo] = []
    changed = False
    for s in _recent_unrecorded(project, now)[:limit]:
        entry = cache.get(s.id)
        if not (entry and _stamp(s) and entry.get("updated") == _stamp(s)):
            try:
                wrapped, substantial = verdict(export_session(project, s.id))
            except OpenCodeUnavailable:
                continue
            entry = {
                "updated": _stamp(s),
                "wrapped": wrapped,
                "substantial": substantial,
            }
            cache[s.id] = entry
            changed = True
        if not entry["wrapped"] and entry["substantial"]:
            out.append(s)
    if changed:
        _save_cache(project, cache)
    return out


def cached_unwrapped(
    project: Project, *, now: datetime | None = None
) -> list[SessionInfo]:
    """The same, from the cache alone (one `session list`, no exports): fast
    enough for `rai open`. Sessions not yet in the cache are not counted."""
    cache = _load_cache(project)
    return [
        s
        for s in _recent_unrecorded(project, now)
        if (entry := cache.get(s.id))
        and _stamp(s)
        and entry.get("updated") == _stamp(s)
        and not entry.get("wrapped")
        and entry.get("substantial")
    ]


__all__ = [
    "OpenCodeUnavailable",
    "SessionInfo",
    "cached_unwrapped",
    "called_wrap",
    "current_session_id",
    "link_unrecorded_episodes",
    "export_session",
    "export_turns",
    "list_sessions",
    "project_sessions",
    "unwrapped_sessions",
    "verdict",
]
