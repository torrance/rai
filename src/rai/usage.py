"""A light record of how the tools are used, so memory can be checked in practice.

Every MCP tool call appends one line to ``.rai/logs/tools.jsonl`` (never the
arguments or results, only the tool's name, the time, which server process made
the call, and for `read_notes` which view). `rai status` summarises it with the
memory ledger: are the notes being read, how many are created, revised and
consolidated, and how well are the checked claims backed.
"""

from __future__ import annotations

import json
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

from .config import Project
from .memory import CommitmentsStore, KnowledgeStore
from .opencode_sessions import OpenCodeUnavailable, project_sessions

# Which server process made a call. This is NOT a session: OpenCode's background
# service spawns the server, one server can serve several sessions, and the server
# cannot tell which one is calling. Sessions are attributed from OpenCode's own
# session list (see `_attribute`).
PROCESS_ID = uuid.uuid4().hex[:8]
UNATTRIBUTED = "unattributed"
# A session's calls can land a little before its recorded creation and after its
# last update.
WINDOW_BEFORE = timedelta(seconds=60)
WINDOW_AFTER = timedelta(seconds=120)
# Without OpenCode's list, a gap this long in the log starts a new estimated session.
SESSION_GAP = timedelta(minutes=30)
MEMORY_READ_TOOLS = {"read_note", "search_notes"}
MEMORY_VIEWS = {"notes", "note", "sessions"}


def log_path(project: Project):
    return project.state_dir / "logs" / "tools.jsonl"


def log_tool_call(project: Project, tool: str, what: str = "") -> None:
    """Append one line. Logging must never get in the way of a tool."""
    try:
        path = log_path(project)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {
            "ts": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "tool": tool,
            "process": PROCESS_ID,
        }
        if what:
            entry["what"] = what
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def _read_log(project: Project) -> list[dict[str, Any]]:
    path = log_path(project)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


def _reads_memory(entry: dict[str, Any]) -> bool:
    tool = entry.get("tool", "")
    return tool in MEMORY_READ_TOOLS or (
        tool == "read_notes" and entry.get("what") in MEMORY_VIEWS
    )


def _when(entry: dict[str, Any]) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(entry.get("ts", "")))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _attribute(
    project: Project, entries: list[dict[str, Any]]
) -> tuple[list[str], bool]:
    """The session of each entry, and whether the sessions are only estimated.

    Each call goes to the OpenCode session of this project whose window (from a
    minute before it was created to two after it was last updated) contains it,
    the most recently created if several do, else to "unattributed". If OpenCode
    cannot be asked, sessions are estimated: a gap of more than half an hour in
    the log starts a new one.
    """
    try:
        known = project_sessions(project)
    except (OpenCodeUnavailable, OSError):
        known = None
    times = [_when(e) for e in entries]
    if known is not None:
        windows = [
            (s.created - WINDOW_BEFORE, s.updated + WINDOW_AFTER, s.created, s.id)
            for s in known
            if s.created is not None and s.updated is not None
        ]
        out = []
        for ts in times:
            hits = [w for w in windows if ts and w[0] <= ts <= w[1]]
            out.append(max(hits, key=lambda w: w[2])[3] if hits else UNATTRIBUTED)
        return out, False

    out = [UNATTRIBUTED] * len(entries)
    number, last = 0, None
    for i in sorted((i for i, t in enumerate(times) if t), key=lambda i: times[i]):
        if last is None or times[i] - last > SESSION_GAP:
            number += 1
        out[i] = f"estimated-{number}"
        last = times[i]
    return out, True


def usage_summary(
    project: Project, *, days: int = 30, now: datetime | None = None
) -> dict[str, Any]:
    """Summarise the log. Asks OpenCode for its sessions, so it belongs to
    `rai status` and must not be called from the briefing, which is rebuilt
    inside the MCP server."""
    now = now or datetime.now(UTC)
    since = (now - timedelta(days=days)).isoformat()
    entries = [e for e in _read_log(project) if str(e.get("ts", "")) >= since]
    labels, estimated = _attribute(project, entries)
    sessions = {s for s in labels if s != UNATTRIBUTED}
    reads = [s for e, s in zip(entries, labels, strict=True) if _reads_memory(e)]
    attributed_reads = [s for s in reads if s != UNATTRIBUTED]
    per_session = Counter(attributed_reads)

    months: dict[str, Counter] = defaultdict(Counter)
    for event in KnowledgeStore(project)._events():
        month = str(event.get("ts", ""))[:7]
        if not month:
            continue
        kind = event.get("event")
        if kind == "create" and event.get("kind") != "episode":
            months[month]["created"] += 1
            if event.get("supersedes"):
                months[month]["consolidated"] += 1
        elif kind == "revise":
            months[month]["revised"] += 1

    claims = CommitmentsStore(project).claims_for()
    checked = [c for c in claims if c["status"] != "unchecked"]
    return {
        "days": days,
        "calls": len(entries),
        "sessions": len(sessions),
        "sessions_estimated": estimated,
        "unattributed_calls": labels.count(UNATTRIBUTED),
        "memory_reads": len(reads),
        "memory_reads_attributed": len(attributed_reads),
        "sessions_that_read_memory": len(per_session),
        "by_month": {m: dict(c) for m, c in sorted(months.items())[-6:]},
        "claims_total": len(claims),
        "claims_checked": len(checked),
        "claims_with_evidence": sum(1 for c in checked if c["evidence"]),
    }


def format_usage(s: dict[str, Any]) -> list[str]:
    if not s["calls"] and not s["by_month"] and not s["claims_total"]:
        return []
    lines = []
    if s["calls"]:
        per = s["memory_reads_attributed"] / s["sessions"] if s["sessions"] else 0
        lines.append(
            f"Last {s['days']} days: {s['calls']} tool calls in {s['sessions']} "
            f"session(s); notes read or searched {s['memory_reads']} times "
            f"({per:.1f} per session; {s['sessions_that_read_memory']} session(s) "
            "looked at them at all)."
        )
        if s["sessions_estimated"]:
            lines.append(
                "  (sessions estimated from gaps in activity: OpenCode could not "
                "be asked for its session list)"
            )
        elif s["unattributed_calls"]:
            lines.append(
                f"  ({s['unattributed_calls']} call(s) fall outside any OpenCode "
                "session and are not counted in the per-session figures)"
            )
    for month, c in s["by_month"].items():
        lines.append(
            f"  {month}: {c.get('created', 0)} note(s) created, "
            f"{c.get('revised', 0)} revised, {c.get('consolidated', 0)} consolidated"
        )
    if s["claims_checked"]:
        share = 100 * s["claims_with_evidence"] / s["claims_checked"]
        lines.append(
            f"Claims: {s['claims_checked']} of {s['claims_total']} checked, "
            f"{share:.0f}% of those with evidence cited."
        )
    return lines
