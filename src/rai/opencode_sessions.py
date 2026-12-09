"""A small wrapper around OpenCode's session and catalogue commands.

rai learns about OpenCode's sessions only through `opencode session list` and
`opencode session export`, never by reading OpenCode's own database, whose schema
is internal and versioned. Everything here is defensive about the parts of the
output that are not pinned down (see DESIGN.md): times may be epoch seconds,
epoch milliseconds or ISO strings; text and tool items are told apart by their
keys, not their `type`.

`opencode models` is the authoritative list of models OpenCode can reach, including
providers connected outside rai.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Project

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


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


def available_models(project: Project, *, timeout: float = 30) -> set[str]:
    """Every ``provider/model`` OpenCode lists for this project."""
    out = _run(project, "models", timeout=timeout)
    models: set[str] = set()
    for raw in out.splitlines():
        line = _ANSI_RE.sub("", raw).strip()
        if not line or any(char.isspace() for char in line):
            continue
        provider, sep, model = line.partition("/")
        if sep and provider and model and "#" not in line:
            models.add(line)
    return models
