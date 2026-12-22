"""Shared atomic file, JSON, cached JSONL, and text-clipping helpers."""

from __future__ import annotations

import copy
import json
import logging
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

_Sig = tuple[int, int, int] | None
_CACHE_LOCK = threading.RLock()
_JSONL_CACHE: dict[
    str, tuple[_Sig, list[dict[str, Any]], list[tuple[int, str, str]]]
] = {}
_STATE_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so readers never see a half-written file."""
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


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from ``path``, returning ``{}`` when missing or invalid."""
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path: Path, data: Any) -> str:
    """Atomically write ``data`` as pretty-printed UTF-8 JSON and return the text."""
    raw = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(path, raw)
    return raw


def stat_sig(path: Path) -> tuple[int, int, int] | None:
    """Return ``(mtime_ns, size, ino)`` for cache invalidation, or ``None``."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def cached_state(kind: str, path: Path, extra: Any, compute: Callable[[], Any]) -> Any:
    """Cache derived state by ``path``'s ``(mtime_ns, size, ino)`` and ``extra``."""
    key = (kind, str(path))
    sig = (stat_sig(path), extra)
    with _CACHE_LOCK:
        hit = _STATE_CACHE.get(key)
        if hit is not None and sig[0] is not None and hit[0] == sig:
            return hit[1]
    value = compute()
    if sig[0] is not None:
        with _CACHE_LOCK:
            _STATE_CACHE[key] = (sig, value)
    return value


def _parse_jsonl(
    path: Path,
) -> tuple[list[dict[str, Any]], list[tuple[int, str, str]]]:
    if not path.exists():
        return [], []
    out: list[dict[str, Any]] = []
    problems: list[tuple[int, str, str]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            problems.append((number, "unreadable", line.strip()[:80]))
            continue
        if isinstance(data, dict):
            out.append(data)
        else:
            problems.append((number, "non_object", line.strip()[:80]))
    return out, problems


def _warn_jsonl_problems(
    warn_logger: logging.Logger | None,
    path: Path,
    problems: list[tuple[int, str, str]],
) -> None:
    if warn_logger is None or not problems:
        return
    for number, kind, _snippet in problems:
        if kind == "unreadable":
            warn_logger.warning("Ignoring unreadable line %s of %s", number, path)
        else:
            warn_logger.warning("Ignoring non-object line %s of %s", number, path)


def _load_jsonl_cached(
    path: Path, warn_logger: logging.Logger | None = None
) -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    key = str(path)
    sig = stat_sig(path)
    with _CACHE_LOCK:
        hit = _JSONL_CACHE.get(key)
        if sig is not None and hit is not None and hit[0] == sig:
            _warn_jsonl_problems(warn_logger, path, hit[2])
            return hit[1], [(num, snippet) for num, _kind, snippet in hit[2]]
    out, problems = _parse_jsonl(path)
    if sig is not None:
        with _CACHE_LOCK:
            _JSONL_CACHE[key] = (sig, out, problems)
    _warn_jsonl_problems(warn_logger, path, problems)
    return out, [(num, snippet) for num, _kind, snippet in problems]


def read_jsonl(
    path: Path, *, warn_logger: logging.Logger | None = None
) -> list[dict[str, Any]]:
    """Read JSON-object records from ``path``, cached by ``(mtime_ns, size, ino)``."""
    out, _problems = _load_jsonl_cached(path, warn_logger=warn_logger)
    return copy.deepcopy(out)


def jsonl_problems(path: Path) -> list[tuple[int, str]]:
    """Return ``(line_number, snippet)`` for unreadable or non-object lines."""
    _out, problems = _load_jsonl_cached(path)
    return list(problems)


def append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Append JSON-object records, healing any missing trailing newline."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    ).encode("utf-8")
    with path.open("a+b") as fh:
        # A crash can leave the last line without its newline; never glue a new
        # record onto it.
        fh.seek(0, 2)
        if fh.tell():
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                payload = b"\n" + payload
        fh.write(payload)


def clip_text(
    text: str,
    limit: int,
    *,
    suffix: str = "…",
    collapse_whitespace: bool = False,
    count_suffix: bool = True,
) -> str:
    """Clip ``text`` to ``limit`` characters, preserving the requested suffix."""
    if collapse_whitespace:
        text = " ".join(text.split())
    if limit <= 0:
        return "" if count_suffix else suffix
    if len(text) <= limit:
        return text
    if not count_suffix:
        return text[:limit] + suffix
    if limit <= len(suffix):
        return suffix[:limit]
    return text[: limit - len(suffix)].rstrip() + suffix
