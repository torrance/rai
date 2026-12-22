"""Background digests of past sessions: an index into the conversation history.

A digest is written by the summarising model, validated against the transcript,
and stored under `.rai/history_digests/`. It is derived material: the turns stay
the record, and every digest says which turns it covers.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from .config import ConfigError, Project, model_identity, same_model
from .history import (
    HistoryTurn,
    _lock,
    _tool_changed,
    digest_body,
    digest_covers,
    digest_path,
    read_digest,
    read_turns,
    session_index,
)
from .io_utils import atomic_write_text
from .llm import artefact_prompt_version, chat_json, load_prompt
from .opencode_sessions import _parse_time
from .progress import (
    item as progress_item,
)
from .progress import (
    plural,
)
from .progress import (
    section as progress_section,
)
from .progress import (
    status as progress_status,
)
from .progress import (
    step as progress_step,
)
from .provenance import utc_now

log = logging.getLogger("rai.history_digest")

MAX_DIGEST_CHARS = 120_000
QUIET = timedelta(minutes=15)
DEFAULT_MAX_DIGESTS = 20
MIN_WRITER_TURNS = 2
MIN_WRITER_CHARS = 200

DIGEST_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "turns": {"type": "string"},
                },
                "required": ["label", "turns"],
            },
        },
        "sources": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string"},
                    "turns": {"type": "string"},
                },
                "required": ["ref", "turns"],
            },
        },
        "writer_positions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "gist": {"type": "string"},
                    "quote": {"type": "string"},
                    "turn": {"type": "string"},
                    "firmness": {
                        "type": "string",
                        "enum": ["decided", "leaning", "exploring", "rejected"],
                    },
                    "supersedes_turn": {"type": "string"},
                },
                "required": ["gist", "quote", "turn", "firmness"],
            },
        },
        "agent_proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "gist": {"type": "string"},
                    "turn": {"type": "string"},
                    "writer_response": {
                        "type": "string",
                        "enum": ["accepted", "modified", "rejected", "unanswered"],
                    },
                    "response_turn": {"type": "string"},
                },
                "required": ["gist", "turn", "writer_response"],
            },
        },
        "open_threads": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "gist": {"type": "string"},
                    "turns": {"type": "string"},
                },
                "required": ["gist", "turns"],
            },
        },
        "left_off": {"type": "string"},
    },
    "required": [
        "title",
        "summary",
        "topics",
        "sources",
        "writer_positions",
        "agent_proposals",
        "open_threads",
        "left_off",
    ],
}


def _now() -> datetime:
    return datetime.now(UTC)


def render_transcript(turns: list[HistoryTurn]) -> str:
    lines = []
    for t in turns:
        head = f"[T{t.turn} · {t.speaker} · {t.ts[:10]}]"
        if t.forgotten:
            lines.append(f"{head} (forgotten)")
        elif t.speaker == "tool":
            lines.append(f"{head} {t.text[:300]}")
        else:
            lines.append(f"{head} {t.text}")
    return "\n\n".join(lines)


def _split_turns(turns: list[HistoryTurn]) -> list[list[HistoryTurn]]:
    chunks: list[list[HistoryTurn]] = []
    current: list[HistoryTurn] = []
    size = 0
    for turn in turns:
        rendered = render_transcript([turn])
        addition = len(rendered) + (2 if current else 0)
        if current and size + addition > MAX_DIGEST_CHARS:
            chunks.append(current)
            current = []
            size = 0
        current.append(turn)
        size += len(rendered) + (2 if size else 0)
    if current:
        chunks.append(current)
    return chunks or [[]]


def _merge_parts(parts: list[dict[str, Any]]) -> dict[str, Any]:
    first = parts[0] if parts else {}
    count = len(parts)
    title = str(first.get("title") or "")
    summary = str(first.get("summary") or "")
    if count > 1:
        suffix = f" (Long session: {count} parts.)"
        title += suffix
        summary += suffix
    merged: dict[str, Any] = {
        "title": title,
        "summary": summary,
        "left_off": str((parts[-1] if parts else {}).get("left_off") or ""),
    }
    for key in (
        "topics",
        "sources",
        "writer_positions",
        "agent_proposals",
        "open_threads",
    ):
        merged[key] = [
            item
            for part in parts
            for item in (part.get(key) or [])
            if isinstance(item, dict)
        ]
    return merged


def validate_digest(raw: dict[str, Any], turns: list[HistoryTurn]) -> dict[str, Any]:
    by_n = {t.turn: t for t in turns}

    def turn_of(ref: str) -> int | None:
        match = re.fullmatch(r"\s*T?(\d+)\s*", str(ref or ""))
        return int(match.group(1)) if match and int(match.group(1)) in by_n else None

    def span_ok(ref: str) -> bool:  # "T3", "T3-T9", "T3, T7"
        nums = re.findall(r"\d+", str(ref or ""))
        return bool(nums) and all(int(number) in by_n for number in nums)

    def flat(value: Any) -> str:
        return " ".join(str(value).casefold().split())

    out: dict[str, Any] = {
        key: str(raw.get(key) or "") for key in ("title", "summary", "left_off")
    }
    topics = []
    for item in raw.get("topics") or []:
        if isinstance(item, dict) and span_ok(item.get("turns")):
            topics.append(item)
        else:
            log.warning("Digest dropped a topic with unknown turns: %r", item)
    out["topics"] = topics
    sources = []
    for item in raw.get("sources") or []:
        if isinstance(item, dict) and span_ok(item.get("turns")):
            sources.append(item)
        else:
            log.warning("Digest dropped a source with unknown turns: %r", item)
    out["sources"] = sources
    threads = []
    for item in raw.get("open_threads") or []:
        if isinstance(item, dict) and span_ok(item.get("turns")):
            threads.append(item)
        else:
            log.warning("Digest dropped a thread with unknown turns: %r", item)
    out["open_threads"] = threads

    positions = []
    writer_turns = [t for t in turns if t.speaker == "writer" and not t.forgotten]
    for position in raw.get("writer_positions") or []:
        if not isinstance(position, dict):
            log.warning("Digest dropped a non-object writer position.")
            continue
        number = turn_of(position.get("turn"))
        quote = str(position.get("quote") or "").strip()
        if not quote or len(quote.split()) > 40:
            log.warning("Digest dropped a writer position without a short quote.")
            continue
        home = next(
            (
                t
                for t in writer_turns
                if t.turn == number and flat(quote) in flat(t.text)
            ),
            None,
        ) or next((t for t in writer_turns if flat(quote) in flat(t.text)), None)
        if home is None:
            log.warning("Digest dropped a writer position whose quote is not theirs.")
            continue
        position = {**position, "turn": f"T{home.turn}"}
        if (
            position.get("supersedes_turn")
            and turn_of(position["supersedes_turn"]) is None
        ):
            position.pop("supersedes_turn")
        positions.append(position)
    out["writer_positions"] = positions

    proposals = []
    for proposal in raw.get("agent_proposals") or []:
        if not isinstance(proposal, dict):
            log.warning("Digest dropped a non-object agent proposal.")
            continue
        number = turn_of(proposal.get("turn"))
        if number is None or by_n[number].speaker in ("writer", "tool"):
            log.warning("Digest dropped an agent proposal not from an agent turn.")
            continue
        proposal = {**proposal, "turn": f"T{number}"}
        if (
            proposal.get("response_turn") is not None
            and str(proposal.get("response_turn")).strip()
        ):
            resp_n = turn_of(proposal["response_turn"])
            if resp_n is not None:
                proposal["response_turn"] = f"T{resp_n}"
            else:
                proposal.pop("response_turn", None)
        proposals.append(proposal)
    out["agent_proposals"] = proposals
    return out


_RECORD_TOOLS = frozenset(
    {
        "rai_record_decision",
        "rai_raise_objections",
        "rai_save_candidate",
        "rai_save_candidates",
    }
)
_RECORD_ID = re.compile(r"\b[DOC]\d+\b")


def _record_ids(value: Any) -> set[str]:
    found: set[str] = set()

    def walk(item: Any) -> None:
        if isinstance(item, dict):
            if item.get("ok") is False:
                return
            record_id = item.get("id")
            if isinstance(record_id, str) and _RECORD_ID.fullmatch(record_id):
                found.add(record_id)
            for child in item.values():
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(value)
    return found


def records_made(turns: list[HistoryTurn]) -> list[dict[str, str]]:
    """Ids of records the agents made, from successful creating tools."""
    found: dict[str, str] = {}
    for turn in turns:
        if turn.speaker != "tool" or not turn.tool:
            continue
        if str(turn.tool.get("name") or "") not in _RECORD_TOOLS:
            continue
        if str(turn.tool.get("status") or "") == "error":
            continue
        result = str(turn.tool.get("result") or "")
        try:
            value = json.loads(result)
        except (TypeError, ValueError):
            # A clipped or non-JSON result can still contain an early id.
            ids = set(_RECORD_ID.findall(result))
        else:
            ids = _record_ids(value)
        for record_id in ids:
            found.setdefault(record_id, f"T{turn.turn}")
    return [{"id": record_id, "turn": turn} for record_id, turn in found.items()]


def digest_session(project: Project, handle: str) -> dict[str, Any]:
    """Write one session's digest from its stored turns; return the file data."""
    handle = handle.strip().upper()
    turns = read_turns(project, handle)
    if not turns:
        raise ValueError(f"No turns in {handle}.")
    parts = _split_turns(turns)
    system = load_prompt("history_digest")
    raws = []
    for number, part in enumerate(parts, start=1):
        user = render_transcript(part)
        if len(parts) > 1:
            user = f"Part {number} of {len(parts)}.\n\n{user}"
        raws.append(
            chat_json(
                project,
                system,
                user,
                DIGEST_SCHEMA,
                stage="summarising",
            )
        )
    first = raws[0] if raws else {}
    if (
        not str(first.get("title") or "").strip()
        or not str(first.get("summary") or "").strip()
    ):
        raise ValueError(f"The model returned an empty digest for {handle}.")
    digest = validate_digest(_merge_parts(raws), turns)
    digest["records_made"] = records_made(turns)
    with _lock(project):
        fresh = read_turns(project, handle)
        if len(fresh) != len(turns) or any(
            new.turn != old.turn
            or new.speaker != old.speaker
            or new.text != old.text
            or new.forgotten != old.forgotten
            or _tool_changed(old.tool, new.tool)
            for new, old in zip(fresh, turns, strict=False)
        ):
            raise ValueError(f"{handle} changed while it was being digested.")
        record = session_index(project).get(handle, {})
        data = {
            "session": handle,
            "opencode_id": str(record.get("opencode_id") or ""),
            "covers_through_turn": turns[-1].turn,
            "prompt_version": artefact_prompt_version("history_digest"),
            "model": model_identity(project.models.summarising),
            "generated_at": utc_now(),
            "digest": digest,
        }
        atomic_write_text(
            digest_path(project, handle),
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        )
    return data


def digest_candidates(
    project: Project, *, quiet: timedelta = QUIET
) -> list[dict[str, Any]]:
    """Quiet, substantial sessions needing a digest.

    ``model_stale`` marks digests that are otherwise current (cover every
    turn, prompt current, valid title/summary) but were written by another
    model; missing, behind, prompt-stale and invalid digests carry
    ``model_stale=False``.
    """
    now = _now()
    version = artefact_prompt_version("history_digest")
    out: list[dict[str, Any]] = []
    try:
        handles = session_index(project)
    except (OSError, ValueError) as exc:
        log.warning("Could not read the history session index: %s", exc)
        return out
    for handle in handles:
        try:
            turns = read_turns(project, handle)
        except (OSError, ValueError):
            continue
        if not turns:
            continue
        last = _parse_time(turns[-1].ts)
        if last is None or now - last < quiet:
            continue
        writers = [
            turn for turn in turns if turn.speaker == "writer" and not turn.forgotten
        ]
        writer_chars = sum(len(turn.text) for turn in writers)
        if len(writers) < MIN_WRITER_TURNS and writer_chars < MIN_WRITER_CHARS:
            continue
        current = read_digest(project, handle)
        model_stale = False
        if current is not None:
            body = digest_body(current) or {}
            otherwise_current = bool(
                digest_covers(current, turns[-1].turn)
                and current.get("prompt_version") == version
                and str(body.get("title") or "").strip()
                and str(body.get("summary") or "").strip()
            )
            if otherwise_current and same_model(
                current.get("model"), project.models.summarising
            ):
                continue
            # Otherwise current but written by another model: a routine
            # (deferring) run may skip it; anything else rebuilds.
            model_stale = otherwise_current
        out.append(
            {
                "session": handle,
                "turns": len(turns),
                "chars": sum(len(turn.text) for turn in turns),
                "last_ts": turns[-1].ts,
                "model_stale": model_stale,
            }
        )
    out.sort(key=lambda item: item["last_ts"], reverse=True)
    return out


@contextmanager
def try_lock(project: Project) -> Iterator[bool]:
    path = project.state_dir / "locks" / "history_digest.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fcntl = None
        try:
            import fcntl as _fcntl

            fcntl = _fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        except ImportError:
            pass
        try:
            yield True
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(fh, fcntl.LOCK_UN)
                except Exception:  # noqa: BLE001
                    pass


def run_background(
    project: Project,
    *,
    max_digests: int = DEFAULT_MAX_DIGESTS,
    quiet: timedelta = QUIET,
    defer_model_only: bool = False,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Ingest, embed, digest and rebuild, each step isolated from the others."""
    from .brief import build_brief
    from .history import ingest_sessions
    from .history_index import sync_history_index, sync_links

    with try_lock(project) as locked:
        if not locked:
            return {"skipped": "another run is in progress"}
        result: dict[str, Any] = {
            "skipped": "",
            "digested": 0,
            "deferred": 0,
            "failed": [],
        }
        progress_section(say, "Importing recent conversation history...")
        progress_status(say, "checking OpenCode sessions")
        ingested = None
        import_error = ""
        try:
            ingested = ingest_sessions(project)
            if ingested.unavailable:
                log.warning("history digest: %s", ingested.unavailable)
            if ingested.mismatched:
                log.warning(
                    "history digest: changed transcripts: %s",
                    ", ".join(ingested.mismatched),
                )
        except Exception as exc:  # noqa: BLE001
            log.exception("history digest: ingestion failed")
            import_error = str(exc)
        unavailable = str(getattr(ingested, "unavailable", "") or "")
        mismatched = list(getattr(ingested, "mismatched", []) or [])
        if import_error or unavailable:
            progress_step(
                say,
                1,
                1,
                f"history import failed: {import_error or unavailable}",
            )
        else:
            new_sessions = int(getattr(ingested, "new_sessions", 0))
            new_turns = int(getattr(ingested, "new_turns", 0))
            changed = (
                f"; changed transcripts: {', '.join(mismatched)}" if mismatched else ""
            )
            progress_step(
                say,
                1,
                1,
                f"history imported: {plural(new_sessions, 'session')}, "
                f"{plural(new_turns, 'turn')} added{changed}",
            )

        progress_section(say, "Updating history index and embeddings...")
        progress_status(say, "embedding conversation history")
        indexed: dict[str, Any] = {}
        embed_error = ""
        try:
            indexed = sync_history_index(project, embed=True)
            if indexed.get("warning"):
                log.warning("history digest: %s", indexed["warning"])
        except Exception as exc:  # noqa: BLE001
            log.exception("history digest: indexing failed")
            embed_error = str(exc)
        warning = str(indexed.get("warning") or "") if isinstance(indexed, dict) else ""
        if embed_error or warning:
            progress_step(
                say,
                1,
                1,
                f"history embeddings failed: {embed_error or warning}",
            )
        else:
            embedded = int(indexed.get("embedded", 0) or 0)
            progress_step(
                say,
                1,
                1,
                f"history embeddings: {plural(embedded, 'vector')} built",
            )

        progress_status(say, "checking history for sessions needing digests")
        try:
            candidates = digest_candidates(project, quiet=quiet)
        except Exception as exc:  # noqa: BLE001
            log.exception("history digest: could not list sessions needing a digest")
            progress_item(say, f"history digests unavailable: {exc}")
            candidates = []
        if defer_model_only:
            # Filter before the cap, so model-stale digests cannot starve
            # changed-content digests of this run's slots.
            result["deferred"] = sum(
                1 for candidate in candidates if candidate.get("model_stale")
            )
            candidates = [
                candidate
                for candidate in candidates
                if not candidate.get("model_stale")
            ]
        selected = candidates[: max(0, int(max_digests))]
        if selected:
            progress_section(
                say, f"Writing {plural(len(selected), 'history digest')}..."
            )
            for index, candidate in enumerate(selected, start=1):
                handle = candidate["session"]
                progress_status(
                    say, f"[{index}/{len(selected)}] writing history digest {handle}"
                )
                try:
                    digest_session(project, handle)
                    result["digested"] += 1
                    progress_step(
                        say,
                        index,
                        len(selected),
                        f"{handle}: digest written",
                    )
                except Exception as exc:  # noqa: BLE001
                    log.exception("history digest: %s failed", handle)
                    result["failed"].append(f"{handle}: {exc}")
                    progress_step(
                        say,
                        index,
                        len(selected),
                        f"{handle}: failed: {exc}",
                    )
                    if getattr(exc, "fatal_batch", False) or isinstance(
                        exc, ConfigError
                    ):
                        remaining = len(selected) - index
                        if remaining > 0:
                            msg = (
                                f"skipped {plural(remaining, 'remaining digest')} "
                                "due to provider/configuration error"
                            )
                            log.warning("history digest: %s", msg)
                            progress_item(say, msg)
                        break

        if result["digested"] > 0:
            progress_section(
                say,
                f"Embedding {plural(result['digested'], 'new history digest')}...",
            )
            progress_status(say, "embedding history digests")
            indexed = {}
            embed_error = ""
            try:
                indexed = sync_history_index(project, embed=True)
                if indexed.get("warning"):
                    log.warning("history digest: %s", indexed["warning"])
            except Exception as exc:  # noqa: BLE001
                log.exception("history digest: indexing new digests failed")
                embed_error = str(exc)
            warning = (
                str(indexed.get("warning") or "") if isinstance(indexed, dict) else ""
            )
            if embed_error or warning:
                progress_step(
                    say,
                    1,
                    1,
                    f"history digest embeddings failed: {embed_error or warning}",
                )
            else:
                embedded = int(indexed.get("embedded", 0) or 0)
                progress_step(
                    say,
                    1,
                    1,
                    f"history digest embeddings: {plural(embedded, 'vector')} built",
                )

        progress_section(say, "Updating history links and briefing...")
        progress_status(say, "linking writer records")
        links_error = ""
        try:
            _, links_error = sync_links(project)
        except Exception as exc:  # noqa: BLE001
            log.exception("history digest: linking writer records failed")
            links_error = str(exc)
        if links_error:
            progress_step(
                say,
                1,
                2,
                f"history links failed: {links_error}",
            )
        else:
            progress_step(say, 1, 2, "history links updated")
        progress_status(say, "rebuilding briefing")
        brief_error = ""
        try:
            build_brief(project)
        except Exception as exc:  # noqa: BLE001
            log.exception("history digest: briefing rebuild failed")
            brief_error = str(exc)
        if brief_error:
            progress_step(
                say,
                2,
                2,
                f"briefing rebuild failed: {brief_error}",
            )
        else:
            progress_step(say, 2, 2, "briefing rebuilt")
        return result


def spawn_background(project: Project) -> None:
    """Start `rai history digest` detached; it outlives `rai open`'s exec."""
    from .render import rai_command

    logs = project.state_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "history.out").open("ab") as out:
        subprocess.Popen(
            [
                *rai_command(project),
                "--project",
                str(project.root),
                "history",
                "digest",
                "--quiet-minutes",
                "0",
            ],
            cwd=project.root,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "RAI_LOG_NAME": "history.log", "PWD": str(project.root)},
        )
