"""Two-Plane Working Memory for rai.

Plane 1 — ``CommitmentsStore`` (``.rai/ledger/commitments.jsonl``):
  Authoritative writer state: explicit ``Decision`` records, writer-only
  ``WriterReadingRecord`` entries (keyed by immutable ``source_key``),
  draft-anchored ``DraftAnchor`` entries (unifying critic objections and claim
  checks), and assessed ``CandidateRecord`` proposals.

Plane 2 — ``KnowledgeStore`` (``.rai/ledger/knowledge.jsonl`` + derived SQLite
hybrid index in ``library.db``):
  Unified typed ``KnowledgeNode`` graph (``episode``, ``concept_note``,
  ``tension``, ``source_bridge``, ``thread``) with non-destructive lifecycle
  (``active`` / ``superseded`` / ``archived``), pre-verified ``SourceCitation``
  links, and FTS5 + vector retrieval.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import logging
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from .config import Project, parse_ref
from .embed import embed_query, embed_texts
from .provenance import (
    Author,
    EpistemicStatus,
    Provenance,
    SourceCitation,
    agent_memory_provenance,
    candidate_provenance,
    provenance_for,
    writer_record_provenance,
)
from .refs import ref_key
from .search import fts_query
from .store import VEC_K_MAX, Store, is_metadata_only, now

# Constants -------------------------------------------------------------------
OBJECTION_STATUSES = ("open", "will_address", "answered", "dismissed")
CLAIM_STATUSES = (
    "unchecked",
    "supported",
    "partly supported",
    "contradicted",
    "unsupported",
)
READING_STATUSES = ("not read", "skimmed", "read", "studied")
CANDIDATE_DECISIONS = ("shortlisted", "maybe", "dismissed")
LIBRARY_JUDGEMENTS = ("same", "different")
CANDIDATE_FIELDS = (
    "title",
    "serves",
    "claim",
    "evidence",
    "standing",
    "fit",
    "read_depth",
    "access",
    "verdict",
)
CANDIDATE_ASSESSMENT_FIELDS = (
    "serves",
    "claim",
    "evidence",
    "standing",
    "fit",
    "read_depth",
    "access",
    "verdict",
)
# Bibliographic metadata captured from the cached read_candidate result. These
# are not supplied by the agent; they come from OpenAlex or the source itself.
CANDIDATE_BIB_FIELDS = (
    "authors",
    "year",
    "venue",
    "work_type",
    "cited_by_count",
    "is_retracted",
    "is_oa",
)


def normalise_scope(value: str) -> str:
    """Canonical reading scope; ``recommended`` is the only reserved word."""
    scope = str(value or "").strip()
    return "recommended" if scope.lower() == "recommended" else scope


def normalise_bib(
    meta: dict[str, Any], *, type_key: str = "work_type"
) -> dict[str, Any]:
    authors = meta.get("authors") or []
    if isinstance(authors, str):
        authors = [authors]
    elif not isinstance(authors, (list, tuple)):
        authors = []
    count = meta.get("cited_by_count")
    return {
        "authors": [
            str(a).strip() for a in authors if a is not None and str(a).strip()
        ],
        "year": str(meta.get("year") or "").strip(),
        "venue": str(meta.get("venue") or "").strip(),
        "work_type": str(meta.get(type_key) or "").strip(),
        "cited_by_count": (
            count if isinstance(count, int) and not isinstance(count, bool) else None
        ),
        "is_retracted": bool(meta.get("is_retracted")),
        "is_oa": bool(meta.get("is_oa")),
    }


MATCH_THRESHOLD = 80
# Below this similarity a re-extracted claim counts as a different claim and its
# check is discarded; between this and 95 its check is kept but flagged.
LIGHT_EDIT_BELOW = 85
NODE_VERIFIED = ("exact", "near", "elsewhere", "unverified")
CANONICAL_LINK_KEYS = ("nodes", "decisions", "anchors", "questions")
LINK_ALIASES = {
    "nodes": "nodes",
    "notes": "nodes",
    "sessions": "nodes",
    "decisions": "decisions",
    "anchors": "anchors",
    "objections": "anchors",
    "claims": "anchors",
    "questions": "questions",
}

RRF_K = 60
CANDIDATES = 50
MIN_SIMILARITY = 0.25
_MAX_DISTANCE = (2 - 2 * MIN_SIMILARITY) ** 0.5


# Typed schemas ---------------------------------------------------------------
class NodeKind(StrEnum):
    EPISODE = "episode"
    CONCEPT_NOTE = "concept_note"
    TENSION = "tension"
    SOURCE_BRIDGE = "source_bridge"
    THREAD = "thread"


class NodeLifecycle(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


class Authorship(BaseModel):
    """Who authored a durable record, who recorded it, and whether the writer
    confirmed it. Provenance labels are derived from these, not from which
    store a record lives in."""

    model_config = ConfigDict(extra="forbid")

    author: str = Author.AGENT.value
    recorded_by: str = ""
    writer_utterance: str = ""
    confirmed_by_writer: bool = False
    session: str = ""


class Decision(Authorship):
    id: str
    text: str
    refs: str = ""
    date: str = ""
    revoked: bool = False
    provenance: Provenance = Field(default_factory=writer_record_provenance)


class WriterReadingRecord(Authorship):
    source_key: str
    cite_key: str
    status: Literal["not read", "skimmed", "read", "studied"]
    note: str = ""
    scope: str = ""
    date: str = ""
    ts: str = ""
    provenance: Provenance = Field(
        default_factory=lambda: writer_record_provenance(source_key="")
    )


class DraftAnchor(Authorship):
    id: str
    kind: Literal["objection", "claim_check"]
    draft_path: str
    chapter: str = ""
    para: int | None = None
    para_range: str = ""
    opening: str = ""
    content_hash: str = ""
    summary_or_claim: str
    claim_type: str = ""
    cited: str | None = None
    status: str
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    note: str = ""
    raised: str = ""
    decided: str = ""
    active: bool = True
    draft_changed_since: bool = False
    # The claim's wording changed a little since it was last checked: its status
    # is kept, but worth checking again.
    text_changed_since_check: bool = False
    provenance: Provenance
    # An objection is the Critic's point; what the writer made of it is theirs.
    # Kept apart so a later "I'll fix it" or reopening neither hands the objection
    # to the writer nor loses what they said.
    disposition_provenance: Provenance | None = None
    disposition_utterance: str = ""
    disposition_recorded_by: str = ""


class CandidateRecord(Authorship):
    id: str
    ref: str
    status: Literal["shortlisted", "maybe", "dismissed"]
    note: str = ""
    decided: str = ""
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: str = ""
    venue: str = ""
    work_type: str = ""
    cited_by_count: int | None = None
    is_retracted: bool = False
    is_oa: bool = False
    serves: str = ""
    claim: str = ""
    evidence: str = ""
    standing: str = ""
    fit: str = ""
    read_depth: str = ""
    access: str = ""
    verdict: str = ""
    provenance: Provenance = Field(default_factory=candidate_provenance)
    # A candidate mixes two authors: the agent wrote the assessment, and the
    # writer (once they decide) made the decision. Neither colours the other.
    assessment_provenance: Provenance = Field(default_factory=agent_memory_provenance)
    decision_provenance: Provenance | None = None


class KnowledgeNode(Authorship):
    id: str
    kind: NodeKind = NodeKind.CONCEPT_NOTE
    title: str
    abstract: str
    body: str = ""
    lifecycle: NodeLifecycle = NodeLifecycle.ACTIVE
    superseded_by: str | None = None
    supersedes: list[str] = Field(default_factory=list)
    source_keys: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    citations: list[SourceCitation] = Field(default_factory=list)
    links: dict[str, list[str]] = Field(default_factory=dict)
    episode: dict[str, Any] | None = None
    # Agents that have added to a note the writer authored. It stays the
    # writer's, and this says who else has touched it.
    contributors: list[str] = Field(default_factory=list)
    created: str = ""
    created_at: str = ""  # the full timestamp of the create event
    revised: str = ""
    archived_at: str = ""
    archive_note: str = ""
    provenance: Provenance = Field(default_factory=agent_memory_provenance)


# Shared helpers --------------------------------------------------------------
_held = threading.local()


def _lock_path(path: Path) -> Path:
    """Where the lock for a ledger (or the pending plan) lives: `.rai/locks/`."""
    state = path.parent.parent if path.parent.name == "ledger" else path.parent
    return state / "locks" / f"{path.name}.lock"


@contextmanager
def ledger_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on a ledger while reading it to allocate an id and
    appending the event, so the MCP server and the background hook cannot both
    hand out the same id.

    Re-entrant within a thread. On platforms without ``fcntl`` this is a no-op.
    The lock files live in ``.rai/locks/``, which a project's ``.rai/*`` ignore
    rule already covers; the ledger directory is git-tracked and must hold only
    the ledger.
    """
    held: set[str] = _held.__dict__.setdefault("paths", set())
    key = str(path)
    if key in held:
        yield
        return
    lock = _lock_path(path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as fh:
        try:
            import fcntl
        except ImportError:  # non-POSIX: best effort
            fcntl = None  # type: ignore[assignment]
        if fcntl is not None:
            fcntl.flock(fh, fcntl.LOCK_EX)
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)
            if fcntl is not None:
                fcntl.flock(fh, fcntl.LOCK_UN)


def _append_jsonl_many(
    path: Path, records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = now()
    entries = [{"ts": stamp, **record} for record in records]
    text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(text)
    return entries


def _append_jsonl(path: Path, record: dict[str, Any]) -> dict[str, Any]:
    return _append_jsonl_many(path, [record])[0]


# Replaying a ledger is the same work every time until the file changes, and a
# briefing or a search replays it many times. These caches are keyed on the file's
# (mtime, size): every append changes the size, so a stale entry is never served.
# What they return is shared, so callers treat replayed state as read-only (none
# of them change it).
_Sig = tuple[int, int] | None
_JSONL_CACHE: dict[str, tuple[_Sig, list[dict[str, Any]]]] = {}
_STATE_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _stat_sig(path: Path) -> _Sig:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _cached_state(kind: str, path: Path, extra: Any, compute: Any) -> Any:
    sig = (_stat_sig(path), extra)
    hit = _STATE_CACHE.get((kind, str(path)))
    if hit is not None and sig[0] is not None and hit[0] == sig:
        return hit[1]
    value = compute()
    if sig[0] is not None:
        _STATE_CACHE[(kind, str(path))] = (sig, value)
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    sig = _stat_sig(path)
    hit = _JSONL_CACHE.get(str(path))
    if sig is not None and hit is not None and hit[0] == sig:
        return list(hit[1])
    out = _parse_jsonl(path)
    if sig is not None:
        _JSONL_CACHE[str(path)] = (sig, out)
    return list(out)


# Lines that could not be read as events, by ledger path: (line number, the first 80
# characters). A line is never repaired or dropped from the file; it is skipped when
# replaying, and recorded here so that it can be reported (see ledger_problems).
_LEDGER_PROBLEMS: dict[str, list[tuple[int, str]]] = {}
_CONFLICT_MARKER = re.compile(r"^(<{7}|>{7})( |$)|^={7}$")


def _parse_jsonl(path: Path) -> list[dict[str, Any]]:
    problems: list[tuple[int, str]] = []
    _LEDGER_PROBLEMS[str(path)] = problems
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            problems.append((number, line.strip()[:80]))
            continue
        if isinstance(data, dict):
            out.append(data)
        else:
            problems.append((number, line.strip()[:80]))
    return out


def _candidate_status_problems(project: Project) -> list[str]:
    """Candidates whose replayed status is missing or outside the vocabulary."""
    state = CommitmentsStore(project)._candidates_state()
    return [
        f"candidate {cid} has no valid status; tell the agent what to do with it "
        f"('shortlist {cid}', 'put {cid} on the maybe pile' or "
        f"'don't show me {cid} again')"
        for cid, item in state.items()
        if item["status"] not in CANDIDATE_DECISIONS
    ]


def ledger_problems_by_file(project: Project) -> dict[str, list[str]]:
    """Problems in each ledger, as sentences for the writer.

    A merge conflict in git, a half-written line after a crash or a hand edit gone
    wrong would otherwise make records vanish without a trace, and the ledger is the
    one thing in `.rai/` that cannot be rebuilt. This also reports candidates whose
    replayed status is invalid. This only reports: repairing unreadable lines is the
    writer's to do, with git.
    """
    out: dict[str, list[str]] = {}
    for path in (project.commitments_path, project.knowledge_path):
        if not path.exists():
            continue
        _read_jsonl(path)  # parses (or finds it already parsed)
        lines = []
        for number, text in _LEDGER_PROBLEMS.get(str(path), []):
            if _CONFLICT_MARKER.match(text):
                what = f'is a git merge conflict marker ("{text}")'
            else:
                try:
                    json.loads(text)
                    what = f'is not a JSON object: "{text}"'
                except json.JSONDecodeError:
                    what = f'is not valid JSON: "{text}"'
            lines.append(f"{path.name} line {number} {what}")
        if path == project.commitments_path:
            lines.extend(_candidate_status_problems(project))
        if lines:
            out[path.name] = lines
    return out


def ledger_problems(project: Project) -> list[str]:
    by_file = ledger_problems_by_file(project)
    return [line for lines in by_file.values() for line in lines]


def _next_id(
    events: list[dict[str, Any]],
    prefix: str,
    *,
    predicate: Any = None,
) -> str:
    numbers = []
    for e in events:
        if predicate is not None and not predicate(e):
            continue
        raw_id = str(e.get("id", ""))
        if raw_id.startswith(prefix) and raw_id[len(prefix) :].isdigit():
            numbers.append(int(raw_id[len(prefix) :]))
    return f"{prefix}{max(numbers, default=0) + 1}"


def draft_rel(project: Project, file: str) -> str:
    """A draft's project-relative path, from 'ch1.md', 'drafts/ch1.md' or absolute."""
    raw = Path(file)
    options = [
        raw if raw.is_absolute() else project.root / raw,
        project.drafts_dir / raw,
    ]
    for option in options:
        if option.exists():
            return project.rel(option)
    return file


def file_hash(project: Project, rel: str) -> str:
    path = project.root / rel
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _source_maps(
    project: Project, store: Store | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(source_key -> cite_key, cite_key -> source_key)``.

    Never creates ``library.db`` if it does not already exist. Without a store this
    reads just the two columns through a bare connection, which is cheap enough to
    do each time (and what the replay caches are keyed on).
    """
    if store is None:
        if not project.db_path.exists():
            return {}, {}
        try:
            conn = sqlite3.connect(project.db_path, timeout=30.0)
            try:
                rows = conn.execute("SELECT key, cite_key FROM sources").fetchall()
            finally:
                conn.close()
        except sqlite3.Error:
            return {}, {}
    else:
        rows = [(r["key"], r["cite_key"]) for r in store.sources()]
    key_to_cite: dict[str, str] = {}
    cite_to_key: dict[str, str] = {}
    for key, cite in rows:
        skey = str(key or "").strip()
        ckey = str(cite or "").strip()
        if skey and ckey:
            key_to_cite[skey] = ckey
            cite_to_key[ckey] = skey
            cite_to_key[skey] = skey
    return key_to_cite, cite_to_key


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join((text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"


def _strings(values: Any) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    out: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in out:
            out.append(text)
    return out


def _superseded(node: KnowledgeNode) -> Provenance:
    """A node's provenance once superseded: same author, marked as superseded."""
    return node.provenance.model_copy(
        update={"epistemic_status": EpistemicStatus.SUPERSEDED}
    )


def agent_author(agent: str) -> str:
    """The author value for an agent that identified itself."""
    name = str(agent or "").strip().lower()
    if name in {Author.PEER.value, Author.CRITIC.value}:
        return name
    return Author.AGENT.value


def _stamp(
    author: str,
    *,
    recorded_by: str = "",
    writer_utterance: str = "",
    confirmed_by_writer: bool = False,
    session: str = "",
) -> dict[str, Any]:
    """Authorship fields to put on a ledger event."""
    out: dict[str, Any] = {
        "author": str(author),
        "confirmed_by_writer": bool(confirmed_by_writer),
    }
    for key, value in (
        ("recorded_by", recorded_by),
        ("writer_utterance", writer_utterance),
        ("session", session),
    ):
        text = str(value or "").strip()
        if text:
            out[key] = text
    return out


def _decide_event(
    cid: str,
    decision: str,
    note: str,
    writer_utterance: str,
    agent: str,
    session: str,
) -> dict[str, Any]:
    """The writer's decision on a candidate, as a ledger event."""
    return {
        "entity": "candidate",
        "event": "decide",
        "id": cid,
        "decision": decision,
        "note": str(note or "").strip(),
        **_stamp(
            Author.WRITER.value,
            recorded_by=agent,
            writer_utterance=writer_utterance,
            confirmed_by_writer=True,
            session=session,
        ),
    }


def _authorship(event: dict[str, Any]) -> dict[str, Any]:
    """The authorship an event was stamped with (see ``_stamp``)."""
    return {
        "author": str(event.get("author") or Author.AGENT.value),
        "recorded_by": str(event.get("recorded_by", "")),
        "writer_utterance": str(event.get("writer_utterance", "")),
        "confirmed_by_writer": bool(event.get("confirmed_by_writer", False)),
        "session": str(event.get("session", "")),
    }


# Plane 1: CommitmentsStore ---------------------------------------------------
class CommitmentsStore:
    """Authoritative writer commitments, reading log, draft anchors, candidates."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.path = project.commitments_path

    def _events(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.path)

    def _append(self, record: dict[str, Any]) -> dict[str, Any]:
        return _append_jsonl(self.path, record)

    # Decisions ---------------------------------------------------------------
    def decisions_state(self) -> dict[str, Decision]:
        state: dict[str, Decision] = {}
        for e in self._events():
            if e.get("entity") != "decision":
                continue
            did = str(e.get("id", "")).strip().upper()
            if e.get("event") == "decide" and did:
                auth = _authorship(e)
                state[did] = Decision(
                    id=did,
                    text=str(e.get("text", "")),
                    refs=str(e.get("refs", "")),
                    date=str(e.get("ts", ""))[:10],
                    revoked=False,
                    provenance=provenance_for(
                        auth["author"], confirmed_by_writer=auth["confirmed_by_writer"]
                    ),
                    **auth,
                )
            elif e.get("event") == "revoke" and did in state:
                state[did].revoked = True
        return state

    def list_decisions(self) -> list[dict[str, Any]]:
        return [
            {
                "id": d.id,
                "text": d.text,
                "refs": d.refs,
                "date": d.date,
                "author": d.author,
                "recorded_by": d.recorded_by,
                "writer_utterance": d.writer_utterance,
                "provenance": d.provenance.model_dump(mode="json"),
            }
            for d in self.decisions_state().values()
            if not d.revoked
        ]

    def record_decision(
        self,
        text: str,
        refs: str = "",
        *,
        writer_utterance: str = "",
        agent: str = "",
        session: str = "",
    ) -> dict[str, Any]:
        """Record a decision the writer has made.

        Only call this when the writer has said it. ``text`` is the agent's
        wording; ``writer_utterance`` should hold the writer's own words.
        """
        text = str(text or "").strip()
        if not text:
            return {"error": "A decision needs some text."}
        with ledger_lock(self.path):
            did = _next_id(
                self._events(),
                "D",
                predicate=lambda e: e.get("entity") == "decision",
            )
            self._append(
                {
                    "entity": "decision",
                    "event": "decide",
                    "id": did,
                    "text": text,
                    "refs": str(refs or "").strip(),
                    **_stamp(
                        Author.WRITER.value,
                        recorded_by=agent or Author.AGENT.value,
                        writer_utterance=writer_utterance,
                        confirmed_by_writer=True,
                        session=session,
                    ),
                }
            )
        result: dict[str, Any] = {"ok": True, "id": did}
        if not str(writer_utterance or "").strip():
            result["warnings"] = [
                "Record the writer's exact words in writer_utterance."
            ]
        return result

    def revoke_decision(
        self, did: str, *, writer_utterance: str = "", agent: str = ""
    ) -> dict[str, Any]:
        did = str(did or "").strip().upper()
        known = {d["id"] for d in self.list_decisions()}
        if did not in known:
            return {"error": f"No active decision {did!r}."}
        self._append(
            {
                "entity": "decision",
                "event": "revoke",
                "id": did,
                **_stamp(
                    Author.WRITER.value,
                    recorded_by=agent or "",
                    writer_utterance=writer_utterance,
                    confirmed_by_writer=True,
                ),
            }
        )
        return {"ok": True, "id": did}

    # Writer reading status ---------------------------------------------------
    def set_reading_status(
        self,
        cite_key: str,
        status: str,
        note: str = "",
        *,
        scope: str = "",
        source_key: str = "",
        writer_utterance: str = "",
        agent: str = "",
        session: str = "",
    ) -> dict[str, Any]:
        if status not in READING_STATUSES:
            return {"error": f"status must be one of {', '.join(READING_STATUSES)}"}
        cite_key = str(cite_key or "").strip()
        scope = normalise_scope(scope)
        resolved_source_key = str(source_key or "").strip()
        if not resolved_source_key and self.project.db_path.exists():
            store = Store(self.project)
            try:
                src = store.source(cite_key)
                if src is not None:
                    resolved_source_key = str(src["key"] or "").strip()
                    cite_key = str(src["cite_key"] or cite_key).strip()
            finally:
                store.close()
        candidate_like = cite_key.upper()
        if (
            not resolved_source_key
            and candidate_like[:1] == "C"
            and candidate_like[1:].isdigit()
        ):
            return {
                "error": (
                    f"{cite_key!r} is a listed work; resolve it with "
                    "candidates.reading_target() and pass its source_key."
                )
            }
        resolved_source_key = resolved_source_key or cite_key
        self._append(
            {
                "entity": "reading",
                "event": "set",
                "source_key": resolved_source_key,
                "cite_key": cite_key,
                "status": status,
                "note": str(note or "").strip(),
                "scope": scope,
                **_stamp(
                    Author.WRITER.value,
                    recorded_by=agent,
                    writer_utterance=writer_utterance,
                    confirmed_by_writer=True,
                    session=session,
                ),
            }
        )
        return {
            "ok": True,
            "source_key": resolved_source_key,
            "cite_key": cite_key,
            "status": status,
            "scope": scope,
        }

    def reading_records(self, store: Store | None = None) -> list[WriterReadingRecord]:
        key_to_cite, cite_to_key = _source_maps(self.project, store)
        by_key: dict[str, WriterReadingRecord] = {}
        for e in self._events():
            if e.get("entity") != "reading":
                continue
            stored_ckey = str(e.get("cite_key", "")).strip()
            stored_skey = str(e.get("source_key", "")).strip() or stored_ckey
            # If a record was saved before ingest with cite_key only, upgrade its
            # identity once the source is ingested under that cite_key.
            canonical_skey = (
                stored_skey
                if stored_skey in key_to_cite
                else cite_to_key.get(
                    stored_skey, cite_to_key.get(stored_ckey, stored_skey)
                )
            )
            current_ckey = key_to_cite.get(
                canonical_skey, stored_ckey or canonical_skey
            )
            status = str(e.get("status", "not read"))
            if status not in READING_STATUSES:
                continue
            auth = _authorship(e)
            ts = str(e.get("ts", ""))
            by_key[canonical_skey] = WriterReadingRecord(
                source_key=canonical_skey,
                cite_key=current_ckey,
                status=status,  # type: ignore[arg-type]
                note=str(e.get("note", "")),
                scope=str(e.get("scope") or ""),
                date=ts[:10],
                ts=ts,
                provenance=provenance_for(
                    auth["author"],
                    confirmed_by_writer=auth["confirmed_by_writer"],
                    source_key=canonical_skey,
                ),
                **auth,
            )
        return list(by_key.values())

    def reading_statuses(self, store: Store | None = None) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for rec in self.reading_records(store):
            out[rec.cite_key] = {
                "source_key": rec.source_key,
                "cite_key": rec.cite_key,
                "status": rec.status,
                "note": rec.note,
                "scope": rec.scope,
                "date": rec.date,
                "ts": rec.ts,
                "provenance": rec.provenance.model_dump(mode="json"),
            }
        return out

    # Draft anchors (objections + claim checks) -------------------------------
    def _anchors_state(self) -> dict[str, DraftAnchor]:
        return dict(
            _cached_state("anchors", self.path, None, self._compute_anchors_state)
        )

    def _compute_anchors_state(self) -> dict[str, DraftAnchor]:
        state: dict[str, DraftAnchor] = {}
        for e in self._events():
            if e.get("entity") != "anchor":
                continue
            aid = str(e.get("id", "")).strip()
            ev = e.get("event")
            if ev == "raise_objection" and aid:
                state[aid] = DraftAnchor(
                    id=aid,
                    kind="objection",
                    draft_path=str(e.get("file", "")),
                    chapter=Path(str(e.get("file", ""))).stem,
                    para_range=str(e.get("paras", "")),
                    content_hash=str(e.get("file_hash", "")),
                    summary_or_claim=str(e.get("summary", "")),
                    status="open",
                    raised=str(e.get("ts", ""))[:10],
                    decided="",
                    active=True,
                    provenance=agent_memory_provenance(
                        epistemic_status=EpistemicStatus.SYNTHESIS
                    ),
                    **_authorship(e),
                )
            elif ev == "resolve_objection" and aid in state:
                anchor = state[aid]
                anchor.status = str(e.get("status", anchor.status))
                anchor.note = str(e.get("note", ""))
                anchor.decided = str(e.get("ts", ""))[:10]
                anchor.content_hash = str(e.get("file_hash", ""))
                # Whatever the status (dismissed, answered, will_address, or open
                # again), this is the writer's disposition. The objection itself
                # stays the Critic's.
                auth = _authorship(e)
                anchor.disposition_utterance = auth["writer_utterance"]
                anchor.disposition_recorded_by = auth["recorded_by"]
                anchor.disposition_provenance = provenance_for(
                    auth["author"], confirmed_by_writer=auth["confirmed_by_writer"]
                )
            elif ev == "upsert_claim" and aid:
                up_auth = _authorship(e)
                up_auth["confirmed_by_writer"] = False
                state[aid] = DraftAnchor(
                    id=aid,
                    kind="claim_check",
                    draft_path=str(e.get("draft_path", "")),
                    chapter=str(e.get("chapter", "")),
                    para=e.get("para"),
                    para_range=str(e.get("para") or ""),
                    opening=str(e.get("opening", "")),
                    content_hash=str(e.get("chapter_hash", "")),
                    summary_or_claim=str(e.get("claim", "")),
                    claim_type=str(e.get("claim_type", "")),
                    cited=e.get("cited"),
                    status=str(e.get("status", "unchecked")),
                    evidence=list(e.get("evidence") or []),
                    decided=str(e.get("checked_at", "")),
                    active=bool(e.get("active", True)),
                    text_changed_since_check=bool(
                        e.get("text_changed_since_check", False)
                    ),
                    # The claim text is a pipeline model's paraphrase of the
                    # writer's prose. A status carried over from an earlier
                    # check (re-mapping copies it forward) is the agent's
                    # reading of the library, not the pipeline's.
                    provenance=provenance_for(
                        up_auth["author"],
                        confirmed_by_writer=False,
                        stage="chapter_note",
                    ),
                    **up_auth,
                )
            elif ev == "update_claim" and aid in state:
                anchor = state[aid]
                anchor.status = str(e.get("status", anchor.status))
                anchor.evidence = list(e.get("evidence") or [])
                anchor.text_changed_since_check = False  # a fresh check
                anchor.decided = str(e.get("checked_at", e.get("ts", "")))
                # A claim check is the agent's reading of the library, not
                # the writer's word.
                auth = _authorship(e)
                auth["confirmed_by_writer"] = False
                for key, value in auth.items():
                    setattr(anchor, key, value)
                anchor.provenance = provenance_for(
                    auth["author"], confirmed_by_writer=False
                )
            elif ev == "deactivate_claim" and aid in state:
                state[aid].active = False
        return state

    def raise_objections(
        self,
        file: str,
        items: list[dict[str, Any]],
        *,
        agent: str = "",
        session: str = "",
    ) -> list[dict[str, Any]]:
        rel = draft_rel(self.project, file)
        digest = file_hash(self.project, rel)
        with ledger_lock(self.path):
            return self._raise_objections_locked(rel, digest, items, agent, session)

    def _raise_objections_locked(
        self,
        rel: str,
        digest: str,
        items: list[dict[str, Any]],
        agent: str,
        session: str,
    ) -> list[dict[str, Any]]:
        events = self._events()
        raised = []
        for item in items:
            summary = str(item.get("summary", "")).strip()
            if not summary:
                continue
            oid = _next_id(
                events,
                "O",
                predicate=lambda e: (
                    e.get("entity") == "anchor" and e.get("event") == "raise_objection"
                ),
            )
            paras = str(item.get("paras", "")).strip()
            record = self._append(
                {
                    "entity": "anchor",
                    "event": "raise_objection",
                    "id": oid,
                    "file": rel,
                    "paras": paras,
                    "summary": summary,
                    "file_hash": digest,
                    **_stamp(
                        agent_author(agent) if agent else Author.CRITIC.value,
                        recorded_by=agent,
                        session=session,
                    ),
                }
            )
            events.append(record)
            raised.append({"id": oid, "file": rel, "paras": paras, "summary": summary})
        return raised

    def resolve_objection(
        self,
        oid: str,
        status: str,
        note: str = "",
        *,
        writer_utterance: str = "",
        agent: str = "",
        session: str = "",
    ) -> dict[str, Any]:
        if status not in OBJECTION_STATUSES:
            return {"error": f"status must be one of {', '.join(OBJECTION_STATUSES)}"}
        state = {
            k: v for k, v in self._anchors_state().items() if v.kind == "objection"
        }
        current = state.get(oid.strip().upper())
        if current is None:
            known = ", ".join(state) or "none yet"
            return {"error": f"No objection {oid!r}. Known: {known}."}
        self._append(
            {
                "entity": "anchor",
                "event": "resolve_objection",
                "id": current.id,
                "status": status,
                "note": note,
                "file_hash": file_hash(self.project, current.draft_path),
                **_stamp(
                    Author.WRITER.value,
                    recorded_by=agent,
                    writer_utterance=writer_utterance,
                    confirmed_by_writer=True,
                    session=session,
                ),
            }
        )
        return {"ok": True, "id": current.id, "status": status}

    def list_objections(self, file: str = "", status: str = "") -> list[dict[str, Any]]:
        rel = draft_rel(self.project, file) if file else ""
        out: list[dict[str, Any]] = []
        for item in self._anchors_state().values():
            if item.kind != "objection":
                continue
            if rel and item.draft_path != rel:
                continue
            if status == "unresolved":
                if item.status not in ("open", "will_address"):
                    continue
            elif status and item.status != status:
                continue
            current = file_hash(self.project, item.draft_path)
            out.append(
                {
                    "id": item.id,
                    "file": item.draft_path,
                    "paras": item.para_range,
                    "summary": item.summary_or_claim,
                    "status": item.status,
                    "note": item.note,
                    "raised": item.raised,
                    "decided": item.decided,
                    "disposition_utterance": item.disposition_utterance,
                    "disposition_recorded_by": item.disposition_recorded_by,
                    "hash_when_decided": item.content_hash,
                    "draft_changed_since": bool(current)
                    and current != item.content_hash,
                }
            )
        return out

    # Claims (as claim_check DraftAnchors) ------------------------------------
    def sync_draft_claims(
        self,
        chapter: str,
        draft_path: str,
        chapter_hash: str,
        extracted: list[dict[str, Any]],
        paragraphs: dict[int, dict[str, Any]],
    ) -> list[str]:
        with ledger_lock(self.path):
            all_anchors = self._anchors_state()
            chapter_all = [
                a
                for a in all_anchors.values()
                if a.kind == "claim_check" and a.chapter == chapter
            ]
            existing = [a for a in chapter_all if a.active]
            numbers = [
                int(m.group(1))
                for a in chapter_all
                if (m := re.search(r"-c(\d+)$", a.id))
            ]
            next_n = max(numbers, default=0) + 1
            used: set[str] = set()
            ids: list[str] = []

            for claim in extracted:
                para = paragraphs.get(claim["para"], {})
                cited = "; ".join(para.get("citations", [])) or None
                opening = " ".join(para.get("text", "").split()[:8])
                best: DraftAnchor | None = None
                best_score = 0.0
                for anchor in existing:
                    if anchor.id in used:
                        continue
                    score = fuzz.token_set_ratio(
                        claim["claim"], anchor.summary_or_claim
                    )
                    if score > best_score:
                        best, best_score = anchor, score
                if best is not None and best_score >= MATCH_THRESHOLD:
                    used.add(best.id)
                    # A different citation, or a claim reworded beyond recognition,
                    # needs checking from scratch. A light rewording keeps the
                    # status and evidence but is flagged for another look.
                    changed = (
                        best_score < LIGHT_EDIT_BELOW or (best.cited or None) != cited
                    )
                    reworded = not changed and best_score < 95
                    status = "unchecked" if changed else best.status
                    evidence = [] if changed else best.evidence
                    text_changed = (
                        best.text_changed_since_check or reworded
                    ) and status != "unchecked"
                    # A carried-over status is still its checker's, not the pipeline's.
                    carried = (
                        _stamp(best.author, recorded_by=best.recorded_by)
                        if not changed and status != "unchecked"
                        else _stamp(Author.PIPELINE.value)
                    )
                    unchanged = (
                        best.draft_path == draft_path
                        and best.para == claim["para"]
                        and best.opening == opening
                        and best.summary_or_claim == claim["claim"]
                        and best.claim_type == claim["type"]
                        and (best.cited or None) == cited
                        and best.status == status
                        and best.evidence == evidence
                        and best.text_changed_since_check == text_changed
                    )
                    if unchanged:
                        # Re-mapping a chapter must not fill the git-tracked ledger
                        # with events that say nothing new.
                        ids.append(best.id)
                        continue
                    self._append(
                        {
                            **carried,
                            "entity": "anchor",
                            "event": "upsert_claim",
                            "id": best.id,
                            "draft_path": draft_path,
                            "chapter": chapter,
                            "para": claim["para"],
                            "opening": opening,
                            "claim": claim["claim"],
                            "claim_type": claim["type"],
                            "cited": cited,
                            "status": status,
                            "evidence": evidence,
                            "chapter_hash": chapter_hash,
                            "active": True,
                            "text_changed_since_check": text_changed,
                        }
                    )
                    ids.append(best.id)
                else:
                    cid = f"{chapter}-c{next_n:02d}"
                    next_n += 1
                    self._append(
                        {
                            **_stamp(Author.PIPELINE.value),
                            "entity": "anchor",
                            "event": "upsert_claim",
                            "id": cid,
                            "draft_path": draft_path,
                            "chapter": chapter,
                            "para": claim["para"],
                            "opening": opening,
                            "claim": claim["claim"],
                            "claim_type": claim["type"],
                            "cited": cited,
                            "status": "unchecked",
                            "evidence": [],
                            "chapter_hash": chapter_hash,
                            "active": True,
                        }
                    )
                    ids.append(cid)

            for anchor in existing:
                if anchor.id not in used:
                    self._append(
                        {
                            "entity": "anchor",
                            "event": "deactivate_claim",
                            "id": anchor.id,
                        }
                    )
            return ids

    def deactivate_missing_chapters(self, live_chapters: set[str]) -> None:
        for anchor in self._anchors_state().values():
            if (
                anchor.kind == "claim_check"
                and anchor.active
                and anchor.chapter not in live_chapters
            ):
                self._append(
                    {"entity": "anchor", "event": "deactivate_claim", "id": anchor.id}
                )

    def update_claim(
        self,
        claim_id: str,
        status: str,
        evidence: list[dict[str, Any]],
        *,
        agent: str = "",
        session: str = "",
    ) -> dict[str, Any]:
        if status not in CLAIM_STATUSES:
            return {"error": f"status must be one of {', '.join(CLAIM_STATUSES)}"}
        with ledger_lock(self.path):
            anchor = self._anchors_state().get(claim_id)
            if anchor is None or anchor.kind != "claim_check":
                return {"error": f"No claim {claim_id}."}
            self._append(
                {
                    "entity": "anchor",
                    "event": "update_claim",
                    "id": claim_id,
                    "status": status,
                    "evidence": evidence,
                    "checked_at": now(),
                    **_stamp(
                        agent_author(agent) if agent else Author.PEER.value,
                        recorded_by=agent,
                        session=session,
                    ),
                }
            )
        self.render_claims()
        return {"ok": True, "id": claim_id, "status": status}

    def claims_for(self, chapter: str | None = None) -> list[dict[str, Any]]:
        rows = [
            a
            for a in self._anchors_state().values()
            if a.kind == "claim_check"
            and a.active
            and (chapter is None or a.chapter == chapter)
        ]
        rows.sort(key=lambda a: (a.chapter, a.para or 0, a.id))
        return [
            {
                "id": a.id,
                "draft_path": a.draft_path,
                "chapter": a.chapter,
                "para": a.para or 0,
                "opening": a.opening,
                "claim": a.summary_or_claim,
                "type": a.claim_type,
                "cited": a.cited,
                "status": a.status,
                "evidence": a.evidence,
                "text_changed_since_check": a.text_changed_since_check,
                "checked_at": a.decided,
                "chapter_hash": a.content_hash,
                "active": 1 if a.active else 0,
            }
            for a in rows
        ]

    def claims_summary(self) -> dict[str, Any]:
        rows = self.claims_for()
        by_status = Counter(r["status"] for r in rows)
        uncited_empirical = [
            r["id"] for r in rows if r["type"] == "empirical" and not r["cited"]
        ]
        single_source = []
        for r in rows:
            evidence = r["evidence"] or []
            if (
                r["status"] == "supported"
                and len({e.get("source") for e in evidence}) == 1
            ):
                single_source.append(r["id"])
        return {
            "total": len(rows),
            "by_status": dict(by_status),
            "uncited_empirical": uncited_empirical,
            "contradicted": [r["id"] for r in rows if r["status"] == "contradicted"],
            "single_source": single_source,
        }

    def render_claims(self) -> str:
        rows = self.claims_for()
        s = self.claims_summary()
        lines = [
            "# Claims ledger",
            "",
            "Generated by rai from the drafts; statuses are set by claim checks.",
            "",
            "## Summary",
            f"- {s['total']} claims: "
            + ", ".join(f"{n} {k}" for k, n in sorted(s["by_status"].items())),
            "- Uncited empirical claims: "
            + (", ".join(s["uncited_empirical"]) or "none"),
            f"- Contradicted: {', '.join(s['contradicted']) or 'none'}",
            "- Supported by one source only: "
            + (", ".join(s["single_source"]) or "none"),
            "",
            "## Claims",
            "| ID | Where | Claim | Type | Cited | Status | Evidence |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            evidence = "; ".join(
                f"{e.get('citation', e.get('source', ''))} {e.get('note', '')}".strip()
                for e in (r["evidence"] or [])
            )
            claim = str(r["claim"]).replace("|", "/")
            lines.append(
                f"| {r['id']} | {r['chapter']} para {r['para']} | {claim} | "
                f"{r['type']} | {r['cited'] or '-'} | "
                f"{r['status']}{' (re-check)' if r['text_changed_since_check'] else ''}"
                f" | {evidence or '-'} |"
            )
        text = "\n".join(lines) + "\n"
        self.project.claims_path.parent.mkdir(parents=True, exist_ok=True)
        self.project.claims_path.write_text(text, encoding="utf-8")
        return text

    # Candidates --------------------------------------------------------------
    def _candidates_state(self) -> dict[str, dict[str, Any]]:
        state: dict[str, dict[str, Any]] = {}
        for e in self._events():
            if e.get("entity") != "candidate":
                continue
            cid = str(e.get("id", ""))
            if e.get("event") == "propose" and cid:
                auth = _authorship(e)
                state[cid] = {
                    **{k: e.get(k, "") for k in CANDIDATE_FIELDS},
                    **normalise_bib(e),
                    "id": cid,
                    "ref": e.get("ref", ""),
                    "status": None,
                    "note": "",
                    # The assessment is the agent's; a decision, once made, is
                    # the writer's. Each carries its own provenance.
                    "assessed_by": auth["recorded_by"] or auth["author"],
                    "assessment_provenance": agent_memory_provenance(
                        warning="The agent's assessment of an external work."
                    ).model_dump(mode="json"),
                    "decision_provenance": None,
                }
            elif e.get("event") == "reassess" and cid in state:
                auth = _authorship(e)
                state[cid].update(
                    {
                        key: str(e.get(key, "")).strip()
                        for key in CANDIDATE_ASSESSMENT_FIELDS
                        if key in e
                    },
                    assessed_by=auth["recorded_by"] or auth["author"],
                    assessment_provenance=agent_memory_provenance(
                        warning="The agent's reassessment of an external work."
                    ).model_dump(mode="json"),
                )
            elif e.get("event") == "decide" and cid in state:
                auth = _authorship(e)
                state[cid].update(
                    status=e.get("decision"),
                    note=e.get("note", ""),
                    decided=str(e.get("ts", ""))[:10],
                    decision_provenance=provenance_for(
                        auth["author"],
                        confirmed_by_writer=auth["confirmed_by_writer"],
                    ).model_dump(mode="json"),
                    decision_utterance=auth["writer_utterance"],
                    decision_recorded_by=auth["recorded_by"],
                )
        return state

    def candidates(self) -> list[dict[str, Any]]:
        items = self._candidates_state().values()
        return [item for item in items if item["status"] in CANDIDATE_DECISIONS]

    def find_candidate(
        self,
        ref: str,
        *,
        include_invalid: bool = False,
        aliases: set[str] | None = None,
    ) -> dict[str, Any] | None:
        raw = ref.strip()
        keys = {ref_key(raw)}
        keys.update(aliases or ())
        keys.discard("")
        if not keys:
            return None
        id_wanted = raw.upper() if re.fullmatch(r"C\d+", raw, re.IGNORECASE) else ""
        items = (
            self._candidates_state().values() if include_invalid else self.candidates()
        )
        for item in items:
            if id_wanted and str(item["id"]).strip().upper() == id_wanted:
                return item
            if ref_key(item["ref"]) in keys:
                return item
        return None

    def add_candidate(
        self,
        entry: dict[str, Any],
        *,
        status: str,
        note: str = "",
        writer_utterance: str = "",
        agent: str = "",
        session: str = "",
        aliases: set[str] | None = None,
        reassess: bool = False,
    ) -> dict[str, Any]:
        status = str(status or "").strip()
        if status not in CANDIDATE_DECISIONS:
            allowed = ", ".join(CANDIDATE_DECISIONS)
            return {"ok": False, "error": f"status must be one of {allowed}"}
        note = str(note or "").strip()
        ref = str(entry.get("url_or_doi", "")).strip()
        if not ref:
            return {"ok": False, "error": "A candidate needs a DOI or URL."}
        with ledger_lock(self.path):
            existing = self.find_candidate(ref, aliases=aliases)
            if existing:
                changed = (
                    {
                        key: value
                        for key in CANDIDATE_ASSESSMENT_FIELDS
                        if (value := str(entry.get(key, "")).strip())
                        and value != str(existing.get(key, "")).strip()
                    }
                    if reassess
                    else {}
                )
                status_changed = existing["status"] != status
                events: list[dict[str, Any]] = []
                if changed:
                    events.append(
                        {
                            "entity": "candidate",
                            "event": "reassess",
                            "id": existing["id"],
                            **changed,
                            **_stamp(
                                agent_author(agent),
                                recorded_by=agent,
                                session=session,
                            ),
                        }
                    )
                if status_changed:
                    events.append(
                        _decide_event(
                            existing["id"],
                            status,
                            note or existing.get("note", ""),
                            writer_utterance,
                            agent,
                            session,
                        )
                    )
                if events:
                    _append_jsonl_many(self.path, events)
                    return {
                        "ok": True,
                        "id": existing["id"],
                        "status": status,
                        "updated": status_changed,
                        "reassessed": bool(changed),
                    }
                return {
                    "ok": False,
                    "duplicate": True,
                    "id": existing["id"],
                    "status": existing["status"],
                    "updated": False,
                    "reassessed": False,
                    "message": (
                        f"{existing['id']} is already on the list "
                        f"({existing['status']}); not added again."
                    ),
                }
            invalid = self.find_candidate(ref, include_invalid=True, aliases=aliases)
            if invalid is not None:
                invalid_id = invalid["id"]
                return {
                    "ok": False,
                    "id": invalid_id,
                    "error": (
                        f"{invalid_id} has no valid status; tell the agent what to "
                        f"do with it ('shortlist {invalid_id}', 'put {invalid_id} on "
                        f"the maybe pile' or 'don't show me {invalid_id} again') "
                        "before adding candidates."
                    ),
                }
            cid = _next_id(
                self._events(),
                "C",
                predicate=lambda e: (
                    e.get("entity") == "candidate" and e.get("event") == "propose"
                ),
            )
            propose_event = {
                "entity": "candidate",
                "event": "propose",
                "id": cid,
                "ref": ref,
                **{k: str(entry.get(k, "")).strip() for k in CANDIDATE_FIELDS},
                **normalise_bib(entry),
                **_stamp(
                    agent_author(agent),
                    recorded_by=agent,
                    session=session,
                ),
            }
            _append_jsonl_many(
                self.path,
                [
                    propose_event,
                    _decide_event(cid, status, note, writer_utterance, agent, session),
                ],
            )
            return {
                "ok": True,
                "id": cid,
                "status": status,
                "updated": False,
                "reassessed": False,
            }

    def decide_candidate(
        self,
        cid: str,
        decision: str,
        note: str = "",
        *,
        writer_utterance: str = "",
        agent: str = "",
        session: str = "",
    ) -> dict[str, Any]:
        if decision not in CANDIDATE_DECISIONS:
            allowed = ", ".join(CANDIDATE_DECISIONS)
            return {"error": f"decision must be one of {allowed}"}
        note = str(note or "").strip()
        cid = cid.strip().upper()
        with ledger_lock(self.path):
            current = next(
                (
                    c
                    for c in self._candidates_state().values()
                    if str(c["id"]).strip().upper() == cid
                ),
                None,
            )
            if current is None:
                return {"error": f"No candidate {cid!r}."}
            stored_id = str(current["id"])
            self._append(
                _decide_event(
                    stored_id,
                    decision,
                    note or current.get("note", ""),
                    writer_utterance,
                    agent,
                    session,
                )
            )
        return {"ok": True, "id": stored_id, "status": decision}

    def judge_library_match(
        self,
        candidate: str,
        source_key: str,
        judgement: str,
        *,
        writer_utterance: str,
        agent: str = "",
    ) -> dict[str, Any]:
        """Record the writer's answer about a candidate and a library source."""
        judgement = str(judgement or "").strip().lower()
        if judgement not in LIBRARY_JUDGEMENTS:
            allowed = ", ".join(LIBRARY_JUDGEMENTS)
            return {"error": f"judgement must be one of {allowed}"}
        writer_utterance = str(writer_utterance or "").strip()
        if not writer_utterance:
            return {"error": "A library match judgement needs the writer's words."}
        source_key = str(source_key or "").strip()
        if not source_key:
            return {"error": "A library match judgement needs a source key."}
        cid = str(candidate or "").strip().upper()
        with ledger_lock(self.path):
            current = next(
                (
                    c
                    for c in self._candidates_state().values()
                    if str(c["id"]).strip().upper() == cid
                ),
                None,
            )
            if current is None:
                return {"error": f"No candidate {candidate!r}."}
            stored_id = str(current["id"])
            self._append(
                {
                    "entity": "library_match",
                    "event": "judge",
                    "candidate": stored_id,
                    "source_key": source_key,
                    "judgement": judgement,
                    **_stamp(
                        Author.WRITER.value,
                        recorded_by=agent,
                        writer_utterance=writer_utterance,
                        confirmed_by_writer=True,
                    ),
                }
            )
        return {
            "ok": True,
            "candidate": stored_id,
            "source_key": source_key,
            "judgement": judgement,
        }

    def library_judgements(self) -> dict[tuple[str, str], dict[str, Any]]:
        return dict(
            _cached_state(
                "library_judgements",
                self.path,
                None,
                self._compute_library_judgements,
            )
        )

    def _compute_library_judgements(
        self,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        state: dict[tuple[str, str], dict[str, Any]] = {}
        for order, e in enumerate(self._events()):
            if e.get("entity") != "library_match" or e.get("event") != "judge":
                continue
            cid = str(e.get("candidate", "")).strip().upper()
            source_key = str(e.get("source_key", "")).strip()
            judgement = str(e.get("judgement", "")).strip().lower()
            if not cid or not source_key or judgement not in LIBRARY_JUDGEMENTS:
                continue
            auth = _authorship(e)
            state[(cid, source_key)] = {
                "candidate": cid,
                "source_key": source_key,
                "judgement": judgement,
                "writer_utterance": auth["writer_utterance"],
                "date": str(e.get("ts", ""))[:10],
                "ts": str(e.get("ts", "")),
                "order": order,
            }
        return state


# Plane 2: KnowledgeStore -----------------------------------------------------
def citation_needs_verification(entry: SourceCitation | dict[str, Any]) -> bool:
    """Whether a citation entry stores a quotation that was not verified."""
    if isinstance(entry, SourceCitation):
        return entry.match_note == "unverified" and bool(entry.quote.strip())
    verified = entry.get("match_note") or entry.get("verified")
    quote = str(entry.get("quote", "")).strip()
    return verified == "unverified" and bool(quote)


def _normalise_citations(
    raw_citations: Any,
    cite_to_key: dict[str, str],
) -> list[SourceCitation]:
    if not raw_citations or not isinstance(raw_citations, list):
        return []
    out: list[SourceCitation] = []
    for entry in raw_citations:
        if isinstance(entry, SourceCitation):
            entry = entry.model_dump()
        if not isinstance(entry, dict):
            continue
        ckey = str(entry.get("cite_key") or "").strip()
        skey = str(entry.get("source_key") or "").strip()
        if not ckey and not skey:
            continue
        resolved_skey = skey or cite_to_key.get(ckey, ckey)
        resolved_ckey = ckey or skey
        quote = str(entry.get("quote", "")).strip()
        loc = str(entry.get("loc") or entry.get("location") or "").strip()
        raw_match = (
            str(entry.get("match_note") or entry.get("verified") or "").strip().lower()
        )
        if raw_match in NODE_VERIFIED:
            match_note = raw_match
        else:
            match_note = "unverified" if quote else ""
        out.append(
            SourceCitation(
                source_key=resolved_skey,
                cite_key=resolved_ckey,
                quote=quote,
                loc=loc,
                verified=match_note in {"exact", "near", "elsewhere"},
                match_note=match_note,
            )
        )
    return out


def _normalise_source_keys(
    sources: Any,
    citations: list[SourceCitation],
    cite_to_key: dict[str, str],
) -> list[str]:
    raw_list = _strings(sources)
    out: list[str] = []
    for item in raw_list:
        skey = cite_to_key.get(item, item)
        if skey not in out:
            out.append(skey)
    for cit in citations:
        skey = cit.source_key or cite_to_key.get(cit.cite_key, cit.cite_key)
        if skey and skey not in out:
            out.append(skey)
    return out


def _normalise_links(links: Any, known_nodes: set[str]) -> dict[str, list[str]]:
    if not links:
        return {}
    if not isinstance(links, dict):
        raise ValueError("links must be an object of lists.")
    out: dict[str, list[str]] = {}
    for raw_key, raw_vals in links.items():
        canonical = LINK_ALIASES.get(str(raw_key).strip().lower())
        if canonical is None:
            continue
        values = _strings(raw_vals)
        if canonical == "questions":
            # Positional ids are upper-cased (Q3); tag ids (q-autonomy) are
            # lower-case; anything else is a free label and kept as written.
            values = [
                v.upper()
                if re.fullmatch(r"[Qq]\d+", v)
                else v.lower()
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{1,40}", v)
                else v
                for v in values
            ]
        else:
            values = [v.upper() for v in values]
        if canonical == "nodes":
            unknown = [v for v in values if v not in known_nodes]
            if unknown:
                raise ValueError(
                    "No knowledge node "
                    + ", ".join(repr(v) for v in unknown)
                    + " to link."
                )
        if values:
            existing = out.setdefault(canonical, [])
            for v in values:
                if v not in existing:
                    existing.append(v)
    return out


def verify_citations_against_library(
    project: Project, raw_citations: Any
) -> tuple[list[SourceCitation], list[str]]:
    """Verify quotations against the library before storing on a KnowledgeNode."""
    from .verify import verify_quote

    _, cite_to_key = _source_maps(project)
    entries = _normalise_citations(raw_citations, cite_to_key)
    if not entries:
        return [], []
    warnings: list[str] = []
    store = Store(project)
    try:
        for entry in entries:
            lookup = entry.source_key or entry.cite_key
            src = store.source(lookup) or store.source(entry.cite_key)
            if src is not None:
                entry.source_key = str(src["key"])
                entry.cite_key = str(src["cite_key"] or entry.cite_key)
            if not entry.quote:
                continue
            if src is None:
                entry.match_note = "unverified"
                entry.verified = False
                warnings.append(
                    f"{entry.cite_key or lookup}: not in the library, "
                    "so the quotation is unverified."
                )
                continue
            if is_metadata_only(src):
                entry.match_note = "unverified"
                entry.verified = False
                warnings.append(
                    f"{entry.cite_key or lookup}: held without text (no attachment "
                    "in Zotero), so the quotation could not be checked; it was kept "
                    "but marked unverified."
                )
                continue
            result = verify_quote(store, src["id"], entry.quote, entry.loc or None)
            status = str(result.get("status", ""))
            if status == "exact":
                entry.match_note = "exact"
                entry.verified = True
            elif status == "near":
                entry.quote = str(result.get("actual_wording") or entry.quote)
                entry.match_note = "near"
                entry.verified = True
            elif status == "elsewhere":
                if result.get("actual_wording"):
                    entry.quote = str(result["actual_wording"])
                entry.loc = str(result.get("location") or entry.loc)
                entry.match_note = "elsewhere"
                entry.verified = True
            else:
                entry.quote = ""
                entry.match_note = "unverified"
                entry.verified = False
                warnings.append(
                    f"{entry.cite_key}: quotation not found at "
                    f"{entry.loc or 'the source'}; kept the location and dropped "
                    "the quotation."
                )
    finally:
        store.close()
    return entries, warnings


class KnowledgeStore:
    """Unified episodic + semantic memory graph for the agents' synthesis."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.path = project.knowledge_path

    def _events(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.path)

    def _append(self, record: dict[str, Any]) -> dict[str, Any]:
        return _append_jsonl(self.path, record)

    def _resolve_citations_and_sources(
        self,
        node: KnowledgeNode,
        key_to_cite: dict[str, str],
    ) -> KnowledgeNode:
        resolved_sources: list[str] = []
        for skey in node.source_keys:
            ckey = key_to_cite.get(skey, skey)
            if ckey and ckey not in resolved_sources:
                resolved_sources.append(ckey)
        resolved_citations: list[SourceCitation] = []
        for cit in node.citations:
            ckey = key_to_cite.get(cit.source_key, cit.cite_key or cit.source_key)
            resolved_citations.append(cit.model_copy(update={"cite_key": ckey}))
        return node.model_copy(
            update={"sources": resolved_sources, "citations": resolved_citations}
        )

    def nodes_state(self, store: Store | None = None) -> dict[str, KnowledgeNode]:
        """Every node as the ledger now stands (shared: treat as read-only)."""
        return dict(
            _cached_state(
                "nodes",
                self.path,
                frozenset(_source_maps(self.project, store)[0].items()),
                lambda: self._compute_nodes_state(store),
            )
        )

    def _compute_nodes_state(
        self, store: Store | None = None
    ) -> dict[str, KnowledgeNode]:
        key_to_cite, cite_to_key = _source_maps(self.project, store)
        state: dict[str, KnowledgeNode] = {}
        for event in self._events():
            ev = event.get("event")
            nid = str(event.get("id", "")).strip().upper()
            if not nid:
                continue
            if ev == "create":
                raw_kind = str(event.get("kind", NodeKind.CONCEPT_NOTE.value))
                try:
                    kind = NodeKind(raw_kind)
                except ValueError:
                    kind = NodeKind.CONCEPT_NOTE
                citations = _normalise_citations(event.get("citations"), cite_to_key)
                skeys = _normalise_source_keys(
                    event.get("source_keys", event.get("sources")),
                    citations,
                    cite_to_key,
                )
                links = {
                    LINK_ALIASES.get(k, k): _strings(v)
                    for k, v in (event.get("links") or {}).items()
                    if LINK_ALIASES.get(k, k) in CANONICAL_LINK_KEYS
                }
                ts_date = str(event.get("ts", ""))[:10]
                auth = _authorship(event)
                state[nid] = KnowledgeNode(
                    id=nid,
                    kind=kind,
                    title=str(event.get("title", "")).strip(),
                    abstract=str(event.get("abstract", "")).strip(),
                    body=str(event.get("body", "")).strip(),
                    lifecycle=NodeLifecycle.ACTIVE,
                    supersedes=_strings(event.get("supersedes")),
                    source_keys=skeys,
                    citations=citations,
                    links=links,
                    episode=event.get("episode"),
                    created=ts_date,
                    created_at=str(event.get("ts", "")),
                    revised=ts_date,
                    provenance=provenance_for(
                        auth["author"],
                        confirmed_by_writer=auth["confirmed_by_writer"],
                    ),
                    **auth,
                )
                for target_id in _strings(event.get("supersedes")):
                    t_upper = target_id.upper()
                    if t_upper in state:
                        state[t_upper].lifecycle = NodeLifecycle.SUPERSEDED
                        state[t_upper].superseded_by = nid
                        state[t_upper].provenance = _superseded(state[t_upper])
            elif ev == "revise" and nid in state:
                node = state[nid]
                raw_kind = str(event.get("kind") or node.kind.value)
                try:
                    kind = NodeKind(raw_kind)
                except ValueError:
                    kind = node.kind
                citations = _normalise_citations(event.get("citations"), cite_to_key)
                skeys = _normalise_source_keys(
                    event.get("source_keys", event.get("sources")),
                    citations,
                    cite_to_key,
                )
                links = {
                    LINK_ALIASES.get(k, k): _strings(v)
                    for k, v in (event.get("links") or {}).items()
                    if LINK_ALIASES.get(k, k) in CANONICAL_LINK_KEYS
                }
                node.kind = kind
                node.title = str(event.get("title", "")).strip()
                node.abstract = str(event.get("abstract", "")).strip()
                node.body = str(event.get("body", "")).strip()
                node.source_keys = skeys
                node.citations = citations
                node.links = links
                node.revised = str(event.get("ts", ""))[:10]
                if "author" in event:
                    auth = _authorship(event)
                    by_writer = (
                        auth["author"] == Author.WRITER and auth["confirmed_by_writer"]
                    )
                    if by_writer:
                        # The writer revised it, so it is now theirs.
                        if not auth["writer_utterance"]:
                            auth["writer_utterance"] = node.writer_utterance
                        for key, value in auth.items():
                            setattr(node, key, value)
                        node.provenance = provenance_for(
                            auth["author"], confirmed_by_writer=True
                        )
                    elif auth["confirmed_by_writer"]:
                        # The writer reviewed an agent's revision and agreed with
                        # it. That endorses the note; it does not make the writer
                        # its author.
                        node.confirmed_by_writer = True
                        node.writer_utterance = auth["writer_utterance"]
                        node.recorded_by = auth["recorded_by"] or node.recorded_by
                        node.provenance = provenance_for(
                            node.author, confirmed_by_writer=True
                        )
                    elif node.author == Author.WRITER and node.confirmed_by_writer:
                        # An agent tidying the writer's note: it stays theirs,
                        # and we record who touched it.
                        node.recorded_by = auth["recorded_by"] or node.recorded_by
                        who = auth["recorded_by"] or auth["author"]
                        if who and who not in node.contributors:
                            node.contributors.append(who)
                    else:
                        for key, value in auth.items():
                            setattr(node, key, value)
                        node.provenance = provenance_for(
                            auth["author"],
                            confirmed_by_writer=auth["confirmed_by_writer"],
                        )
            elif ev == "supersede" and nid in state:
                state[nid].lifecycle = NodeLifecycle.SUPERSEDED
                state[nid].superseded_by = str(event.get("by", "")).strip().upper()
                state[nid].archive_note = str(event.get("note", "")).strip()
                state[nid].provenance = _superseded(state[nid])
            elif ev == "link_session" and nid in state:
                # An episode recorded without a session, linked to the OpenCode
                # session it came from afterwards. Authorship is untouched.
                state[nid].session = str(event.get("session", "")).strip()
                if state[nid].episode is not None:
                    state[nid].episode = {
                        **state[nid].episode,
                        "session_inferred": bool(event.get("session_inferred")),
                    }
            elif ev == "archive" and nid in state:
                state[nid].lifecycle = NodeLifecycle.ARCHIVED
                state[nid].archived_at = str(event.get("ts", ""))[:10]
                state[nid].archive_note = str(event.get("note", "")).strip()

        return {
            nid: self._resolve_citations_and_sources(node, key_to_cite)
            for nid, node in state.items()
        }

    def node(self, node_id: str, store: Store | None = None) -> KnowledgeNode | None:
        return self.nodes_state(store).get(str(node_id).strip().upper())

    def list_nodes(
        self,
        *,
        kind: str = "",
        lifecycle: str = "active",
        include_inactive: bool = False,
        source: str = "",
        store: Store | None = None,
    ) -> list[KnowledgeNode]:
        lc = lifecycle.strip().lower()
        valid_lc = {"active", "superseded", "archived", "all"}
        if lc and lc not in valid_lc:
            return []
        _, cite_to_key = _source_maps(self.project, store)
        wanted_skey = cite_to_key.get(source, source) if source else ""
        items = list(self.nodes_state(store).values())
        if lc == "all" or include_inactive:
            pass
        elif lc:
            items = [n for n in items if n.lifecycle.value == lc]
        else:
            items = [n for n in items if n.lifecycle == NodeLifecycle.ACTIVE]
        if kind:
            k_norm = kind.strip().lower()
            items = [n for n in items if n.kind.value == k_norm]
        if source:
            items = [
                n for n in items if source in n.sources or wanted_skey in n.source_keys
            ]
        items.sort(
            key=lambda n: (n.revised, int(n.id[1:]) if n.id[1:].isdigit() else 0),
            reverse=True,
        )
        return items

    def episodes(self, *, include_superseded: bool = False) -> list[dict[str, Any]]:
        """Episode nodes newest first, excluding superseded/archived by default."""
        items = [
            n
            for n in self.list_nodes(
                kind=NodeKind.EPISODE.value,
                lifecycle="all" if include_superseded else "active",
            )
        ]
        # Newest first, but a roll-up of old sessions is never "the last
        # session": it sorts after every real one.
        items.sort(
            key=lambda n: (
                not (n.episode or {}).get("rollup"),
                int(n.id[1:]) if n.id[1:].isdigit() else 0,
            ),
            reverse=True,
        )
        out: list[dict[str, Any]] = []
        for n in items:
            ep = n.episode or {}
            texts = list(ep.get("understandings", []))
            authors = list(ep.get("understanding_authors") or [])
            understandings_by = [
                {"text": t, "author": a} for t, a in zip(texts, authors, strict=True)
            ]
            out.append(
                {
                    "id": n.id,
                    "created_at": n.created_at,
                    "supersedes": list(n.supersedes),
                    "session": n.session,
                    "session_inferred": bool(ep.get("session_inferred")),
                    "rollup": bool(ep.get("rollup")),
                    "month": str(ep.get("month", "")),
                    "body": n.body,
                    "date": n.created,
                    "author": n.author,
                    "recorded_by": n.recorded_by,
                    "agent": ep.get("agent", ""),
                    "discussed": ep.get("discussed", ""),
                    "understandings": ep.get("understandings", []),
                    "understandings_by": understandings_by,
                    "left_off": ep.get("left_off", ""),
                    "reports": ep.get("reports", []),
                    "notes": (n.links.get("nodes") or []),
                    "title": n.title,
                    "abstract": n.abstract,
                    "lifecycle": n.lifecycle.value,
                    "superseded_by": n.superseded_by,
                }
            )
        return out

    def rollup_episodes(
        self, older_than_days: int = 45, *, today: date | None = None
    ) -> list[dict[str, Any]]:
        """Fold old session summaries into one episode per calendar month.

        No model is involved and nothing is lost: each month with at least two
        old episodes gets one new episode whose body carries every original's
        date, title, what was discussed, what was understood and where it left
        off, and which supersedes them. The originals stay readable with
        ``include_deleted``. A month's earlier roll-up is folded in again.
        """
        today = today or date.today()
        cutoff = (today - timedelta(days=older_than_days)).isoformat()
        by_month: dict[str, list[KnowledgeNode]] = {}
        for node in self.list_nodes(kind=NodeKind.EPISODE.value, lifecycle="active"):
            ep = node.episode or {}
            if ep.get("rollup"):
                by_month.setdefault(str(ep.get("month", "")), []).append(node)
            elif node.created and node.created < cutoff:
                by_month.setdefault(node.created[:7], []).append(node)

        results: list[dict[str, Any]] = []
        for month, nodes in sorted(by_month.items()):
            if len(nodes) < 2 or not month:
                continue
            # A roll-up stands for the month's earlier sessions, so it goes first.
            nodes.sort(
                key=lambda n: (
                    f"{month}-00" if (n.episode or {}).get("rollup") else n.created,
                    int(n.id[1:]) if n.id[1:].isdigit() else 0,
                )
            )
            year, mon = month.split("-")
            label = f"{calendar.month_name[int(mon)]} {year}"
            sections: list[str] = []
            # (text, author) pairs: whose idea each understanding was survives a
            # roll-up, and a roll-up of roll-ups.
            understandings: list[tuple[str, str]] = []
            reports: list[str] = []
            linked: list[str] = []
            count = 0
            for node in nodes:
                ep = node.episode or {}
                texts = [str(u) for u in ep.get("understandings") or []]
                authors = list(ep.get("understanding_authors") or [])
                pairs = list(zip(texts, authors, strict=True))
                if ep.get("rollup"):
                    sections.append(node.body)
                    count += int(ep.get("sessions", 1))
                else:
                    count += 1
                    lines = [f"## {node.created} — {node.title} ({node.id})"]
                    if ep.get("discussed"):
                        lines.append(f"Discussed: {ep['discussed']}")
                    if pairs:
                        lines.append("Understandings:")
                        lines += [
                            f"- {text}" if who == "unknown" else f"- ({who}) {text}"
                            for text, who in pairs
                        ]
                    lines.append(f"Left off: {ep.get('left_off') or '-'}")
                    sections.append("\n".join(lines))
                for pair in pairs:
                    if pair not in understandings:
                        understandings.append(pair)
                for r in ep.get("reports") or []:
                    if r not in reports:
                        reports.append(r)
                for nid in node.links.get("nodes") or []:
                    if nid not in linked:
                        linked.append(nid)
            res = self.create_node(
                title=f"Sessions in {label}",
                abstract=f"{count} sessions in {label}, rolled up; originals kept.",
                body="\n\n".join(sections),
                kind=NodeKind.EPISODE,
                links={"nodes": linked} if linked else None,
                supersedes=[n.id for n in nodes],
                episode={
                    "agent": "",
                    "discussed": f"Roll-up of {count} sessions in {label}.",
                    "understandings": [text for text, _ in understandings],
                    "understanding_authors": [who for _, who in understandings],
                    "left_off": "",
                    "reports": reports,
                    "replaces": "",
                    "rollup": True,
                    "month": month,
                    "sessions": count,
                },
                author=Author.HARNESS.value,
                recorded_by="rollup",
            )
            results.append({**res, "month": label, "superseded": [n.id for n in nodes]})
        return results

    def create_node(
        self,
        *,
        title: str,
        abstract: str,
        body: str = "",
        kind: str | NodeKind = NodeKind.CONCEPT_NOTE,
        sources: list[str] | None = None,
        citations: list[dict[str, Any] | SourceCitation] | None = None,
        links: dict[str, list[str]] | None = None,
        supersedes: list[str] | None = None,
        episode: dict[str, Any] | None = None,
        author: str = Author.AGENT.value,
        recorded_by: str = "",
        writer_utterance: str = "",
        confirmed_by_writer: bool = False,
        session: str = "",
    ) -> dict[str, Any]:
        title = str(title or "").strip()
        abstract = str(abstract or "").strip()
        if not title:
            return {"ok": False, "error": "A knowledge node needs a title."}
        if not abstract:
            return {
                "ok": False,
                "error": (
                    "A knowledge node needs an abstract: a one- or two-sentence gist."
                ),
            }
        try:
            kind_enum = NodeKind(str(kind).strip().lower())
        except ValueError:
            valid = ", ".join(k.value for k in NodeKind)
            return {
                "ok": False,
                "error": f"Unknown node kind {kind!r}; choose {valid}.",
            }

        state = self.nodes_state()
        try:
            clean_links = _normalise_links(links, set(state))
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        clean_supersedes = [s.strip().upper() for s in (supersedes or []) if s.strip()]
        unknown_sup = [s for s in clean_supersedes if s not in state]
        if unknown_sup:
            return {
                "ok": False,
                "error": "Cannot supersede missing node(s): " + ", ".join(unknown_sup),
            }

        clean_citations, warnings = verify_citations_against_library(
            self.project, citations
        )
        if len(abstract.split()) > 50:
            warnings.append(
                f"The abstract is {len(abstract.split())} words; keep it to about 50 "
                "so knowledge nodes stay easy to survey."
            )
        _, cite_to_key = _source_maps(self.project)
        source_keys = _normalise_source_keys(sources, clean_citations, cite_to_key)

        with ledger_lock(self.path):
            node_id = _next_id(self._events(), "K")
            self._append(
                {
                    "event": "create",
                    "id": node_id,
                    "kind": kind_enum.value,
                    "title": title,
                    "abstract": abstract,
                    "body": str(body or "").strip(),
                    "source_keys": source_keys,
                    "citations": [c.model_dump(mode="json") for c in clean_citations],
                    "links": clean_links,
                    "supersedes": clean_supersedes,
                    "episode": episode,
                    **_stamp(
                        author,
                        recorded_by=recorded_by,
                        writer_utterance=writer_utterance,
                        confirmed_by_writer=confirmed_by_writer,
                        session=session,
                    ),
                }
            )
        return {"ok": True, "id": node_id, "warnings": warnings}

    def record_episode(
        self,
        discussed: str,
        understandings: list[str | dict[str, str]],
        left_off: str,
        agent: str = "",
        reports: list[str] | None = None,
        replaces: str = "",
        note_ids: list[str] | None = None,
        title: str = "",
        session: str = "",
        author: str | None = None,
        recorded_by: str | None = None,
    ) -> dict[str, Any]:
        discussed_clean = str(discussed or "").strip()
        left_off_clean = str(left_off or "").strip()
        if not (discussed_clean or left_off_clean):
            return {
                "error": (
                    "An episode summary needs what was discussed or where you left off."
                )
            }
        replaces_clean = str(replaces or "").strip().upper()
        known_episodes = {ep["id"] for ep in self.episodes(include_superseded=True)}
        if replaces_clean and replaces_clean not in known_episodes:
            return {"error": f"No episode {replaces_clean!r} to replace."}

        clean_understandings: list[str] = []
        understanding_authors: list[str] = []
        for item in understandings or []:
            if isinstance(item, dict):
                text = str(item.get("text", "")).strip()
                who = str(item.get("author", "")).strip().lower()
            else:
                text = str(item or "").strip()
                who = ""
            if not text:
                continue
            clean_understandings.append(text)
            # Whose idea it was, as the agent attributes it. A plain string
            # does not say.
            understanding_authors.append(
                who if who in {"writer", "agent"} else "unknown"
            )
        clean_reports = [
            str(r).strip() for r in (reports or []) if r and str(r).strip()
        ]
        clean_agent = str(agent or "").strip()
        clean_note_ids = [
            str(n).strip().upper() for n in (note_ids or []) if n and str(n).strip()
        ]

        ep_title = title.strip() or (
            f"Session {now()[:10]}" + (f" ({clean_agent})" if clean_agent else "")
        )
        ep_abstract = _clip(left_off_clean or discussed_clean, 280)
        body_lines = [f"Discussed: {discussed_clean or '-'}"]
        if clean_understandings:
            body_lines.append("Understandings:")
            body_lines.extend(
                f"- {u}" if who == "unknown" else f"- ({who}) {u}"
                for u, who in zip(
                    clean_understandings, understanding_authors, strict=True
                )
            )
        body_lines.append(f"Left off: {left_off_clean or '-'}")
        if clean_reports:
            body_lines.append("Reports: " + ", ".join(clean_reports))

        links = {"nodes": clean_note_ids} if clean_note_ids else None
        result = self.create_node(
            title=ep_title,
            abstract=ep_abstract,
            body="\n".join(body_lines),
            kind=NodeKind.EPISODE,
            links=links,
            supersedes=[replaces_clean] if replaces_clean else None,
            episode={
                "agent": clean_agent,
                "discussed": discussed_clean,
                "understandings": clean_understandings,
                "understanding_authors": understanding_authors,
                "left_off": left_off_clean,
                "reports": clean_reports,
                "replaces": replaces_clean,
            },
            author=author or agent_author(clean_agent),
            recorded_by=clean_agent if recorded_by is None else recorded_by,
            session=session,
        )
        return result

    def revise_node(
        self,
        node_id: str,
        *,
        kind: str | NodeKind | None = None,
        title: str | None = None,
        abstract: str | None = None,
        body: str | None = None,
        sources: list[str] | None = None,
        citations: list[dict[str, Any] | SourceCitation] | None = None,
        links: dict[str, list[str]] | None = None,
        author: str = Author.AGENT.value,
        recorded_by: str = "",
        writer_utterance: str = "",
        confirmed_by_writer: bool = False,
        session: str = "",
    ) -> dict[str, Any]:
        node_id = str(node_id or "").strip().upper()
        state = self.nodes_state()
        current = state.get(node_id)
        if current is None:
            return {"ok": False, "error": f"No knowledge node {node_id!r}."}
        if current.lifecycle != NodeLifecycle.ACTIVE:
            return {
                "ok": False,
                "error": (
                    f"{node_id} is {current.lifecycle.value} and cannot be revised. "
                    "Create a new node and link the old one."
                ),
            }
        new_kind = current.kind
        if kind is not None:
            try:
                new_kind = NodeKind(str(kind).strip().lower())
            except ValueError:
                return {"ok": False, "error": f"Unknown node kind {kind!r}."}
        new_title = current.title if title is None else str(title).strip()
        new_abstract = current.abstract if abstract is None else str(abstract).strip()
        writer_revision = author == Author.WRITER and confirmed_by_writer
        body_value = current.body if body is None else str(body).strip()
        if (
            current.author == Author.WRITER
            and current.confirmed_by_writer
            and not writer_revision
        ):
            # The writer's own note. Anyone else may add to it, openly, but may
            # not retitle it, reword its gist or replace what the writer wrote.
            if new_title != current.title or new_abstract != current.abstract:
                return {
                    "ok": False,
                    "error": (
                        f"{node_id} is the writer's own note: its title and "
                        "abstract change only when the writer says so (pass "
                        "their words as writer_utterance), or with `rai note "
                        "edit`. You may add to the body, sources and links."
                    ),
                }
            if body is not None and body_value != current.body:
                if not body_value.startswith(current.body):
                    return {
                        "ok": False,
                        "error": (
                            f"{node_id} is the writer's own note: you may add to "
                            "its body but not rewrite or replace it. Send the "
                            "existing body unchanged, followed by what you add."
                        ),
                    }
                addition = body_value[len(current.body) :].strip()
                who = recorded_by or author
                body_value = (
                    f"{current.body}\n\n---\nAdded by {who} ({now()[:10]}):\n{addition}"
                ).strip()
        if not new_title:
            return {"ok": False, "error": "A knowledge node needs a title."}
        if not new_abstract:
            return {"ok": False, "error": "A knowledge node needs an abstract."}
        try:
            clean_links = (
                current.links
                if links is None
                else _normalise_links(links, set(state) - {node_id})
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        if citations is None:
            if any(citation_needs_verification(c) for c in current.citations):
                clean_citations, warnings = verify_citations_against_library(
                    self.project, current.citations
                )
            else:
                clean_citations, warnings = current.citations, []
        else:
            clean_citations, warnings = verify_citations_against_library(
                self.project, citations
            )

        if len(new_abstract.split()) > 50:
            warnings.append(
                f"The abstract is {len(new_abstract.split())} words; keep it to about "
                "50 so knowledge nodes stay easy to survey."
            )

        _, cite_to_key = _source_maps(self.project)
        if sources is None:
            source_keys = list(current.source_keys)
            for cit in clean_citations:
                skey = cit.source_key or cite_to_key.get(cit.cite_key, cit.cite_key)
                if skey and skey not in source_keys:
                    source_keys.append(skey)
        else:
            source_keys = _normalise_source_keys(sources, clean_citations, cite_to_key)

        self._append(
            {
                "event": "revise",
                "id": node_id,
                "kind": new_kind.value,
                "title": new_title,
                "abstract": new_abstract,
                "body": body_value,
                "source_keys": source_keys,
                "citations": [c.model_dump(mode="json") for c in clean_citations],
                "links": clean_links,
                **_stamp(
                    author,
                    recorded_by=recorded_by,
                    writer_utterance=writer_utterance,
                    confirmed_by_writer=confirmed_by_writer,
                    session=session,
                ),
            }
        )
        return {"ok": True, "id": node_id, "warnings": warnings}

    def consolidate_nodes(
        self,
        old_ids: list[str],
        *,
        title: str,
        abstract: str,
        body: str = "",
        kind: str | NodeKind = NodeKind.CONCEPT_NOTE,
        sources: list[str] | None = None,
        citations: list[dict[str, Any] | SourceCitation] | None = None,
        links: dict[str, list[str]] | None = None,
        author: str = Author.AGENT.value,
        recorded_by: str = "",
        session: str = "",
        writer_utterance: str = "",
        confirmed_by_writer: bool = False,
    ) -> dict[str, Any]:
        cleaned_old = [str(i).strip().upper() for i in old_ids if str(i).strip()]
        if len(cleaned_old) < 1:
            return {
                "ok": False,
                "error": "Consolidation needs at least one old node id.",
            }
        state = self.nodes_state()
        for oid in cleaned_old:
            node = state.get(oid)
            if node is None:
                return {"ok": False, "error": f"No knowledge node {oid!r}."}
            if node.lifecycle != NodeLifecycle.ACTIVE:
                return {
                    "ok": False,
                    "error": f"{oid} is {node.lifecycle.value}, not active.",
                }
            if node.author == Author.WRITER and author != Author.WRITER:
                # Merging replaces the note with someone else's synthesis.
                return {
                    "ok": False,
                    "error": (
                        f"{oid} is the writer's own note and cannot be merged into "
                        "a synthesis. Link to it, or ask the writer."
                    ),
                }
        merged_links = dict(links or {})
        existing_nodes_links = _strings(merged_links.get("nodes"))
        for oid in cleaned_old:
            if oid not in existing_nodes_links:
                existing_nodes_links.append(oid)
        merged_links["nodes"] = existing_nodes_links

        # The merged node keeps everything the old ones carried. Evidence and
        # text are combined here, in code, so that they never depend on what a
        # model chose to repeat. Citations are re-verified by create_node,
        # which is deterministic and cheap.
        _, cite_to_key = _source_maps(self.project)
        merged_sources: list[str] = []
        merged_citations: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()

        def add_citation(raw: dict[str, Any] | SourceCitation) -> None:
            data = (
                raw.model_dump(mode="json")
                if isinstance(raw, SourceCitation)
                else dict(raw)
            )
            skey = str(data.get("source_key") or "").strip() or cite_to_key.get(
                str(data.get("cite_key") or "").strip(), ""
            )
            ident = (
                skey or str(data.get("cite_key") or "").strip(),
                str(data.get("loc") or data.get("location") or "").strip(),
                str(data.get("quote") or "").strip(),
            )
            if ident in seen:
                return
            seen.add(ident)
            merged_citations.append(data)

        originals: list[str] = []
        for oid in cleaned_old:
            node = state[oid]
            for skey in node.source_keys:
                if skey not in merged_sources:
                    merged_sources.append(skey)
            for cit in node.citations:
                add_citation(cit)
            originals.append(_consolidation_section(node))
        # Anything the caller supplies goes on top.
        for item in _strings(sources):
            if item not in merged_sources:
                merged_sources.append(item)
        for raw in citations or []:
            if isinstance(raw, SourceCitation | dict):
                add_citation(raw)

        carried = "---\nConsolidated from:\n" + "\n\n".join(originals)
        new_body = f"{str(body or '').strip()}\n\n{carried}".strip()
        return self.create_node(
            title=title,
            abstract=abstract,
            body=new_body,
            kind=kind,
            sources=merged_sources,
            citations=merged_citations,
            links=merged_links,
            supersedes=cleaned_old,
            author=author,
            recorded_by=recorded_by,
            session=session,
            writer_utterance=writer_utterance,
            confirmed_by_writer=confirmed_by_writer,
        )

    def archive_node(self, node_id: str, note: str = "") -> dict[str, Any]:
        node_id = str(node_id or "").strip().upper()
        current = self.node(node_id)
        if current is None:
            return {"ok": False, "error": f"No knowledge node {node_id!r}."}
        if current.lifecycle == NodeLifecycle.ARCHIVED:
            return {"ok": True, "id": node_id, "lifecycle": "archived", "already": True}
        self._append(
            {
                "event": "archive",
                "id": node_id,
                "note": str(note or "").strip(),
            }
        )
        return {"ok": True, "id": node_id, "lifecycle": "archived"}

    def link_session(
        self, node_id: str, session: str, *, inferred: bool = True
    ) -> dict[str, Any]:
        """Attach an OpenCode session id to an episode recorded without one."""
        node_id = str(node_id or "").strip().upper()
        session = str(session or "").strip()
        if not session:
            return {"ok": False, "error": "A session id is needed."}
        with ledger_lock(self.path):
            node = self.node(node_id)
            if node is None or node.kind != NodeKind.EPISODE:
                return {"ok": False, "error": f"{node_id} is not an episode."}
            if node.lifecycle == NodeLifecycle.ARCHIVED:
                return {"ok": False, "error": f"{node_id} is archived."}
            if node.session:
                return {
                    "ok": False,
                    "error": f"{node_id} is already linked to {node.session}.",
                }
            self._append(
                {
                    "event": "link_session",
                    "id": node_id,
                    "session": session,
                    "session_inferred": bool(inferred),
                }
            )
        return {"ok": True, "id": node_id, "session": session}

    def node_history(self, node_id: str) -> list[dict[str, Any]]:
        node_id = str(node_id or "").strip().upper()
        out: list[dict[str, Any]] = []
        previous: dict[str, Any] | None = None
        for event in self._events():
            ev = event.get("event")
            if str(event.get("id", "")).strip().upper() != node_id:
                continue
            changed: list[str] = []
            if ev == "create":
                changed = ["created"]
            elif ev == "revise" and previous is not None:
                for field in (
                    "kind",
                    "title",
                    "abstract",
                    "body",
                    "source_keys",
                    "citations",
                    "links",
                ):
                    if event.get(field) != previous.get(field):
                        changed.append(field)
            out.append(
                {
                    "event": ev or "",
                    "ts": str(event.get("ts", "")),
                    "title": str(event.get("title", "")),
                    "abstract": str(event.get("abstract", "")),
                    "note": str(event.get("note", "")),
                    "by": str(event.get("by", "")),
                    "changed": changed,
                }
            )
            if ev in {"create", "revise"}:
                previous = event
        return out


# Derived Knowledge Index & Hybrid Search -------------------------------------
# How much of a note's body is embedded with its title and abstract. Detail
# below the abstract is otherwise reachable only by keyword.
EMBED_BODY_CHARS = 1500


def _node_embed_text(node: KnowledgeNode) -> str:
    return f"{node.title}\n\n{node.abstract}\n\n{node.body[:EMBED_BODY_CHARS]}"


def source_notes(project: Project, cite_key: str) -> list[KnowledgeNode]:
    """Active durable notes that cite a source, most recently revised first."""
    return [
        n
        for n in KnowledgeStore(project).list_nodes(lifecycle="active")
        if n.kind != NodeKind.EPISODE and cite_key in n.sources
    ]


def notes_by_source(project: Project) -> dict[str, list[str]]:
    """cite_key -> ids of the active durable notes citing it, most recent first."""
    out: dict[str, list[str]] = {}
    for node in KnowledgeStore(project).list_nodes(lifecycle="active"):
        if node.kind == NodeKind.EPISODE:
            continue
        for key in node.sources:
            out.setdefault(key, []).append(node.id)
    return out


def _consolidation_section(node: KnowledgeNode) -> str:
    """A node's own text, for carrying into the node that supersedes it."""
    parts = [node.abstract, node.body]
    if node.episode:
        for label, field in (
            ("Discussed", "discussed"),
            ("Understandings", "understandings"),
            ("Left off", "left_off"),
        ):
            value = node.episode.get(field)
            if isinstance(value, list):
                value = "; ".join(str(v) for v in value)
            if value:
                parts.append(f"{label}: {value}")
    text = "\n\n".join(p.strip() for p in parts if p and p.strip())
    return f"{node.id} — {node.title}\n{text}".rstrip()


def node_content_hash(node: KnowledgeNode) -> str:
    """Short hash of everything about a node that a proposal could depend on."""
    payload = {
        "kind": node.kind.value,
        "title": node.title,
        "abstract": node.abstract,
        "body": node.body,
        "lifecycle": node.lifecycle.value,
        "source_keys": node.source_keys,
        "sources": node.sources,
        "citations": [c.model_dump(mode="json") for c in node.citations],
        "links": node.links,
        "revised": node.revised,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


_node_content_hash = node_content_hash  # private alias for existing callers


def _node_embed_hash(node: KnowledgeNode) -> str:
    return hashlib.sha256(_node_embed_text(node).encode("utf-8")).hexdigest()[:16]


def _delete_node_row(store: Store, rowid: int) -> None:
    store.conn.execute("DELETE FROM knowledge_nodes WHERE rowid=?", (rowid,))
    store.conn.execute("DELETE FROM knowledge_nodes_fts WHERE rowid=?", (rowid,))
    if store.has_vec:
        store.conn.execute("DELETE FROM knowledge_nodes_vec WHERE rowid=?", (rowid,))


def _upsert_node_row(
    store: Store, node: KnowledgeNode, vector: np.ndarray | None = None
) -> None:
    blob = (
        np.asarray(vector, dtype=np.float32).tobytes() if vector is not None else None
    )
    existing = store.conn.execute(
        "SELECT rowid, embedding, embed_hash FROM knowledge_nodes WHERE node_id=?",
        (node.id,),
    ).fetchone()
    sources_json = json.dumps(node.sources, ensure_ascii=False)
    links_json = json.dumps(node.links, ensure_ascii=False)
    chash = _node_content_hash(node)
    ehash = _node_embed_hash(node)
    if existing is None:
        cur = store.conn.execute(
            "INSERT INTO knowledge_nodes(node_id, kind, title, abstract, body, "
            "lifecycle, sources_json, links_json, revised, content_hash, embed_hash, "
            "embedding) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                node.id,
                node.kind.value,
                node.title,
                node.abstract,
                node.body,
                node.lifecycle.value,
                sources_json,
                links_json,
                node.revised,
                chash,
                ehash,
                blob,
            ),
        )
        rowid = int(cur.lastrowid)
    else:
        rowid = int(existing["rowid"])
        stale = blob is None and existing["embed_hash"] != ehash
        stored_blob = (
            blob if blob is not None else (None if stale else existing["embedding"])
        )
        store.conn.execute(
            "UPDATE knowledge_nodes SET node_id=?, kind=?, title=?, abstract=?, "
            "body=?, lifecycle=?, sources_json=?, links_json=?, revised=?, "
            "content_hash=?, embed_hash=?, embedding=? WHERE rowid=?",
            (
                node.id,
                node.kind.value,
                node.title,
                node.abstract,
                node.body,
                node.lifecycle.value,
                sources_json,
                links_json,
                node.revised,
                chash,
                ehash,
                stored_blob,
                rowid,
            ),
        )
        if stale and store.has_vec:
            store.conn.execute(
                "DELETE FROM knowledge_nodes_vec WHERE rowid=?", (rowid,)
            )
    store.conn.execute("DELETE FROM knowledge_nodes_fts WHERE rowid=?", (rowid,))
    store.conn.execute(
        "INSERT INTO knowledge_nodes_fts(rowid, node_id, title, abstract, body) "
        "VALUES(?,?,?,?,?)",
        (rowid, node.id, node.title, node.abstract, node.body),
    )
    if store.has_vec and blob is not None:
        store.conn.execute("DELETE FROM knowledge_nodes_vec WHERE rowid=?", (rowid,))
        store.conn.execute(
            "INSERT INTO knowledge_nodes_vec(rowid, embedding) VALUES(?, ?)",
            (rowid, blob),
        )


def _embedding_mismatch(store: Store, project: Project) -> str:
    row = store.conn.execute("SELECT count(*) n FROM knowledge_nodes").fetchone()
    if not row or not row["n"]:
        return ""
    parsed = parse_ref(project.models.embedding, field="[models] embedding")
    stored_ref = store.get_meta("kn_embed_ref")
    stored_dims = store.get_meta("kn_embed_dims")
    stored_template = store.get_meta("kn_embed_doc_template")
    if stored_ref is None:
        return ""
    if (
        stored_ref == str(parsed)
        and int(stored_dims or 0) == project.models.embedding_dims
        and stored_template == project.models.document_template
    ):
        return ""
    return (
        f"Knowledge index was built with {stored_ref} ({stored_dims} dims, "
        f"document template {stored_template!r}) but the settings now say "
        f"{parsed} ({project.models.embedding_dims} dims, "
        f"{project.models.document_template!r}). Run `rai refresh` to rebuild it."
    )


def _set_kn_meta(store: Store, project: Project) -> None:
    parsed = parse_ref(project.models.embedding, field="[models] embedding")
    store.set_meta("kn_embed_ref", str(parsed))
    store.set_meta("kn_embed_dims", str(project.models.embedding_dims))
    store.set_meta("kn_embed_doc_template", project.models.document_template)
    store.conn.commit()


def sync_knowledge_index(
    project: Project, store: Store | None = None, rebuild: bool = False
) -> dict[str, Any]:
    """Bring the derived SQLite knowledge index in line with ``knowledge.jsonl``."""
    owns = store is None
    active_store = store or Store(project)
    try:
        if not rebuild and _embedding_mismatch(active_store, project):
            rebuild = True
        if rebuild:
            active_store.conn.execute("DELETE FROM knowledge_nodes")
            active_store.conn.execute("DELETE FROM knowledge_nodes_fts")
            if active_store.has_vec:
                active_store.conn.execute("DROP TABLE IF EXISTS knowledge_nodes_vec")
                active_store.conn.execute(
                    "CREATE VIRTUAL TABLE knowledge_nodes_vec "
                    f"USING vec0(embedding float[{project.models.embedding_dims}])"
                )
        nodes = KnowledgeStore(project).nodes_state(active_store)
        existing = {
            row["node_id"]: row
            for row in active_store.conn.execute("SELECT * FROM knowledge_nodes")
        }
        for node_id, row in existing.items():
            if node_id not in nodes:
                _delete_node_row(active_store, int(row["rowid"]))
        need_vectors = [
            node
            for node in nodes.values()
            if (
                (row := existing.get(node.id)) is None
                or row["embed_hash"] != _node_embed_hash(node)
                or row["embedding"] is None
            )
        ]
        vectors: dict[str, np.ndarray] = {}
        warning = ""
        if need_vectors:
            try:
                matrix = embed_texts(
                    project,
                    [_node_embed_text(n) for n in need_vectors],
                    interactive=True,
                )
                vectors = {node.id: matrix[i] for i, node in enumerate(need_vectors)}
            except Exception as exc:  # noqa: BLE001 - keyword search must survive
                # After a failure embed.py declines interactive calls for a minute
                # (and says why), so a burst of tool calls does not wait repeatedly.
                warning = (
                    "Knowledge-node vectors could not be built "
                    f"({exc}); keyword search still works and `rai refresh` "
                    "will try again."
                )
        for node in nodes.values():
            row = existing.get(node.id)
            vector = vectors.get(node.id)
            if (
                row is None
                or row["content_hash"] != _node_content_hash(node)
                or row["embed_hash"] != _node_embed_hash(node)
                or (vector is not None and row["embedding"] is None)
            ):
                _upsert_node_row(active_store, node, vector)
        if vectors:
            _set_kn_meta(active_store, project)
        active_store.conn.commit()
        return {
            "ok": True,
            "indexed": len(nodes),
            "embedded": len(vectors),
            "warning": warning,
        }
    finally:
        if owns:
            active_store.close()


def knowledge_index_problem(project: Project, store: Store | None = None) -> str:
    owns = store is None
    active_store = store or Store(project)
    try:
        nodes = KnowledgeStore(project).nodes_state(active_store)
        rows = {
            row["node_id"]: str(row["content_hash"])
            for row in active_store.conn.execute(
                "SELECT node_id, content_hash FROM knowledge_nodes"
            )
        }
        if not nodes and not rows:
            return ""
        if len(nodes) != len(rows) or set(nodes) != set(rows):
            return (
                f"Knowledge search index has {len(rows)} of {len(nodes)} nodes; "
                "run `rai refresh`."
            )
        stale = [
            nid for nid, node in nodes.items() if rows[nid] != _node_content_hash(node)
        ]
        if stale:
            return (
                "Knowledge search index is stale for "
                + ", ".join(sorted(stale))
                + "; run `rai refresh`."
            )
        missing = active_store.conn.execute(
            "SELECT count(*) AS n FROM knowledge_nodes WHERE embedding IS NULL"
        ).fetchone()
        if missing and int(missing["n"]):
            return (
                "Knowledge search index is missing vectors for "
                f"{int(missing['n'])} node(s); run `rai refresh`."
            )
        return _embedding_mismatch(active_store, project)
    finally:
        if owns:
            active_store.close()


def _kind_sql(
    column: str, kinds: Sequence[str], exclude: Sequence[str]
) -> tuple[str, list[str]]:
    """A SQL clause restricting notes by kind. Explicit ``kinds`` win; otherwise
    ``exclude`` are left out. Applied in the query itself, before the candidate
    pool is cut, so a flood of one kind (session summaries) cannot push the rest
    out of the pool."""
    if kinds:
        return f" AND {column} IN ({','.join('?' * len(kinds))})", list(kinds)
    if exclude:
        return f" AND {column} NOT IN ({','.join('?' * len(exclude))})", list(exclude)
    return "", []


def _kind_allowed(
    node: KnowledgeNode, kinds: Sequence[str], exclude: Sequence[str]
) -> bool:
    return node.kind.value in kinds if kinds else node.kind.value not in exclude


def _vector_hits(
    store: Store,
    qvec: np.ndarray,
    pool: int = CANDIDATES,
    active_only: bool = True,
    kinds: Sequence[str] = (),
    exclude_kinds: Sequence[str] = (),
) -> list[int]:
    blob = np.asarray(qvec, dtype=np.float32).tobytes()
    kind_clause, _ = _kind_sql("k.kind", kinds, exclude_kinds)
    # The vector index cuts to its k nearest before any kind filter is applied, so a
    # filtered search would have to ask for every note, and k is capped. Notes
    # number in the thousands at most, so a filtered search compares them exactly.
    if store.has_vec and not kind_clause:
        lc_clause = " AND k.lifecycle = 'active'" if active_only else ""
        nearest = min(pool * 4, VEC_K_MAX)
        kind_params: list[str] = []
        rows = store.conn.execute(
            "SELECT v.rowid AS id, v.distance AS distance FROM knowledge_nodes_vec v "
            "JOIN knowledge_nodes k ON k.rowid = v.rowid "
            "WHERE v.embedding MATCH ? AND k = ?"
            + lc_clause
            + kind_clause
            + " ORDER BY v.distance",
            (blob, nearest, *kind_params),
        ).fetchall()
        return [int(r["id"]) for r in rows if r["distance"] <= _MAX_DISTANCE][:pool]
    lc_clause = " AND lifecycle = 'active'" if active_only else ""
    kind_clause, kind_params = _kind_sql("kind", kinds, exclude_kinds)
    rows = store.conn.execute(
        "SELECT rowid AS id, embedding FROM knowledge_nodes "
        "WHERE embedding IS NOT NULL" + lc_clause + kind_clause,
        kind_params,
    ).fetchall()
    if not rows:
        return []
    matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    sims = matrix @ qvec
    order = np.argsort(-sims)
    return [int(rows[i]["id"]) for i in order if sims[i] >= MIN_SIMILARITY][:pool]


def _keyword_hits(
    store: Store,
    query: str,
    pool: int = CANDIDATES,
    active_only: bool = True,
    kinds: Sequence[str] = (),
    exclude_kinds: Sequence[str] = (),
) -> list[int]:
    match = fts_query(query)
    if not match:
        return []
    lc_clause = " AND k.lifecycle = 'active'" if active_only else ""
    kind_clause, kind_params = _kind_sql("k.kind", kinds, exclude_kinds)
    rows = store.conn.execute(
        "SELECT f.rowid AS id FROM knowledge_nodes_fts f "
        "JOIN knowledge_nodes k ON k.rowid = f.rowid "
        "WHERE knowledge_nodes_fts MATCH ?"
        + lc_clause
        + kind_clause
        + " ORDER BY bm25(knowledge_nodes_fts) LIMIT ?",
        (match, *kind_params, pool),
    ).fetchall()
    return [int(r["id"]) for r in rows]


def _result(node: KnowledgeNode, score: float) -> dict[str, Any]:
    return {
        "id": node.id,
        "kind": node.kind.value,
        "title": node.title,
        "abstract": node.abstract,
        "lifecycle": node.lifecycle.value,
        "status": node.lifecycle.value,
        "sources": node.sources,
        "revised": node.revised,
        "score": round(float(score), 4),
        "author": node.author,
        "provenance": node.provenance.model_dump(mode="json"),
    }


def _fallback_search(
    nodes: list[KnowledgeNode], query: str, limit: int
) -> list[dict[str, Any]]:
    terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
    scored = []
    for node in nodes:
        words = re.findall(r"\w+", f"{node.title} {node.abstract} {node.body}".lower())
        score = sum(words.count(term) for term in terms)
        if score:
            scored.append((score, node))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [_result(node, score / 10.0) for score, node in scored[:limit]]


def search_knowledge(
    project: Project,
    query: str,
    limit: int = 8,
    *,
    kind: str = "",
    kinds: Sequence[str] | None = None,
    exclude_kinds: Sequence[str] = ("episode",),
    include_inactive: bool = False,
) -> list[dict[str, Any]]:
    """Hybrid search over knowledge nodes (active by default).

    Session summaries (episodes) are left out unless asked for: they are about the
    same things as the notes, there are many of them, and they would crowd the notes
    out of the results. ``kinds`` (or the single ``kind``) restricts the search to
    those kinds, episodes included if named; ``exclude_kinds=()`` includes every kind.
    The restriction is made in the query, before the candidate pool is chosen.
    """
    limit = max(1, min(int(limit or 8), 20))
    wanted = [k.strip().lower() for k in (kinds or []) if k and k.strip()]
    if kind.strip():
        wanted.append(kind.strip().lower())
    excluded = [k for k in exclude_kinds if k not in wanted]
    store = Store(project)
    try:
        try:
            sync_knowledge_index(project, store)
        except Exception:  # noqa: BLE001 - search must still work
            pass
        nodes = {
            node.id: node
            for node in KnowledgeStore(project).nodes_state(store).values()
            if (include_inactive or node.lifecycle == NodeLifecycle.ACTIVE)
            and _kind_allowed(node, wanted, excluded)
        }
        if not nodes:
            return []
        scores: dict[int, float] = {}
        try:
            qvec = embed_query(project, query)
        except Exception:  # noqa: BLE001
            qvec = None
        active_only = not include_inactive
        by_rowid = {
            int(row["rowid"]): row["node_id"]
            for row in store.conn.execute("SELECT rowid, node_id FROM knowledge_nodes")
        }
        vector_hits: list[int] = []
        if qvec is not None:
            try:
                vector_hits = _vector_hits(
                    store,
                    qvec,
                    active_only=active_only,
                    kinds=wanted,
                    exclude_kinds=excluded,
                )
            except sqlite3.Error:
                # Keyword hits still rank, so a broken vector index costs quality,
                # not the search.
                logging.getLogger("rai.memory").exception("note vector search failed")
        for hits in (
            vector_hits,
            _keyword_hits(
                store,
                query,
                active_only=active_only,
                kinds=wanted,
                exclude_kinds=excluded,
            ),
        ):
            for rank, rowid in enumerate(hits):
                scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (RRF_K + rank + 1)
        ranked = sorted(scores, key=lambda rid: scores.get(rid, 0.0), reverse=True)
        results = []
        for rowid in ranked:
            node_id = by_rowid.get(rowid)
            if node_id not in nodes:
                continue
            results.append(_result(nodes[node_id], scores[rowid]))
            if len(results) >= limit:
                break
        if results:
            return results
        if by_rowid and qvec is not None:
            return []
        return _fallback_search(list(nodes.values()), query, limit)
    finally:
        store.close()
