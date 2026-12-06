"""The commitments ledger and its shared helpers.

``CommitmentsStore`` (``.rai/ledger/commitments.jsonl``) holds authoritative
writer state: explicit ``Decision`` records, writer-only ``WriterReadingRecord``
entries (keyed by immutable ``source_key``), draft-anchored ``DraftAnchor``
entries (unifying critic objections and claim checks), and assessed
``CandidateRecord`` proposals.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from .config import Project
from .provenance import (
    Author,
    EpistemicStatus,
    Provenance,
    agent_memory_provenance,
    candidate_provenance,
    provenance_for,
    writer_record_provenance,
)
from .refs import ref_key
from .store import Store, now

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


# Typed schemas ---------------------------------------------------------------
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
    path = project.commitments_path
    if not path.exists():
        return out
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


# CommitmentsStore ------------------------------------------------------------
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
