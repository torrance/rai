"""The derived, rebuildable search index over the conversation history.

The turns themselves live in `.rai/ledger/history/`, which is the record. These
SQLite tables only make them searchable and can always be rebuilt from the ledger.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from rapidfuzz import fuzz

from .config import Project, parse_ref
from .embed import embed_query
from .history import (
    DIGEST_DIR,
    digest_body,
    digest_covers,
    read_digest,
    read_turns,
    session_index,
    turn_path,
)
from .opencode_sessions import _parse_time
from .output import MAX_TOOL_OUTPUT_BYTES, clip_tool_text
from .search import RRF_K, SEARCH_DEGRADED, fts_query
from .store import VEC_K_MAX, Store

log = logging.getLogger("rai.history_index")

TURN_PART_CHARS = 1500
EMBED_BATCH = 64
POOL = 50
DIGEST_NOTE = "A model's summary: open the turns before relying on it."
NO_DIGEST_NOTE = "No digest covers this session yet."
SAID_BY = {
    "writer": "the writer, in their own words on that date",
    "peer": (
        "Peer, an AI agent (possibly you in an earlier session): a suggestion or "
        "reading, not evidence"
    ),
    "critic": "Critic, an AI agent: an objection or reading, not evidence",
    "agent": "an AI agent: a suggestion or reading, not evidence",
    "tool": "a tool's output at that time; things may have changed since",
}


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _stat_sig(path: Path) -> str:
    try:
        stat = path.stat()
    except OSError:
        return ""
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def _split_text(text: str, limit: int = TURN_PART_CHARS) -> list[str]:
    """Split a long turn at paragraph breaks; never return a part over ``limit``."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    parts: list[str] = []
    current = ""
    for paragraph in paragraphs:
        while len(paragraph) > limit:
            if current:
                parts.append(current)
                current = ""
            cut = paragraph.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            parts.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if not paragraph:
            continue
        if not current:
            current = paragraph
        elif len(current) + 2 + len(paragraph) <= limit:
            current = f"{current}\n\n{paragraph}"
        else:
            parts.append(current)
            current = paragraph
    if current:
        parts.append(current)
    return parts or [text[:limit]]


def digest_index_text(digest: dict[str, Any]) -> str:
    """The text one digest contributes to keyword and semantic search."""
    parts = [
        str(digest.get("title") or "").strip(),
        str(digest.get("summary") or "").strip(),
    ]
    for topic in digest.get("topics") or []:
        if isinstance(topic, dict):
            parts.append(str(topic.get("label") or "").strip())
    for thread in digest.get("open_threads") or []:
        if isinstance(thread, dict):
            parts.append(str(thread.get("gist") or "").strip())
    return "\n".join(part for part in parts if part)


def _embedding_mismatch(store: Store, project: Project) -> str:
    row = store.conn.execute(
        "SELECT (SELECT count(*) FROM history_turns) + "
        "(SELECT count(*) FROM history_digest_rows) AS n"
    ).fetchone()
    if not row or not int(row["n"]):
        return ""
    embedded = store.conn.execute(
        "SELECT (SELECT count(*) FROM history_turns "
        "WHERE embedding IS NOT NULL) + "
        "(SELECT count(*) FROM history_digest_rows "
        "WHERE embedding IS NOT NULL) AS n"
    ).fetchone()
    if not embedded or not int(embedded["n"]):
        return ""  # nothing to mix; the next clean run records the current model
    if store.get_meta("hist_embed_ref") is None:
        return (
            "History vectors exist but the model that made them was never "
            "recorded. Run `rai reembed`."
        )
    return store.embedding_settings_differ(
        "hist_embed",
        project.models.embedding,
        project.models.embedding_dims,
        project.models.document_template,
    )


def _set_history_meta(store: Store, project: Project, *, commit: bool = True) -> None:
    parsed = parse_ref(project.models.embedding, field="[models] embedding")
    store.set_meta("hist_embed_ref", str(parsed))
    store.set_meta("hist_embed_dims", str(project.models.embedding_dims))
    store.set_meta("hist_embed_doc_template", project.models.document_template)
    if commit:
        store.conn.commit()


def _reset_vectors(project: Project, store: Store) -> None:
    store.conn.execute("UPDATE history_turns SET embedding=NULL")
    store.conn.execute("UPDATE history_digest_rows SET embedding=NULL")
    if store.has_vec:
        store.conn.execute("DROP TABLE IF EXISTS history_turns_vec")
        store.conn.execute("DROP TABLE IF EXISTS history_digest_vec")
        store.conn.execute(
            "CREATE VIRTUAL TABLE history_turns_vec "
            f"USING vec0(embedding float[{project.models.embedding_dims}])"
        )
        store.conn.execute(
            "CREATE VIRTUAL TABLE history_digest_vec "
            f"USING vec0(embedding float[{project.models.embedding_dims}])"
        )


def _set_turn_fts(store: Store, rowid: int, text: str) -> None:
    store.conn.execute("DELETE FROM history_turns_fts WHERE rowid=?", (rowid,))
    store.conn.execute(
        "INSERT INTO history_turns_fts(rowid, text) VALUES(?, ?)", (rowid, text)
    )


def _set_digest_fts(store: Store, rowid: int, text: str) -> None:
    store.conn.execute("DELETE FROM history_digest_fts WHERE rowid=?", (rowid,))
    store.conn.execute(
        "INSERT INTO history_digest_fts(rowid, text) VALUES(?, ?)", (rowid, text)
    )


def _delete_turn_row(store: Store, rowid: int) -> None:
    store.conn.execute("DELETE FROM history_turns WHERE rowid=?", (rowid,))
    store.conn.execute("DELETE FROM history_turns_fts WHERE rowid=?", (rowid,))
    if store.has_vec:
        store.conn.execute("DELETE FROM history_turns_vec WHERE rowid=?", (rowid,))


def _delete_digest_row(store: Store, rowid: int) -> None:
    store.conn.execute("DELETE FROM history_digest_rows WHERE rowid=?", (rowid,))
    store.conn.execute("DELETE FROM history_digest_fts WHERE rowid=?", (rowid,))
    if store.has_vec:
        store.conn.execute("DELETE FROM history_digest_vec WHERE rowid=?", (rowid,))


def _sync_turns(project: Project, store: Store, handle: str) -> None:
    meta_key = f"hist_sig:{handle}"
    try:
        path = turn_path(project, handle)
        sig = _stat_sig(path)
        if store.get_meta(meta_key) == sig:
            return
        turns = read_turns(project, handle)
    except (OSError, ValueError) as exc:
        log.warning("Could not read session %s for the history index: %s", handle, exc)
        return

    desired: dict[tuple[int, int], tuple[str, str, str]] = {}
    for turn in turns:
        if turn.forgotten or not turn.text.strip():
            continue
        for part, text in enumerate(_split_text(turn.text)):
            desired[(turn.turn, part)] = (turn.ts, turn.speaker, text)

    existing = {
        (int(row["turn"]), int(row["part"])): row
        for row in store.conn.execute(
            "SELECT rowid, turn, part, ts, embed_hash FROM history_turns "
            "WHERE session=?",
            (handle,),
        )
    }
    for key, row in existing.items():
        if key not in desired:
            _delete_turn_row(store, int(row["rowid"]))

    for (turn, part), (ts, speaker, text) in desired.items():
        digest = _hash(f"{speaker}\x00{text}")
        row = existing.get((turn, part))
        if row is None:
            cur = store.conn.execute(
                "INSERT INTO history_turns(session, turn, part, ts, speaker, text, "
                "embed_hash) VALUES(?,?,?,?,?,?,?)",
                (handle, turn, part, ts, speaker, text, digest),
            )
            rowid = int(cur.lastrowid)
            _set_turn_fts(store, rowid, text)
        else:
            rowid = int(row["rowid"])
            if str(row["embed_hash"]) != digest:
                store.conn.execute(
                    "UPDATE history_turns SET ts=?, speaker=?, text=?, embed_hash=?, "
                    "embedding=NULL WHERE rowid=?",
                    (ts, speaker, text, digest, rowid),
                )
                if store.has_vec:
                    store.conn.execute(
                        "DELETE FROM history_turns_vec WHERE rowid=?", (rowid,)
                    )
                _set_turn_fts(store, rowid, text)
            elif str(row["ts"]) != ts:
                store.conn.execute(
                    "UPDATE history_turns SET ts=? WHERE rowid=?", (ts, rowid)
                )
    store.set_meta(meta_key, sig)


def _sync_digests(project: Project, store: Store) -> None:
    directory = project.state_dir / DIGEST_DIR
    paths = {path.stem: path for path in directory.glob("*.json")}
    existing = {
        str(row["key"]): row
        for row in store.conn.execute(
            "SELECT rowid, key, embed_hash FROM history_digest_rows"
        )
    }
    seen: set[str] = set()
    for key, path in paths.items():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("Could not read digest %s: %s", path, exc)
            seen.add(key)
            continue
        digest = digest_body(data) or {}
        text = digest_index_text(digest)
        seen.add(key)
        if not text:
            continue
        digest_hash = _hash(text)
        row = existing.get(key)
        if row is not None and str(row["embed_hash"]) == digest_hash:
            continue
        if row is None:
            cur = store.conn.execute(
                "INSERT INTO history_digest_rows(key, text, embed_hash) VALUES(?,?,?)",
                (key, text, digest_hash),
            )
            rowid = int(cur.lastrowid)
        else:
            rowid = int(row["rowid"])
            store.conn.execute(
                "UPDATE history_digest_rows SET text=?, embed_hash=?, "
                "embedding=NULL WHERE rowid=?",
                (text, digest_hash, rowid),
            )
            if store.has_vec:
                store.conn.execute(
                    "DELETE FROM history_digest_vec WHERE rowid=?", (rowid,)
                )
        _set_digest_fts(store, rowid, text)
    for key, row in existing.items():
        if key not in seen:
            _delete_digest_row(store, int(row["rowid"]))


def _embed_rows(
    project: Project,
    store: Store,
    table: str,
    vec_table: str,
    where: str,
) -> tuple[int, str]:
    """Embed rows of `table` that have no vector yet; commit per batch."""
    from .embed import embed_texts

    rows = store.conn.execute(
        f"SELECT rowid, text FROM {table} WHERE embedding IS NULL{where} ORDER BY rowid"
    ).fetchall()
    existing = store.conn.execute(
        "SELECT (SELECT count(*) FROM history_turns "
        "WHERE embedding IS NOT NULL) + "
        "(SELECT count(*) FROM history_digest_rows "
        "WHERE embedding IS NOT NULL) AS n"
    ).fetchone()
    claim_model = not existing or not int(existing["n"])
    done = 0
    for start in range(0, len(rows), EMBED_BATCH):
        batch = rows[start : start + EMBED_BATCH]
        try:
            matrix = embed_texts(project, [row["text"] for row in batch])
            if len(matrix) != len(batch):
                raise ValueError(f"got {len(matrix)} vectors for {len(batch)} texts")
        except Exception as exc:  # noqa: BLE001 - keyword search must survive
            return done, (
                f"History vectors could not be built ({exc}); keyword search "
                "still works and the next background run or `rai refresh` will "
                "try again."
            )
        if claim_model:
            _set_history_meta(store, project)  # claim the first vectors
            claim_model = False
        for row, vector in zip(batch, matrix, strict=True):
            blob = np.asarray(vector, dtype=np.float32).tobytes()
            rowid = int(row["rowid"])
            store.conn.execute(
                f"UPDATE {table} SET embedding=? WHERE rowid=?", (blob, rowid)
            )
            if store.has_vec:
                store.conn.execute(f"DELETE FROM {vec_table} WHERE rowid=?", (rowid,))
                store.conn.execute(
                    f"INSERT INTO {vec_table}(rowid, embedding) VALUES(?, ?)",
                    (rowid, blob),
                )
        store.conn.commit()
        done += len(batch)
    return done, ""


def _embed_history(project: Project, store: Store) -> tuple[int, int, list[str]]:
    turns, turn_warning = _embed_rows(
        project,
        store,
        "history_turns",
        "history_turns_vec",
        " AND speaker != 'tool'",
    )
    digests, digest_warning = _embed_rows(
        project, store, "history_digest_rows", "history_digest_vec", ""
    )
    return turns, digests, [m for m in (turn_warning, digest_warning) if m]


def sync_history_index(
    project: Project, store: Store | None = None, *, embed: bool
) -> dict[str, Any]:
    """Bring the derived history index in line with the ledger.

    Only turn files whose size or mtime changed are read. Embedding failures
    are reported, never raised.
    """
    owns = store is None
    active = store or Store(project)
    warning = ""
    try:
        mismatch = _embedding_mismatch(active, project)
        try:
            handles = session_index(project)
        except (OSError, ValueError) as exc:
            log.warning("Could not read the history session index: %s", exc)
            handles = {}
            warning = f"The history index could not be fully updated: {exc}"
        for handle in handles:
            _sync_turns(project, active, handle)
        _sync_digests(project, active)
        active.conn.commit()  # release the write lock before any embedding call
        embedded = 0
        if embed and mismatch:
            warning = "; ".join(message for message in (warning, mismatch) if message)
        elif embed:
            turns, digests, embed_warnings = _embed_history(project, active)
            embedded = turns + digests
            warning = "; ".join([m for m in (warning, *embed_warnings) if m])
        active.conn.commit()
        return {
            "ok": True,
            "sessions": len(handles),
            "embedded": embedded,
            "warning": warning,
        }
    finally:
        if owns:
            active.close()


def _embed_all_rows(
    project: Project, rows: list[sqlite3.Row]
) -> list[tuple[int, bytes]]:
    from .embed import embed_texts

    vectors: list[tuple[int, bytes]] = []
    for start in range(0, len(rows), EMBED_BATCH):
        batch = rows[start : start + EMBED_BATCH]
        matrix = embed_texts(project, [row["text"] for row in batch])
        if len(matrix) != len(batch):
            raise ValueError(f"got {len(matrix)} vectors for {len(batch)} texts")
        for row, vector in zip(batch, matrix, strict=True):
            arr = np.asarray(vector, dtype=np.float32)
            if arr.shape != (project.models.embedding_dims,):
                raise ValueError(
                    f"got vector of shape {arr.shape}, "
                    f"expected ({project.models.embedding_dims},)"
                )
            vectors.append((int(row["rowid"]), arr.tobytes()))
    return vectors


def reembed_history(project: Project) -> dict[str, Any]:
    """Drop and rebuild all history vectors; return counts and warnings."""
    warnings: list[str] = []
    store = Store(project)
    try:
        sync = sync_history_index(project, store, embed=False)
        if sync.get("warning"):
            warnings.append(str(sync["warning"]))
        turn_rows = store.conn.execute(
            "SELECT rowid, text FROM history_turns "
            "WHERE speaker != 'tool' ORDER BY rowid"
        ).fetchall()
        digest_rows = store.conn.execute(
            "SELECT rowid, text FROM history_digest_rows ORDER BY rowid"
        ).fetchall()
        try:
            parse_ref(project.models.embedding, field="[models] embedding")
            turn_vectors = _embed_all_rows(project, turn_rows)
            digest_vectors = _embed_all_rows(project, digest_rows)
        except Exception as exc:  # noqa: BLE001 - keyword search must survive
            warnings.append(
                f"History vectors could not be rebuilt ({exc}); existing "
                "vectors were kept unchanged."
            )
            return {
                "history_turns": 0,
                "history_digests": 0,
                "warnings": warnings,
            }
        with store.conn:
            _reset_vectors(project, store)
            for table, vec_table, vectors in (
                ("history_turns", "history_turns_vec", turn_vectors),
                ("history_digest_rows", "history_digest_vec", digest_vectors),
            ):
                for rowid, blob in vectors:
                    store.conn.execute(
                        f"UPDATE {table} SET embedding=? WHERE rowid=?",
                        (blob, rowid),
                    )
                    if store.has_vec:
                        store.conn.execute(
                            f"INSERT INTO {vec_table}(rowid, embedding) VALUES(?, ?)",
                            (rowid, blob),
                        )
            _set_history_meta(store, project, commit=False)
        return {
            "history_turns": len(turn_vectors),
            "history_digests": len(digest_vectors),
            "warnings": warnings,
        }
    finally:
        store.close()


def _filters(
    speaker: str, since: str, until: str, session: str
) -> tuple[str, list[str]]:
    """A SQL fragment for ``history_turns`` aliased as ``h``."""
    clauses: list[str] = []
    args: list[str] = []
    if speaker.strip():
        clauses.append("h.speaker = ?")
        args.append(speaker.strip().lower())
    else:
        clauses.append("h.speaker != 'tool'")
    if since.strip():
        clauses.append("substr(h.ts, 1, 10) >= ?")
        args.append(since.strip())
    if until.strip():
        clauses.append("substr(h.ts, 1, 10) <= ?")
        args.append(until.strip())
    if session.strip():
        clauses.append("h.session = ?")
        args.append(session.strip().upper())
    return " AND " + " AND ".join(clauses), args


def _exact_hits(store: Store, query: str, where: str, args: list[str]) -> list[int]:
    query = query.strip()
    if not query:
        return []
    escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    rows = store.conn.execute(
        "SELECT h.rowid AS id FROM history_turns h "
        "WHERE h.text LIKE ? ESCAPE '\\'" + where + " ORDER BY h.ts DESC LIMIT ?",
        (f"%{escaped}%", *args, POOL),
    ).fetchall()
    return [int(row["id"]) for row in rows]


def _vector_hits(
    store: Store,
    qvec: np.ndarray,
    where: str,
    args: list[str],
    *,
    filtered: bool,
) -> list[int]:
    """Nearest turns by meaning.

    sqlite-vec applies `k` before any joined filter, so a filtered search would
    silently lose matches; filtered searches rank the filtered rows directly.
    """
    if store.has_vec and not filtered:
        blob = np.asarray(qvec, dtype=np.float32).tobytes()
        rows = store.conn.execute(
            "SELECT v.rowid AS id FROM history_turns_vec v "
            "JOIN history_turns h ON h.rowid = v.rowid "
            "WHERE v.embedding MATCH ? AND k = ?" + where + " ORDER BY v.distance",
            (blob, min(POOL * 4, VEC_K_MAX), *args),
        ).fetchall()
        return [int(row["id"]) for row in rows][:POOL]
    rows = store.conn.execute(
        "SELECT h.rowid AS id, h.embedding FROM history_turns h "
        "WHERE h.embedding IS NOT NULL" + where,
        args,
    ).fetchall()
    if not rows:
        return []
    matrix = np.stack(
        [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
    )
    order = np.argsort(-(matrix @ qvec))[:POOL]
    return [int(rows[i]["id"]) for i in order]


def _keyword_hits(store: Store, query: str, where: str, args: list[str]) -> list[int]:
    match = fts_query(query)
    if not match:
        return []
    rows = store.conn.execute(
        "SELECT h.rowid AS id FROM history_turns_fts f "
        "JOIN history_turns h ON h.rowid = f.rowid "
        "WHERE history_turns_fts MATCH ?"
        + where
        + " ORDER BY bm25(history_turns_fts) LIMIT ?",
        (match, *args, POOL),
    ).fetchall()
    return [int(row["id"]) for row in rows]


def _rrf(lists: list[list[int]]) -> list[int]:
    scores: dict[int, float] = {}
    for hits in lists:
        for rank, rowid in enumerate(hits):
            scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def _dedupe_by_turn(store: Store, ranked: list[int]) -> list[Any]:
    out = []
    seen: set[tuple[str, int]] = set()
    for rowid in ranked:
        row = store.conn.execute(
            "SELECT rowid, session, turn, ts, speaker, text FROM history_turns "
            "WHERE rowid=?",
            (rowid,),
        ).fetchone()
        if row is None:
            continue
        key = (str(row["session"]), int(row["turn"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
        if len(out) >= POOL:
            break
    return out


def _clip_search(text: str, limit: int = 600) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _read_hint(session: str, turn: int, *, context: bool = True) -> str:
    if context:
        return (
            f"read_history(session='{session}', from_turn={max(1, turn - 3)}, "
            f"to_turn={turn + 3})"
        )
    return (
        f"read_history(session='{session}', from_turn={turn}, to_turn={turn}, "
        "include_tool_output=True)"
    )


def _hit(row: Any, matched_by: str = "words") -> dict[str, Any]:
    turn = int(row["turn"])
    session = str(row["session"])
    speaker = str(row["speaker"])
    return {
        "ref": f"{session} T{turn}",
        "date": str(row["ts"])[:10],
        "speaker": speaker,
        "said_by": SAID_BY.get(speaker, SAID_BY["agent"]),
        "matched_by": matched_by,
        "text": _clip_search(str(row["text"])),
        "read": _read_hint(session, turn, context=speaker != "tool"),
        "later_matches": [],
    }


def _speaker_group(speaker: str) -> str:
    if speaker == "writer":
        return "writer"
    if speaker == "tool":
        return "tool"
    return "agent"


def _add_later_matches(hits: list[dict[str, Any]], rows: list[Any]) -> None:
    for hit, row in zip(hits, rows, strict=False):
        group = _speaker_group(str(row["speaker"]))
        later: list[str] = []
        for other in rows:
            if (
                str(other["session"]),
                int(other["turn"]),
            ) == (str(row["session"]), int(row["turn"])):
                continue
            if _speaker_group(str(other["speaker"])) != group:
                continue
            if str(other["ts"]) <= str(row["ts"]):
                continue
            ref = f"{other['session']} T{int(other['turn'])}"
            if ref not in later:
                later.append(ref)
            if len(later) >= 3:
                break
        hit["later_matches"] = later


def _digest_date(project: Project, session: str) -> str:
    try:
        record = session_index(project).get(session, {})
    except (OSError, ValueError):
        record = {}
    date = str(record.get("created") or "")[:10]
    if date:
        return date
    try:
        turns = read_turns(project, session)
    except (OSError, ValueError):
        return ""
    return str(turns[0].ts)[:10] if turns else ""


def _digest_vector_hits(store: Store, qvec: np.ndarray) -> list[int]:
    blob = np.asarray(qvec, dtype=np.float32).tobytes()
    if store.has_vec:
        rows = store.conn.execute(
            "SELECT v.rowid AS id FROM history_digest_vec v "
            "WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance",
            (blob, min(12, VEC_K_MAX)),
        ).fetchall()
        return [int(row["id"]) for row in rows]
    rows = store.conn.execute(
        "SELECT rowid AS id, embedding FROM history_digest_rows "
        "WHERE embedding IS NOT NULL"
    ).fetchall()
    if not rows:
        return []
    matrix = np.stack(
        [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
    )
    order = np.argsort(-(matrix @ qvec))[:12]
    return [int(rows[i]["id"]) for i in order]


def _digest_keyword_hits(store: Store, query: str) -> list[int]:
    match = fts_query(query)
    if not match:
        return []
    rows = store.conn.execute(
        "SELECT f.rowid AS id FROM history_digest_fts f "
        "WHERE history_digest_fts MATCH ? "
        "ORDER BY bm25(history_digest_fts) LIMIT 12",
        (match,),
    ).fetchall()
    return [int(row["id"]) for row in rows]


def _digest_hits(
    store: Store,
    project: Project,
    query: str,
    *,
    qvec: np.ndarray | None = None,
    warnings: list[str] | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    vec: list[int] = []
    if qvec is not None:
        try:
            vec = _digest_vector_hits(store, qvec)
        except Exception:  # noqa: BLE001 - keyword search must survive
            if warnings is not None:
                warnings.append(SEARCH_DEGRADED)
    ranked = _rrf([vec, _digest_keyword_hits(store, query)])
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rowid in ranked:
        row = store.conn.execute(
            "SELECT key FROM history_digest_rows WHERE rowid=?", (rowid,)
        ).fetchone()
        if row is None:
            continue
        session = str(row["key"])
        if session in seen:
            continue
        seen.add(session)
        data = read_digest(project, session)
        digest = digest_body(data)
        if digest is None:
            continue
        try:
            turns = read_turns(project, session)
        except (OSError, ValueError) as exc:
            if warnings is not None:
                warnings.append(
                    f"Could not read {session}'s turns; "
                    f"its digest was not checked ({exc})."
                )
            turns = []
        last = turns[-1].turn if turns else 0
        covered = bool(turns) and digest_covers(data, last)
        out.append(
            {
                "session": session,
                "date": _digest_date(project, session),
                "title": str(digest.get("title") or ""),
                "summary": str(digest.get("summary") or "") if covered else "",
                "digest": "yes" if covered else "pending",
                "digest_note": DIGEST_NOTE if covered else NO_DIGEST_NOTE,
            }
        )
        if len(out) >= limit:
            break
    return out


def search_history(
    project: Project,
    query: str,
    *,
    mode: str = "hybrid",
    speaker: str = "",
    since: str = "",
    until: str = "",
    session: str = "",
    limit: int = 8,
) -> dict[str, Any]:
    """Search turns of earlier conversations, with dates and speakers attached."""
    limit = max(1, min(int(limit or 8), 20))
    mode = (mode or "hybrid").strip().lower()
    if mode not in {"hybrid", "exact", "semantic"}:
        mode = "hybrid"
    query = query.strip()
    if not query:
        return {"hits": [], "sessions": [], "warnings": []}
    store = Store(project)
    try:
        try:
            sync = sync_history_index(project, store, embed=False)
            warnings = [sync["warning"]] if sync.get("warning") else []
        except sqlite3.OperationalError as exc:  # busy: search the index as it is
            store.conn.rollback()
            warnings = [
                f"The history index could not be updated just now ({exc}); "
                "the newest turns may be missing."
            ]
        mismatch = _embedding_mismatch(store, project)
        if mismatch:
            warnings.append(
                "Meaning-based search is off until the history is re-embedded "
                "(`rai reembed`); these are keyword matches only."
            )
        where, args = _filters(speaker, since, until, session)
        filtered = bool(
            speaker.strip() or since.strip() or until.strip() or session.strip()
        )
        qvec: np.ndarray | None = None
        vec: list[int] = []
        keyword: list[int] = []
        if mode == "exact":
            ranked = _exact_hits(store, query, where, args)
        else:
            if not mismatch:
                try:
                    qvec = embed_query(project, query)
                    vec = _vector_hits(store, qvec, where, args, filtered=filtered)
                except Exception:  # noqa: BLE001 - keyword search must survive
                    warnings.append(SEARCH_DEGRADED)
            if mode == "hybrid" or mismatch or (mode == "semantic" and not vec):
                keyword = _keyword_hits(store, query, where, args)
            ranked = _rrf([vec, keyword])
        rows = _dedupe_by_turn(store, ranked)
        vec_ids, keyword_ids = set(vec), set(keyword)
        hits: list[dict[str, Any]] = []
        for row in rows[:limit]:
            rowid = int(row["rowid"])
            if mode == "exact":
                matched_by = "words"
            elif rowid in vec_ids and rowid in keyword_ids:
                matched_by = "words and meaning"
            elif rowid in vec_ids:
                matched_by = "meaning only"
            else:
                matched_by = "words"
            hits.append(_hit(row, matched_by))
        _add_later_matches(hits, rows)
        return {
            "hits": hits,
            "sessions": _digest_hits(
                store, project, query, qvec=qvec, warnings=warnings, limit=3
            ),
            "warnings": warnings,
        }
    finally:
        store.close()


def _tool_view(
    tool: dict[str, Any], *, full: bool, session: str, turn: int
) -> dict[str, Any]:
    view: dict[str, Any] = {
        "name": str(tool.get("name") or ""),
        "called_by": str(tool.get("called_by") or ""),
    }
    status = str(tool.get("status") or "")
    if status:
        view["status"] = status
    for key in ("args_chars", "result_chars", "error_chars"):
        if key in tool:
            view[key] = tool[key]
    for key in (
        "args_clipped",
        "result_clipped",
        "error_clipped",
        "truncated_by_opencode",
    ):
        if key in tool:
            view[key] = bool(tool[key])
    if full:
        clipped = False
        for key in ("args", "result", "error"):
            value = str(tool.get(key) or "")
            if not value:
                continue
            value, omitted = clip_tool_text(
                value,
                limit_bytes=MAX_TOOL_OUTPUT_BYTES // 5,
                hint="Tool output clipped; read one turn at a time.",
            )
            view[key] = value
            clipped = clipped or bool(omitted)
        if clipped:
            view["tool_output_truncated"] = True
    else:
        view["read"] = _read_hint(session, turn, context=False)
    return view


def _tool_payload_turn(
    turns: list[Any], include_tool_output: bool
) -> tuple[int | None, str]:
    if not include_tool_output:
        return None, ""
    tool_turns = [
        turn
        for turn in turns
        if turn.speaker == "tool" and isinstance(turn.tool, dict) and not turn.forgotten
    ]
    if len(tool_turns) > 1:
        return None, (
            f"Tool details were omitted because these turns have {len(tool_turns)} "
            "tool turns; read one tool turn at a time."
        )
    return (tool_turns[0].turn if tool_turns else None), ""


def _turn_dict(
    turn: Any, session: str, *, include_tool_output: bool, tool_payload: bool
) -> dict[str, Any]:
    if turn.forgotten:
        text = "[forgotten at the writer's request]"
    elif turn.speaker == "tool" and not (include_tool_output and tool_payload):
        text = turn.text[:300]
    else:
        text = turn.text
    stamp = turn.ts
    result = {
        "ref": f"{session} T{turn.turn}",
        "date": stamp[:10],
        "time": stamp[11:19] if len(stamp) >= 19 else stamp,
        "speaker": turn.speaker,
        "said_by": SAID_BY.get(turn.speaker, SAID_BY["agent"]),
        "text": text,
    }
    if not turn.forgotten and isinstance(turn.tool, dict):
        result["tool"] = _tool_view(
            turn.tool,
            full=include_tool_output and tool_payload,
            session=session,
            turn=turn.turn,
        )
    return result


def last_turns_hint(session: str, last_turn: int) -> str:
    return (
        f"read_history(session='{session}', "
        f"from_turn={max(1, last_turn - 9)}, to_turn={last_turn})"
    )


def read_history(
    project: Project,
    session: str,
    from_turn: int = 0,
    to_turn: int = 0,
    *,
    include_tool_output: bool = False,
    max_turns: int | None = None,
) -> dict[str, Any]:
    """Read a session's digest and first turns, or a range of turns verbatim."""
    handle = session.strip().upper()
    try:
        index = session_index(project)
    except (OSError, ValueError) as exc:
        log.warning("Could not read the history session index: %s", exc)
        return {"error": f"Could not read the history index: {exc}"}
    if handle not in index:
        return {"error": f"No session {handle}. Use list_sessions."}
    try:
        turns = read_turns(project, handle)
    except (OSError, ValueError) as exc:
        return {"error": f"Could not read {handle}: {exc}"}

    last = turns[-1].turn if turns else 0
    if from_turn <= 0 and to_turn <= 0:
        data = read_digest(project, handle)
        result: dict[str, Any] = {}
        if data is not None and turns and digest_covers(data, last):
            result["digest"] = digest_body(data)
            result["digest_note"] = DIGEST_NOTE
        else:
            result["digest"] = None
            if last:
                result["digest_note"] = (
                    f"{NO_DIGEST_NOTE} Read its last turns: "
                    + last_turns_hint(handle, last)
                )
            else:
                result["digest_note"] = "This session has no turns yet."
        page = max_turns or 20
        selected = turns[:page]
        payload_turn, payload_warning = _tool_payload_turn(
            selected, include_tool_output
        )
        result["turns"] = [
            _turn_dict(
                turn,
                handle,
                include_tool_output=include_tool_output,
                tool_payload=turn.turn == payload_turn,
            )
            for turn in selected
        ]
        result["total_turns"] = len(turns)
        result["last_turn"] = last
        if len(turns) > page:
            result["truncated"] = True
            result["next_from_turn"] = turns[page].turn
        if payload_warning:
            result["warning"] = payload_warning
        return result

    start = max(1, int(from_turn or 1))
    end = int(to_turn or 0)
    cap = max_turns or 40
    if end < start:
        end = start + cap - 1
    warnings: list[str] = []
    next_from_turn: int | None = None
    capped = False
    if end - start + 1 > cap:
        cut = start + cap - 1
        if cut < last:
            end = cut
            capped = True
            next_from_turn = cut + 1
            if max_turns is None:
                next_end = min(cut + cap, last)
                tool_flag = ", include_tool_output=True" if include_tool_output else ""
                warnings.append(
                    f"Next: read_history(session='{handle}', from_turn={cut + 1}, "
                    f"to_turn={next_end}{tool_flag})"
                )
        else:
            end = min(end, last)
    selected = [turn for turn in turns if start <= turn.turn <= end]
    if (
        next_from_turn is None
        and end - start + 1 >= cap
        and selected
        and selected[-1].turn < last
    ):
        # A full page that ends before the session does: point at the
        # first unshown turn so paging can continue past an exact-cap range.
        following = [turn.turn for turn in turns if turn.turn > selected[-1].turn]
        if following:
            next_from_turn = following[0]
    payload_turn, payload_warning = _tool_payload_turn(selected, include_tool_output)
    if payload_warning:
        warnings.append(payload_warning)
    result: dict[str, Any] = {
        "turns": [
            _turn_dict(
                turn,
                handle,
                include_tool_output=include_tool_output,
                tool_payload=turn.turn == payload_turn,
            )
            for turn in selected
        ],
        "total_turns": len(turns),
        "last_turn": last,
    }
    if next_from_turn is not None:
        result["next_from_turn"] = next_from_turn
        if capped:
            result["truncated"] = True
    if warnings:
        result["warning"] = " ".join(warnings)
    return result


def history_sessions(project: Project) -> tuple[list[dict[str, Any]], list[str]]:
    """Sessions with their turns and digest, newest activity first."""
    try:
        index = session_index(project)
    except (OSError, ValueError) as exc:
        log.warning("Could not read the history session index: %s", exc)
        return [], [f"Could not read the history index: {exc}"]
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for handle, record in index.items():
        try:
            turns = read_turns(project, handle)
        except (OSError, ValueError) as exc:
            log.warning("Could not read %s: %s", handle, exc)
            warnings.append(f"Could not read {handle}: {exc}")
            continue
        if not turns:
            continue
        dates = [str(turn.ts)[:10] for turn in turns if turn.ts]
        data = read_digest(project, handle)
        digest = digest_body(data)
        if digest is not None:
            try:
                covered = int(data.get("covers_through_turn") or 0)
            except (ArithmeticError, TypeError, ValueError):
                covered = 0
            digest = {**digest, "covers_through_turn": covered}
        named = {turn.speaker for turn in turns}
        for turn in turns:
            called_by = (turn.tool or {}).get("called_by")
            if called_by:
                named.add(str(called_by))
        rows.append(
            {
                "session": handle,
                "turns": turns,
                "last_turn": turns[-1].turn,
                "turn_count": len(turns),
                "digest": digest,
                "first_date": dates[0] if dates else "",
                "last_date": dates[-1] if dates else "",
                "last_ts": str(turns[-1].ts or record.get("created") or ""),
                "opencode_title": str(record.get("title") or ""),
                "agents": [
                    speaker
                    for speaker in ("peer", "critic", "agent")
                    if speaker in named
                ],
            }
        )
    rows.sort(key=lambda row: row["last_ts"], reverse=True)
    return rows, warnings


def list_sessions(
    project: Project, *, since: str = "", until: str = "", limit: int = 20
) -> dict[str, Any]:
    """List earlier sessions, newest first, with their digest titles."""
    limit = max(1, min(int(limit or 20), 100))
    rows, warnings = history_sessions(project)
    filtered = []
    for row in rows:
        if since.strip() and row["last_date"] < since.strip():
            continue
        if until.strip() and row["first_date"] > until.strip():
            continue
        filtered.append(row)
    total = len(filtered)
    sessions = []
    for row in filtered[:limit]:
        digest = row["digest"] or {}
        covered = bool(row["turn_count"]) and digest_covers(
            digest, int(row["last_turn"])
        )
        sessions.append(
            {
                "session": row["session"],
                "first_date": row["first_date"],
                "last_date": row["last_date"],
                "agents": row["agents"],
                "turns": row["turn_count"],
                "title": str(
                    (digest.get("title") if covered else "")
                    or row["opencode_title"]
                    or row["session"]
                ),
                "summary": str((digest.get("summary") if covered else "") or ""),
                "digest": "yes" if covered else "pending",
            }
        )
    result: dict[str, Any] = {"sessions": sessions, "total": total}
    if warnings:
        result["warning"] = "; ".join(warnings)
    return result


def _link_record_id(
    event: dict[str, Any],
    key_to_cite: dict[str, str],
    cite_to_key: dict[str, str],
) -> str:
    entity = str(event.get("entity") or "")
    if entity == "reading":
        stored_cite = str(event.get("cite_key") or "").strip()
        stored_key = str(event.get("source_key") or "").strip() or stored_cite
        canonical = (
            stored_key
            if stored_key in key_to_cite
            else cite_to_key.get(stored_key, cite_to_key.get(stored_cite, stored_key))
        )
        return f"reading:{canonical}" if canonical else ""
    if entity == "library_match":
        candidate = str(event.get("candidate") or "")
        source_key = str(event.get("source_key") or "")
        return f"library:{candidate}:{source_key}" if candidate else ""
    if entity in {"decision", "anchor", "candidate"}:
        return str(event.get("id") or "")
    return ""


def sync_links(project: Project) -> tuple[int, str]:
    """Link writer records to the turn where the writer said them.

    A link is derived: every event that carries the writer's words is compared
    with writer turns within 24 hours, and the best match at 90+ is kept. The
    table is rebuilt whole each time, unless a session cannot be read: then it
    is left untouched and a warning is returned alongside a zero count.
    """
    from .memory import CommitmentsStore, _source_maps

    sessions, warnings = history_sessions(project)
    if warnings:
        message = "History links were not rebuilt: " + "; ".join(warnings)
        log.warning(message)
        return 0, message
    writer_turns = [
        (row["session"], turn)
        for row in sessions
        for turn in row["turns"]
        if turn.speaker == "writer" and not turn.forgotten
    ]
    key_to_cite, cite_to_key = _source_maps(project)

    rows: list[tuple[str, str, str, int]] = []
    for event in CommitmentsStore(project)._events():
        utterance = str(event.get("writer_utterance") or "").strip()
        record_id = _link_record_id(event, key_to_cite, cite_to_key)
        if not utterance or not record_id:
            continue
        event_time = _parse_time(event.get("ts"))
        if event_time is None:
            continue
        best_score = 0.0
        best: tuple[str, int] | None = None
        for session, turn in writer_turns:
            turn_time = _parse_time(turn.ts)
            if turn_time is None:
                continue
            if abs((turn_time - event_time).total_seconds()) > 24 * 60 * 60:
                continue
            score = fuzz.partial_ratio(
                " ".join(utterance.casefold().split()),
                " ".join(turn.text.casefold().split()),
            )
            if score >= 90 and score > best_score:
                best_score = score
                best = (session, turn.turn)
        if best is not None:
            rows.append((record_id, str(event.get("ts") or ""), best[0], best[1]))

    unique: dict[tuple[str, str], tuple[str, str, str, int]] = {}
    for row in rows:
        unique[(row[0], row[1])] = row
    rows = list(unique.values())
    store = Store(project)
    try:
        store.conn.execute("DELETE FROM history_links")
        store.conn.executemany(
            "INSERT OR REPLACE INTO history_links(record_id, event_ts, session, turn) "
            "VALUES(?,?,?,?)",
            rows,
        )
        store.conn.commit()
    finally:
        store.close()
    return len(rows), ""


def links_for(project: Project, record_ids: set[str] | None = None) -> dict[str, str]:
    """Latest ``record_id -> "S14 T32"`` links, optionally only for some ids."""
    if not project.db_path.exists():
        return {}
    store = Store(project)
    try:
        rows = list(
            store.conn.execute(
                "SELECT record_id, session, turn FROM history_links ORDER BY event_ts"
            )
        )
    except Exception:  # noqa: BLE001 - the link table is derived
        return {}
    finally:
        store.close()
    links: dict[str, str] = {}
    for row in rows:
        record_id = str(row["record_id"])
        if record_ids is None or record_id in record_ids:
            links[record_id] = f"{row['session']} T{row['turn']}"
    return links


def link_for(project: Project, record_id: str) -> str:
    """The latest turn linked to a writer record, as ``S14 T32``, or ``""``."""
    return links_for(project, {record_id}).get(record_id, "")


def history_index_state(project: Project) -> dict[str, Any]:
    """The history index's missing-vector count and embedding-mismatch message."""
    store = Store(project)
    try:
        mismatch = _embedding_mismatch(store, project)
        row = store.conn.execute(
            "SELECT count(*) AS n FROM history_turns "
            "WHERE speaker != 'tool' AND embedding IS NULL"
        ).fetchone()
        return {
            "missing": int(row["n"]) if row else 0,
            "mismatch": mismatch,
        }
    finally:
        store.close()
