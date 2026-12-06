"""The derived, rebuildable search index over the conversation history.

The turns themselves live in `.rai/ledger/history/`, which is the record. These
SQLite tables only make them searchable and can always be rebuilt from the ledger.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from .config import Project, parse_ref
from .history import history_dir, read_turns, session_index, turn_path
from .store import Store

log = logging.getLogger("rai.history_index")

TURN_PART_CHARS = 1500
EMBED_BATCH = 64
DIGEST_DIR = "history_digests"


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


def _forgotten_sessions(project: Project) -> set[str]:
    path = history_dir(project) / "forgotten.jsonl"
    if not path.exists():
        return set()
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except OSError:
        return set()
    out: set[str] = set()
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("session"):
            out.add(str(event["session"]))
    return out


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
    stored_ref = store.get_meta("hist_embed_ref")
    if stored_ref is None:
        return ""
    parsed = parse_ref(project.models.embedding, field="[models] embedding")
    stored_dims = store.get_meta("hist_embed_dims")
    stored_template = store.get_meta("hist_embed_doc_template")
    if (
        stored_ref == str(parsed)
        and int(stored_dims or 0) == project.models.embedding_dims
        and stored_template == project.models.document_template
    ):
        return ""
    return (
        f"History index was built with {stored_ref} ({stored_dims} dims, "
        f"document template {stored_template!r}) but the settings now say "
        f"{parsed} ({project.models.embedding_dims} dims, "
        f"{project.models.document_template!r}). Run `rai refresh` to rebuild it."
    )


def _set_history_meta(store: Store, project: Project) -> None:
    parsed = parse_ref(project.models.embedding, field="[models] embedding")
    store.set_meta("hist_embed_ref", str(parsed))
    store.set_meta("hist_embed_dims", str(project.models.embedding_dims))
    store.set_meta("hist_embed_doc_template", project.models.document_template)
    store.conn.commit()


def _has_vectors(store: Store) -> bool:
    row = store.conn.execute(
        "SELECT (SELECT count(*) FROM history_turns WHERE embedding IS NOT NULL) + "
        "(SELECT count(*) FROM history_digest_rows WHERE embedding IS NOT NULL) AS n"
    ).fetchone()
    return bool(row and int(row["n"]))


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


def _sync_turns(project: Project, store: Store, handle: str, *, force: bool) -> None:
    meta_key = f"hist_sig:{handle}"
    try:
        path = turn_path(project, handle)
        sig = _stat_sig(path)
        if not force and store.get_meta(meta_key) == sig:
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
            "SELECT rowid, turn, part, embed_hash FROM history_turns WHERE session=?",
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
            else:
                store.conn.execute(
                    "UPDATE history_turns SET ts=?, speaker=?, text=? WHERE rowid=?",
                    (ts, speaker, text, rowid),
                )
        _set_turn_fts(store, rowid, text)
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
        digest = data.get("digest") if isinstance(data, dict) else None
        if not isinstance(digest, dict):
            digest = data if isinstance(data, dict) else {}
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


def _embed_missing(project: Project, store: Store) -> tuple[int, str]:
    from .embed import embed_texts

    embedded = 0
    warning = ""
    rows = store.conn.execute(
        "SELECT rowid, text FROM history_turns "
        "WHERE speaker != 'tool' AND embedding IS NULL ORDER BY rowid"
    ).fetchall()
    for start in range(0, len(rows), EMBED_BATCH):
        batch = rows[start : start + EMBED_BATCH]
        try:
            matrix = embed_texts(project, [row["text"] for row in batch])
            if len(matrix) != len(batch):
                raise ValueError(
                    f"the embedding service returned {len(matrix)} vectors "
                    f"for {len(batch)} texts"
                )
        except Exception as exc:  # noqa: BLE001 - keyword search must survive
            warning = (
                "History turn vectors could not be built "
                f"({exc}); keyword search still works and `rai refresh` "
                "will try again."
            )
            break
        for row, vector in zip(batch, matrix, strict=True):
            blob = np.asarray(vector, dtype=np.float32).tobytes()
            rowid = int(row["rowid"])
            store.conn.execute(
                "UPDATE history_turns SET embedding=? WHERE rowid=?", (blob, rowid)
            )
            if store.has_vec:
                store.conn.execute(
                    "DELETE FROM history_turns_vec WHERE rowid=?", (rowid,)
                )
                store.conn.execute(
                    "INSERT INTO history_turns_vec(rowid, embedding) VALUES(?, ?)",
                    (rowid, blob),
                )
            embedded += 1
    if embedded:
        _set_history_meta(store, project)

    digest_rows = store.conn.execute(
        "SELECT rowid, text FROM history_digest_rows WHERE embedding IS NULL "
        "ORDER BY rowid"
    ).fetchall()
    digest_embedded = 0
    for start in range(0, len(digest_rows), EMBED_BATCH):
        batch = digest_rows[start : start + EMBED_BATCH]
        try:
            matrix = embed_texts(project, [row["text"] for row in batch])
            if len(matrix) != len(batch):
                raise ValueError(
                    f"the embedding service returned {len(matrix)} vectors "
                    f"for {len(batch)} texts"
                )
        except Exception as exc:  # noqa: BLE001 - keyword search must survive
            if not warning:
                warning = (
                    "History digest vectors could not be built "
                    f"({exc}); keyword search still works and `rai refresh` "
                    "will try again."
                )
            break
        for row, vector in zip(batch, matrix, strict=True):
            blob = np.asarray(vector, dtype=np.float32).tobytes()
            rowid = int(row["rowid"])
            store.conn.execute(
                "UPDATE history_digest_rows SET embedding=? WHERE rowid=?",
                (blob, rowid),
            )
            if store.has_vec:
                store.conn.execute(
                    "DELETE FROM history_digest_vec WHERE rowid=?", (rowid,)
                )
                store.conn.execute(
                    "INSERT INTO history_digest_vec(rowid, embedding) VALUES(?, ?)",
                    (rowid, blob),
                )
            digest_embedded += 1
    if digest_embedded:
        _set_history_meta(store, project)
    return embedded + digest_embedded, warning


def sync_history_index(
    project: Project, store: Store | None = None, *, embed: bool
) -> dict[str, Any]:
    """Bring the derived history index in line with the ledger.

    Only turn files whose size or mtime changed are read, plus sessions named in
    `forgotten.jsonl`. Embedding failures are reported, never raised.
    """
    owns = store is None
    active = store or Store(project)
    warning = ""
    try:
        if _embedding_mismatch(active, project) and _has_vectors(active):
            _reset_vectors(project, active)
        forgotten = _forgotten_sessions(project)
        try:
            handles = session_index(project)
        except (OSError, ValueError) as exc:
            log.warning("Could not read the history session index: %s", exc)
            handles = {}
            warning = f"The history index could not be fully updated: {exc}"
        for handle in handles:
            _sync_turns(project, active, handle, force=handle in forgotten)
        _sync_digests(project, active)
        embedded = 0
        if embed:
            embedded, embed_warning = _embed_missing(project, active)
            warning = warning or embed_warning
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


def history_index_problem(project: Project) -> str:
    store = Store(project)
    try:
        mismatch = _embedding_mismatch(store, project)
        row = store.conn.execute(
            "SELECT count(*) AS n FROM history_turns "
            "WHERE speaker != 'tool' AND embedding IS NULL"
        ).fetchone()
        missing = int(row["n"]) if row else 0
        messages = [message for message in (mismatch,) if message]
        if missing:
            messages.append(
                f"History search index is missing vectors for {missing} turn "
                "part(s); run `rai refresh`."
            )
        return " ".join(messages)
    finally:
        store.close()
