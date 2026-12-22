"""The project index: one SQLite file at ``<project>/.rai/library.db``.

Full text lives in ``blocks`` (reading order, with locations). ``chunks`` group
blocks for retrieval and carry both an FTS5 row and a vector. Vectors are also
kept as plain BLOBs so search still works if sqlite-vec is unavailable.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np

from .config import Project, parse_ref
from .llm import prompt_current

# sqlite-vec refuses a nearest-neighbour `k` above this ("k value in knn query too
# large"), so every vec0 query clamps to it.
VEC_K_MAX = 4096
METADATA_ONLY = "metadata_only"


def is_metadata_only(source: Any) -> bool:
    """A source rai holds only as a bibliographic record, with no text."""
    try:
        return str(source["status"] or "") == METADATA_ONLY
    except (KeyError, IndexError, TypeError):
        return False


def held_without_text(cite_key: str) -> str:
    return f"{cite_key} is held without text (no attachment in Zotero)"


def read_unavailable_message(cite_key: str) -> str:
    return (
        f"{held_without_text(cite_key)}. rai cannot read or quote it. Ask the writer, "
        "use their Zotero notes (`read_annotations`), or suggest attaching a PDF or "
        "EPUB in Zotero and running `rai refresh`."
    )


SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
  id INTEGER PRIMARY KEY,
  key TEXT UNIQUE,               -- zotero:<itemKey> or local:<relative path>
  title TEXT, authors TEXT, year TEXT, kind TEXT,
  cite_key TEXT, doi TEXT, url TEXT,
  file_path TEXT, file_sha256 TEXT,
  tags TEXT, collections TEXT,
  status TEXT, status_detail TEXT,
  ingested_at TEXT,
  role TEXT                      -- primary | secondary | theory | writer_notes
);
CREATE INDEX IF NOT EXISTS sources_cite_key ON sources(cite_key);

-- Every identifier a source is known by, in refs.ref_key form.
CREATE TABLE IF NOT EXISTS source_identifiers (
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  ident TEXT NOT NULL,
  PRIMARY KEY (source_id, ident)
);
CREATE INDEX IF NOT EXISTS source_identifiers_ident ON source_identifiers(ident);

-- The writer's own reading trail, read from Zotero: highlights, margin comments
-- and notes. Derived and rebuildable, so it lives here and not in the ledger.
CREATE TABLE IF NOT EXISTS writer_annotations (
  id INTEGER PRIMARY KEY,
  source_id INTEGER REFERENCES sources(id) ON DELETE CASCADE,
  zotero_key TEXT UNIQUE,
  kind TEXT,                -- highlight | underline | note | child_note
  text TEXT, comment TEXT, page_label TEXT, color TEXT, tags TEXT,
  modified TEXT,
  loc TEXT,                 -- location in rai's blocks, when it could be resolved
  block_seq INTEGER
);
CREATE INDEX IF NOT EXISTS writer_annotations_source
  ON writer_annotations(source_id, block_seq);
-- Footnote and bibliography entries parsed out of each source, and what they
-- match in the library. Derived and rebuildable.
CREATE TABLE IF NOT EXISTS references_out (
  id INTEGER PRIMARY KEY,
  source_id INTEGER REFERENCES sources(id) ON DELETE CASCADE,
  block_seq INTEGER, loc TEXT, raw TEXT, year TEXT, doi TEXT,
  matched_source_id INTEGER, matched_candidate TEXT, score REAL
);
CREATE INDEX IF NOT EXISTS references_out_source ON references_out(source_id);
CREATE INDEX IF NOT EXISTS references_out_matched ON references_out(matched_source_id);
CREATE VIRTUAL TABLE IF NOT EXISTS writer_annotations_fts USING fts5(
  text, comment, tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS blocks (
  id INTEGER PRIMARY KEY,
  source_id INTEGER REFERENCES sources(id) ON DELETE CASCADE,
  seq INTEGER,
  kind TEXT,
  heading_path TEXT,
  text TEXT,
  page_index INTEGER,
  page_label TEXT,
  chapter INTEGER,
  para INTEGER,
  anchor TEXT
);
CREATE INDEX IF NOT EXISTS blocks_source_seq ON blocks(source_id, seq);

CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  source_id INTEGER REFERENCES sources(id) ON DELETE CASCADE,
  kind TEXT DEFAULT 'text',
  first_block INTEGER, last_block INTEGER,
  heading_path TEXT, text TEXT,
  loc_label TEXT,
  embedding BLOB
);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source_id, kind);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, heading_path, tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS units (
  source_id INTEGER REFERENCES sources(id) ON DELETE CASCADE,
  unit_no INTEGER, first_block INTEGER, last_block INTEGER,
  title TEXT, output_json TEXT, prompt_version TEXT, model TEXT,
  PRIMARY KEY (source_id, unit_no)
);

CREATE TABLE IF NOT EXISTS notes (
  path TEXT PRIMARY KEY,
  kind TEXT,
  input_hashes TEXT,
  model TEXT, prompt_version TEXT, generated_at TEXT
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- Conversation history lives in .rai/ledger/history/. These tables are only a
-- derived, rebuildable index over it.
CREATE TABLE IF NOT EXISTS history_turns (
  rowid INTEGER PRIMARY KEY,
  session TEXT NOT NULL,          -- S14
  turn INTEGER NOT NULL,
  part INTEGER NOT NULL DEFAULT 0,  -- long turns are split into parts
  ts TEXT NOT NULL,
  speaker TEXT NOT NULL,
  text TEXT NOT NULL,
  embed_hash TEXT NOT NULL,
  embedding BLOB,
  UNIQUE(session, turn, part)
);
CREATE INDEX IF NOT EXISTS history_turns_ts ON history_turns(ts);
CREATE VIRTUAL TABLE IF NOT EXISTS history_turns_fts USING fts5(
  text, tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS history_digest_rows (
  rowid INTEGER PRIMARY KEY,
  key TEXT UNIQUE NOT NULL,       -- "S14"
  text TEXT NOT NULL,
  embed_hash TEXT NOT NULL,
  embedding BLOB
);
CREATE VIRTUAL TABLE IF NOT EXISTS history_digest_fts USING fts5(
  text, tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS history_links (
  record_id TEXT NOT NULL,        -- D4, O12, C3, reading:<source_key>
  event_ts TEXT NOT NULL,
  session TEXT NOT NULL,
  turn INTEGER NOT NULL,
  PRIMARY KEY (record_id, event_ts)
);
"""


def now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def read_input_hashes(note: Any) -> dict[str, str]:
    """Parse a note's recorded input hashes, tolerating a missing/bad record."""
    try:
        value = json.loads((note["input_hashes"] if note else "") or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _load_vec(conn: sqlite3.Connection) -> bool:
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return True
    except Exception:  # noqa: BLE001 - fall back to NumPy search
        return False


class Store:
    """Thin wrapper around the project's SQLite index."""

    def __init__(self, project: Project, dims: int | None = None) -> None:
        self.project = project
        project.state_dir.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(project.db_path, timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA busy_timeout = 30000")
        self.has_vec = _load_vec(self.conn)
        self.dims = dims or project.models.embedding_dims
        self.conn.executescript(SCHEMA)
        if self.has_vec:
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec "
                f"USING vec0(embedding float[{self.dims}])"
            )
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS history_turns_vec "
                f"USING vec0(embedding float[{self.dims}])"
            )
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS history_digest_vec "
                f"USING vec0(embedding float[{self.dims}])"
            )
        self.conn.commit()
        self._sections_cache: dict[int, tuple[tuple[int, int | None], Any]] = {}

    def close(self) -> None:
        self.conn.close()

    # Meta --------------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        # Opening a Store sets the schema version every time. Writing the same
        # value again still dirties the database, which makes anything keyed on
        # the file's state (the ledger replay caches) think it changed.
        if self.get_meta(key) == value:
            return
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def _set_embedding_meta(self, ref: str, dims: int, doc_template: str) -> None:
        parsed = parse_ref(ref, field="[models] embedding")
        self.set_meta("embed_ref", str(parsed))
        self.set_meta("embed_dims", str(dims))
        self.set_meta("embed_doc_template", doc_template)
        self.conn.commit()
        self._sections_cache: dict[int, tuple[tuple[int, int | None], Any]] = {}

    def embedding_settings_differ(
        self, prefix: str, ref: str, dims: int, doc_template: str
    ) -> str:
        """Describe how vectors recorded under `prefix` differ from the settings."""
        stored_ref = self.get_meta(f"{prefix}_ref")
        if stored_ref is None:
            return ""
        parsed = parse_ref(ref, field="[models] embedding")
        stored_dims = self.get_meta(f"{prefix}_dims")
        stored_template = self.get_meta(f"{prefix}_doc_template")
        if (
            stored_ref == str(parsed)
            and int(stored_dims or 0) == dims
            and stored_template == doc_template
        ):
            return ""
        return (
            f"Vectors were made with {stored_ref} ({stored_dims} dims, document "
            f"template {stored_template!r}) but the settings now say {parsed} "
            f"({dims} dims, {doc_template!r}). Run `rai reembed`."
        )

    def embedding_mismatch(
        self, ref: str, dims: int, doc_template: str = "{text}"
    ) -> str:
        """Return a description of an embedding mismatch, without changing meta."""
        if self.conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is None:
            return ""
        return self.embedding_settings_differ("embed", ref, dims, doc_template)

    def check_embedding_model(
        self, ref: str, dims: int, doc_template: str = "{text}"
    ) -> None:
        """Refuse to mix vectors made with different embedding setups."""
        parsed = parse_ref(ref, field="[models] embedding")
        if self.conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is None:
            self._set_embedding_meta(str(parsed), dims, doc_template)
            return
        problem = self.embedding_mismatch(ref, dims, doc_template)
        if problem:
            raise RuntimeError(problem)

    # Sources -----------------------------------------------------------------
    def source_by_key(self, key: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM sources WHERE key=?", (key,)).fetchone()

    def source(self, ref: str | int) -> sqlite3.Row | None:
        """Find a source by numeric id, cite key or stored key."""
        if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
            return self.conn.execute(
                "SELECT * FROM sources WHERE id=?", (int(ref),)
            ).fetchone()
        row = self.conn.execute(
            "SELECT * FROM sources WHERE cite_key=?", (ref,)
        ).fetchone()
        return row or self.source_by_key(str(ref))

    def sources(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM sources ORDER BY cite_key, title"))

    def source_by_doi_or_url(
        self,
        doi: str = "",
        url: str = "",
        *,
        include_writer_notes: bool = False,
    ) -> sqlite3.Row | None:
        role_filter = (
            "" if include_writer_notes else " AND coalesce(role, '') != 'writer_notes'"
        )
        if doi:
            row = self.conn.execute(
                "SELECT * FROM sources WHERE lower(doi)=lower(?)" + role_filter,
                (doi,),
            ).fetchone()
            if row:
                return row
        if url:
            return self.conn.execute(
                "SELECT * FROM sources WHERE url=?" + role_filter, (url,)
            ).fetchone()
        return None

    def set_source_identifiers(self, source_key: str, idents: list[str]) -> None:
        row = self.source_by_key(source_key)
        if row is None:
            return
        with self.conn:
            self.conn.execute(
                "DELETE FROM source_identifiers WHERE source_id=?", (row["id"],)
            )
            self.conn.executemany(
                "INSERT OR IGNORE INTO source_identifiers(source_id, ident) "
                "VALUES (?, ?)",
                [(row["id"], i) for i in dict.fromkeys(idents) if i],
            )

    def source_identifiers(self) -> dict[int, list[str]]:
        out: dict[int, list[str]] = {}
        for r in self.conn.execute("SELECT source_id, ident FROM source_identifiers"):
            out.setdefault(int(r["source_id"]), []).append(str(r["ident"]))
        return out

    # The writer's annotations -----------------------------------------------
    def replace_annotations(
        self, source_id: int, rows: Sequence[dict[str, Any]]
    ) -> int:
        """Make the stored annotations of a source exactly ``rows``."""
        keep = {r["zotero_key"] for r in rows}
        with self.conn:
            for old in self.conn.execute(
                "SELECT id, zotero_key FROM writer_annotations WHERE source_id=?",
                (source_id,),
            ).fetchall():
                if old["zotero_key"] not in keep:
                    self.conn.execute(
                        "DELETE FROM writer_annotations_fts WHERE rowid=?", (old["id"],)
                    )
                    self.conn.execute(
                        "DELETE FROM writer_annotations WHERE id=?", (old["id"],)
                    )
            for r in rows:
                existing = self.conn.execute(
                    "SELECT id FROM writer_annotations WHERE zotero_key=?",
                    (r["zotero_key"],),
                ).fetchone()
                values = (
                    source_id,
                    r["kind"],
                    r.get("text", ""),
                    r.get("comment", ""),
                    r.get("page_label", ""),
                    r.get("color", ""),
                    json.dumps(r.get("tags", [])),
                    r.get("modified", ""),
                    r.get("loc", ""),
                    r.get("block_seq"),
                )
                if existing:
                    rowid = existing["id"]
                    self.conn.execute(
                        "UPDATE writer_annotations SET source_id=?, kind=?, text=?, "
                        "comment=?, page_label=?, color=?, tags=?, modified=?, loc=?, "
                        "block_seq=? WHERE id=?",
                        (*values, rowid),
                    )
                    self.conn.execute(
                        "DELETE FROM writer_annotations_fts WHERE rowid=?", (rowid,)
                    )
                else:
                    rowid = int(
                        self.conn.execute(
                            "INSERT INTO writer_annotations(source_id, kind, text, "
                            "comment, page_label, color, tags, modified, loc, "
                            "block_seq, zotero_key) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                            (*values, r["zotero_key"]),
                        ).lastrowid
                    )
                self.conn.execute(
                    "INSERT INTO writer_annotations_fts(rowid, text, comment) "
                    "VALUES(?,?,?)",
                    (rowid, r.get("text", ""), r.get("comment", "")),
                )
        return len(rows)

    def annotations(self, source_id: int | None = None) -> list[sqlite3.Row]:
        sql = (
            "SELECT a.*, s.cite_key, s.key AS source_key FROM writer_annotations a "
            "JOIN sources s ON s.id = a.source_id"
        )
        args: tuple[Any, ...] = ()
        if source_id is not None:
            sql += " WHERE a.source_id=?"
            args = (source_id,)
        return list(
            self.conn.execute(sql + " ORDER BY a.source_id, a.block_seq, a.id", args)
        )

    def delete_source(self, source_id: int, *, remove_notes: bool = True) -> None:
        for row in self.conn.execute(
            "SELECT id FROM writer_annotations WHERE source_id=?", (source_id,)
        ).fetchall():
            self.conn.execute(
                "DELETE FROM writer_annotations_fts WHERE rowid=?", (row["id"],)
            )
        source = self.source(source_id)
        chunk_ids = [
            r["id"]
            for r in self.conn.execute(
                "SELECT id FROM chunks WHERE source_id=?", (source_id,)
            )
        ]
        self._delete_chunk_index(chunk_ids)
        if remove_notes and source is not None and source["cite_key"]:
            from .cards import (
                card_json_path,
                card_path,
                project_note_json_path,
                project_note_path,
            )

            card_md = card_path(self.project, source["cite_key"])
            card_js = card_json_path(self.project, source["cite_key"])
            for path in (
                card_md,
                card_md.with_suffix(".prev.md"),
                project_note_path(self.project, source["cite_key"]),
                card_js,
                card_js.with_suffix(".prev.json"),
                project_note_json_path(self.project, source["cite_key"]),
            ):
                path.unlink(missing_ok=True)
                self.conn.execute(
                    "DELETE FROM notes WHERE path=?", (self.project.rel(path),)
                )
        self.conn.execute(
            "DELETE FROM source_identifiers WHERE source_id=?", (source_id,)
        )
        self.conn.execute("DELETE FROM sources WHERE id=?", (source_id,))
        self._sections_cache.pop(source_id, None)

    def _delete_chunk_index(self, chunk_ids: Sequence[int]) -> None:
        for cid in chunk_ids:
            self.conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (cid,))
            if self.has_vec:
                self.conn.execute("DELETE FROM chunks_vec WHERE rowid=?", (cid,))

    def set_source_role(self, key: str, role: str | None) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE sources SET role=? WHERE key=?", (role or None, key)
            )

    def write_source(
        self,
        meta: dict[str, Any],
        blocks: Sequence[dict[str, Any]],
        chunks: Sequence[dict[str, Any]],
        vectors: np.ndarray,
    ) -> int:
        """Replace a source and everything derived from its text, atomically."""
        with self.conn:
            existing = self.source_by_key(meta["key"])
            if existing:
                # Replacing the text is not a deletion: keep the cards and
                # notes on disk until the source is rebuilt or actually removed.
                self.delete_source(existing["id"], remove_notes=False)
            cur = self.conn.execute(
                "INSERT INTO sources(key, title, authors, year, kind, cite_key, doi, "
                "url, file_path, file_sha256, tags, collections, status, "
                "status_detail, ingested_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    meta["key"],
                    meta.get("title", ""),
                    json.dumps(meta.get("authors", [])),
                    meta.get("year", ""),
                    meta.get("kind", ""),
                    meta.get("cite_key", ""),
                    meta.get("doi", ""),
                    meta.get("url", ""),
                    meta.get("file_path", ""),
                    meta.get("file_sha256", ""),
                    json.dumps(meta.get("tags", [])),
                    json.dumps(meta.get("collections", [])),
                    meta.get("status", "ok"),
                    meta.get("status_detail", ""),
                    now(),
                ),
            )
            source_id = int(cur.lastrowid)
            self.conn.executemany(
                "INSERT INTO blocks(source_id, seq, kind, heading_path, text, "
                "page_index, page_label, chapter, para, anchor) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        source_id,
                        b["seq"],
                        b.get("kind", "paragraph"),
                        b.get("heading_path", ""),
                        b["text"],
                        b.get("page_index"),
                        b.get("page_label"),
                        b.get("chapter"),
                        b.get("para"),
                        b.get("anchor"),
                    )
                    for b in blocks
                ],
            )
            self._insert_chunks(source_id, chunks, vectors, kind="text")
        self._sections_cache.clear()
        return source_id

    def _insert_chunks(
        self,
        source_id: int,
        chunks: Sequence[dict[str, Any]],
        vectors: np.ndarray,
        kind: str,
    ) -> None:
        for chunk, vec in zip(chunks, vectors, strict=True):
            blob = np.asarray(vec, dtype=np.float32).tobytes()
            cur = self.conn.execute(
                "INSERT INTO chunks(source_id, kind, first_block, last_block, "
                "heading_path, text, loc_label, embedding) VALUES(?,?,?,?,?,?,?,?)",
                (
                    source_id,
                    kind,
                    chunk.get("first_block"),
                    chunk.get("last_block"),
                    chunk.get("heading_path", ""),
                    chunk["text"],
                    chunk.get("loc_label", ""),
                    blob,
                ),
            )
            cid = int(cur.lastrowid)
            self.conn.execute(
                "INSERT INTO chunks_fts(rowid, text, heading_path) VALUES(?,?,?)",
                (cid, chunk["text"], chunk.get("heading_path", "")),
            )
            if self.has_vec:
                self.conn.execute(
                    "INSERT INTO chunks_vec(rowid, embedding) VALUES(?, ?)",
                    (cid, blob),
                )

    def replace_card_chunks(
        self,
        source_id: int,
        chunks: Sequence[dict[str, Any]],
        vectors: np.ndarray,
    ) -> None:
        with self.conn:
            self._delete_card_chunks(source_id)
            self._insert_chunks(source_id, chunks, vectors, kind="card")

    def _delete_card_chunks(self, source_id: int) -> None:
        ids = [
            r["id"]
            for r in self.conn.execute(
                "SELECT id FROM chunks WHERE source_id=? AND kind='card'",
                (source_id,),
            )
        ]
        self._delete_chunk_index(ids)
        self.conn.execute(
            "DELETE FROM chunks WHERE source_id=? AND kind='card'", (source_id,)
        )

    def remove_card_chunks(self, source_id: int) -> None:
        """Forget a source's card from search (its text stays searchable)."""
        with self.conn:
            self._delete_card_chunks(source_id)

    def forget_notes(self, paths: Sequence[str]) -> None:
        """Drop the build records of generated notes that no longer exist."""
        with self.conn:
            for path in paths:
                self.conn.execute("DELETE FROM notes WHERE path=?", (path,))

    def replace_vector(self, chunk_id: int, vec: np.ndarray) -> None:
        blob = np.asarray(vec, dtype=np.float32).tobytes()
        self.conn.execute("UPDATE chunks SET embedding=? WHERE id=?", (blob, chunk_id))
        if self.has_vec:
            self.conn.execute("DELETE FROM chunks_vec WHERE rowid=?", (chunk_id,))
            self.conn.execute(
                "INSERT INTO chunks_vec(rowid, embedding) VALUES(?, ?)",
                (chunk_id, blob),
            )

    # Blocks ------------------------------------------------------------------
    def blocks(
        self, source_id: int, first: int | None = None, last: int | None = None
    ) -> list[sqlite3.Row]:
        sql = "SELECT * FROM blocks WHERE source_id=?"
        args: list[Any] = [source_id]
        if first is not None:
            sql += " AND seq>=?"
            args.append(first)
        if last is not None:
            sql += " AND seq<=?"
            args.append(last)
        return list(self.conn.execute(sql + " ORDER BY seq", args))

    # Notes -------------------------------------------------------------------
    def record_note(
        self,
        path: str,
        kind: str,
        input_hashes: dict[str, str],
        model: str,
        prompt_version: str,
    ) -> None:
        self.conn.execute(
            "INSERT INTO notes(path, kind, input_hashes, model, prompt_version, "
            "generated_at) VALUES(?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET "
            "kind=excluded.kind, input_hashes=excluded.input_hashes, "
            "model=excluded.model, prompt_version=excluded.prompt_version, "
            "generated_at=excluded.generated_at",
            (path, kind, json.dumps(input_hashes), model, prompt_version, now()),
        )
        self.conn.commit()
        self._sections_cache: dict[int, tuple[tuple[int, int | None], Any]] = {}

    def note(self, path: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM notes WHERE path=?", (path,)).fetchone()

    def note_prompt_current(self, path: str, kind: str) -> bool:
        """Whether the note at path was built with the current prompts.

        ``kind`` names the artefact (a key of ``llm.ARTEFACT_PROMPTS``), so only
        a change to the prompts that artefact uses makes it stale.

        A note with no record is treated as stale: it cannot be shown to have
        been built from the current prompts.
        """
        note = self.note(path)
        return note is not None and prompt_current(note["prompt_version"], kind)

    def notes(self, kind: str | None = None) -> list[sqlite3.Row]:
        if kind:
            return list(self.conn.execute("SELECT * FROM notes WHERE kind=?", (kind,)))
        return list(self.conn.execute("SELECT * FROM notes"))


def authors_list(row: sqlite3.Row) -> list[str]:
    try:
        return list(json.loads(row["authors"] or "[]"))
    except (TypeError, json.JSONDecodeError):
        return []


def _field(block: sqlite3.Row | dict[str, Any], key: str) -> Any:
    try:
        return block[key]
    except (KeyError, IndexError):
        return None


def heading_path_label(path: str) -> str:
    """Normalise a heading path for display and location matching."""
    return " > ".join(
        part.strip() for part in (path or "").split(" > ") if part.strip()
    )


def loc_label(blocks: Iterable[sqlite3.Row | dict[str, Any]]) -> str:
    """Human-readable location for a run of blocks, used in citations."""
    items = list(blocks)
    if not items:
        return ""
    labels = [_field(b, "page_label") for b in items if _field(b, "page_label")]
    if labels:
        first, last = labels[0], labels[-1]
        return f"p. {first}" if first == last else f"pp. {first}-{last}"
    chapters = {_field(b, "chapter") for b in items if _field(b, "chapter") is not None}
    if chapters:
        if len(chapters) > 1:
            seqs = [
                int(_field(b, "seq")) for b in items if _field(b, "seq") is not None
            ]
            if seqs:
                first, last = min(seqs), max(seqs)
                return f"seq:{first}" if first == last else f"seq:{first}-{last}"
        ch = _field(items[0], "chapter")
        if ch is None:
            ch = next(
                _field(b, "chapter") for b in items if _field(b, "chapter") is not None
            )
        same_chapter = [b for b in items if _field(b, "chapter") == ch]
        scope = ""
        for b in same_chapter:
            label = heading_path_label(str(_field(b, "heading_path") or ""))
            if label:
                scope = label
                break
        seqs = [
            int(_field(b, "seq")) for b in same_chapter if _field(b, "seq") is not None
        ]
        if not scope:
            # An internal spine chapter number is not a canonical location;
            # emit an exact seq range that always round-trips.
            if seqs:
                first, last = min(seqs), max(seqs)
                return f"seq:{first}" if first == last else f"seq:{first}-{last}"
            return f"ch. {ch}"
        if len(scope.encode("utf-8")) > 80 and seqs:
            first, last = min(seqs), max(seqs)
            return f"seq:{first}" if first == last else f"seq:{first}-{last}"
        paras = [
            int(_field(b, "para"))
            for b in same_chapter
            if _field(b, "para") is not None
        ]
        if paras:
            lo, hi = min(paras), max(paras)
            span = f"para {lo}" if lo == hi else f"paras {lo}-{hi}"
            return f"{scope}, {span}"
        return scope
    paras = [_field(b, "para") for b in items if _field(b, "para") is not None]
    if paras:
        lo, hi = min(int(p) for p in paras), max(int(p) for p in paras)
        return f"para {lo}" if lo == hi else f"paras {lo}-{hi}"
    anchors = [_field(b, "anchor") for b in items if _field(b, "anchor")]
    return f"section '{anchors[0]}'" if anchors else ""


def citation(row: sqlite3.Row, loc: str) -> str:
    key = row["cite_key"] or f"src{row['id']}"
    return f"[@{key}, {loc}]" if loc else f"[@{key}]"
