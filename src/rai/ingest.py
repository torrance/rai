"""Bring sources into a project's index.

Scope comes from ``rai.toml`` (collection and/or tags). Command-line overrides
apply to one run only and never remove anything from the index.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .chunk import embedding_text, make_chunks
from .config import Project, parse_ref
from .embed import embed_texts
from .extract import EPUB_SUFFIXES, HTML_SUFFIXES, SUPPORTED, extract
from .progress import (
    format_duration,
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
from .refs import ref_key
from .store import METADATA_ONLY, Store, is_metadata_only
from .zotero import NO_ATTACHMENT, Zotero, ZoteroItem

log = logging.getLogger("rai.ingest")


@dataclass
class _IndexOutcome:
    ok: bool
    status: str
    blocks: int = 0
    chunks: int = 0
    elapsed: float = 0.0

    def describe(self) -> str:
        if self.ok and self.status in {"added", "updated"}:
            return (
                f"{self.status} ({self.blocks} blocks, {self.chunks} chunks, "
                f"{format_duration(self.elapsed)})"
            )
        return self.status


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    flagged: list[tuple[str, str, str]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    planned: list[str] = field(default_factory=list)
    renamed: list[tuple[str, str]] = field(default_factory=list)
    generated_keys: list[str] = field(default_factory=list)
    placeholder_keys: list[str] = field(default_factory=list)
    metadata_only: list[str] = field(default_factory=list)
    annotations: int = 0  # the writer's Zotero highlights and notes read
    annotation_problems: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _alpha_suffix(n: int) -> str:
    chars: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("a") + rem))
    return "".join(reversed(chars))


def _unique_cite_key(store: Store, wanted: str, own_key: str) -> str:
    candidate, n = wanted, 0
    while True:
        row = store.conn.execute(
            "SELECT key FROM sources WHERE cite_key=?", (candidate,)
        ).fetchone()
        if row is None or row["key"] == own_key:
            return candidate
        n += 1
        candidate = f"{wanted}{_alpha_suffix(n)}"


def _index_file(
    project: Project,
    store: Store,
    meta: dict[str, Any],
    path: Path,
    report: IngestReport,
    pdf_engine: str,
    say: Callable[[str], None],
    fallback_title: str = "",
) -> _IndexOutcome:
    started = time.monotonic()
    digest = sha256(path)
    existing = store.source_by_key(meta["key"])
    old_key = existing["cite_key"] if existing else ""
    label = meta.get("cite_key") or meta["key"]
    if existing and existing["file_sha256"] == digest:
        _refresh_metadata(project, store, existing, meta, report)
        report.unchanged.append(meta.get("cite_key") or label)
        return _IndexOutcome(True, "unchanged")
    progress_status(say, f"extracting {label} ({path.suffix})")
    result = extract(path, pdf_engine=pdf_engine)
    if result.status == "failed" or not result.blocks:
        report.skipped.append((label, result.detail or "no text extracted"))
        return _IndexOutcome(False, f"skipped: {result.detail or 'no text extracted'}")
    for key in ("title", "year", "url"):
        if not meta.get(key) and result.metadata.get(key):
            meta[key] = result.metadata[key]
    if not meta.get("authors") and result.metadata.get("authors"):
        meta["authors"] = result.metadata["authors"]
    meta["title"] = meta.get("title") or fallback_title or path.stem
    meta.setdefault("authors", [])
    meta.setdefault("year", "")
    meta.setdefault("url", "")
    meta.setdefault("doi", "")
    meta["cite_key"] = _unique_cite_key(store, meta["cite_key"], meta["key"])
    meta.update(
        file_path=str(path),
        file_sha256=digest,
        status=result.status,
        status_detail=result.detail,
    )
    chunks = make_chunks(
        result.blocks, project.limits.chunk_min_tokens, project.limits.chunk_max_tokens
    )
    progress_status(say, f"embedding {plural(len(chunks), 'chunk')} for {label}")
    vectors = embed_texts(project, [embedding_text(meta, c) for c in chunks])
    store.write_source(meta, result.blocks, chunks, vectors)
    if old_key and old_key != meta["cite_key"]:
        from .cards import rename_source_notes

        rename_source_notes(project, store, old_key, meta["cite_key"])
        report.renamed.append((old_key, meta["cite_key"]))
    (report.updated if existing else report.added).append(meta["cite_key"])
    if result.status != "ok":
        report.flagged.append((meta["cite_key"], result.status, result.detail))
    log.info(
        "indexed %s (%s blocks, %s chunks)", label, len(result.blocks), len(chunks)
    )
    return _IndexOutcome(
        True,
        "updated" if existing else "added",
        blocks=len(result.blocks),
        chunks=len(chunks),
        elapsed=time.monotonic() - started,
    )


META_FIELDS = ("title", "year", "kind", "doi", "url")
JSON_FIELDS = ("authors", "tags", "collections")


def _refresh_metadata(
    project: Project,
    store: Store,
    existing: Any,
    meta: dict[str, Any],
    report: IngestReport,
) -> None:
    """Pick up metadata edits in Zotero (above all citation keys) without re-reading.

    Better BibTeX may fill in or change a key after the first ingest; the card
    and project note follow it.
    """
    from .cards import rename_source_notes

    new_key = _unique_cite_key(store, meta["cite_key"], meta["key"])
    meta["cite_key"] = new_key
    updates: dict[str, Any] = {}
    for f in META_FIELDS:
        if f in meta:
            if f == "title" and not meta[f]:
                meta[f] = existing[f]
            elif meta[f] != existing[f]:
                updates[f] = meta[f]
        else:
            meta[f] = existing[f]
    for f in JSON_FIELDS:
        if f in meta and json.dumps(meta[f]) != existing[f]:
            updates[f] = json.dumps(meta[f])
    old_key = existing["cite_key"]
    if new_key != old_key:
        updates["cite_key"] = new_key
        rename_source_notes(project, store, old_key, new_key)
        report.renamed.append((old_key, new_key))
    if updates:
        sets = ", ".join(f"{k}=?" for k in updates)
        store.conn.execute(
            f"UPDATE sources SET {sets} WHERE id=?", (*updates.values(), existing["id"])
        )
        store.conn.commit()


def _index_metadata_only(
    project: Project,
    store: Store,
    meta: dict[str, Any],
    report: IngestReport,
) -> None:
    """Hold a Zotero item with no attachment as a bibliographic record."""
    existing = store.source_by_key(meta["key"])
    if existing is not None and is_metadata_only(existing):
        _refresh_metadata(project, store, existing, meta, report)
        report.unchanged.append(meta["cite_key"])
        report.metadata_only.append(meta["cite_key"])
        return
    old_key = existing["cite_key"] if existing else ""
    meta["cite_key"] = _unique_cite_key(store, meta["cite_key"], meta["key"])
    meta.update(
        file_path="",
        file_sha256="",
        status=METADATA_ONLY,
        status_detail="no attachment in Zotero",
    )
    dims = project.models.embedding_dims
    store.write_source(meta, [], [], np.zeros((0, dims), dtype=np.float32))
    if old_key and old_key != meta["cite_key"]:
        from .cards import rename_source_notes

        rename_source_notes(project, store, old_key, meta["cite_key"])
        report.renamed.append((old_key, meta["cite_key"]))
    if existing is not None:
        # It had text before and its attachment was removed in Zotero.
        report.flagged.append(
            (
                meta["cite_key"],
                METADATA_ONLY,
                "attachment removed in Zotero; text dropped",
            )
        )
        report.updated.append(meta["cite_key"])
    else:
        report.added.append(meta["cite_key"])
    report.metadata_only.append(meta["cite_key"])


def identifier_keys(meta: dict[str, Any]) -> list[str]:
    keys = [ref_key(str(meta.get("doi") or "")), ref_key(str(meta.get("url") or ""))]
    keys += ["isbn:" + code for code in meta.get("isbns") or []]
    return [k for k in keys if k]


def _zotero_meta(item: ZoteroItem) -> dict[str, Any]:
    return {
        "key": f"zotero:{item.key}",
        "title": item.title,
        "authors": item.authors,
        "year": item.year,
        "kind": item.kind,
        "cite_key": item.cite_key,
        "doi": item.doi,
        "url": item.url,
        "isbns": item.isbns,
        "tags": item.tags,
        "collections": item.collections,
    }


def ingest_zotero(
    project: Project,
    collection: str | None = None,
    tags: list[str] | None = None,
    tag_match: str | None = None,
    all_items: bool = False,
    dry_run: bool = False,
    pdf_engine: str = "docling",
    say: Callable[[str], None] = print,
) -> IngestReport:
    overridden = collection is not None or bool(tags) or all_items
    collection = project.zotero.collection if collection is None else collection
    tags = tags if tags else ([] if all_items else list(project.zotero.tags))
    tag_match = tag_match or project.zotero.tag_match
    if not collection and not tags and not all_items:
        raise ValueError(
            "No Zotero scope. Set [zotero] collection and/or tags in rai.toml, "
            "pass --tag/--collection, or use --all for the whole library."
        )
    report = IngestReport()
    zotero = Zotero(project.zotero)
    scope = ", ".join(
        part
        for part in (
            f"collection {collection!r}" if collection else "",
            f"tags {tags} ({tag_match})" if tags else "",
        )
        if part
    )
    if dry_run:
        progress_status(say, f"reading Zotero item list ({scope or 'whole library'})")
        items = zotero.items(collection=collection, tags=tags, tag_match=tag_match)
        for item in items:
            if item.file:
                status = item.file.suffix
            elif item.file_note == NO_ATTACHMENT:
                status = "metadata only"
            else:
                status = f"skip: {item.file_note}"
            report.planned.append(f"{item.cite_key}  {item.title[:60]}  [{status}]")
        return report

    progress_section(
        say,
        f"Ingesting Zotero sources ({scope or 'whole library'})...",
    )
    progress_status(say, f"reading Zotero item list ({scope or 'whole library'})")
    items = zotero.items(collection=collection, tags=tags, tag_match=tag_match)

    store = Store(project)
    try:
        store.check_embedding_model(
            project.models.embedding,
            project.models.embedding_dims,
            project.models.document_template,
        )
        total = len(items)
        seen: set[str] = set()
        for index, item in enumerate(items, start=1):
            label = item.cite_key
            progress_status(say, f"[{index}/{total}] checking {label}")
            meta = _zotero_meta(item)
            seen.add(meta["key"])
            if item.key_source == "generated":
                report.generated_keys.append(label)
            elif item.key_source == "placeholder":
                report.placeholder_keys.append(label)
            if item.file is None:
                if item.file_note == NO_ATTACHMENT:
                    try:
                        _index_metadata_only(project, store, meta, report)
                        store.set_source_identifiers(meta["key"], identifier_keys(meta))
                        store.set_source_role(
                            meta["key"], source_role(item.kind, item.tags, {})
                        )
                    except Exception as exc:  # noqa: BLE001 - report and carry on
                        log.exception("failed on %s", label)
                        report.skipped.append((label, f"error: {exc}"))
                        progress_step(
                            say,
                            index,
                            total,
                            f"{label}: skipped: error: {exc}",
                        )
                        continue
                    if project.zotero.annotations:
                        try:
                            _ingest_annotations(
                                store, zotero, item, meta["key"], report
                            )
                        except Exception as exc:  # noqa: BLE001
                            log.exception("failed annotations on %s", label)
                            report.annotation_problems.append(f"{label}: {exc}")
                    progress_step(
                        say,
                        index,
                        total,
                        f"{label}: held without text",
                    )
                    continue
                report.skipped.append((label, item.file_note))
                progress_step(
                    say,
                    index,
                    total,
                    f"{label}: skipped: {item.file_note}",
                )
                continue
            try:
                outcome = _index_file(
                    project, store, meta, item.file, report, pdf_engine, say
                )
                if outcome.ok:
                    store.set_source_identifiers(meta["key"], identifier_keys(meta))
                store.set_source_role(
                    meta["key"], source_role(item.kind, item.tags, {})
                )
            except Exception as exc:  # noqa: BLE001 - report and carry on
                log.exception("failed on %s", label)
                report.skipped.append((label, f"error: {exc}"))
                progress_step(
                    say,
                    index,
                    total,
                    f"{label}: skipped: error: {exc}",
                )
                continue
            if project.zotero.annotations:
                try:
                    _ingest_annotations(store, zotero, item, meta["key"], report)
                except Exception as exc:  # noqa: BLE001
                    log.exception("failed annotations on %s", label)
                    report.annotation_problems.append(f"{label}: {exc}")
            progress_step(
                say,
                index,
                total,
                f"{meta.get('cite_key') or label}: {outcome.describe()}",
            )

        removed: list[str] = []
        if not overridden:
            for row in store.sources():
                if row["key"].startswith("zotero:") and row["key"] not in seen:
                    store.delete_source(row["id"])
                    report.removed.append(row["cite_key"])
                    removed.append(row["cite_key"])
            store.conn.commit()
        for removed_index, key in enumerate(removed, start=1):
            progress_step(say, removed_index, len(removed), f"{key}: removed")
        _rebuild_references(project, store)
    finally:
        store.close()
    return report


def _rebuild_references(project: Project, store: Store) -> None:
    """Refresh the local citation graph; never let it fail an ingest."""
    from .references import rebuild_references

    try:
        rebuild_references(project, store)
    except Exception:  # noqa: BLE001
        log.exception("could not rebuild the references table")


def _html_text(html: str) -> str:
    from bs4 import BeautifulSoup

    text = BeautifulSoup(html or "", "html.parser").get_text("\n")
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def _annotation_rows(
    store: Store,
    source_id: int,
    annotations: list[dict],
    notes: list[dict],
    known: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The writer's annotations and notes as rows, with locations resolved.

    ``known`` holds the rows already stored for this source. Resolving a highlight
    searches the whole text for it, so an annotation Zotero reports as unchanged
    (same modification date, text and page) keeps its stored location. Stored
    rows exist only while the source's text is unchanged: replacing a source
    deletes its annotations with it, so a changed file is always resolved afresh.
    """
    known = known or {}
    from .locate import resolve_location
    from .verify import verify_quote

    rows: list[dict[str, Any]] = []
    for a in annotations:
        kind = str(a.get("annotationType", ""))
        text = str(a.get("annotationText", "") or "").strip()
        comment = str(a.get("annotationComment", "") or "").strip()
        if not text and not comment:
            continue  # an image or ink mark with nothing written
        label = str(a.get("annotationPageLabel", "") or "").strip()
        loc = f"p. {label}" if label else ""
        block_seq = None
        modified = str(a.get("dateModified", "") or "")
        old = known.get(a["key"])
        if (
            old is not None
            and modified
            and old["modified"] == modified
            and (old["text"] or "") == text
            and (old["page_label"] or "") == label
        ):
            loc, block_seq = old["loc"] or "", old["block_seq"]
        else:
            if text and kind in {"highlight", "underline"}:
                found = verify_quote(store, source_id, text, label or None)
                where = str(found.get("location") or "")
                if found.get("status") in {"exact", "near", "elsewhere"} and where:
                    loc = where
            if loc:
                try:
                    span = resolve_location(store, source_id, loc)
                except (ValueError, IndexError):
                    span = None
                block_seq = span[0] if span else None
        rows.append(
            {
                "zotero_key": a["key"],
                "kind": kind or "highlight",
                "text": text,
                "comment": comment,
                "page_label": label,
                "color": str(a.get("annotationColor", "") or ""),
                "tags": [t.get("tag", "") for t in a.get("tags", [])],
                "modified": modified,
                "loc": loc,
                "block_seq": block_seq,
            }
        )
    for n in notes:
        text = _html_text(str(n.get("note", "")))
        if not text:
            continue
        rows.append(
            {
                "zotero_key": n["key"],
                "kind": "child_note",
                "text": "",
                "comment": text,
                "tags": [t.get("tag", "") for t in n.get("tags", [])],
                "modified": str(n.get("dateModified", "") or ""),
            }
        )
    return rows


def _ingest_annotations(
    store: Store,
    zotero: Zotero,
    item: ZoteroItem,
    source_key: str,
    report: IngestReport,
) -> None:
    """Read the writer's highlights, margin comments and notes for one item.

    Done for unchanged sources too, so new annotations appear without the file
    changing, and annotations deleted in Zotero disappear here.
    """
    from .zotero import ZoteroError

    source = store.source_by_key(source_key)
    if source is None:
        return
    try:
        annotations = (
            zotero.annotations(item.attachment_key) if item.attachment_key else []
        )
        notes = zotero.child_notes(item.key)
    except ZoteroError as exc:
        report.annotation_problems.append(f"{item.cite_key}: {exc}")
        return
    known = {r["zotero_key"]: r for r in store.annotations(source["id"])}
    rows = _annotation_rows(store, source["id"], annotations, notes, known)
    report.annotations += store.replace_annotations(source["id"], rows)


def _sidecar(path: Path) -> dict[str, Any]:
    side = path.with_name(path.name + ".yaml")
    if side.exists():
        return yaml.safe_load(side.read_text(encoding="utf-8")) or {}
    return {}


# Zotero item types that are usually primary material rather than scholarship.
# A newspaper article can be either, depending on the project: tag it
# `role:primary` or `role:secondary` in Zotero to say which.
PRIMARY_ITEM_TYPES = frozenset(
    {
        "letter",
        "manuscript",
        "interview",
        "document",
        "artwork",
        "film",
        "podcast",
        "radioBroadcast",
        "tvBroadcast",
        "statute",
        "bill",
        "case",
        "hearing",
        "newspaperArticle",
    }
)


def source_role(item_type: str, tags: list[str], sidecar: dict[str, Any]) -> str:
    """What a source is to this project: primary, secondary, theory or the
    writer's own notes. The writer's own word wins: a sidecar `role:` first,
    then a Zotero tag `role:...`, and only then a guess from the item type."""
    from_sidecar = str(sidecar.get("role", "")).strip().lower()
    if from_sidecar in SOURCE_ROLES:
        return from_sidecar
    for tag in tags:
        name = tag.strip().lower()
        if name.startswith("role:") and name[5:].strip() in SOURCE_ROLES:
            return name[5:].strip()
    return "primary" if item_type in PRIMARY_ITEM_TYPES else "secondary"


# What a local source is. `writer_notes` marks the writer's own writing (their
# notes, fieldwork, drafts of ideas), which is served in their voice, not as a
# source's.
SOURCE_ROLES = ("writer_notes", "primary", "secondary", "theory")


def ingest_local(
    project: Project,
    dry_run: bool = False,
    pdf_engine: str = "docling",
    say: Callable[[str], None] = print,
) -> IngestReport:
    report = IngestReport()
    files = sorted(
        p
        for p in project.sources_local_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED
        and p.name.lower() != "readme.md"
    )
    if dry_run:
        report.planned = [project.rel(p) for p in files]
        return report
    store = Store(project)
    try:
        store.check_embedding_model(
            project.models.embedding,
            project.models.embedding_dims,
            project.models.document_template,
        )
        total = len(files)
        progress_section(
            say,
            f"Ingesting {plural(total, 'local source')} from "
            f"{project.rel(project.sources_local_dir)}...",
        )
        seen: set[str] = set()
        for index, path in enumerate(files, start=1):
            rel = project.rel(path)
            label = path.stem
            progress_status(say, f"[{index}/{total}] checking {label}")
            side = _sidecar(path)
            meta: dict[str, Any] = {
                "key": f"local:{rel}",
                "kind": side.get("kind", "note"),
                "cite_key": side.get("cite_key", f"local-{path.stem}".lower()),
                "doi": str(side.get("doi") or ""),
            }
            authors = side.get("authors", side.get("author", [])) or []
            if isinstance(authors, str):
                authors = [authors]
            title = str(side.get("title") or "").strip()
            year = str(side.get("year", side.get("date", "")) or "")[:4]
            url = str(side.get("url") or "")
            if path.suffix.lower() in (EPUB_SUFFIXES | HTML_SUFFIXES):
                if title:
                    meta["title"] = title
                if "authors" in side or "author" in side:
                    meta["authors"] = authors
                if "year" in side or "date" in side:
                    meta["year"] = year
                if "url" in side:
                    meta["url"] = url
            else:
                meta["title"] = title or path.stem
                meta["authors"] = authors
                meta["year"] = year
                meta["url"] = url
            label = meta["cite_key"]
            seen.add(meta["key"])
            role = str(side.get("role") or "").strip().lower()
            if role and role not in SOURCE_ROLES:
                msg = f"unknown role {role!r}; use one of {', '.join(SOURCE_ROLES)}"
                report.skipped.append((rel, msg))
                progress_step(say, index, total, f"{label}: skipped: {msg}")
                continue
            try:
                outcome = _index_file(
                    project,
                    store,
                    meta,
                    path,
                    report,
                    pdf_engine,
                    say,
                    fallback_title=path.stem,
                )
                if outcome.ok:
                    store.set_source_identifiers(meta["key"], identifier_keys(meta))
                store.set_source_role(meta["key"], source_role(meta["kind"], [], side))
            except Exception as exc:  # noqa: BLE001
                log.exception("failed on %s", rel)
                report.skipped.append((rel, f"error: {exc}"))
                progress_step(
                    say,
                    index,
                    total,
                    f"{label}: skipped: error: {exc}",
                )
                continue
            progress_step(
                say,
                index,
                total,
                f"{meta.get('cite_key') or label}: {outcome.describe()}",
            )
        removed: list[str] = []
        for row in store.sources():
            if row["key"].startswith("local:") and row["key"] not in seen:
                store.delete_source(row["id"])
                report.removed.append(row["cite_key"])
                removed.append(row["cite_key"])
        store.conn.commit()
        for removed_index, key in enumerate(removed, start=1):
            progress_step(say, removed_index, len(removed), f"{key}: removed")
        _rebuild_references(project, store)
    finally:
        store.close()
    return report


def reembed_library(project: Project, say: Callable[[str], None] = print) -> int:
    """Re-embed every chunk with the configured model, keeping all text."""
    store = Store(project)
    try:
        store.dims = project.models.embedding_dims
        rows = store.conn.execute(
            "SELECT c.id, c.heading_path, c.text, s.title, s.authors, s.year "
            "FROM chunks c JOIN sources s ON s.id = c.source_id ORDER BY c.id"
        ).fetchall()
        progress_section(
            say,
            f"Re-embedding {plural(len(rows), 'chunk')} "
            f"with {project.models.embedding}...",
        )
        progress_status(say, f"embedding {plural(len(rows), 'chunk')}")
        texts = [
            embedding_text(
                {
                    "title": r["title"],
                    "authors": json.loads(r["authors"] or "[]"),
                    "year": r["year"],
                },
                {"heading_path": r["heading_path"], "text": r["text"]},
            )
            for r in rows
        ]
        vectors = embed_texts(project, texts) if texts else []
        with store.conn:
            if store.has_vec:
                store.conn.execute("DROP TABLE IF EXISTS chunks_vec")
                store.conn.execute(
                    "CREATE VIRTUAL TABLE chunks_vec "
                    f"USING vec0(embedding float[{project.models.embedding_dims}])"
                )
            store.dims = project.models.embedding_dims
            for row, vec in zip(rows, vectors, strict=True):
                store.replace_vector(row["id"], vec)
            ref = parse_ref(project.models.embedding)
            store.set_meta("embed_ref", str(ref))
            store.set_meta("embed_dims", str(project.models.embedding_dims))
            store.set_meta("embed_doc_template", project.models.document_template)
        progress_step(say, 1, 1, f"{plural(len(rows), 'chunk')} embedded")
        return len(rows)
    finally:
        store.close()
