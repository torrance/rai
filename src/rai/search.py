"""Hybrid search (vectors + BM25 merged by reciprocal rank fusion)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .embed import embed_query
from .store import VEC_K_MAX, Store, authors_list, citation

RRF_K = 60
CANDIDATES = 50
SEARCH_DEGRADED = (
    "Meaning-based search is unavailable (embedding service unreachable); these "
    "are keyword matches only."
)


def fts_query(query: str) -> str:
    terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
    return " OR ".join(f'"{t}"' for t in terms)


def _vector_hits(
    store: Store,
    qvec: np.ndarray,
    kind: str,
    source_ids: list[int] | None = None,
    pool: int | None = CANDIDATES,
    exact: bool = False,
) -> list[int]:
    blob = np.asarray(qvec, dtype=np.float32).tobytes()
    clause, source_args = _source_clause(source_ids)
    if store.has_vec and not exact:
        k = min((pool or CANDIDATES) * 4, VEC_K_MAX)
        rows = store.conn.execute(
            "SELECT v.rowid AS id FROM chunks_vec v JOIN chunks c ON c.id = v.rowid "
            "WHERE v.embedding MATCH ? AND k = ? AND c.kind = ?"
            + clause
            + " ORDER BY v.distance",
            (blob, k, kind, *source_args),
        ).fetchall()
        return [r["id"] for r in rows][:pool] if pool else [r["id"] for r in rows]
    rows = store.conn.execute(
        "SELECT c.id, c.embedding FROM chunks c WHERE c.kind = ?" + clause,
        (kind, *source_args),
    ).fetchall()
    if not rows:
        return []
    matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    order = np.argsort(-(matrix @ qvec))
    if pool:
        order = order[:pool]
    return [rows[i]["id"] for i in order]


def _keyword_hits(
    store: Store,
    query: str,
    kind: str,
    source_ids: list[int] | None = None,
    pool: int = CANDIDATES,
) -> list[int]:
    match = fts_query(query)
    if not match:
        return []
    clause, source_args = _source_clause(source_ids)
    rows = store.conn.execute(
        "SELECT f.rowid AS id FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
        "WHERE chunks_fts MATCH ? AND c.kind = ?"
        + clause
        + " ORDER BY bm25(chunks_fts) LIMIT ?",
        (match, kind, *source_args, pool),
    ).fetchall()
    return [r["id"] for r in rows]


def _source_clause(source_ids: list[int] | None) -> tuple[str, list[int]]:
    if not source_ids:
        return "", []
    marks = ", ".join("?" for _ in source_ids)
    return f" AND c.source_id IN ({marks})", list(source_ids)


def _resolve_sources(
    store: Store, sources: list[str] | tuple[str, ...] | None
) -> list[int]:
    if not sources:
        return []
    ids: list[int] = []
    missing: list[str] = []
    for ref in sources:
        source = store.source(ref)
        if source is None:
            missing.append(str(ref))
        elif source["id"] not in ids:
            ids.append(source["id"])
    if missing:
        joined = ", ".join(repr(ref) for ref in missing)
        raise ValueError(f"No source matches {joined}.")
    return ids


def search(
    store: Store,
    query: str,
    kind: str = "text",
    limit: int = 8,
    sources: list[str] | tuple[str, ...] | None = None,
    per_source_limit: int = 0,
) -> list[dict[str, Any]]:
    """Hybrid search, optionally inside named sources and balanced across sources.

    If the embedding service cannot be reached, or the vectors were built with
    different settings, it falls back to keyword matches alone and each hit says
    why in `degraded`.
    """
    return search_with_status(store, query, kind, limit, sources, per_source_limit)[0]


def search_with_status(
    store: Store,
    query: str,
    kind: str = "text",
    limit: int = 8,
    sources: list[str] | tuple[str, ...] | None = None,
    per_source_limit: int = 0,
    *,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], str, str]:
    """``search``, why it was degraded, and the warning to report ("" if none).

    An empty result list cannot carry a flag, so callers that report to an agent use
    this and say so even when nothing matched.
    """
    mismatch = store.embedding_mismatch(
        store.project.models.embedding,
        store.project.models.embedding_dims,
        store.project.models.document_template,
    )
    source_ids = _resolve_sources(store, sources)
    per_source_limit = max(0, per_source_limit)
    offset = max(0, int(offset or 0))
    pool = max(CANDIDATES, limit * 10) if per_source_limit else CANDIDATES
    exact = bool(source_ids) or kind == "card" or per_source_limit > 0
    vector_pool = None if per_source_limit else pool
    scores: dict[int, float] = {}
    degraded = ""
    warning = ""
    if mismatch:
        qvec = None
        degraded = mismatch
        warning = mismatch
    else:
        try:
            qvec = embed_query(store.project, query)
        except RuntimeError as exc:
            # The full-text index alone still gives useful results.
            qvec = None
            degraded = f"keyword only: {str(exc)[:160]}"
            warning = SEARCH_DEGRADED
    for hits in (
        _vector_hits(store, qvec, kind, source_ids, vector_pool, exact)
        if qvec is not None
        else [],
        _keyword_hits(store, query, kind, source_ids, pool),
    ):
        for rank, cid in enumerate(hits):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    ranked = sorted(scores, key=scores.get, reverse=True)
    results = []
    per_source: dict[int, int] = {}
    accepted = 0
    for cid in ranked:
        chunk = store.conn.execute("SELECT * FROM chunks WHERE id=?", (cid,)).fetchone()
        source_id = chunk["source_id"]
        if per_source_limit and per_source.get(source_id, 0) >= per_source_limit:
            continue
        accepted += 1
        if accepted <= offset:
            # Skipped hits still count toward per_source_limit, in rank
            # order, but build no snippet and look up no source.
            per_source[source_id] = per_source.get(source_id, 0) + 1
            continue
        source = store.source(source_id)
        words = chunk["text"].split()
        snippet = " ".join(words[:150]) + (" ..." if len(words) > 150 else "")
        results.append(
            {
                "citation": citation(source, chunk["loc_label"]),
                "source_id": source["id"],
                "cite_key": source["cite_key"],
                "title": source["title"],
                "authors": authors_list(source),
                "year": source["year"],
                "location": chunk["loc_label"],
                "first_block": chunk["first_block"],
                "last_block": chunk["last_block"],
                "heading_path": chunk["heading_path"],
                "snippet": snippet,
            }
        )
        per_source[source_id] = per_source.get(source_id, 0) + 1
        if len(results) >= limit:
            break
    if degraded:
        for hit in results:
            hit["degraded"] = degraded
    return results, degraded, warning
