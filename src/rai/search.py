"""Hybrid search (vectors + BM25 merged by reciprocal rank fusion) and reading."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from typing import Any

import numpy as np
from rapidfuzz import fuzz

from .config import estimate_tokens
from .embed import embed_query
from .output import (
    MAX_TOOL_OUTPUT_BYTES,
    MAX_TOOL_OUTPUT_TOKENS,
    clip_tool_text,
    next_call,
)
from .store import VEC_K_MAX, Store, authors_list, citation, loc_label

log = logging.getLogger(__name__)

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


# Locations -------------------------------------------------------------------
PAGE_PREFIX = re.compile(r"^(?:pp?\.?|pages?)\s*(.+)$", re.IGNORECASE)
PAGE_TOKEN = re.compile(r"^([A-Za-z0-9]+)(?:\s*[-\u2013]\s*([A-Za-z0-9]+))?$")
BARE_PAGE_SPAN = re.compile(
    r"^[A-Za-z0-9]+(?:\s*[-\u2013]\s*[A-Za-z0-9]+)?"
    r"(?:\s*,\s*[A-Za-z0-9]+(?:\s*[-\u2013]\s*[A-Za-z0-9]+)?)*$"
)
CHAPTER_RE = re.compile(r"\bch(?:apter)?\.?\s*(\d+)(?:\D+(\d+))?", re.IGNORECASE)
CHAPTER_PARA_RANGE_RE = re.compile(
    r"ch(?:apter)?\.?\s*(\d+)\s*,?\s*(?:para(?:graph)?)s?\.?\s*"
    r"(\d+)\s*[-\u2013]\s*(\d+)",
    re.IGNORECASE,
)
SECTION_RE = re.compile(
    r"^(?:section|heading|anchor)\s*:?\s*"
    r"['\"\u2018\u2019\u201c\u201d]?(.+?)['\"\u2018\u2019\u201c\u201d]?\s*$",
    re.IGNORECASE,
)


def _heading_aliases(name: str) -> list[str]:
    """Ways a model may name a heading, most literal first."""
    base = name.strip().strip("'\"\u2018\u2019\u201c\u201d").strip()
    if not base:
        return []
    aliases = [base]
    without_directive = re.sub(
        r"^(?:chapter|ch\.?|part|section)\s+\d+[.:)]?\s+", "", base, flags=re.I
    ).strip()
    if without_directive and without_directive != base:
        aliases.append(without_directive)
    without_number = re.sub(r"^\d+[.:)]?\s+", "", base).strip()
    if without_number and without_number != base:
        aliases.append(without_number)
    for value in list(aliases):
        if ":" in value:
            aliases.extend(part.strip() for part in value.split(":") if part.strip())
    return list(dict.fromkeys(alias for alias in aliases if alias))


def _heading_span(store: Store, source_id: int, name: str) -> tuple[int, int] | None:
    aliases = _heading_aliases(name)
    if not aliases:
        return None
    rows = store.conn.execute(
        "SELECT seq, text FROM blocks WHERE source_id=? AND kind='heading' "
        "ORDER BY seq",
        (source_id,),
    ).fetchall()
    if not rows:
        return None
    lowered = [(row["seq"], str(row["text"] or "").casefold()) for row in rows]
    for alias in aliases:
        wanted = alias.casefold()
        for seq, text in lowered:
            if wanted in text:
                return seq, seq + 20
    # Models often shorten or lightly reword a long heading. Accept a unique,
    # high-confidence fuzzy match; exact/alias matches above always win. Skip
    # one- and two-word headings and aliases: a short generic title such as
    # "State" is contained in almost any long query and would match wrongly.
    for alias in aliases:
        words = re.findall(r"\w+", alias.casefold())
        if len(words) < 3:
            continue
        wanted = " ".join(words)
        scored = []
        for seq, text in lowered:
            heading_words = re.findall(r"\w+", text)
            if len(heading_words) < 3:
                continue
            scored.append((fuzz.token_set_ratio(wanted, text), seq))
        scored.sort(reverse=True)
        if scored and scored[0][0] >= 92:
            best_score = scored[0][0]
            best = [seq for score, seq in scored if score == best_score]
            if len(best) == 1:
                return best[0], best[0] + 20
    return None


def _page_parts(loc: str) -> list[tuple[str, str]] | None:
    # Models often add a sentence-ending period or a parenthetical gloss.
    loc = loc.strip()
    loc = re.sub(r"[.,;:]+$", "", loc).strip()
    loc = re.sub(r"\s*\([^)]*\)\s*$", "", loc).strip()
    match = PAGE_PREFIX.match(loc)
    if match:
        body = match.group(1)
    elif BARE_PAGE_SPAN.match(loc):
        body = loc
    else:
        return None
    parts = []
    for piece in re.split(r"\s*,\s*|\s+(?:and|&)\s+", body.strip()):
        token = PAGE_TOKEN.match(piece.strip())
        if token is None:
            return None
        parts.append((token.group(1), token.group(2) or token.group(1)))
    return parts or None


def _page_index_bounds(
    store: Store,
    source_id: int,
    label: str,
    *,
    start: bool,
    allow_fallback: bool = True,
) -> tuple[int, int] | None:
    """Page indexes carrying ``label``; when it has no blocks, use its neighbours."""
    conn = store.conn
    row = conn.execute(
        "SELECT min(page_index) a, max(page_index) b FROM blocks "
        "WHERE source_id=? AND page_label IS NOT NULL "
        "AND lower(page_label)=lower(?)",
        (source_id, label),
    ).fetchone()
    if row and row["a"] is not None:
        return row["a"], row["b"]
    if not allow_fallback or not label.isdigit():
        return None
    # A citation can name a page with no text blocks (e.g. a full-page figure).
    # Only bridge a small gap; never snap p. 0 or pp. 79-999 to the book's edge.
    target = int(label)
    rows = conn.execute(
        "SELECT DISTINCT page_index, page_label FROM blocks "
        "WHERE source_id=? AND page_index IS NOT NULL",
        (source_id,),
    ).fetchall()
    numeric = [
        (r["page_index"], int(r["page_label"]))
        for r in rows
        if r["page_label"] and r["page_label"].isdigit()
    ]
    if not numeric:
        return None
    numbers = [number for _, number in numeric]
    if target < min(numbers) or target > max(numbers):
        return None
    candidates = [
        index
        for index, number in numeric
        if abs(number - target) <= 2
        and (number >= target if start else number <= target)
    ]
    if not candidates:
        return None
    index = min(candidates) if start else max(candidates)
    return index, index


def _page_part_range(
    store: Store, source_id: int, first_label: str, last_label: str
) -> tuple[int, int, int, int] | None:
    """(first page, last page, first seq, last seq) for one page interval."""
    conn = store.conn
    if first_label == last_label:
        first = _page_index_bounds(
            store, source_id, first_label, start=True, allow_fallback=False
        )
        if first is None:
            return None
        last = first
    else:
        first = _page_index_bounds(
            store, source_id, first_label, start=True, allow_fallback=True
        )
        last = _page_index_bounds(
            store, source_id, last_label, start=False, allow_fallback=True
        )
        if first is None or last is None or last[1] < first[0]:
            return None
    a = conn.execute(
        "SELECT min(seq) s FROM blocks WHERE source_id=? AND page_index=?",
        (source_id, first[0]),
    ).fetchone()
    b = conn.execute(
        "SELECT max(seq) s FROM blocks WHERE source_id=? "
        "AND page_index BETWEEN ? AND ?",
        (source_id, first[0], last[1]),
    ).fetchone()
    if a and a["s"] is not None and b and b["s"] is not None:
        return first[0], last[1], a["s"], b["s"]
    return None


def resolve_location_parts(
    store: Store, source_id: int, loc: str
) -> list[tuple[int, int]] | None:
    """Page intervals in a location, or None when it is not a page location."""
    parts = _page_parts(loc)
    if parts is None:
        return None
    spans = [
        (span[2], span[3])
        for first_label, last_label in parts
        if (span := _page_part_range(store, source_id, first_label, last_label))
        is not None
    ]
    return spans or None


def _page_span(store: Store, source_id: int, loc: str) -> tuple[int, int] | None:
    parts = _page_parts(loc)
    if parts is None:
        return None
    ranges = [
        span
        for first_label, last_label in parts
        if (span := _page_part_range(store, source_id, first_label, last_label))
        is not None
    ]
    if not ranges:
        return None
    ranges.sort()
    if len(ranges) == 1:
        return ranges[0][2], ranges[0][3]
    # Do not bridge a discontinuous citation from page 5 to page 310.
    if all(
        next_start - last_end <= 1
        for (_, last_end, _, _), (next_start, _, _, _) in zip(
            ranges, ranges[1:], strict=False
        )
    ):
        return ranges[0][2], ranges[-1][3]
    return ranges[0][2], ranges[0][3]


def resolve_location(store: Store, source_id: int, loc: str) -> tuple[int, int] | None:
    """Turn a location string into a (first_seq, last_seq) range of blocks."""
    loc = (loc or "").strip()
    conn = store.conn
    if loc.startswith("seq:"):
        parts = loc[4:].split("-")
        first = int(parts[0])
        return first, int(parts[1]) if len(parts) > 1 else first
    if m := SECTION_RE.match(loc):
        # A real heading can itself begin with "Section"/"Heading"/"Anchor";
        # try the full string before treating the word as a directive.
        span = _heading_span(store, source_id, loc)
        if span is None:
            span = _heading_span(store, source_id, m.group(1))
        if span is not None:
            return span
    if m := CHAPTER_PARA_RANGE_RE.search(loc):
        chapter = int(m.group(1))
        row = conn.execute(
            "SELECT min(seq) a, max(seq) b FROM blocks WHERE source_id=? "
            "AND chapter=? AND para BETWEEN ? AND ?",
            (source_id, chapter, int(m.group(2)), int(m.group(3))),
        ).fetchone()
        # Do not fall through to the single-paragraph parser: a reversed or
        # absent range must fail rather than silently return another passage.
        return (row["a"], row["b"]) if row and row["a"] is not None else None
    if m := CHAPTER_RE.search(loc):
        chapter = int(m.group(1))
        sql = (
            "SELECT min(seq) a, max(seq) b FROM blocks WHERE source_id=? AND chapter=?"
        )
        args: list[Any] = [source_id, chapter]
        if m.group(2):
            sql += " AND para=?"
            args.append(int(m.group(2)))
        row = conn.execute(sql, args).fetchone()
        if row and row["a"] is not None:
            return row["a"], row["b"]
    span = _page_span(store, source_id, loc)
    if span is not None:
        return span
    if m := re.match(r"^paras?\.?\s*(\d+)(?:\s*[-\u2013]\s*(\d+))?$", loc):
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        row = conn.execute(
            "SELECT min(seq) a, max(seq) b FROM blocks WHERE source_id=? "
            "AND para BETWEEN ? AND ?",
            (source_id, lo, hi),
        ).fetchone()
        if row and row["a"] is not None:
            return row["a"], row["b"]
    if loc:
        span = _heading_span(store, source_id, loc)
        if span is not None:
            return span
    return None


def widen(
    store: Store, source_id: int, first: int, last: int, radius: int
) -> tuple[int, int]:
    """Extend a range by ``radius`` pages (PDF) or ``radius * 3`` blocks."""
    conn = store.conn
    edge = conn.execute(
        "SELECT page_index FROM blocks WHERE source_id=? AND seq IN (?, ?)",
        (source_id, first, last),
    ).fetchall()
    pages = [r["page_index"] for r in edge if r["page_index"] is not None]
    if pages:
        row = conn.execute(
            "SELECT min(seq) a, max(seq) b FROM blocks WHERE source_id=? "
            "AND page_index BETWEEN ? AND ?",
            (source_id, min(pages) - radius, max(pages) + radius),
        ).fetchone()
        return row["a"], row["b"]
    return max(0, first - radius * 3), last + radius * 3


def format_blocks(
    blocks: list[sqlite3.Row],
    max_tokens: int,
    *,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES,
) -> tuple[str, list[sqlite3.Row], bool, int | None]:
    """Render blocks to budget; return the first unshown block's seq.

    A block that does not fit mid-page is deferred (it starts the next
    page). A first block that alone exceeds the budget is clip-consumed
    (its tail is lost) so paging always makes progress.
    """
    out: list[str] = []
    shown: list[sqlite3.Row] = []
    used = 0
    used_bytes = 0
    truncated = False
    next_seq: int | None = None
    last_marker = None
    for index, b in enumerate(blocks):
        marker = loc_label([b])
        line = ("## " if b["kind"] == "heading" else "") + b["text"]
        if marker and marker != last_marker:
            line = f"[{marker}] {line}"
            last_marker = marker
        line_bytes = len(line.encode("utf-8")) + (2 if out else 0)
        if (
            used + estimate_tokens(line) > max_tokens
            or used_bytes + line_bytes > max_bytes
        ):
            truncated = True
            if not shown:
                budget = min(max_bytes, max(512, max_tokens * 4))
                clipped, _omitted = clip_tool_text(
                    line,
                    limit_bytes=budget,
                    hint="Ask for a narrower range.",
                )
                out.append(clipped)
                shown.append(b)
                next_seq = blocks[index + 1]["seq"] if index + 1 < len(blocks) else None
            else:
                next_seq = b["seq"]
            break
        used += estimate_tokens(line)
        used_bytes += line_bytes
        out.append(line)
        shown.append(b)
    return "\n\n".join(out), shown, truncated, next_seq


def is_toc(loc: str) -> bool:
    return (loc or "").strip().casefold() == "toc"


def outline(
    store: Store,
    source_ref: str | int,
    max_tokens: int = MAX_TOOL_OUTPUT_TOKENS,
    *,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES,
) -> dict[str, Any]:
    """A bounded outline of the source's headings."""
    source = store.source(source_ref)
    if source is None:
        return {"error": f"No source matches {source_ref!r}."}
    rows = store.conn.execute(
        "SELECT * FROM blocks WHERE source_id=? AND kind='heading' ORDER BY seq",
        (source["id"],),
    ).fetchall()
    all_headings: list[dict[str, Any]] = []
    for row in rows:
        path = row["heading_path"] or ""
        title = row["text"] or ""
        if path:
            level = path.count(" > ") + 1 - title.count(" > ")
        else:
            level = 1
        all_headings.append(
            {
                "level": max(1, level),
                "title": title,
                "location": loc_label([row]) or f"seq:{row['seq']}",
                "seq": row["seq"],
            }
        )

    selected: list[dict[str, Any]] = []
    lines: list[str] = []
    used = 0
    used_bytes = 0
    for level in sorted({h["level"] for h in all_headings}):
        for heading in (h for h in all_headings if h["level"] == level):
            line = (
                f"{'  ' * (heading['level'] - 1)}- "
                f"{heading['title']} ({heading['location']})"
            )
            entry = {key: heading[key] for key in ("level", "title", "location", "seq")}
            entry_bytes = len(json.dumps(entry, ensure_ascii=False).encode("utf-8")) + 2
            if (
                used + estimate_tokens(line) > max_tokens
                # -2,000 pop/envelope headroom, -500 for the other result fields
                or used_bytes + entry_bytes > max_bytes - 2_500
            ):
                break
            selected.append(heading)
            lines.append(line)
            used += estimate_tokens(line)
            used_bytes += entry_bytes
        if len(selected) < len([h for h in all_headings if h["level"] <= level]):
            break

    selected.sort(key=lambda h: h["seq"])
    headings = [
        {key: heading[key] for key in ("level", "title", "location", "seq")}
        for heading in selected
    ]
    truncated = len(selected) < len(all_headings)
    result: dict[str, Any] = {
        "source_id": source["id"],
        "cite_key": source["cite_key"],
        "title": source["title"],
        "range": "toc",
        "headings": headings,
        "total_headings": len(all_headings),
        "truncated": truncated,
    }
    # `headings` already carries every selected heading; a rendered `text`
    # duplicate would only repeat it. Keep `text` only where it is the
    # sole explanation (nothing selected / no headings at all).
    if not selected and all_headings:
        result["text"] = (
            "The outline is too large to show. Ask for a specific chapter or "
            "heading, or use read_location with a page/seq location."
        )
    elif not selected:
        result["text"] = (
            "No headings were extracted for this source. Use page, paragraph or "
            "seq: locations instead."
        )

    def add_resume() -> None:
        selected_seqs = {h["seq"] for h in result["headings"]}
        omitted = [h for h in all_headings if h["seq"] not in selected_seqs]
        if omitted:
            result["resume_at"] = omitted[0]["location"]

    if truncated:
        result["next"] = (
            "The outline was shortened. Ask for a specific chapter or heading, "
            "or use read_location with a page/seq location."
        )
        add_resume()
    # Keep room for the ToolResult envelope: drop the explanation text,
    # then trim headings from the tail as a last resort.
    data_budget = max_bytes - 2_000
    if len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > data_budget:
        result.pop("text", None)
        while (
            result["headings"]
            and len(json.dumps(result, ensure_ascii=False).encode("utf-8"))
            > data_budget
        ):
            result["headings"].pop()
            result["truncated"] = True
            result["next"] = (
                "The outline was shortened. Ask for a specific chapter or heading, "
                "or use read_location with a page/seq location."
            )
            add_resume()
        result["truncated"] = True
        add_resume()
    return result


def read_location(
    store: Store,
    source_ref: str | int,
    loc: str,
    radius: int = 2,
    max_tokens: int = 8000,
    *,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES,
) -> dict[str, Any]:
    source = store.source(source_ref)
    if source is None:
        return {"error": f"No source matches {source_ref!r}."}
    if is_toc(loc):
        return outline(
            store,
            source_ref,
            max_tokens=min(max_tokens, MAX_TOOL_OUTPUT_TOKENS),
            max_bytes=max_bytes,
        )
    span = resolve_location(store, source["id"], loc)
    if span is None:
        headings = outline(store, source_ref, max_tokens=MAX_TOOL_OUTPUT_TOKENS).get(
            "headings", []
        )[:5]
        examples = ", ".join(f"{h['title']!r} ({h['location']})" for h in headings)
        hint = (
            f"Couldn't find location {loc!r} in {source['cite_key']}. "
            "Use a page, paragraph, chapter, seq: number or heading title; "
            "'toc' lists them with their locations."
        )
        if examples:
            hint += f" Some headings: {examples}."
        return {"error": hint}
    # Resuming a seq: range at radius 0 must not widen: widen() expands a
    # bare seq: to its whole PDF page, which would repeat the same text.
    if radius == 0 and (loc or "").strip().startswith("seq:"):
        first, last = span
    else:
        first, last = widen(store, source["id"], *span, radius=radius)
    blocks = store.blocks(source["id"], first, last)
    max_tokens = min(max_tokens, MAX_TOOL_OUTPUT_TOKENS)
    # Reserve room for citation/title/range/resume_at/next plus the
    # ToolResult envelope, so no post-hoc clipping is ever needed (which
    # would corrupt the cursor: next_seq is computed from shown blocks).
    text_bytes = max_bytes - 3_500
    text, shown, truncated, next_seq = format_blocks(
        blocks, max_tokens, max_bytes=text_bytes
    )
    result: dict[str, Any] = {
        "citation": citation(source, loc_label(shown))[:300],
        "source_id": source["id"],
        "title": str(source["title"] or "")[:200],
        "range": f"seq:{blocks[0]['seq']}-{shown[-1]['seq']}" if shown else "",
        "truncated": truncated,
        "text": text,
    }
    if truncated and next_seq is not None:
        resume_at = f"seq:{next_seq}-{blocks[-1]['seq']}"
        result["resume_at"] = resume_at
        result["next"] = next_call(
            "read_location",
            source=str(source["cite_key"] or source_ref),
            location=resume_at,
            radius=0,
            max_tokens=max_tokens,
            fallback=f"Call read_location with location={resume_at}, radius=0.",
        )
    size = len(json.dumps(result, ensure_ascii=False).encode("utf-8"))
    if size > max_bytes:
        log.warning(
            "read_location result for %s is %s bytes, above %s budget",
            source["cite_key"],
            size,
            max_bytes,
        )
    return result
