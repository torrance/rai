"""Hybrid search (vectors + BM25 merged by reciprocal rank fusion) and reading."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rapidfuzz import fuzz

from .config import estimate_tokens
from .embed import embed_query
from .output import (
    MAX_TOOL_OUTPUT_BYTES,
    MAX_TOOL_OUTPUT_TOKENS,
    clamp_bytes,
    clip_tool_text,
    next_call,
)
from .store import (
    VEC_K_MAX,
    Store,
    authors_list,
    citation,
    heading_path_label,
    loc_label,
)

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
SEQ_RE = re.compile(r"^seq:\s*(\d+)(?:\s*[-\u2013]\s*(\d+))?$", re.IGNORECASE)
CHAPTER_RE = re.compile(r"^(?:ch(?:apter)?\.?)\s*(\d+)(?:\D+(\d+))?$", re.IGNORECASE)
HEADING_PARA_RE = re.compile(
    r"^(?P<heading>.+?)(?:,\s*|\s+)"
    r"(?P<label>paras?|paragraphs?)\.?\s*"
    r"(?P<lo>\d+)(?:\s*[-\u2013]\s*(?P<hi>\d+))?$",
    re.IGNORECASE,
)
GLOBAL_PARA_RE = re.compile(
    r"^(?:paras?|paragraphs?)\.?\s*(\d+)(?:\s*[-\u2013]\s*(\d+))?$",
    re.IGNORECASE,
)
SECTION_RE = re.compile(
    r"^(?:section|heading|anchor)\s*:?\s*"
    r"['\"\u2018\u2019\u201c\u201d]?(.+?)['\"\u2018\u2019\u201c\u201d]?\s*$",
    re.IGNORECASE,
)
LOCATION_RESULT_RESERVE_BYTES = 4_000


@dataclass(frozen=True)
class Section:
    title: str
    path: str
    level: int
    first_seq: int
    last_seq: int
    first_para: int | None
    last_para: int | None
    para_count: int
    heading_seq: int | None = None
    heading_block: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class LocationMatch:
    span: tuple[int, int] | None
    section: str = ""
    total_paras: int | None = None
    error: str = ""
    notice: str = ""
    clamped: bool = False
    scope_span: tuple[int, int] | None = None


@dataclass
class ReadMeta:
    resume_seq: int | None = None
    evidence_parts: tuple[str, ...] = ()
    shown_span: tuple[int, int] | None = None
    clip_consumed_first_block: bool = False


def _heading_aliases(name: str) -> list[str]:
    """Ways a model may name a heading, most literal first."""
    base = name.strip().strip("'\"\u2018\u2019\u201c\u201d").strip()
    if not base:
        return []
    aliases = [base]
    if m := re.fullmatch(r"(?:ch(?:apter)?\.?)\s*(\d+)", base, re.IGNORECASE):
        aliases.append(f"Chapter {int(m.group(1))}")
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


_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_ROMAN_RE = re.compile(r"^m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


def _roman_number(text: str) -> int | None:
    value = text.casefold()
    if not value or not _ROMAN_RE.fullmatch(value):
        return None
    total = 0
    previous = 0
    for char in reversed(value):
        number = _ROMAN_VALUES[char]
        if number < previous:
            total -= number
        else:
            total += number
            previous = number
    return total


def _word_number(text: str) -> int | None:
    words = [
        word for word in re.split(r"[-\s]+", text.casefold()) if word and word != "and"
    ]
    if not words:
        return None
    total = 0
    current = 0
    for word in words:
        if word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word]
        elif word == "hundred":
            current = max(1, current) * 100
        elif word == "thousand":
            total += max(1, current) * 1000
            current = 0
        else:
            return None
    return total + current


def _parse_number_phrase(text: str) -> int | None:
    token = text.strip().strip(".,;:")
    if not token or any(char in token for char in ":()[]{}"):
        return None
    if token.isdigit():
        return int(token)
    if re.fullmatch(r"[ivxlcdmIVXLCDM]+", token):
        return _roman_number(token)
    if any(char.isdigit() for char in token):
        return None
    return _word_number(token)


def _parse_chapter_query(text: str) -> int | None:
    match = re.match(r"^(?:chapter|ch\.?)\s*(.+)$", text.strip(), re.IGNORECASE)
    if not match:
        return None
    return _parse_number_phrase(match.group(1))


def _leading_chapter_number(text: str) -> int | None:
    match = re.match(r"^\s*chapters?\s+(.+)$", text or "", re.IGNORECASE)
    if not match:
        return None
    rest = re.split(
        r"[:;,(]|\.(?=\s|$)|[\u2013\u2014]|\s-\s", match.group(1), maxsplit=1
    )[0].strip()
    parts = rest.split()
    if not parts:
        return None
    number_words: list[str] = []
    for part in parts:
        token = part.strip(".,;:")
        pieces = [piece for piece in token.casefold().split("-") if piece]
        if not pieces or any(
            piece not in _NUMBER_WORDS and piece not in {"hundred", "thousand", "and"}
            for piece in pieces
        ):
            break
        number_words.append(token)
    if number_words:
        value = _word_number(" ".join(number_words))
        if value is not None:
            return value
    return _parse_number_phrase(parts[0])


def _chapter_number(section: Section) -> int | None:
    return _leading_chapter_number(section.title or "")


def _contains_alias(text: str, wanted: str) -> bool:
    if not wanted:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(wanted)}(?!\w)", text, re.IGNORECASE))


def _chapter_directive(text: str) -> int | None:
    return _parse_chapter_query(text)


def _parse_heading_para(loc: str) -> tuple[str, int, int] | None:
    cleaned = re.sub(r"[.,;:]+$", "", loc.strip())
    cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned).strip()
    match = HEADING_PARA_RE.match(cleaned)
    if not match:
        return None
    lo = int(match.group("lo"))
    hi = int(match.group("hi") or lo)
    return match.group("heading").strip(), lo, hi


def _source_sections(store: Store, source_id: int) -> tuple[Section, ...]:
    rows = store.conn.execute(
        "SELECT seq, kind, heading_path, para, chapter, page_index, page_label, "
        "anchor, CASE WHEN kind='heading' THEN text ELSE '' END AS text "
        "FROM blocks WHERE source_id=? ORDER BY seq",
        (source_id,),
    ).fetchall()
    runs: list[dict[str, Any]] = []
    standalone: dict[str, Any] | None = None
    for row in rows:
        path = heading_path_label(str(row["heading_path"] or ""))
        if path:
            standalone = None
            if (
                runs
                and not runs[-1]["standalone"]
                and runs[-1]["path"] == path
                and runs[-1]["chapter"] == row["chapter"]
            ):
                run = runs[-1]
            else:
                leaf = path.split(" > ")[-1]
                run = {
                    "path": path,
                    "title": leaf,
                    "level": len(path.split(" > ")),
                    "heading_seq": None,
                    "heading_block": None,
                    "standalone": False,
                    "chapter": row["chapter"],
                    "first_seq": int(row["seq"]),
                    "last_seq": int(row["seq"]),
                    "paras": [],
                }
                runs.append(run)
        elif row["kind"] == "heading":
            title = str(row["text"] or "").strip()
            if not title:
                continue
            run = {
                "path": "",
                "title": title,
                "level": 1,
                "heading_seq": int(row["seq"]),
                "heading_block": row,
                "standalone": True,
                "chapter": row["chapter"],
                "first_seq": int(row["seq"]),
                "last_seq": int(row["seq"]),
                "paras": [],
            }
            runs.append(run)
            standalone = run
        elif standalone is not None and standalone["chapter"] == row["chapter"]:
            run = standalone
        else:
            standalone = None
            continue
        run["last_seq"] = int(row["seq"])
        if row["kind"] == "heading" and run["heading_seq"] is None:
            title = str(row["text"] or "").strip() or run["title"]
            run["title"] = title
            run["heading_seq"] = int(row["seq"])
            run["heading_block"] = row
            path_for_level = run["path"]
            run["level"] = (
                max(1, path_for_level.count(" > ") + 1 - title.count(" > "))
                if path_for_level
                else 1
            )
        if row["para"] is not None:
            run["paras"].append((int(row["para"]), row["chapter"]))

    sections: list[Section] = []
    for index, run in enumerate(runs):
        first = run["first_seq"]
        last = run["last_seq"]
        paras = list(run["paras"])
        if not run["standalone"] and run["path"]:
            for later in runs[index + 1 :]:
                later_path = later["path"]
                if later["standalone"] or not later_path.startswith(
                    run["path"] + " > "
                ):
                    break
                last = max(last, later["last_seq"])
                paras.extend(later["paras"])
        para_values = [value for value, _chapter in paras]
        para_chapters = {chapter for _value, chapter in paras}
        single_para_scope = len(para_chapters) <= 1
        sections.append(
            Section(
                title=run["title"],
                path=run["path"],
                level=run["level"],
                first_seq=first,
                last_seq=last,
                first_para=(
                    min(para_values) if para_values and single_para_scope else None
                ),
                last_para=(
                    max(para_values) if para_values and single_para_scope else None
                ),
                para_count=len(paras),
                heading_seq=run["heading_seq"],
                heading_block=run["heading_block"],
            )
        )
    sections.sort(key=lambda item: item.first_seq)
    return tuple(sections)


def _find_exact_path_matches(sections: tuple[Section, ...], name: str) -> list[Section]:
    aliases = _heading_aliases(name)
    if not aliases or not sections:
        return []
    lowered = [(s, s.path.casefold() if s.path else "") for s in sections]
    for alias in aliases:
        wanted = alias.casefold()
        matches = [section for section, path in lowered if path == wanted]
        if matches:
            return matches
    return []


def _resolve_exact_path_section(
    sections: tuple[Section, ...], name: str
) -> tuple[Section | None, str, bool]:
    matches = _find_exact_path_matches(sections, name)
    if len(matches) == 1:
        return matches[0], "", True
    if len(matches) > 1:
        return None, _ambiguous_sections_error(name, matches), True
    return None, "", False


def _find_exact_section_matches(
    sections: tuple[Section, ...], name: str
) -> list[Section]:
    aliases = _heading_aliases(name)
    if not aliases or not sections:
        return []
    lowered = [
        (s, s.path.casefold() if s.path else "", s.title.casefold()) for s in sections
    ]
    for alias in aliases:
        wanted = alias.casefold()
        matches = [section for section, path, _title in lowered if path == wanted]
        if matches:
            return matches
        matches = [section for section, _path, title in lowered if title == wanted]
        if matches:
            return matches
    return []


def _find_section_matches(sections: tuple[Section, ...], name: str) -> list[Section]:
    aliases = _heading_aliases(name)
    if not aliases or not sections:
        return []
    exact = _find_exact_section_matches(sections, name)
    if exact:
        return exact
    lowered = [
        (s, s.path.casefold() if s.path else "", s.title.casefold()) for s in sections
    ]
    for alias in aliases:
        wanted = alias.casefold()
        matches = [
            section
            for section, path, title in lowered
            if _contains_alias(path or title, wanted)
        ]
        if matches:
            return matches
    for alias in aliases:
        words = re.findall(r"\w+", alias.casefold())
        if len(words) < 3:
            continue
        wanted = " ".join(words)
        scored = []
        for section, _path, title in lowered:
            heading_words = re.findall(r"\w+", title)
            if len(heading_words) < 3:
                continue
            scored.append((fuzz.token_set_ratio(wanted, title), section.first_seq))
        scored.sort(reverse=True)
        if scored and scored[0][0] >= 92:
            best_score = scored[0][0]
            best = [seq for score, seq in scored if score == best_score]
            if len(best) == 1:
                return [next(s for s in sections if s.first_seq == best[0])]
    return []


def _find_section(sections: tuple[Section, ...], name: str) -> Section | None:
    matches = _find_section_matches(sections, name)
    return matches[0] if len(matches) == 1 else None


def _ambiguous_sections_error(name: str, matches: list[Section]) -> str:
    options = ", ".join(
        f"{section.path or section.title} (seq:{section.first_seq}-{section.last_seq})"
        for section in matches[:8]
    )
    return (
        f"{name!r} matches multiple sections: {options}. "
        "Use a qualified heading path or a seq: range."
    )


def _resolve_exact_section(
    sections: tuple[Section, ...], name: str
) -> tuple[Section | None, str, bool]:
    matches = _find_exact_section_matches(sections, name)
    if len(matches) == 1:
        return matches[0], "", True
    if len(matches) > 1:
        return None, _ambiguous_sections_error(name, matches), True
    return None, "", False


def _resolve_named_section(
    sections: tuple[Section, ...], name: str
) -> tuple[Section | None, str]:
    matches = _find_section_matches(sections, name)
    if len(matches) == 1:
        return matches[0], ""
    if len(matches) > 1:
        return None, _ambiguous_sections_error(name, matches)
    return None, ""


def _section_chapter_info(section: Section) -> tuple[int, str, str, str] | None:
    title_number = _leading_chapter_number(section.title or "")
    segments = [
        segment.strip()
        for segment in (section.path or "").split(" > ")
        if segment.strip()
    ]
    for index, segment in enumerate(segments):
        number = _leading_chapter_number(segment)
        if number is None:
            continue
        prefix = " > ".join(segments[: index + 1])
        label = (
            section.title
            if title_number == number and title_number is not None
            else segment
        )
        return number, f"path:{prefix.casefold()}", label, prefix
    if title_number is not None:
        label = section.title or ""
        return (
            title_number,
            f"title:{re.sub(r'\s+', ' ', label).strip().casefold()}",
            label,
            label,
        )
    return None


def _has_canonical_chapters(sections: tuple[Section, ...]) -> bool:
    return any(_section_chapter_info(section) is not None for section in sections)


def _available_chapters(sections: tuple[Section, ...]) -> str:
    titles: list[str] = []
    for section in sections:
        info = _section_chapter_info(section)
        if info is not None and info[2] not in titles:
            titles.append(info[2])
    if not titles:
        return ""
    return ", ".join(titles[:20]) + (", ..." if len(titles) > 20 else "")


def _chapter_groups(
    sections: tuple[Section, ...], number: int
) -> list[tuple[str, list[Section]]]:
    groups: dict[str, tuple[str, list[Section]]] = {}
    for section in sections:
        info = _section_chapter_info(section)
        if info is None or info[0] != number:
            continue
        key, label = info[1], info[2]
        if key not in groups:
            groups[key] = (label, [])
        groups[key][1].append(section)
    values = list(groups.values())
    if len(values) <= 1:
        return values
    min_level = min(
        min(section.level for section in matched) for _label, matched in values
    )
    return [
        (label, matched)
        for label, matched in values
        if min(section.level for section in matched) == min_level
    ]


def _chapter_target(
    sections: tuple[Section, ...], number: int, heading: str
) -> tuple[LocationMatch | None, str, tuple[int, int] | None, int | None]:
    groups = _chapter_groups(sections, number)
    if not groups:
        available = _available_chapters(sections)
        return (
            LocationMatch(
                None,
                error=(
                    f"{heading} does not exist in this source."
                    + (f" Available chapters: {available}." if available else "")
                ),
            ),
            "",
            None,
            None,
        )
    if len(groups) > 1:
        options = ", ".join(
            f"{matched[0].path or label} "
            f"(seq:{min(s.first_seq for s in matched)}-"
            f"{max(s.last_seq for s in matched)})"
            for label, matched in groups[:8]
        )
        return (
            LocationMatch(
                None,
                error=(
                    f"Chapter {number} matches multiple chapters: {options}. "
                    "Use a qualified heading path or a seq: range."
                ),
            ),
            "",
            None,
            None,
        )
    label, matched = groups[0]
    top_level = [
        section
        for section in matched
        if not any(
            other is not section
            and other.first_seq <= section.first_seq
            and section.last_seq <= other.last_seq
            for other in matched
        )
    ]
    span = (
        min(section.first_seq for section in top_level),
        max(section.last_seq for section in top_level),
    )
    total_paras = sum(section.para_count for section in top_level) or None
    return None, label, span, total_paras


def _chapter_match(
    sections: tuple[Section, ...], number: int, heading: str
) -> LocationMatch:
    error, label, span, total_paras = _chapter_target(sections, number, heading)
    if error is not None:
        return error
    return LocationMatch(span, section=label, total_paras=total_paras, scope_span=span)


def _sections_in(
    store: Store, source_id: int, span: tuple[int, int]
) -> list[sqlite3.Row]:
    return store.blocks(source_id, span[0], span[1])


def _match_section(section: Section) -> LocationMatch:
    label = section.path or section.title
    span = (section.first_seq, section.last_seq)
    return LocationMatch(
        span,
        section=label,
        total_paras=section.para_count or None,
        scope_span=span,
    )


def _match_para_range(
    rows: list[sqlite3.Row],
    *,
    lo: int,
    hi: int,
    label: str,
    total_paras: int | None,
    scope_span: tuple[int, int] | None = None,
) -> LocationMatch:
    if lo > hi:
        return LocationMatch(
            None, section=label, error=f"Paragraph range {lo}-{hi} is reversed."
        )
    para_rows = [r for r in rows if r["para"] is not None]
    if not para_rows:
        return LocationMatch(
            None, section=label, error=f"{label} has no paragraph markers."
        )
    chapters = {r["chapter"] for r in para_rows}
    if len(chapters) > 1:
        return LocationMatch(
            None,
            section=label,
            error=(
                f"{label} spans multiple chapters whose paragraph numbers restart; "
                "use a narrower section or a seq: range."
            ),
        )
    available = [int(r["para"]) for r in para_rows]
    min_p, max_p = min(available), max(available)
    if lo > max_p or hi < min_p:
        return LocationMatch(
            None,
            section=label,
            error=(
                f"{label} has paragraphs {min_p}-{max_p}; requested paras {lo}-{hi}."
            ),
        )
    clamped = lo < min_p or hi > max_p
    a, b = max(lo, min_p), min(hi, max_p)
    selected = [r for r in para_rows if a <= int(r["para"]) <= b]
    if not selected:
        return LocationMatch(
            None, section=label, error=f"{label} has no paragraphs in {lo}-{hi}."
        )
    notice = ""
    if clamped:
        notice = (
            f"Requested paras {lo}-{hi}; {label} has paragraphs {min_p}-{max_p}, "
            f"available range is {a}-{b}."
        )
    span = (
        min(int(r["seq"]) for r in selected),
        max(int(r["seq"]) for r in selected),
    )
    return LocationMatch(
        span,
        section=label,
        total_paras=total_paras if total_paras is not None else len(para_rows),
        notice=notice,
        clamped=clamped,
        scope_span=scope_span if scope_span is not None else span,
    )


def _chapter_para_match(
    store: Store, source_id: int, chapter: int, lo: int, hi: int
) -> LocationMatch:
    label = f"ch. {chapter}"
    rows = store.blocks(source_id)
    chapter_rows = [
        r for r in rows if r["chapter"] == chapter and r["para"] is not None
    ]
    if not chapter_rows:
        return LocationMatch(
            None, section=label, error=f"No chapter {chapter} in this source."
        )
    # Prefer a heading path label from the chapter blocks.
    for r in chapter_rows:
        path = heading_path_label(str(r["heading_path"] or ""))
        if path:
            label = f"{label} ({path})"
            break
    span = (
        min(int(r["seq"]) for r in chapter_rows),
        max(int(r["seq"]) for r in chapter_rows),
    )
    return _match_para_range(
        chapter_rows,
        lo=lo,
        hi=hi,
        label=label,
        total_paras=len(chapter_rows),
        scope_span=span,
    )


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


def _clean_location(loc: str) -> str:
    cleaned = re.sub(r"[.,;:]+$", "", loc.strip())
    return re.sub(r"\s*\([^)]*\)\s*$", "", cleaned).strip()


def locate(store: Store, source_id: int, loc: str) -> LocationMatch:
    """Resolve a human location to blocks, with section-aware bounds errors."""
    loc = (loc or "").strip()
    if not loc:
        return LocationMatch(None, error="Location is empty.")
    if m := SEQ_RE.match(loc):
        first = int(m.group(1))
        last = int(m.group(2) or first)
        if first > last:
            return LocationMatch(None, error=f"seq range {first}-{last} is reversed.")
        row = store.conn.execute(
            "SELECT min(seq) a, max(seq) b FROM blocks WHERE source_id=? "
            "AND seq BETWEEN ? AND ?",
            (source_id, first, last),
        ).fetchone()
        if row is None or row["a"] is None:
            return LocationMatch(
                None, error=f"seq:{first}-{last} has no blocks in this source."
            )
        return LocationMatch((int(row["a"]), int(row["b"])))
    if loc.casefold().startswith("seq:"):
        return LocationMatch(
            None,
            error=(
                f"Malformed seq location {loc!r}; use seq:N or seq:A-B with "
                "non-negative numbers."
            ),
        )
    cleaned = _clean_location(loc)
    if parsed := _parse_heading_para(cleaned):
        heading, lo, hi = parsed
        if lo > hi:
            return LocationMatch(None, error=f"Paragraph range {lo}-{hi} is reversed.")
        sections = _source_sections(store, source_id)
        has_chapters = _has_canonical_chapters(sections)
        heading_candidates = [heading]
        if hm := SECTION_RE.match(heading):
            inner = hm.group(1).strip()
            if inner and inner not in heading_candidates:
                heading_candidates.append(inner)
        for candidate in heading_candidates:
            chapter = _chapter_directive(candidate) if has_chapters else None
            if chapter is None:
                continue
            section, exact_error, found = _resolve_exact_path_section(
                sections, candidate
            )
            if exact_error:
                return LocationMatch(None, error=exact_error)
            if found and section is not None:
                span = (section.first_seq, section.last_seq)
                return _match_para_range(
                    _sections_in(store, source_id, span),
                    lo=lo,
                    hi=hi,
                    label=section.path or section.title,
                    total_paras=section.para_count or None,
                    scope_span=span,
                )
            error, label, span, total_paras = _chapter_target(
                sections, chapter, candidate
            )
            if error is not None:
                return error
            assert span is not None
            return _match_para_range(
                store.blocks(source_id, span[0], span[1]),
                lo=lo,
                hi=hi,
                label=label,
                total_paras=total_paras,
                scope_span=span,
            )
        for candidate in heading_candidates:
            section, exact_error, found = _resolve_exact_section(sections, candidate)
            if exact_error:
                return LocationMatch(None, error=exact_error)
            if found and section is not None:
                span = (section.first_seq, section.last_seq)
                return _match_para_range(
                    _sections_in(store, source_id, span),
                    lo=lo,
                    hi=hi,
                    label=section.path or section.title,
                    total_paras=section.para_count or None,
                    scope_span=span,
                )
        for candidate in heading_candidates:
            section, error = _resolve_named_section(sections, candidate)
            if error:
                return LocationMatch(None, error=error)
            if section is not None:
                span = (section.first_seq, section.last_seq)
                return _match_para_range(
                    _sections_in(store, source_id, span),
                    lo=lo,
                    hi=hi,
                    label=section.path or section.title,
                    total_paras=section.para_count or None,
                    scope_span=span,
                )
        for candidate in heading_candidates:
            chapter = _chapter_directive(candidate)
            if chapter is not None:
                return _chapter_para_match(store, source_id, chapter, lo, hi)
    if m := SECTION_RE.match(cleaned):
        sections = _source_sections(store, source_id)
        has_chapters = _has_canonical_chapters(sections)
        section_candidates = (loc, cleaned, m.group(1))
        for candidate in section_candidates:
            chapter = _parse_chapter_query(candidate) if has_chapters else None
            if chapter is None:
                continue
            section, error, found = _resolve_exact_path_section(sections, candidate)
            if error:
                return LocationMatch(None, error=error)
            if found and section is not None:
                return _match_section(section)
            return _chapter_match(sections, chapter, candidate)
        for candidate in section_candidates:
            section, error, found = _resolve_exact_section(sections, candidate)
            if error:
                return LocationMatch(None, error=error)
            if found and section is not None:
                return _match_section(section)
        for candidate in section_candidates:
            section, error = _resolve_named_section(sections, candidate)
            if error:
                return LocationMatch(None, error=error)
            if section is not None:
                return _match_section(section)
    span = _page_span(store, source_id, cleaned)
    if span is not None:
        return LocationMatch(span)
    if m := GLOBAL_PARA_RE.match(cleaned):
        chaptered = store.conn.execute(
            "SELECT 1 FROM blocks WHERE source_id=? AND chapter IS NOT NULL LIMIT 1",
            (source_id,),
        ).fetchone()
        if chaptered is not None:
            return LocationMatch(
                None,
                error=(
                    "Paragraph locations on this source are per chapter; use "
                    "'Chapter X, para N' or seq:N."
                ),
            )
        lo = int(m.group(1))
        hi = int(m.group(2) or lo)
        if lo > hi:
            return LocationMatch(None, error=f"Paragraph range {lo}-{hi} is reversed.")
        row = store.conn.execute(
            "SELECT min(para) a, max(para) b FROM blocks WHERE source_id=? "
            "AND para IS NOT NULL",
            (source_id,),
        ).fetchone()
        if row is None or row["a"] is None:
            return LocationMatch(None, error="This source has no paragraph markers.")
        min_p, max_p = int(row["a"]), int(row["b"])
        if lo > max_p or hi < min_p:
            return LocationMatch(
                None,
                error=(
                    f"Source has paragraphs {min_p}-{max_p}; requested paras {lo}-{hi}."
                ),
            )
        clamped = lo < min_p or hi > max_p
        selected = store.conn.execute(
            "SELECT min(seq) a, max(seq) b FROM blocks WHERE source_id=? "
            "AND para BETWEEN ? AND ?",
            (source_id, max(lo, min_p), min(hi, max_p)),
        ).fetchone()
        if selected is None or selected["a"] is None:
            return LocationMatch(None, error=f"No paragraphs in range {lo}-{hi}.")
        notice = ""
        if clamped:
            notice = (
                f"Requested paras {lo}-{hi}; source has paragraphs {min_p}-{max_p}, "
                f"available range is {max(lo, min_p)}-{min(hi, max_p)}."
            )
        return LocationMatch(
            (int(selected["a"]), int(selected["b"])),
            notice=notice,
            clamped=clamped,
        )
    sections = _source_sections(store, source_id)
    has_chapters = _has_canonical_chapters(sections)
    if has_chapters:
        chapter = _parse_chapter_query(cleaned)
        if chapter is not None:
            for candidate in (loc, cleaned):
                section, error, found = _resolve_exact_path_section(sections, candidate)
                if error:
                    return LocationMatch(None, error=error)
                if found and section is not None:
                    return _match_section(section)
            return _chapter_match(sections, chapter, cleaned)
    for candidate in (loc, cleaned):
        section, error, found = _resolve_exact_section(sections, candidate)
        if error:
            return LocationMatch(None, error=error)
        if found and section is not None:
            return _match_section(section)
    if has_chapters and re.match(r"^(?:chapter|ch\.?)\s+", cleaned, re.IGNORECASE):
        available = _available_chapters(sections)
        return LocationMatch(
            None,
            error=(
                f"{cleaned} does not exist in this source."
                + (f" Available chapters: {available}." if available else "")
            ),
        )
    for candidate in (loc, cleaned):
        section, error = _resolve_named_section(sections, candidate)
        if error:
            return LocationMatch(None, error=error)
        if section is not None:
            return _match_section(section)
    if m := CHAPTER_RE.match(cleaned):
        chapter = int(m.group(1))
        if _has_canonical_chapters(sections):
            available = _available_chapters(sections)
            return LocationMatch(
                None,
                error=(
                    f"Chapter {chapter} does not exist in this source."
                    + (f" Available chapters: {available}." if available else "")
                ),
            )
        if m.group(2):
            return _chapter_para_match(
                store, source_id, chapter, int(m.group(2)), int(m.group(2))
            )
        rows = [r for r in store.blocks(source_id) if r["chapter"] == chapter]
        if not rows:
            return LocationMatch(None, error=f"No chapter {chapter} in this source.")
        label = f"ch. {chapter}"
        for r in rows:
            path = heading_path_label(str(r["heading_path"] or ""))
            if path:
                label = f"{label} ({path})"
                break
        span = (min(int(r["seq"]) for r in rows), max(int(r["seq"]) for r in rows))
        return LocationMatch(
            span,
            section=label,
            total_paras=sum(1 for r in rows if r["para"] is not None) or None,
            scope_span=span,
        )
    return LocationMatch(None)


def resolve_location(store: Store, source_id: int, loc: str) -> tuple[int, int] | None:
    """Turn a location string into a (first_seq, last_seq) range of blocks."""
    return locate(store, source_id, loc).span


def _location_error(
    store: Store,
    source_ref: str | int,
    source: Any,
    loc: str,
    match: LocationMatch,
) -> str:
    identify = clamp_bytes(str(source["cite_key"] or source_ref), 200, " [...]")
    if match.error:
        return clamp_bytes(
            f"{match.error} Use a page, paragraph, chapter, seq: number or heading "
            f"title; 'toc' lists them with their locations.",
            1_000,
            " [...]",
        )
    sections = _source_sections(store, source["id"])
    chapter_examples: list[tuple[str, str]] = []
    seen_chapters: set[str] = set()
    for section in sections:
        info = _section_chapter_info(section)
        if info is None or info[1] in seen_chapters:
            continue
        seen_chapters.add(info[1])
        chapter_examples.append((info[2], info[3]))
    if chapter_examples:
        examples = chapter_examples
    else:
        fallback = [section for section in sections if section.level == 1]
        if not fallback:
            fallback = list(sections)
        examples = [
            (section.title, section.path or section.title) for section in fallback
        ]
    examples_text = ", ".join(
        f"{clamp_bytes(title, 120, ' [...]')!r} "
        f"({clamp_bytes(location, 160, ' [...]')})"
        for title, location in examples[:5]
    )
    shown_loc = clamp_bytes(str(loc), 300, " [...]")
    hint = (
        f"Couldn't find location {shown_loc!r} in {identify}. "
        "Use a page, paragraph, chapter, seq: number or heading title; "
        "'toc' lists them with their locations."
    )
    if examples_text:
        hint += f" Some headings: {examples_text}."
    return clamp_bytes(hint, 1_500, " [...]")


def widen(
    store: Store, source_id: int, first: int, last: int, radius: int
) -> tuple[int, int]:
    """Extend a range by ``radius`` pages (PDF) or ``radius * 3`` blocks."""
    if radius <= 0:
        return first, last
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


def _format_blocks(
    blocks: list[sqlite3.Row],
    max_tokens: int,
    *,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES,
) -> tuple[str, list[sqlite3.Row], bool, int | None, bool]:
    """Render blocks to budget; return (text, shown, truncated, next_seq, clipped)."""

    def escaped_len(text: str) -> int:
        return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2

    def clip_line(line: str, budget: int) -> str:
        limit = budget
        while True:
            clipped, _omitted = clip_tool_text(
                line,
                limit_bytes=max(1, limit),
                hint="Ask for a narrower range.",
            )
            size = escaped_len(clipped)
            if size <= budget or limit <= 1:
                return clipped
            limit = max(1, limit - (size - budget) - 1)

    out: list[str] = []
    shown: list[sqlite3.Row] = []
    used = 0
    used_bytes = 0
    truncated = False
    next_seq: int | None = None
    clip_consumed = False
    last_marker = None
    for index, b in enumerate(blocks):
        marker = loc_label([b])
        line = ("## " if b["kind"] == "heading" else "") + b["text"]
        if marker and marker != last_marker:
            line = f"[{marker}] {line}"
            last_marker = marker
        line_bytes = escaped_len(line) + (4 if out else 0)
        if (
            used + estimate_tokens(line) > max_tokens
            or used_bytes + line_bytes > max_bytes
        ):
            truncated = True
            if not shown:
                budget = min(max_bytes, max(512, max_tokens * 4))
                clipped = clip_line(line, budget)
                out.append(clipped)
                shown.append(b)
                clip_consumed = clipped != line
                next_seq = blocks[index + 1]["seq"] if index + 1 < len(blocks) else None
            else:
                next_seq = b["seq"]
            break
        used += estimate_tokens(line)
        used_bytes += line_bytes
        out.append(line)
        shown.append(b)
    return "\n\n".join(out), shown, truncated, next_seq, clip_consumed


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
    text, shown, truncated, next_seq, _clip_consumed = _format_blocks(
        blocks, max_tokens, max_bytes=max_bytes
    )
    return text, shown, truncated, next_seq


def is_toc(loc: str) -> bool:
    return (loc or "").strip().casefold() == "toc"


def _section_location(sections: tuple[Section, ...], section: Section) -> str:
    fallback = (
        f"seq:{section.first_seq}"
        if section.first_seq == section.last_seq
        else f"seq:{section.first_seq}-{section.last_seq}"
    )

    def resolves_to_section(location: str) -> bool:
        cleaned = _clean_location(location)
        if m := SECTION_RE.match(cleaned):
            name = m.group(1)
        else:
            name = cleaned
        matches = _find_section_matches(sections, name)
        return len(matches) == 1 and matches[0] == section

    label = section.path or section.title
    if section.heading_block is not None:
        heading_loc = loc_label([section.heading_block])
        if section.heading_block["page_label"]:
            return heading_loc or fallback
        if heading_loc and not heading_loc.startswith("seq:"):
            if resolves_to_section(heading_loc):
                return heading_loc
        elif heading_loc and label and resolves_to_section(label):
            return label
        return fallback
    if label and resolves_to_section(label):
        return label
    return fallback


def outline(
    store: Store,
    source_ref: str | int,
    max_tokens: int = MAX_TOOL_OUTPUT_TOKENS,
    *,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES,
) -> dict[str, Any]:
    """A bounded outline of the source's sections."""
    source = store.source(source_ref)
    if source is None:
        return {"error": f"No source matches {source_ref!r}."}
    sections = _source_sections(store, source["id"])
    all_headings: list[dict[str, Any]] = []
    for section in sections:
        entry: dict[str, Any] = {
            "level": section.level,
            "title": section.title,
            "location": _section_location(sections, section),
            "seq": section.first_seq,
        }
        if section.para_count:
            entry["paragraphs"] = section.para_count
            if section.first_para is not None and section.last_para is not None:
                entry["para_range"] = f"{section.first_para}-{section.last_para}"
        all_headings.append(entry)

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
            entry_json = json.dumps(heading, ensure_ascii=False)
            entry_bytes = len(entry_json.encode("utf-8")) + 2
            entry_tokens = max(estimate_tokens(line), estimate_tokens(entry_json))
            if (
                used + entry_tokens > max_tokens
                # -2,000 pop/envelope headroom, -500 for the other result fields
                or used_bytes + entry_bytes > max_bytes - 2_500
            ):
                break
            selected.append(heading)
            lines.append(line)
            used += entry_tokens
            used_bytes += entry_bytes
        if len(selected) < len([h for h in all_headings if h["level"] <= level]):
            break

    selected.sort(key=lambda h: h["seq"])
    truncated = len(selected) < len(all_headings)
    result: dict[str, Any] = {
        "source_id": source["id"],
        "cite_key": source["cite_key"],
        "title": source["title"],
        "range": "toc",
        "headings": selected,
        "total_headings": len(all_headings),
        "truncated": truncated,
    }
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


def _clip_field(value: str, limit: int = 300) -> str:
    return clamp_bytes(value, limit)


def _coverage_for(
    *,
    requested: str,
    match: LocationMatch,
    shown: list[sqlite3.Row | dict[str, Any]],
    truncated: bool,
) -> dict[str, Any]:
    coverage: dict[str, Any] = {
        "mode": "location",
        "section": _clip_field(match.section),
        "requested": _clip_field(requested),
        "truncated": bool(truncated),
        "clamped": bool(match.clamped),
    }
    para_blocks = [block for block in shown if block["para"] is not None]
    if para_blocks:
        chapters = {block["chapter"] for block in para_blocks}
        if len(chapters) == 1:
            paras = [int(block["para"]) for block in para_blocks]
            coverage.update(start_para=min(paras), end_para=max(paras))
            scope = match.scope_span
            total_known = match.total_paras is not None and scope is not None
            within_section = total_known and all(
                scope[0] <= int(block["seq"]) <= scope[1] for block in para_blocks
            )
            if total_known and within_section:
                coverage["total_paras"] = match.total_paras
    pages = [str(block["page_label"]) for block in shown if block["page_label"]]
    if pages:
        coverage.update(start_page=pages[0], end_page=pages[-1])
    return coverage


def _safe_citation(source: Any, where: str) -> str:
    full = citation(source, where)
    if len(full.encode("utf-8")) <= 300:
        return full
    return clamp_bytes(full, 300, suffix="]")


def read_from_match(
    store: Store,
    source: Any,
    match: LocationMatch,
    *,
    requested: str,
    radius: int = 0,
    max_tokens: int = 8000,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES,
) -> tuple[dict[str, Any], ReadMeta]:
    if match.span is None:
        return {
            "error": _location_error(
                store, str(source["cite_key"] or source["id"]), source, requested, match
            )
        }, ReadMeta()
    first, last = match.span
    if radius > 0:
        first, last = widen(store, source["id"], first, last, radius=radius)
    blocks = store.blocks(source["id"], first, last)
    text_bytes = max_bytes - LOCATION_RESULT_RESERVE_BYTES
    text, shown, truncated, next_seq, clip_consumed = _format_blocks(
        blocks, max_tokens, max_bytes=text_bytes
    )
    coverage = _coverage_for(
        requested=requested, match=match, shown=shown, truncated=truncated
    )
    result: dict[str, Any] = {
        "citation": _safe_citation(source, loc_label(shown)),
        "source_id": source["id"],
        "title": clamp_bytes(str(source["title"] or ""), 200, " [...]"),
        "range": f"seq:{blocks[0]['seq']}-{shown[-1]['seq']}" if shown else "",
        "coverage": coverage,
        "truncated": truncated,
        "text": text,
    }
    notices: list[str] = []
    if match.notice:
        notices.append(clamp_bytes(str(match.notice), 800, " [...]"))
    if truncated:
        label = str(coverage.get("section") or "")
        if coverage.get("start_para") is not None:
            part = f"paras {coverage['start_para']}-{coverage['end_para']}"
            if coverage.get("total_paras") is not None:
                part += f" of {coverage['total_paras']}"
            span_text = f"{label}, {part}" if label else part
        elif coverage.get("start_page") is not None:
            part = f"pages {coverage['start_page']}-{coverage['end_page']}"
            span_text = f"{label}, {part}" if label else part
        else:
            span_text = label or str(coverage.get("requested") or "")
        if next_seq is not None:
            tail = "see next/resume_at."
        else:
            tail = "the remaining text was clipped and has no continuation."
        notices.append(f"Read only {span_text}; {tail}")
    if notices:
        result["notice"] = clamp_bytes(" ".join(notices), 1_500, " [...]")
    if truncated and next_seq is not None:
        resume_at = f"seq:{next_seq}-{blocks[-1]['seq']}"
        result["resume_at"] = resume_at
        result["next"] = next_call(
            "read_location",
            source=str(source["cite_key"] or source["id"]),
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
    # A clip-consumed first block has hidden text that was not supplied to the
    # reading model, so exclude it from the raw evidence parts.
    evidence_blocks = shown[1:] if clip_consumed else shown
    evidence_parts = tuple(str(block["text"]) for block in evidence_blocks)
    shown_span = (int(shown[0]["seq"]), int(shown[-1]["seq"])) if shown else None
    return result, ReadMeta(
        resume_seq=next_seq if truncated else None,
        evidence_parts=evidence_parts,
        shown_span=shown_span,
        clip_consumed_first_block=clip_consumed,
    )


def read_location(
    store: Store,
    source_ref: str | int,
    loc: str,
    radius: int = 0,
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
    match = locate(store, source["id"], loc)
    result, _meta = read_from_match(
        store,
        source,
        match,
        requested=loc,
        radius=radius,
        max_tokens=max_tokens,
        max_bytes=max_bytes,
    )
    return result
