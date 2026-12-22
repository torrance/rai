"""A local citation graph from the footnotes and bibliographies already ingested.

OpenAlex is thin on monographs and book chapters, especially for backward
references. rai already extracts every footnote and bibliography in the library,
so this parses those entries, matches them against the library (and the
candidate list), and answers "what does this book cite?" and "who in my library
cites this?" with locations. Parsing is deterministic and heuristic: a match is a
DOI, or a title fragment that closely matches a library title in a compatible
year. Nothing here is a model's reading.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz, process

from .config import Project
from .memory import CommitmentsStore
from .store import Store, authors_list, loc_label

REFERENCE_HEADING = re.compile(
    r"^(bibliography|references|works cited|notes|endnotes|sources)$", re.IGNORECASE
)
YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)[a-z]?\b")
DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")
SEGMENT_BREAK = re.compile(r"[.;:()\[\]“”\"]")
# A new bibliography entry inside one long block: ". Surname, Initial"
ENTRY_START = re.compile(r"(?<=\.)\s+(?=[A-Z][\w'’\-]+,\s+[A-Z])")
MIN_TITLE_WORDS = 5  # for the fallback guess only; see parse_entry
MATCH_SCORE = 90
# How alike in length two titles must be for one to count as inside the other.
MIN_LENGTH_RATIO = 0.6
# A title this short ("Selected Writings", "Introduction", "The State") names many
# works, so the title alone is not evidence. The reference must also name an author.
SHORT_TITLE_WORDS = 3
LEADING_SIGNPOST = re.compile(
    r"^(see( also)?|cf\.?|compare|e\.g\.,?)\s+", re.IGNORECASE
)
NAME_SEGMENT = re.compile(r"^(and |& )?[A-Z][\w'’\-]+,\s+[A-Z]")
FILLER_SEGMENT = re.compile(r"^(?:\d{4}[a-z]?|(?:[A-Z]\.?\s?)+|eds?|trans|n\.d)$")


@dataclass
class Entry:
    block_seq: int
    loc: str
    raw: str
    year: str
    doi: str
    title: str


def fold(text: str) -> str:
    """Lower-case and strip accents, so "Lundström" finds "Lundstrom"."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def author_surnames(authors: list[str]) -> list[str]:
    """Surnames of a source's first two authors, folded, from "First Last" or
    "Last, First" forms."""
    out = []
    for name in authors[:2]:
        words = name.split(",")[0].split() if "," in name else name.split()
        surname = fold(words[-1].strip(".,;")) if words else ""
        if surname:
            out.append(surname)
    return out


def _norm_doi(value: str) -> str:
    value = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", value.strip(), flags=re.I)
    return re.sub(r"^doi:\s*", "", value, flags=re.I).lower().rstrip(".,;)")


def parse_entry(raw: str) -> tuple[str, str, str]:
    """(year, doi, title fragment) of one reference."""
    year = m.group(1) if (m := YEAR.search(raw)) else ""
    doi = _norm_doi(m.group(0)) if (m := DOI.search(raw)) else ""
    without_doi = DOI.sub(" ", raw)
    quoted = re.search(
        r"[“\"‘]([^”\"’]{12,})[”\"’]|(?<!\w)'([^']{12,})'(?!\w)", without_doi
    )
    if quoted:
        inside = (quoted.group(1) or quoted.group(2)).strip(" .,;:")
        if len(inside.split()) >= 3:
            return year, doi, inside
    segments = [
        s.strip(" ,")
        for s in SEGMENT_BREAK.split(LEADING_SIGNPOST.sub("", without_doi.strip()))
        if s.strip(" ,")
    ]
    # "Surname, First. Title. City: Publisher, Year.": the title is the first
    # segment after the author(s), and may be as short as two words.
    if segments and NAME_SEGMENT.match(segments[0]):
        for seg in segments[1:]:
            if NAME_SEGMENT.match(seg) or FILLER_SEGMENT.match(seg):
                continue  # more authors, a year, initials
            if len(seg.split()) >= 2:
                return year, doi, seg
            break
    # Otherwise guess: the longest stretch, which has to be long enough to be
    # unlikely to match by accident.
    longest = max(segments, key=lambda s: len(s.split()), default="")
    title = longest if len(longest.split()) >= MIN_TITLE_WORDS else ""
    return year, doi, title


def title_score(query: str, choice: str, **_: Any) -> float:
    """How well a reference's title fragment matches a library title.

    Both the full title and the main title (before any subtitle) are tried. A
    fragment may sit inside a title only when the two are of comparable length,
    so a long reference title cannot match a library title that is one word of it
    ("Capital in the Twenty-First Century" is not "Capital").
    """
    best = 0.0
    for variant in {choice, choice.split(":")[0].strip()}:
        if not variant:
            continue
        shorter, longer = sorted((len(query), len(variant)))
        if longer and shorter / longer >= MIN_LENGTH_RATIO:
            score = fuzz.partial_ratio(query, variant)
        else:
            score = fuzz.token_sort_ratio(query, variant)
        best = max(best, score)
    return best


def collect_entries(store: Store, source_id: int) -> list[Entry]:
    """Every footnote and bibliography entry in a source."""
    out: list[Entry] = []
    rows = store.conn.execute(
        "SELECT * FROM blocks WHERE source_id=? AND (kind='footnote' OR "
        "heading_path <> '') ORDER BY seq",
        (source_id,),
    ).fetchall()
    for block in rows:
        is_note = block["kind"] == "footnote"
        last_heading = (block["heading_path"] or "").split(" > ")[-1].strip()
        if not is_note and not REFERENCE_HEADING.match(last_heading):
            continue
        where = loc_label([block]) or ("a footnote" if not is_note else "")
        where = (where + (" (footnote)" if is_note else "")).strip() or "a footnote"
        parts: list[str] = []
        for line in (block["text"] or "").splitlines():
            parts.extend(ENTRY_START.split(line) if not is_note else line.split(";"))
        for raw in parts:
            raw = " ".join(raw.split())
            if len(raw) < 15:
                continue
            year, doi, title = parse_entry(raw)
            if year or doi or title:
                out.append(Entry(block["seq"], where.strip(), raw, year, doi, title))
    return out


def rebuild_references(project: Project, store: Store) -> int:
    """Parse and match every source's references again; returns entries stored.

    Done for all sources together, since a newly ingested book can be the match
    for entries elsewhere.
    """
    sources = store.sources()
    # Writer notes can cite real works, but are never a work another source cites.
    targets = [s for s in sources if str(s["role"] or "") != "writer_notes"]
    titles = {s["id"]: (s["title"] or "").lower() for s in targets if s["title"]}
    years = {s["id"]: str(s["year"] or "") for s in targets}
    by_doi = {_norm_doi(s["doi"]): s["id"] for s in targets if s["doi"]}
    candidates = [
        c
        for c in CommitmentsStore(project).candidates()
        if c.get("title") or c.get("ref")
    ]
    cand_titles = {c["id"]: str(c.get("title") or "").lower() for c in candidates}
    cand_doi: dict[str, Any] = {}
    for c in candidates:
        match = DOI.search(str(c.get("ref", "")))
        if match:
            cand_doi[_norm_doi(match.group(0))] = c["id"]

    surnames = {s["id"]: author_surnames(authors_list(s)) for s in targets}

    def best(
        pool: dict[Any, str],
        entry: Entry,
        year_of: dict[Any, str],
        names_of: dict[Any, list[str]] | None,
    ) -> tuple:
        if not entry.title or not pool:
            return None, 0.0
        short = len(entry.title.split()) <= SHORT_TITLE_WORDS
        raw = fold(entry.raw)
        # Several works can share a title (editions, reprints): take the best
        # one whose year does not contradict the reference's.
        hits = process.extract(
            entry.title.lower(),
            pool,
            scorer=title_score,
            score_cutoff=MATCH_SCORE,
            limit=10,
        )
        for _, score, key in sorted(hits, key=lambda h: -h[1]):
            theirs = year_of.get(key, "")
            if entry.year and theirs and entry.year[:4] != theirs[:4]:
                continue
            if short:
                # Without an author to go on, a short title is not a match: candidates
                # have none, and a source with no authors cannot be checked.
                names = (names_of or {}).get(key, [])
                if not any(n in raw for n in names):
                    continue
            return key, float(score)
        return None, 0.0

    rows: list[tuple] = []
    for source in sources:
        for e in collect_entries(store, source["id"]):
            matched_source = matched_candidate = None
            score = 0.0
            if e.doi and e.doi in by_doi:
                matched_source, score = by_doi[e.doi], 100.0
            elif e.doi and e.doi in cand_doi:
                matched_candidate, score = cand_doi[e.doi], 100.0
            else:
                matched_source, score = best(titles, e, years, surnames)
                if matched_source is None:
                    matched_candidate, score = best(cand_titles, e, {}, None)
            if matched_source == source["id"]:
                matched_source, score = None, 0.0  # a book is not its own citation
            rows.append(
                (
                    source["id"],
                    e.block_seq,
                    e.loc,
                    e.raw,
                    e.year,
                    e.doi,
                    matched_source,
                    matched_candidate,
                    score,
                )
            )
    with store.conn:
        store.conn.execute("DELETE FROM references_out")
        store.conn.executemany(
            "INSERT INTO references_out(source_id, block_seq, loc, raw, year, doi, "
            "matched_source_id, matched_candidate, score) VALUES(?,?,?,?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


def local_graph(
    project: Project, target: str, limit: int | None = None
) -> dict[str, Any] | None:
    """What a library source cites, and who in the library cites it.

    None if the target is not a library source. With ``limit``, each list is cut
    to that many entries (matched ones first) so a monograph with hundreds of
    footnotes does not flood an agent's context; the totals say what was cut.
    """
    store = Store(project)
    try:
        source = store.source(target)
        if source is None:
            return None
        cite_key = str(source["cite_key"] or source["key"])
        backward = []
        for r in store.conn.execute(
            "SELECT r.*, m.cite_key AS matched_key FROM references_out r "
            "LEFT JOIN sources m ON m.id = r.matched_source_id "
            "WHERE r.source_id=? ORDER BY r.block_seq, r.id",
            (source["id"],),
        ):
            backward.append(
                {
                    "loc": r["loc"],
                    "raw": r["raw"],
                    "year": r["year"],
                    "doi": r["doi"],
                    "in_library": r["matched_key"],
                    "candidate": r["matched_candidate"],
                    "score": r["score"],
                }
            )
        forward = [
            {
                "cited_in": r["cite_key"],
                "loc": r["loc"],
                "as": r["raw"],
                "score": r["score"],
                "where": f"cited in {r['cite_key']} at {r['loc']}",
            }
            for r in store.conn.execute(
                "SELECT r.*, s.cite_key FROM references_out r "
                "JOIN sources s ON s.id = r.source_id "
                "WHERE r.matched_source_id=? ORDER BY s.cite_key, r.block_seq",
                (source["id"],),
            )
        ]
        unmatched = [
            {"doi": b["doi"], "raw": b["raw"], "loc": b["loc"]}
            for b in backward
            if b["doi"] and not b["in_library"] and not b["candidate"]
        ]
        totals = {
            "backward_total": len(backward),
            "forward_total": len(forward),
            "unmatched_with_doi_total": len(unmatched),
        }
        if limit is not None:
            # What is already in the library, then what is on the reading list,
            # then the rest; each in the order it appears in the book.
            backward.sort(
                key=lambda b: (0 if b["in_library"] else 1 if b["candidate"] else 2,)
            )
            backward, forward = backward[:limit], forward[:limit]
            unmatched = unmatched[:limit]
        graph: dict[str, Any] = {
            "cite_key": cite_key,
            "local_backward": backward,
            "local_forward": forward,
            # Unmatched entries with a DOI can be proposed as candidates.
            "unmatched_with_doi": unmatched,
            **totals,
            "local_note": (
                "Parsed from the library's own footnotes and bibliographies; the raw "
                "text is the source's wording, and a match is a heuristic (a DOI, or "
                "a close title in a compatible year), not a verified identity."
            ),
        }
        if limit is not None and any(
            totals[k] > limit
            for k in ("backward_total", "forward_total", "unmatched_with_doi_total")
        ):
            graph["local_truncated"] = (
                f"Showing at most {limit} of each list ({totals['backward_total']} "
                f"entries cited, {totals['forward_total']} citing it). Ask the writer "
                f"to run `rai refs {cite_key}` for the full list."
            )
        return graph
    finally:
        store.close()


def format_graph(graph: dict[str, Any]) -> str:
    lines = [f"{graph['cite_key']} cites ({len(graph['local_backward'])} entries):"]
    for b in graph["local_backward"]:
        mark = (
            f"-> {b['in_library']}"
            if b["in_library"]
            else f"-> {b['candidate']}"
            if b["candidate"]
            else ""
        )
        lines.append(f"  {b['loc']}: {b['raw'][:110]} {mark}".rstrip())
    lines.append(f"Cited by ({len(graph['local_forward'])}):")
    for f in graph["local_forward"]:
        lines.append(f"  {f['where']}")
    if graph["unmatched_with_doi"]:
        lines.append("Not in the library, with a DOI (candidates to propose):")
        lines += [f"  {u['doi']}" for u in graph["unmatched_with_doi"]]
    return "\n".join(lines)


__all__ = ["rebuild_references", "local_graph", "format_graph", "parse_entry"]
