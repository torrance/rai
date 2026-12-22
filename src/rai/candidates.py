"""Reading candidate works: metadata, open full text, profiles, the queue.

Metadata comes from OpenAlex (DOI lookups are free with a free key). Full text
is looked for in OpenAlex's open-access locations, then Unpaywall, then arXiv.
Everything fetched is cached under ``<project>/.rai/candidates/`` and kept
separate from the library.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from .config import Project, estimate_tokens
from .extract import extract, extract_html_string
from .memory import (
    CANDIDATE_BIB_FIELDS,
    CANDIDATE_DECISIONS,
    CANDIDATE_FIELDS,
    CommitmentsStore,
    normalise_bib,
)
from .output import (
    MAX_TOOL_OUTPUT_BYTES,
    MAX_TOOL_OUTPUT_TOKENS,
    clip_tool_text,
    next_call,
)
from .provenance import ToolResult, candidate_provenance
from .references import MATCH_SCORE, author_surnames, fold, title_score
from .refs import (
    is_doi,
    is_openalex_id,
    normalise_doi,
    normalise_openalex_id,
    ref_key,
)
from .store import Store, authors_list, is_metadata_only, now

UA = "rai/0.1 (non-fiction research harness; mailto:{email})"
OPENALEX_BASE = "https://api.openalex.org"
POSSIBLE_SCORE = 85
TRACE_ABSTRACT_CHARS = 600
MIN_CANDIDATE_HTML_WORDS = 400

log = logging.getLogger("rai.candidates")


def candidate_id(ref: str) -> str:
    return hashlib.sha1(ref_key(ref).encode()).hexdigest()[:12]


def _metadata_fields(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": str(meta.get("title") or "").strip(),
        **normalise_bib(meta, type_key="type"),
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _metadata_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    meta = payload.get("metadata")
    if not isinstance(meta, dict):
        meta = payload
    return _metadata_fields(meta)


def _metadata_sidecar(data: dict[str, Any]) -> dict[str, Any]:
    meta = data.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
    return {
        "ref": str(data.get("ref") or ""),
        "doi": str(data.get("doi") or meta.get("doi") or ""),
        "url": str(data.get("url") or meta.get("url") or ""),
        "openalex_id": str(meta.get("openalex_id") or ""),
        "metadata": meta,
    }


def _write_metadata_sidecar(folder: Path, data: dict[str, Any]) -> None:
    """Keep a small metadata file beside the full candidate cache."""
    try:
        (folder / "metadata.json").write_text(
            json.dumps(_metadata_sidecar(data), ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass


def _ref_aliases(payload: dict[str, Any]) -> list[str]:
    meta = payload.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
    values = [
        payload.get("ref"),
        payload.get("doi"),
        payload.get("url"),
        payload.get("openalex_id"),
        meta.get("doi"),
        meta.get("url"),
        meta.get("openalex_id"),
    ]
    return [str(value).strip() for value in values if str(value or "").strip()]


_ALIAS_INDEX: dict[str, tuple[tuple, dict[str, dict[str, Any]]]] = {}


def _folder_payload(folder: Path) -> dict[str, Any] | None:
    if not folder.is_dir():
        return None
    for name in ("metadata.json", "candidate.json"):
        data = _read_json(folder / name)
        if data is not None:
            return data
    return None


def _payload_sig(path: Path) -> tuple[str, str, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (path.parent.name, path.name, st.st_mtime_ns, st.st_size)


def _payload_index(project: Project) -> dict[str, dict[str, Any]]:
    """Every cached read's payload, keyed by each of its reference keys."""
    root = project.candidates_dir
    if not root.is_dir():
        return {}
    sig = tuple(
        sorted(
            item
            for pattern in ("*/metadata.json", "*/candidate.json")
            for path in root.glob(pattern)
            if (item := _payload_sig(path)) is not None
        )
    )
    hit = _ALIAS_INDEX.get(str(root))
    if hit and hit[0] == sig:
        return hit[1]
    index: dict[str, dict[str, Any]] = {}
    try:
        folders = sorted(root.iterdir())
    except OSError:
        return {}
    for folder in folders:
        data = _folder_payload(folder) if folder.is_dir() else None
        if data is None:
            continue
        for alias in _ref_aliases(data):
            key = ref_key(alias)
            if key:
                index.setdefault(key, data)
    _ALIAS_INDEX[str(root)] = (sig, index)
    return index


def _cached_payload(project: Project, ref: str) -> dict[str, Any] | None:
    ref = str(ref or "").strip()
    if not ref:
        return None
    exact = project.candidates_dir / candidate_id(ref)
    data = _folder_payload(exact)
    if data is not None:
        return data
    # A candidate can be read by one alias (DOI, OpenAlex URL/ID) and saved by
    # another.
    return _payload_index(project).get(ref_key(ref))


def _cached_metadata(project: Project, ref: str) -> dict[str, Any]:
    """Bibliographic metadata from the cached read_candidate result, if any."""
    data = _cached_payload(project, ref)
    return _metadata_from_payload(data) if data is not None else {}


def candidate_aliases(project: Project, ref: str) -> set[str]:
    """Every identifier key the cached read knows for a candidate work."""
    keys = {ref_key(ref)}
    data = _cached_payload(project, ref)
    if data is not None:
        keys.update(ref_key(alias) for alias in _ref_aliases(data))
    return {key for key in keys if key}


def candidate_metadata_index(project: Project) -> dict[str, dict[str, Any]]:
    """Cached bibliographic metadata, keyed by every known reference alias."""
    return {
        key: _metadata_from_payload(data)
        for key, data in _payload_index(project).items()
    }


def candidate_metadata(
    project: Project,
    candidate: dict[str, Any],
    index: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Display metadata for a candidate, falling back to its cached read."""
    meta = {
        "title": str(candidate.get("title") or "").strip(),
        **normalise_bib(candidate),
    }
    ref = str(candidate.get("ref") or "")
    cached = (
        index.get(ref_key(ref), {})
        if index is not None
        else _cached_metadata(project, ref)
    )
    for key in CANDIDATE_BIB_FIELDS:
        if key in {"is_retracted", "is_oa"}:
            if not meta.get(key) and cached.get(key):
                meta[key] = True
        elif meta.get(key) in (None, "", []) and cached.get(key) not in (None, "", []):
            meta[key] = cached[key]
    if not meta["title"]:
        meta["title"] = cached.get("title", "")
    return meta


@dataclass(frozen=True)
class LibraryIndex:
    by_key: dict[str, Any]
    titled: list[tuple[str, list[str], Any]]
    by_source_key: dict[str, Any]


@dataclass(frozen=True)
class EffectiveReading:
    """One reading record per work, keyed for the library and unheld list."""

    by_source: dict[str, dict[str, Any]]
    unheld: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class ReadingTarget:
    """Where a reading record belongs, and whether the work is listed."""

    source_key: str
    cite_key: str
    listed: bool


def library_index(store: Store) -> LibraryIndex:
    """Matchable library sources by identifier, title+authors, and immutable key."""
    by_key: dict[str, Any] = {}
    by_source_key: dict[str, Any] = {}
    titled = []
    idents = store.source_identifiers()
    for row in store.sources():
        if str(row["role"] or "") == "writer_notes":
            continue
        source_key = str(row["key"] or "")
        if source_key:
            by_source_key.setdefault(source_key, row)
            by_key.setdefault("source:" + source_key, row)
        for value in (row["doi"], row["url"]):
            key = ref_key(str(value or ""))
            if key:
                by_key.setdefault(key, row)
        for ident in idents.get(int(row["id"]), []):
            by_key.setdefault(ident, row)
        title = fold(str(row["title"] or "")).lower()
        surnames = author_surnames(authors_list(row))
        if title:
            titled.append((title, surnames, row))
    return LibraryIndex(by_key, titled, by_source_key)


_TRAILING_BRACKETS = re.compile(r"\s*[\(\[][^()\[\]]*[\)\]]\s*$")


def _match_title(value: str) -> str:
    """A candidate title for matching, without a trailing agent-added note."""
    title = fold(str(value or "")).lower().strip()
    stripped = _TRAILING_BRACKETS.sub("", title).strip()
    return stripped or title


def library_match(
    index: LibraryIndex,
    candidate: dict[str, Any],
    meta: dict[str, Any],
    aliases: set[str],
    rejected: set[str] | None = None,
) -> tuple[Any | None, str]:
    """The matching library source, skipping the writer's rejected source keys."""
    rejected = rejected or set()
    for key in [ref_key(str(candidate.get("ref") or "")), *sorted(aliases)]:
        row = index.by_key.get(key) if key else None
        if row is not None and str(row["key"] or "") not in rejected:
            return row, "identifier"
    title = _match_title(str(meta.get("title") or candidate.get("title") or ""))
    surnames = set(author_surnames(meta.get("authors") or []))
    if not title or not surnames:
        return None, ""
    best, best_score = None, 0.0
    for lib_title, lib_surnames, row in index.titled:
        if str(row["key"] or "") in rejected:
            continue
        if not surnames & set(lib_surnames):
            continue
        score = title_score(title, lib_title)
        if score >= MATCH_SCORE and score > best_score:
            best, best_score = row, score
    if best is not None:
        return best, "title_and_author"
    return None, ""


def possible_library_matches(
    index: LibraryIndex,
    title: str,
    candidate_id: str,
    judgements: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Every close library title the writer has not rejected."""
    title = _match_title(title)
    if not title:
        return []
    found: list[tuple[float, Any]] = []
    for lib_title, _, row in index.titled:
        source_key = str(row["key"] or "")
        judgement = judgements.get((candidate_id, source_key))
        if judgement and judgement["judgement"] == "different":
            continue
        score = title_score(title, lib_title)
        if score >= POSSIBLE_SCORE:
            found.append((score, row))
    found.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "source_key": str(row["key"] or ""),
            "cite_key": str(row["cite_key"] or row["key"] or ""),
            "title": str(row["title"] or ""),
            "authors": authors_list(row),
            "year": str(row["year"] or ""),
            "metadata_only": is_metadata_only(row),
            "score": score,
        }
        for score, row in found
    ]


def reading_done(reading: dict[str, Any] | None) -> bool:
    """Whether the writer has read what the list recommended, or the whole work."""
    return (
        bool(reading)
        and str(reading.get("status") or "") in {"read", "studied"}
        and str(reading.get("scope") or "") in {"", "recommended"}
    )


def reading_in_progress(reading: dict[str, Any] | None) -> bool:
    """Whether a reading record shows work begun but not finished."""
    return (
        bool(reading)
        and not reading_done(reading)
        and str(reading.get("status") or "") in {"skimmed", "read", "studied"}
    )


def candidate_number(candidate: dict[str, Any]) -> int:
    """The number in a candidate id, for stable ordering (C2 before C10)."""
    cid = str(candidate.get("id") or "").strip().upper()
    return int(cid[1:]) if cid[:1] == "C" and cid[1:].isdigit() else 0


READING_LIST_SECTIONS: tuple[tuple[str, str], ...] = (
    ("shortlisted", "Shortlisted"),
    ("maybe", "Maybe pile"),
    ("read", "Read"),
    ("dismissed", "Not shown again"),
)
SECTION_NAMES = tuple(name for name, _ in READING_LIST_SECTIONS)


def candidate_section(candidate: dict[str, Any]) -> str:
    """The reading-list section this candidate belongs to."""
    if candidate.get("status") == "dismissed":
        return "dismissed"
    if reading_done(candidate.get("reading")):
        return "read"
    return str(candidate.get("status") or "")


def _choose_record(
    library_record: dict[str, Any] | None,
    candidate_record: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The later of a library and C record; the library wins an exact tie."""
    if library_record and candidate_record:
        library_ts = str(library_record.get("ts") or library_record.get("date") or "")
        candidate_ts = str(
            candidate_record.get("ts") or candidate_record.get("date") or ""
        )
        if candidate_ts > library_ts:
            return {**candidate_record, "from": "candidate"}
        return {**library_record, "from": "source"}
    if library_record:
        return {**library_record, "from": "source"}
    if candidate_record:
        return {**candidate_record, "from": "candidate"}
    return None


def with_library_status(
    project: Project, items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Copy candidates with their library match and the writer's reading status."""

    def annotated(
        item: dict[str, Any],
        row: Any | None,
        reading: dict[str, dict[str, Any]],
        basis: str = "",
        possible: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        library_key = (
            str(row["cite_key"] or row["key"] or "") if row is not None else ""
        )
        candidate_key = str(item.get("id") or "").strip().upper()
        library_record = reading.get(library_key) if library_key else None
        candidate_record = reading.get(candidate_key) if candidate_key else None
        record = _choose_record(library_record, candidate_record)
        return {
            **item,
            "in_library": library_key or None,
            "library_title": str(row["title"] or "") if row is not None else "",
            "library_authors": authors_list(row) if row is not None else [],
            "library_year": str(row["year"] or "") if row is not None else "",
            "library_metadata_only": bool(row) and is_metadata_only(row),
            "reading": record,
            "reading_status": record["status"] if record else None,
            "match_basis": basis,
            "possible_matches": possible or [],
        }

    if not project.db_path.exists():
        reading = CommitmentsStore(project).reading_statuses()
        return [annotated(item, None, reading) for item in items]
    store = Store(project)
    try:
        lib = library_index(store)
        meta_index = candidate_metadata_index(project)
        commitments = CommitmentsStore(project)
        reading = commitments.reading_statuses(store)
        judgements = commitments.library_judgements()
        out = []
        for candidate in items:
            meta = candidate_metadata(project, candidate, index=meta_index)
            candidate_id = str(candidate.get("id") or "").strip().upper()
            rejected = {
                source_key
                for (judged_id, source_key), judgement in judgements.items()
                if judged_id == candidate_id and judgement["judgement"] == "different"
            }
            same = [
                judgement
                for (judged_id, _), judgement in judgements.items()
                if judged_id == candidate_id and judgement["judgement"] == "same"
            ]
            present_same = [
                judgement
                for judgement in same
                if judgement["source_key"] in lib.by_source_key
            ]
            if present_same:
                latest = max(
                    present_same,
                    key=lambda judgement: (
                        judgement.get("ts") or judgement.get("date") or "",
                        judgement.get("order", 0),
                    ),
                )
                row = lib.by_source_key[latest["source_key"]]
                basis = "confirmed_by_writer"
            elif same:
                # The writer confirmed a source that is no longer available.
                # Do not silently substitute an automatic match.
                row, basis = None, ""
            else:
                row, basis = library_match(
                    lib,
                    candidate,
                    meta,
                    candidate_aliases(project, str(candidate.get("ref") or "")),
                    rejected,
                )
            possible = (
                []
                if row is not None or candidate.get("status") == "dismissed"
                else possible_library_matches(
                    lib,
                    str(meta.get("title") or candidate.get("title") or ""),
                    candidate_id,
                    judgements,
                )
            )
            out.append(annotated(candidate, row, reading, basis, possible))
        return out
    finally:
        store.close()


def effective_reading(
    project: Project, candidates: list[dict[str, Any]] | None = None
) -> EffectiveReading:
    """The writer's reading, one record per work, as the list and briefing use it."""
    commitments = CommitmentsStore(project)
    statuses = commitments.reading_statuses()
    by_source = {
        key: {**record, "from": "source"}
        for key, record in statuses.items()
        if not str(record.get("source_key") or "").startswith("candidate:")
    }
    if candidates is None:
        candidates = with_library_status(project, commitments.candidates())
    unheld: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        candidate_id = str(candidate.get("id") or "").strip().upper()
        if not candidate_id:
            continue
        candidate_record = statuses.get(candidate_id)
        if candidate.get("in_library"):
            chosen = _choose_record(
                by_source.get(candidate["in_library"]), candidate_record
            )
            if chosen:
                if chosen.get("from") == "candidate":
                    by_source[candidate["in_library"]] = {
                        **chosen,
                        "candidate": candidate_id,
                    }
        elif candidate_record:
            chosen = _choose_record(None, candidate_record)
            if chosen:
                unheld[candidate_id] = {**chosen, "candidate": candidate_id}
    return EffectiveReading(by_source=by_source, unheld=unheld)


def reading_target(project: Project, work: str) -> ReadingTarget | None:
    """Resolve a cite key, library key or C id to where a reading record belongs."""
    work = str(work or "").strip()
    candidate_id = work.upper()
    candidate = None
    if candidate_id.startswith("C") and candidate_id[1:].isdigit():
        candidate = CommitmentsStore(project).find_candidate(candidate_id)
    if candidate is not None:
        candidate_id = str(candidate["id"]).strip().upper()
        annotated = with_library_status(project, [candidate])[0]
        source = None
        if annotated["in_library"]:
            store = Store(project)
            try:
                source = store.source(annotated["in_library"])
            finally:
                store.close()
        if source is not None:
            source_key = str(source["key"] or "")
            cite_key = str(
                source["cite_key"] or annotated["in_library"] or candidate_id
            )
        else:
            source_key = f"candidate:{candidate_id}"
            cite_key = candidate_id
        return ReadingTarget(source_key=source_key, cite_key=cite_key, listed=True)

    store = Store(project)
    try:
        source = store.source(work)
        if source is None:
            return None
        source_key = str(source["key"] or "")
        cite_key = str(source["cite_key"] or work)
    finally:
        store.close()
    listed = any(
        candidate_match["in_library"] in {cite_key, source_key}
        for candidate_match in with_library_status(
            project, CommitmentsStore(project).candidates()
        )
    )
    return ReadingTarget(source_key=source_key, cite_key=cite_key, listed=listed)


def authors_label(authors: list[str]) -> str:
    names = [str(a).strip() for a in authors if str(a).strip()]
    if not names:
        return "Unknown author"
    if len(names) > 3:
        return "; ".join(names[:3]) + "; et al."
    return "; ".join(names)


def year_label(year: str) -> str:
    return str(year or "").strip() or "n.d."


def reference_link(ref: str) -> str:
    ref = str(ref or "").strip()
    if not ref:
        return "-"
    if is_doi(ref):
        url = f"https://doi.org/{normalise_doi(ref)}"
    elif is_openalex_id(ref):
        url = f"https://openalex.org/{normalise_openalex_id(ref)}"
    elif ref.startswith(("http://", "https://")):
        url = ref
    else:
        return ref
    return f"[{url}]({url})"


def candidate_ref_label(candidate: dict[str, Any]) -> str:
    """The reference to show for a candidate, hiding internal source: refs."""
    ref = str(candidate.get("ref") or "")
    if ref.startswith("source:"):
        return str(candidate.get("in_library") or ref.removeprefix("source:"))
    return ref


def _with_cached_metadata(project: Project, entry: dict[str, Any]) -> dict[str, Any]:
    """Fill bibliographic fields from the cached read_candidate metadata.

    Bibliographic fields are never taken from the agent's entry: they come from
    the cached read, so a model cannot invent authors, years or venues.
    """
    enriched = {
        key: value for key, value in entry.items() if key not in CANDIDATE_BIB_FIELDS
    }
    cached = _cached_metadata(project, str(entry.get("url_or_doi") or ""))
    for key in CANDIDATE_BIB_FIELDS:
        if key in cached:
            enriched[key] = cached[key]
    if not str(enriched.get("title") or "").strip():
        enriched["title"] = cached.get("title") or ""
    return enriched


def _client() -> httpx.Client:
    email = os.environ.get("UNPAYWALL_EMAIL", "unknown@example.org")
    return httpx.Client(
        timeout=60,
        follow_redirects=True,
        headers={"User-Agent": UA.format(email=email)},
    )


def _oa_params(**extra: Any) -> dict[str, Any]:
    return {k: v for k, v in extra.items() if v is not None}


def _oa_headers() -> dict[str, str]:
    if key := os.environ.get("OPENALEX_API_KEY"):
        return {"Authorization": f"Bearer {key}"}
    return {}


def _redact_secrets(text: str) -> str:
    redacted = re.sub(r"api_key=[^&\s'\"]+", "api_key=[REDACTED]", text)
    if key := os.environ.get("OPENALEX_API_KEY"):
        redacted = redacted.replace(key, "[REDACTED]")
    return redacted


def _abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    positions = [(i, word) for word, idx in inverted.items() for i in idx]
    return " ".join(w for _, w in sorted(positions))


def _oa_urls(w: dict[str, Any]) -> list[str]:
    oa_urls = []
    for loc in [w.get("best_oa_location") or {}, *(w.get("locations") or [])]:
        for k in ("pdf_url", "landing_page_url"):
            if loc.get(k) and loc.get("is_oa"):
                oa_urls.append(loc[k])
    top_oa = (w.get("open_access") or {}).get("oa_url")
    if top_oa:
        oa_urls.append(top_oa)
    return list(dict.fromkeys(oa_urls))


def _summarise_openalex_work(w: dict[str, Any]) -> dict[str, Any]:
    primary = (w.get("primary_location") or {}).get("source") or {}
    doi = normalise_doi(str(w.get("doi") or "")) if w.get("doi") else ""
    raw_id = str(w.get("id") or "")
    oa_id = normalise_openalex_id(raw_id) if raw_id else ""
    oa_urls = _oa_urls(w)
    landing = (w.get("primary_location") or {}).get("landing_page_url") or ""
    url = (
        f"https://doi.org/{doi}"
        if doi
        else (landing or (f"https://openalex.org/{oa_id}" if oa_id else ""))
    )
    return {
        "openalex_id": oa_id,
        "doi": doi,
        "url": url,
        "title": w.get("display_name") or w.get("title") or "",
        "authors": [
            a["author"]["display_name"]
            for a in w.get("authorships", [])[:8]
            if (a.get("author") or {}).get("display_name")
        ],
        "year": w.get("publication_year"),
        "type": w.get("type", ""),
        "venue": primary.get("display_name", ""),
        "peer_reviewed_venue": primary.get("type") == "journal",
        "cited_by_count": w.get("cited_by_count"),
        "is_retracted": w.get("is_retracted", False),
        "is_oa": (w.get("open_access") or {}).get("is_oa", False),
        "oa_urls": oa_urls,
        "abstract": _abstract(w.get("abstract_inverted_index")),
    }


def openalex(client: httpx.Client, doi: str) -> dict[str, Any] | None:
    resp = client.get(
        f"{OPENALEX_BASE}/works/doi:{doi}",
        params=_oa_params(),
        headers=_oa_headers(),
    )
    if resp.status_code != 200:
        return None
    return _summarise_openalex_work(resp.json())


def unpaywall(client: httpx.Client, doi: str) -> list[str]:
    email = os.environ.get("UNPAYWALL_EMAIL")
    if not email:
        return []
    resp = client.get(f"https://api.unpaywall.org/v2/{doi}", params={"email": email})
    if resp.status_code != 200:
        return []
    data = resp.json()
    urls = []
    for loc in [data.get("best_oa_location") or {}, *(data.get("oa_locations") or [])]:
        for k in ("url_for_pdf", "url"):
            if loc.get(k):
                urls.append(loc[k])
    return list(dict.fromkeys(urls))


def _arxiv_pdf(ref: str) -> str | None:
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([\w.\-/]+?)(?:v\d+)?(?:\.pdf)?$", ref)
    if not m:
        m = re.search(r"10\.48550/arxiv\.([\w.\-]+)", ref, re.IGNORECASE)
    return f"https://arxiv.org/pdf/{m.group(1)}" if m else None


def _fetch(
    client: httpx.Client, url: str, folder: Path
) -> tuple[Path | None, dict[str, Any]]:
    attempt: dict[str, Any] = {
        "url": url,
        "status": "",
        "http_status": 0,
        "detail": "",
    }
    try:
        resp = client.get(url)
    except httpx.HTTPError as exc:
        attempt["status"] = "http_error"
        attempt["detail"] = f"{type(exc).__name__}: {_redact_secrets(str(exc))}"
        return None, attempt
    attempt["http_status"] = resp.status_code
    if resp.status_code != 200:
        attempt["status"] = "http_error"
        attempt["detail"] = f"HTTP {resp.status_code}"
        return None, attempt
    if not resp.content:
        attempt["status"] = "empty_text"
        attempt["detail"] = "empty response body"
        return None, attempt
    ctype = resp.headers.get("content-type", "")
    if "pdf" in ctype or resp.content[:5] == b"%PDF-":
        path = folder / "source.pdf"
    elif "html" in ctype or "text" in ctype:
        path = folder / "source.html"
    else:
        attempt["status"] = "empty_text"
        attempt["detail"] = f"unsupported content type: {ctype or 'unknown'}"
        return None, attempt
    path.write_bytes(resp.content)
    attempt["status"] = "fetched"
    return path, attempt


def _assign_pdf_headings(path: Path, blocks: list[dict]) -> None:
    """PyMuPDF text has no headings; borrow them from the PDF outline."""
    try:
        import pymupdf

        with pymupdf.open(path) as doc:
            toc = doc.get_toc()
    except Exception:  # noqa: BLE001
        return
    starts = sorted((page, title) for level, title, page in toc if level <= 2)
    for b in blocks:
        current = ""
        for page, title in starts:
            if page <= (b.get("page_index") or 0):
                current = title
        b["heading_path"] = current


def _sections(blocks: list[dict]) -> list[dict]:
    sections: list[dict] = []
    for b in blocks:
        name = (b.get("heading_path") or "Untitled").split(" > ")[0]
        if not sections or sections[-1]["heading"] != name:
            sections.append({"heading": name, "blocks": []})
        sections[-1]["blocks"].append(b)
    return sections


def _text(
    blocks: list[dict],
    max_tokens: int | None = None,
    *,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES - 4_000,
) -> tuple[str, bool, int]:
    """Render blocks to budget; return (text, truncated, next_block_index).

    ``next_block_index`` is relative to ``blocks``: the first block not
    shown (a clip-consumed first block counts as shown), or ``len(blocks)``
    when nothing was truncated. A block that does not fit mid-page is
    deferred (no marker line); a first block that alone exceeds the
    budget is clip-consumed so paging always makes progress.
    """
    out, used, used_bytes = [], 0, 0
    last_page = None
    for index, b in enumerate(blocks):
        line = b["text"]
        if b.get("page_label") and b["page_label"] != last_page:
            line = f"[p. {b['page_label']}] {line}"
            last_page = b["page_label"]
        line_bytes = len(line.encode("utf-8")) + (2 if out else 0)
        est = estimate_tokens(line)
        if (
            max_tokens and used + est > max_tokens
        ) or used_bytes + line_bytes > max_bytes:
            if not out:
                budget = max_bytes
                if max_tokens:
                    budget = min(budget, max(512, max_tokens * 4))
                clipped, _omitted = clip_tool_text(
                    line,
                    limit_bytes=budget,
                    hint="Ask for a smaller section or a narrower heading.",
                )
                out.append(clipped)
                return "\n\n".join(out), True, index + 1
            return "\n\n".join(out), True, index
        used += est
        used_bytes += line_bytes
        out.append(line)
    return "\n\n".join(out), False, len(blocks)


DECISION_PHRASES = {
    "shortlisted": "The writer added this to their shortlist",
    "maybe": "The writer put this on their maybe pile",
    "dismissed": "The writer asked not to see this again",
}


def previous_decision(found: dict[str, Any]) -> dict[str, str]:
    text = DECISION_PHRASES.get(found["status"], found["status"])
    return {
        "id": found["id"],
        "status": f"{text} ({found['id']})",
        "decision": found["status"],
        "note": found["note"],
    }


def _previous_decision(
    project: Project, ref: str, data: dict[str, Any]
) -> dict[str, str] | None:
    lookup = data.get("doi") or data.get("url") or ref
    found = CommitmentsStore(project).find_candidate(
        lookup, aliases=candidate_aliases(project, ref)
    )
    return previous_decision(found) if found is not None else None


MAX_PROFILE_SECTIONS = 200
ABSTRACT_PREVIEW_CHARS = 1_500


def _capped_metadata(metadata: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Copy metadata and shorten a long abstract for the tool result."""
    out = dict(metadata)
    abstract = str(out.get("abstract") or "").strip()
    if len(abstract) > ABSTRACT_PREVIEW_CHARS:
        out["abstract"] = abstract[:ABSTRACT_PREVIEW_CHARS].rstrip() + " [...]"
        return out, True
    return out, False


def _candidate_access(
    data: dict[str, Any], folder: Path
) -> tuple[str, list[dict[str, Any]]]:
    """Say what is available without claiming a copy when one was fetched."""
    attempts = list(data.get("attempts") or [])
    blocks = data.get("blocks") or []
    abstract = str((data.get("metadata") or {}).get("abstract") or "").strip()
    if blocks:
        return ("full text" if abstract else "full text; no abstract"), attempts
    if attempts:
        if any(
            a.get("status") in {"extracted", "unreadable_pdf", "empty_text", "fetched"}
            for a in attempts
        ):
            return "full text fetched but not readable", attempts
        if abstract:
            return "abstract only", attempts
        if any(
            a.get("status") in {"short_html", "empty_html"}
            or a.get("http_status") == 200
            for a in attempts
        ):
            return "full text fetched but not readable", attempts
        return "no free copy found; may need library access", attempts
    # Old caches have no attempts: derive the state from what is on disk.
    fetched = bool(data.get("text_url")) or any(
        (folder / name).exists() for name in ("source.pdf", "source.html")
    )
    if fetched:
        return "full text fetched but not readable", attempts
    if abstract:
        return "abstract only", attempts
    return "no free copy found; may need library access", attempts


def _bound_candidate_result(
    result: dict[str, Any], *, max_bytes: int
) -> dict[str, Any]:
    """Keep a candidate view inside the tool budget, trimming whole sections."""
    budget = max_bytes - 2_000

    def size() -> int:
        return len(json.dumps(result, ensure_ascii=False).encode("utf-8"))

    if size() <= budget:
        return result
    for key in ("table_of_contents", "attempts", "headings"):
        items = list(result.get(key) or [])
        original = len(items)
        while items and size() > budget:
            items.pop()
            result[key] = items
        if key == "table_of_contents" and len(items) < original:
            result["table_of_contents_truncated"] = True
    for key in (
        "text",
        "opening_section",
        "closing_section",
        "abstract",
        "heading",
        "error",
        "url",
        "full_text_source",
    ):
        value = str(result.get(key) or "")
        if not value or size() <= budget:
            continue
        overflow = size() - budget + 500
        limit = max(512, len(value.encode("utf-8")) - overflow)
        result[key], _omitted = clip_tool_text(
            value,
            limit_bytes=limit,
            hint="Ask for a section by heading to read a smaller part.",
        )
    if size() > budget and isinstance(result.get("metadata"), dict):
        result["metadata"] = {
            "title": str(result["metadata"].get("title") or "")[:2_000]
        }
    result["truncated"] = True
    has_reading = any(
        result.get(key)
        for key in ("text", "opening_section", "closing_section", "abstract")
    )
    result.setdefault(
        "next",
        "Use read_candidate_section with a heading from the table of contents"
        " to read a smaller part."
        if has_reading
        else "Ask for a C id, metadata, or a narrower heading.",
    )
    return result


def read_candidate(
    project: Project,
    ref: str,
    max_tokens: int | None = None,
    *,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES,
) -> dict[str, Any]:
    max_tokens = max(
        1,
        min(
            max_tokens or project.limits.candidate_max_tokens,
            MAX_TOOL_OUTPUT_TOKENS,
        ),
    )
    cid = candidate_id(ref)
    folder = project.candidates_dir / cid
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "candidate.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
    else:
        data = _build_candidate(project, ref, folder, cid)
        cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    _write_metadata_sidecar(folder, data)

    store = Store(project)
    in_library = store.source_by_doi_or_url(data.get("doi", ""), data.get("url", ""))
    store.close()
    metadata, abstract_truncated = _capped_metadata(data.get("metadata") or {})
    access, attempts = _candidate_access(data, folder)
    header = {
        "candidate_id": cid,
        "metadata": metadata,
        "doi": data.get("doi", ""),
        "url": data.get("url", ""),
        "in_library": in_library["cite_key"] if in_library else None,
        "previous_decision": _previous_decision(project, ref, data),
        "full_text_source": data.get("text_url"),
        "access": access,
        "attempts": attempts,
    }
    if abstract_truncated:
        header["abstract_truncated"] = True
    blocks = data.get("blocks", [])
    if not blocks:
        return _bound_candidate_result(
            {
                **header,
                "read_depth": "abstract only",
                "abstract": metadata.get("abstract", ""),
            },
            max_bytes=max_bytes,
        )
    total = sum(estimate_tokens(b["text"]) for b in blocks)
    if total <= max_tokens:
        text, truncated, _next_block = _text(blocks, max_bytes=max_bytes - 4_000)
        result = {
            **header,
            "read_depth": "full text",
            "tokens": total,
            "text": text,
        }
        if truncated:
            result["truncated"] = True
            result["next"] = (
                "Use read_candidate_section with a heading from the table of "
                "contents to read a smaller part."
            )
        return _bound_candidate_result(result, max_bytes=max_bytes)
    sections = _sections(blocks)
    all_toc = [
        {
            "heading": s["heading"],
            "tokens": sum(estimate_tokens(b["text"]) for b in s["blocks"]),
        }
        for s in sections
    ]
    toc = all_toc[:MAX_PROFILE_SECTIONS]
    intro, intro_truncated, _intro_next = _text(
        sections[0]["blocks"], max(1, max_tokens // 4), max_bytes=max_bytes - 4_000
    )
    conclusion, conclusion_truncated, _conclusion_next = (
        _text(
            sections[-1]["blocks"],
            max(1, max_tokens // 4),
            max_bytes=max_bytes - 4_000,
        )
        if len(sections) > 1
        else ("", False, 0)
    )
    result = {
        **header,
        "read_depth": "profile (text too long to return whole)",
        "tokens": total,
        "abstract": metadata.get("abstract", ""),
        "table_of_contents": toc,
        "table_of_contents_total": len(all_toc),
        "opening_section": intro,
        "closing_section": conclusion,
        "next_step": "Call read_candidate_section with a heading from the table "
        "of contents to read more.",
    }
    if len(toc) < len(all_toc):
        result["table_of_contents_truncated"] = True
        result["truncated"] = True
        result["next"] = (
            "The table of contents was shortened; use read_candidate_section "
            "with a heading from the table of contents."
        )
    elif intro_truncated or conclusion_truncated:
        result["truncated"] = True
        result["next"] = (
            "Use read_candidate_section with a heading from the table of "
            "contents to read a smaller part."
        )
    return _bound_candidate_result(result, max_bytes=max_bytes)


def _build_candidate(project: Project, ref: str, folder: Path, cid: str) -> dict:
    data: dict[str, Any] = {"ref": ref, "fetched": now(), "attempts": []}
    urls: list[str] = []
    with _client() as client:
        if is_doi(ref):
            doi = normalise_doi(ref)
            data["doi"] = doi
            meta = openalex(client, doi) or {}
            data["metadata"] = meta or {"note": "not found in OpenAlex"}
            urls += meta.get("oa_urls", [])
            urls += unpaywall(client, doi)
        elif is_openalex_id(ref):
            oa_id = normalise_openalex_id(ref)
            work = _fetch_openalex_work(client, openalex_id=oa_id)
            if work is not None:
                meta = _summarise_openalex_work(work)
                data["openalex_id"] = meta["openalex_id"] or oa_id
                data["doi"] = meta["doi"]
                data["url"] = meta["url"]
                data["metadata"] = meta
                urls += meta.get("oa_urls", [])
                if meta["doi"]:
                    urls += unpaywall(client, meta["doi"])
            else:
                data["openalex_id"] = oa_id
                data["url"] = f"https://openalex.org/{oa_id}"
                data["metadata"] = {"note": "not found in OpenAlex"}
        else:
            data["url"] = ref
            data["metadata"] = {}
            urls.append(ref)
        if arxiv := _arxiv_pdf(ref):
            urls.insert(0, arxiv)
        urls.sort(key=lambda u: 0 if u.lower().endswith(".pdf") or "/pdf" in u else 1)
        for url in dict.fromkeys(urls):
            path, attempt = _fetch(client, url, folder)
            data["attempts"].append(attempt)
            if path is None:
                continue
            is_pdf = path.suffix == ".pdf"
            try:
                if is_pdf:
                    result = extract(path, pdf_engine="pymupdf")
                    _assign_pdf_headings(path, result.blocks)
                else:
                    result = extract_html_string(
                        path.read_text("utf-8", errors="replace")
                    )
            except Exception as exc:  # noqa: BLE001
                attempt["status"] = "unreadable_pdf" if is_pdf else "empty_text"
                attempt["detail"] = f"{type(exc).__name__}: {exc}"
                log.debug("Could not extract %s: %s", url, attempt["detail"])
                continue
            for k, v in result.metadata.items():
                if v:
                    data["metadata"].setdefault(k, v)
            if is_pdf:
                if result.blocks and result.status != "needs_ocr":
                    attempt["status"] = "extracted"
                    data["text_url"] = url
                    data["blocks"] = result.blocks
                    break
                attempt["status"] = "unreadable_pdf"
                if result.status == "needs_ocr":
                    attempt["detail"] = "needs OCR"
                elif not result.blocks:
                    attempt["detail"] = "no extractable text"
                log.debug("No usable text from %s: %s", url, attempt["detail"])
            else:
                words = sum(len(b["text"].split()) for b in result.blocks)
                if (
                    result.blocks
                    and result.status != "needs_ocr"
                    and words > MIN_CANDIDATE_HTML_WORDS
                ):
                    attempt["status"] = "extracted"
                    data["text_url"] = url
                    data["blocks"] = result.blocks
                    break
                if result.blocks and 0 < words <= MIN_CANDIDATE_HTML_WORDS:
                    attempt["status"] = "short_html"
                    attempt["detail"] = (
                        f"only {words} words extracted "
                        f"(need > {MIN_CANDIDATE_HTML_WORDS} for full text)"
                    )
                else:
                    attempt["status"] = "empty_html"
                    attempt["detail"] = "no extractable text"
                path.unlink(missing_ok=True)
                log.debug("No usable text from %s: %s", url, attempt["detail"])
                continue
    return data


def read_candidate_section(
    project: Project,
    cid: str,
    heading: str = "",
    max_tokens: int = 9000,
    *,
    offset: int = 0,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES,
) -> dict[str, Any]:
    max_tokens = max(1, min(max_tokens, MAX_TOOL_OUTPUT_TOKENS))
    offset = max(0, int(offset or 0))
    if not isinstance(cid, str) or not re.fullmatch(r"[0-9a-f]{12}", cid):
        return {"error": f"Invalid candidate id {str(cid)[:40]!r}."}
    root = project.candidates_dir.resolve()
    cache = (root / cid / "candidate.json").resolve()
    if not cache.is_relative_to(root) or not cache.exists():
        return {"error": f"No cached candidate {cid}. Call read_candidate first."}
    data = json.loads(cache.read_text(encoding="utf-8"))
    sections = _sections(data.get("blocks", []))
    wanted = heading.strip().lower()
    for s in sections:
        if wanted in s["heading"].lower():
            text, truncated, blocks_shown = _text(
                s["blocks"][offset:], max_tokens, max_bytes=max_bytes - 4_000
            )
            result = {
                "candidate_id": cid,
                "heading": s["heading"],
                "text": text,
            }
            if truncated:
                next_offset = offset + blocks_shown
                result["truncated"] = True
                result["next_offset"] = next_offset
                result["next"] = next_call(
                    "read_candidate_section",
                    candidate_id=cid,
                    heading=s["heading"],
                    offset=next_offset,
                    fallback=f"repeat your call with offset={next_offset}",
                )
            return _bound_candidate_result(result, max_bytes=max_bytes)
    headings = [str(s["heading"])[:120] for s in sections]
    result = {
        "error": f"No section matching {heading!r}.",
        "headings": headings[:40],
        "headings_total": len(headings),
    }
    if len(headings) > 40:
        result["truncated"] = True
        result["next"] = "Ask for a heading closer to the section you want."
    return _bound_candidate_result(result, max_bytes=max_bytes)


READING_LIST_FIELDS = (
    ("Serves", "serves"),
    ("Claim", "claim"),
    ("Evidence", "evidence"),
    ("Standing", "standing"),
    ("Fit", "fit"),
    ("Access", "access"),
)


def _possible_library_line(match: dict[str, Any]) -> str:
    authors = authors_label(match["authors"])
    year = year_label(match["year"])
    return (
        f"**Possibly in your library:** `{match['cite_key']}` "
        f"({authors}, {year}) — tell an agent whether it's the same work"
    )


_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def _reading_date(value: str) -> str:
    try:
        day = date.fromisoformat(str(value or "")[:10])
    except ValueError:
        return str(value or "")
    return f"{day.day} {_MONTHS[day.month - 1]} {day.year}"


def _reading_lines(
    reading: dict[str, Any], section: str, *, markdown: bool = True
) -> list[str]:
    """The writer's reading record, worded for its section."""
    status = str(reading.get("status") or "")
    scope = str(reading.get("scope") or "")
    when = _reading_date(str(reading.get("date") or ""))
    if section == "read":
        what = "the recommended part" if scope == "recommended" else "the whole work"
        label = "**You read:**" if markdown else "you read:"
        line = f"{label} {what} — {status}"
        if when:
            line += f", {when}"
        lines = [line]
        note = str(reading.get("note") or "").strip()
        if note:
            note_label = "**Your note:**" if markdown else "your note:"
            lines.append(f"{note_label} {note}")
        return lines
    if status == "not read":
        word = status
    elif status == "read" and scope and scope != "recommended":
        word = f"read so far: {scope}"
    elif scope == "recommended":
        word = f"{status}: the recommended part"
    elif scope:
        word = f"{status}: {scope}"
    else:
        word = status
    label = "**Your reading:**" if markdown else "your reading:"
    line = f"{label} {word}"
    if when:
        line += f" ({when})"
    return [line]


def _dismissed_line(candidate: dict[str, Any], meta: dict[str, Any]) -> str:
    authors = authors_label(candidate["library_authors"] or meta["authors"])
    year = year_label(candidate["library_year"] or meta["year"])
    title = (
        candidate["library_title"] or meta["title"] or candidate["title"] or "Untitled"
    )
    line = f"- {candidate['id']} · {authors} ({year}) — {title}"
    if candidate["in_library"]:
        line += f" · in your library `{candidate['in_library']}`"
    if candidate["note"]:
        line += f" (your note: {candidate['note']})"
    return line


def section_order(
    candidates: list[dict[str, Any]], section: str
) -> list[dict[str, Any]]:
    """Candidates of one section in reading-list order."""
    group = [
        candidate for candidate in candidates if candidate_section(candidate) == section
    ]
    if section in {"shortlisted", "maybe"}:
        return sorted(
            group,
            key=lambda c: (
                0 if reading_in_progress(c.get("reading")) else 1,
                candidate_number(c),
            ),
        )
    if section == "read":
        return sorted(
            group,
            key=lambda c: (
                str((c.get("reading") or {}).get("date") or ""),
                -candidate_number(c),
            ),
            reverse=True,
        )
    return sorted(group, key=candidate_number)


def _candidate_entry_lines(
    candidate: dict[str, Any], meta: dict[str, Any]
) -> list[str]:
    """One full reading-list entry, held or not."""
    section = candidate_section(candidate)
    authors = authors_label(candidate["library_authors"] or meta["authors"])
    year = year_label(candidate["library_year"] or meta["year"])
    title = (
        candidate["library_title"] or meta["title"] or candidate["title"] or "Untitled"
    )
    lines = [
        f"### {candidate['id']} · {authors} ({year})",
        f"**Title:** {title}",
    ]
    if candidate["in_library"]:
        marker = f"**In your library:** `{candidate['in_library']}`"
        if candidate["library_metadata_only"]:
            marker += " (no text)"
        if candidate["match_basis"] == "confirmed_by_writer":
            marker += " · you confirmed it's the same work"
        lines.append(marker)
    else:
        lines.append("**Not in your library**")
        for possible in candidate["possible_matches"][:3]:
            lines.append(_possible_library_line(possible))
    details = []
    if meta["venue"]:
        details.append(f"**Venue:** {meta['venue']}")
    if meta["work_type"]:
        details.append(f"**Type:** {meta['work_type']}")
    if meta["cited_by_count"] is not None:
        details.append(f"**Cited by:** {meta['cited_by_count']}")
    if meta["is_oa"]:
        details.append("**Open access:** yes")
    if details:
        lines.append(" · ".join(details))
    ref = str(candidate["ref"] or "")
    if ref.startswith("source:"):
        lines.append(f"**Reference:** {candidate_ref_label(candidate)}")
    elif ref:
        lines.append(f"**Reference:** {reference_link(ref)}")
    if meta["is_retracted"]:
        lines.append("**Retracted:** yes")
    lines.append(
        f"**Recommended:** {candidate['verdict'] or '-'} · "
        f"**Assessment basis:** {candidate['read_depth'] or '-'}"
    )
    if candidate.get("reading"):
        lines += _reading_lines(candidate["reading"], section)
    lines += [
        f"- {label}: {str(candidate.get(key, '')).strip() or '-'}"
        for label, key in READING_LIST_FIELDS
    ]
    if candidate["note"]:
        lines.append(f"- Your decision note: {candidate['note']}")
    lines.append("")
    return lines


def render_reading_list(project: Project) -> Path:
    """Write reports/reading-list.md from works the writer has decided about."""
    items = with_library_status(project, CommitmentsStore(project).candidates())
    index: dict[str, dict[str, Any]] | None = None
    lines = [
        "# Reading list",
        "",
        "Works recommended to you, wherever they are: in your library or not. Each "
        "shows what was recommended and why, and what you have read. A work moves to "
        "Read when you have read what was recommended (or the whole work), and stays "
        "there with its record.",
        "",
        "A work is listed only when you say so: 'add this to my shortlist', 'put this "
        "on the maybe pile', or 'don't show me this again'. Tell an agent what you "
        "have read ('I've read chapter 2 of Lafont'), and it updates. If a listed work "
        "may already be in your library, it says so; tell an agent whether it is the "
        "same work.",
        "",
        "The recommendations are the agents' prior assessments, not memory: re-read a "
        "work before relying on its content. Don't edit this file; it is rebuilt from "
        "what you say in chat. To get a work into your library, add it to Zotero "
        "(Connector, or 'Add item by identifier'), then run `rai refresh`.",
        "",
    ]
    if not items:
        lines.append("No works added yet.")
    for name, heading in READING_LIST_SECTIONS:
        group = section_order(items, name)
        if not group:
            continue
        lines += [f"## {heading} ({len(group)})", ""]
        for candidate in group:
            if index is None:
                index = candidate_metadata_index(project)
            meta = candidate_metadata(project, candidate, index=index)
            if name == "dismissed":
                lines.append(_dismissed_line(candidate, meta))
            else:
                lines += _candidate_entry_lines(candidate, meta)
        if name == "dismissed":
            lines.append("")
    path = project.reading_list
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def _library_source(project: Project, ref: str) -> dict[str, str] | None:
    """A library source named by a cite key, key, identifier, or source: ref."""
    wanted = str(ref or "").strip()
    if wanted.startswith("source:"):
        wanted = wanted.removeprefix("source:")
    if not wanted or not project.db_path.exists():
        return None
    store = Store(project)
    try:
        row = store.source(wanted)
        if row is None:
            key = ref_key(wanted)
            row = library_index(store).by_key.get(key) if key else None
        if row is None:
            return None
        return {
            "key": str(row["key"] or ""),
            "cite_key": str(row["cite_key"] or ""),
            "role": str(row["role"] or ""),
        }
    finally:
        store.close()


CANDIDATE_REQUIRED = ("url_or_doi", *CANDIDATE_FIELDS)


def _missing_for_new(
    project: Project,
    entry: dict[str, Any],
    ref: str,
    aliases: set[str],
) -> dict[str, Any] | None:
    """Reject incomplete fields only when this call would create a new entry."""
    if CommitmentsStore(project).find_candidate(ref, aliases=aliases) is not None:
        return None
    missing = [
        field for field in CANDIDATE_REQUIRED if not str(entry.get(field, "")).strip()
    ]
    if not missing:
        return None
    return {
        "ok": False,
        "error": "Missing required fields for a new work: " + ", ".join(missing) + ".",
        "title": str(entry.get("title", "")).strip(),
    }


def _save_one(
    project: Project,
    entry: dict[str, Any],
    *,
    status: str,
    note: str,
    writer_utterance: str,
    agent: str,
    reassess: bool = False,
) -> dict[str, Any]:
    """Resolve a library source, then add or reuse its list entry."""
    status = str(status or "").strip()
    if status not in CANDIDATE_DECISIONS:
        allowed = ", ".join(CANDIDATE_DECISIONS)
        return {"ok": False, "error": f"status must be one of {allowed}"}
    warning = ""
    source = _library_source(project, str(entry.get("url_or_doi") or ""))
    if source is not None:
        if source["role"] == "writer_notes":
            return {
                "ok": False,
                "error": (
                    "That is the writer's own notes, not a work for the reading list."
                ),
            }
        source_key = source["key"]
        cite_key = source["cite_key"] or source_key
        candidates = with_library_status(
            project, CommitmentsStore(project).candidates()
        )
        definite = [
            candidate
            for candidate in candidates
            if candidate["in_library"] in {cite_key, source_key}
        ]
        if definite:
            existing = min(definite, key=candidate_number)
            if len(definite) > 1:
                others = ", ".join(
                    candidate["id"]
                    for candidate in definite
                    if candidate["id"] != existing["id"]
                )
                warning = f"Also matched {others}; reusing {existing['id']}."
            existing_ref = str(existing.get("ref") or "").strip()
            entry = {
                **entry,
                "url_or_doi": existing_ref or f"source:{source_key}",
            }
            ref = str(entry["url_or_doi"])
            aliases = candidate_aliases(project, ref)
            missing = _missing_for_new(project, entry, ref, aliases)
            if missing:
                return missing
            result = CommitmentsStore(project).add_candidate(
                _with_cached_metadata(project, entry),
                status=status,
                note=note,
                writer_utterance=writer_utterance,
                agent=agent,
                aliases=aliases,
                reassess=reassess,
            )
            if result.get("duplicate"):
                result = {
                    "ok": True,
                    "id": existing["id"],
                    "status": existing["status"],
                    "duplicate": True,
                    "updated": False,
                    "reassessed": False,
                }
            if warning:
                result["warnings"] = [warning]
            return result
        possible = [
            candidate
            for candidate in candidates
            if any(
                match["source_key"] == source_key
                for match in candidate["possible_matches"]
            )
        ]
        if possible:
            match = min(possible, key=candidate_number)
            title = match["title"] or "Untitled"
            return {
                "ok": False,
                "error": (
                    f"{match['id']} ('{title}') may be this work (possible match, "
                    "not confirmed). Ask the writer whether they are the same "
                    f"work. If yes, call `judge_library_match({match['id']}, "
                    f"{cite_key}, same=true)` with the writer's exact words in "
                    "`writer_utterance` and save again; if no, call it with "
                    "`same=false` and save again to create a new entry."
                ),
            }
        entry = {**entry, "url_or_doi": f"source:{source_key}"}
    ref = str(entry.get("url_or_doi") or "")
    aliases = candidate_aliases(project, ref)
    missing = _missing_for_new(project, entry, ref, aliases)
    if missing:
        return missing
    result = CommitmentsStore(project).add_candidate(
        _with_cached_metadata(project, entry),
        status=status,
        note=note,
        writer_utterance=writer_utterance,
        agent=agent,
        aliases=aliases,
        reassess=reassess,
    )
    if warning:
        result["warnings"] = [warning]
    return result


def save_candidate(
    project: Project,
    entry: dict[str, Any],
    *,
    status: str,
    note: str = "",
    writer_utterance: str = "",
    agent: str = "",
    reassess: bool = False,
) -> dict[str, Any]:
    """Record a work the writer decided about, and refresh the list.

    ``entry["url_or_doi"]`` may be an external DOI/URL or a library cite key.
    ``reassess`` replaces an existing work's assessment after the writer agrees.
    """
    result = _save_one(
        project,
        entry,
        status=status,
        note=note,
        writer_utterance=writer_utterance,
        agent=agent,
        reassess=reassess,
    )
    render_reading_list(project)
    result["list"] = project.rel(project.reading_list)
    return result


def save_candidates(
    project: Project,
    entries: list[dict[str, Any]],
    *,
    status: str = "",
    note: str = "",
    writer_utterance: str = "",
    agent: str = "",
    reassess: bool = False,
) -> dict[str, Any]:
    """Record several assessed works in one call, reporting each result."""
    if not entries:
        return {"ok": False, "error": "No candidates supplied."}
    results: list[dict[str, Any]] = []
    warnings: list[str] = []
    saved = duplicates = errors = 0
    for entry in entries:
        if not isinstance(entry, dict):
            results.append({"ok": False, "error": "Each candidate must be an object."})
            errors += 1
            continue
        entry_status = str(entry.get("status") or status or "").strip()
        if not entry_status:
            results.append(
                {
                    "ok": False,
                    "error": (
                        "A candidate needs a status: shortlisted, maybe or dismissed."
                    ),
                    "title": str(entry.get("title", "")).strip(),
                }
            )
            errors += 1
            continue
        entry_note = entry.get("note") or note
        entry_utterance = entry.get("writer_utterance") or writer_utterance
        entry_reassess = bool(entry.get("reassess", reassess))
        result = _save_one(
            project,
            entry,
            status=entry_status,
            note=entry_note,
            writer_utterance=entry_utterance,
            agent=agent,
            reassess=entry_reassess,
        )
        warnings.extend(result.get("warnings") or [])
        if result.get("duplicate"):
            duplicates += 1
        elif result.get("ok"):
            saved += 1
        else:
            errors += 1
        results.append(result)
    if results:
        render_reading_list(project)
    path = project.rel(project.reading_list)
    for result in results:
        result["list"] = path
    out = {
        "ok": True,
        "saved": saved,
        "duplicates": duplicates,
        "errors": errors,
        "results": results,
        "list": path,
    }
    if warnings:
        out["warnings"] = warnings
    return out


def _fetch_openalex_work(
    client: httpx.Client,
    *,
    doi: str = "",
    openalex_id: str = "",
    search_query: str = "",
) -> dict[str, Any] | None:
    if openalex_id and is_openalex_id(openalex_id):
        norm_id = normalise_openalex_id(openalex_id)
        resp = client.get(
            f"{OPENALEX_BASE}/works/{norm_id}",
            params=_oa_params(),
            headers=_oa_headers(),
        )
        if resp.status_code == 200:
            return resp.json()
    if doi and is_doi(doi):
        norm_doi = normalise_doi(doi)
        resp = client.get(
            f"{OPENALEX_BASE}/works/doi:{norm_doi}",
            params=_oa_params(),
            headers=_oa_headers(),
        )
        if resp.status_code == 200:
            return resp.json()
    if search_query.strip():
        resp = client.get(
            f"{OPENALEX_BASE}/works",
            params=_oa_params(search=search_query.strip(), **{"per-page": 3}),
            headers=_oa_headers(),
        )
        if resp.status_code == 200:
            results = resp.json().get("results") or []
            if results:
                return results[0]
    return None


def _extract_embedded_ref(url: str) -> tuple[str, str]:
    """Return (doi, openalex_id) embedded in a URL string if any."""
    if not url:
        return ("", "")
    doi_match = re.search(r"(10\.\d+/\S+)", url)
    oa_match = re.search(r"openalex\.org/(W\d+)", url, re.IGNORECASE)
    return (
        normalise_doi(doi_match.group(1)) if doi_match else "",
        oa_match.group(1).upper() if oa_match else "",
    )


def _resolve_seed_work(
    project: Project,
    client: httpx.Client,
    target: str,
) -> tuple[dict[str, Any] | None, dict[str, str]]:
    """Resolve library cite_key, C* candidate, DOI, or OpenAlex ID to a work."""
    raw = target.strip()
    context: dict[str, str] = {"target": raw, "resolved_from": "external"}
    doi = ""
    openalex_id = ""
    search_query = ""

    store = Store(project)
    try:
        src = store.source(raw)
    finally:
        store.close()
    if src is not None:
        context = {
            "target": raw,
            "resolved_from": "library",
            "cite_key": str(src["cite_key"] or ""),
            "source_key": str(src["key"] or ""),
        }
        doi = str(src["doi"] or "")
        url_doi, oa_id = _extract_embedded_ref(str(src["url"] or ""))
        doi = doi or url_doi
        openalex_id = oa_id
        search_query = str(src["title"] or "")
    else:
        cand_row = CommitmentsStore(project).find_candidate(
            raw, aliases=candidate_aliases(project, raw)
        )
        if cand_row is not None:
            ref = str(cand_row["ref"] or "")
            context = {
                "target": raw,
                "resolved_from": "candidate",
                "candidate_id": str(cand_row["id"]),
            }
            if is_doi(ref):
                doi = normalise_doi(ref)
            elif is_openalex_id(ref):
                openalex_id = normalise_openalex_id(ref)
            else:
                doi, openalex_id = _extract_embedded_ref(ref)
            search_query = str(cand_row["title"] or "")
        elif is_doi(raw):
            doi = normalise_doi(raw)
        elif is_openalex_id(raw):
            openalex_id = normalise_openalex_id(raw)
        else:
            doi, openalex_id = _extract_embedded_ref(raw)
            if not doi and not openalex_id:
                search_query = raw

    work = _fetch_openalex_work(
        client,
        doi=doi,
        openalex_id=openalex_id,
        search_query=search_query,
    )
    return work, context


def _annotate_citation_work(
    raw_work: dict[str, Any],
    store: Store,
    commitments: CommitmentsStore,
) -> dict[str, Any]:
    summary = _summarise_openalex_work(raw_work)
    doi = summary["doi"]
    url = summary["url"]
    in_lib = store.source_by_doi_or_url(doi, url)
    if in_lib is None:
        for alt_url in summary["oa_urls"]:
            in_lib = store.source_by_doi_or_url("", alt_url)
            if in_lib is not None:
                break
    lookup = doi or url
    cand = commitments.find_candidate(
        lookup, aliases=candidate_aliases(commitments.project, lookup)
    )
    previous = previous_decision(cand) if cand is not None else None
    abstract = str(summary["abstract"] or "").strip()
    abstract_truncated = len(abstract) > TRACE_ABSTRACT_CHARS
    if abstract_truncated:
        abstract = abstract[:TRACE_ABSTRACT_CHARS].rstrip() + " [...]"
    return {
        "openalex_id": summary["openalex_id"],
        "doi": doi,
        "url": url,
        "title": summary["title"],
        "authors": summary["authors"],
        "year": summary["year"],
        "venue": summary["venue"],
        "cited_by_count": summary["cited_by_count"],
        "is_oa": summary["is_oa"],
        "oa_url": summary["oa_urls"][0] if summary["oa_urls"] else "",
        "abstract": abstract,
        "abstract_truncated": abstract_truncated,
        "in_library": (
            str(in_lib["cite_key"] or in_lib["id"]) if in_lib is not None else None
        ),
        "previous_decision": previous,
    }


def _norm_direction(direction: str) -> str:
    raw = direction.strip().lower()
    if raw in {"both", ""}:
        return "both"
    if raw in {"backward", "references", "cited"}:
        return "backward"
    if raw in {"forward", "cited_by", "citing"}:
        return "forward"
    return ""


def _bound_trace_payload(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    """Keep citation lists inside the shared budget, from the tail in."""
    budget = MAX_TOOL_OUTPUT_BYTES - 3_000
    list_keys = (
        "forward_citations",
        "backward_references",
        "local_forward",
        "local_backward",
        "unmatched_with_doi",
    )
    original = {key: len(data.get(key) or []) for key in list_keys}

    def size() -> int:
        return len(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    if size() <= budget:
        return data
    for key in list_keys:
        items = list(data.get(key) or [])
        while items and size() > budget:
            items.pop()
            data[key] = items
        data[key] = items
    omitted = {
        key: total - len(data.get(key) or [])
        for key, total in original.items()
        if total > len(data.get(key) or [])
    }
    if omitted:
        data["truncated"] = True
        data["omitted"] = omitted
        data["next"] = (
            "Ask for one direction or a smaller limit to see the omitted works."
        )
        warnings.append(
            "The citation lists were shortened; ask for one direction or a "
            "smaller limit."
        )
    return data


def trace_citations(
    project: Project,
    target: str,
    direction: str = "both",
    limit: int = 10,
) -> ToolResult[dict[str, Any]]:
    """Trace backward (references) and/or forward (citing) works via OpenAlex."""
    norm_dir = _norm_direction(direction)
    if not norm_dir:
        err = f"Unknown direction {direction!r}. Use 'backward', 'forward', or 'both'."
        return ToolResult(
            provenance=candidate_provenance(),
            data={"ok": False, "error": err},
            warnings=[err],
        )

    capped = max(1, min(int(limit or 10), 25))
    warnings: list[str] = []
    # What a library source cites and who in the library cites it, from its own
    # footnotes and bibliography: OpenAlex is thin on monographs and chapters.
    from .references import local_graph

    local = local_graph(project, target, limit=capped) or {}

    def without_openalex(err: str) -> ToolResult[dict[str, Any]]:
        # OpenAlex could not help, but the library's own references still can.
        warnings.append(err)
        data = (
            {"ok": True, "target": target, "openalex_error": err, **local}
            if local
            else {"ok": False, "target": target, "error": err}
        )
        return ToolResult(
            provenance=candidate_provenance(),
            data=_bound_trace_payload(data, warnings),
            warnings=warnings,
        )

    try:
        with _client() as client:
            seed_raw, context = _resolve_seed_work(project, client, target)
            if seed_raw is None:
                err = f"Could not resolve {target!r} in OpenAlex."
                if local:
                    return without_openalex(err)
                return ToolResult(
                    provenance=candidate_provenance(),
                    data={"ok": False, "seed": context, "error": err},
                    warnings=[err],
                )

            seed_summary = _summarise_openalex_work(seed_raw)
            seed_oa_id = seed_summary["openalex_id"]

            ref_urls = [str(r) for r in (seed_raw.get("referenced_works") or []) if r]
            references_total = len(ref_urls)
            backward_raw: list[dict[str, Any]] = []
            if norm_dir in {"backward", "both"} and ref_urls:
                ref_ids = [
                    normalise_openalex_id(r)
                    for r in ref_urls
                    if is_openalex_id(normalise_openalex_id(r))
                ][:capped]
                if ref_ids:
                    resp = client.get(
                        f"{OPENALEX_BASE}/works",
                        params=_oa_params(
                            filter=f"openalex_id:{'|'.join(ref_ids)}",
                            **{"per-page": len(ref_ids)},
                        ),
                        headers=_oa_headers(),
                    )
                    if resp.status_code == 200:
                        backward_raw = resp.json().get("results") or []
                    else:
                        warnings.append(
                            "OpenAlex backward references lookup returned "
                            f"HTTP {resp.status_code}."
                        )

            forward_raw: list[dict[str, Any]] = []
            cited_by_total = seed_summary["cited_by_count"] or 0
            if norm_dir in {"forward", "both"} and seed_oa_id:
                resp = client.get(
                    f"{OPENALEX_BASE}/works",
                    params=_oa_params(
                        filter=f"cites:{seed_oa_id}",
                        sort="cited_by_count:desc",
                        **{"per-page": capped},
                    ),
                    headers=_oa_headers(),
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    forward_raw = payload.get("results") or []
                    meta_count = (payload.get("meta") or {}).get("count")
                    if isinstance(meta_count, int):
                        cited_by_total = meta_count
                else:
                    warnings.append(
                        "OpenAlex forward citations lookup returned "
                        f"HTTP {resp.status_code}."
                    )
    except httpx.HTTPError as exc:
        err = f"OpenAlex citation trace failed: {_redact_secrets(str(exc))}"
        if local:
            return without_openalex(err)
        return ToolResult(
            provenance=candidate_provenance(),
            data={"ok": False, "target": target, "error": err},
            warnings=[err],
        )

    store = Store(project)
    commitments = CommitmentsStore(project)
    try:
        backward = sorted(
            (_annotate_citation_work(w, store, commitments) for w in backward_raw),
            key=lambda item: int(item.get("cited_by_count") or 0),
            reverse=True,
        )
        forward = [_annotate_citation_work(w, store, commitments) for w in forward_raw]
    finally:
        store.close()

    data: dict[str, Any] = {
        "ok": True,
        "direction": norm_dir,
        "limit": capped,
        "seed": {
            **context,
            "openalex_id": seed_oa_id,
            "doi": seed_summary["doi"],
            "title": seed_summary["title"],
            "authors": seed_summary["authors"],
            "year": seed_summary["year"],
            "venue": seed_summary["venue"],
            "cited_by_count": seed_summary["cited_by_count"],
            "references_total": references_total,
            "cited_by_total": cited_by_total,
        },
        "backward_references": backward,
        "forward_citations": forward,
        **local,
    }
    return ToolResult(
        provenance=candidate_provenance(),
        data=_bound_trace_payload(data, warnings),
        warnings=warnings,
    )
