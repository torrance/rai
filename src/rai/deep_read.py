"""Internal bounded deep_read engine for library sources and external candidates.

Replaces the external ``reader`` subagent so primary agents (``peer`` and
``critic``) can ask targeted reading questions against long books or long
external candidates using ``[models].reading`` with automatic quote verification
and strict typed ``ToolResult`` provenance envelopes.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import candidates as cand
from .chunk import make_units, marked_text
from .config import Project, estimate_tokens
from .llm import chat_json, load_prompt, map_model_calls
from .memory import CommitmentsStore
from .output import (
    MAX_TOOL_OUTPUT_BYTES,
    MAX_TOOL_OUTPUT_TOKENS,
    clip_tool_text,
    tool_result_bytes,
)
from .provenance import (
    EpistemicStatus,
    Origin,
    Provenance,
    ToolResult,
    VoiceOwner,
    candidate_provenance,
    pipeline_summary_provenance,
    render_xml_block,
)
from .search import read_location as _read_location
from .search import resolve_location, search
from .store import Store, is_metadata_only, read_unavailable_message
from .verify import verify_quote

DEEP_READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "evidence": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": ["claim", "evidence", "location"],
            },
        },
        "passages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "quote": {"type": "string"},
                    "relevance": {"type": "string"},
                },
                "required": ["location", "quote", "relevance"],
            },
        },
        "caveats": {"type": "array", "items": {"type": "string"}},
        "further_reading": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "claims", "passages", "caveats", "further_reading"],
}


class DeepReadPassage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location: str = ""
    quote: str = ""
    relevance: str = ""
    verified: bool = False
    match_note: str = ""
    # Where the quoted words come from. The result as a whole is a reading
    # model's synthesis; only a passage marked verified is the source's own text.
    origin: str = Origin.PRIMARY_SOURCE_EXCERPT.value


class DeepReadClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    evidence: str = ""
    location: str = ""
    # Whether the location the model gave resolves to a real place in the
    # source. It says nothing about whether the claim is true.
    location_ok: bool = False


class DeepReadPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str
    target_kind: str
    cite_key: str = ""
    source_key: str = ""
    candidate_id: str = ""
    title: str = ""
    read_depth: str = ""
    summary: str = ""
    claims: list[DeepReadClaim] = Field(default_factory=list)
    passages: list[DeepReadPassage] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    further_reading: list[str] = Field(default_factory=list)
    table_of_contents: list[dict[str, Any]] = Field(default_factory=list)
    table_of_contents_total: int = 0
    table_of_contents_truncated: bool = False
    passages_truncated: int = 0
    # A concrete next step when the payload had to be cut.
    next: str = ""
    # What the candidate fetch found, so a failure is not mistaken for a paywall.
    access: str = ""
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    # Units the question pointed to but that were not read, roughly best first;
    # units that failed to read are appended, so the agent can ask for more.
    skipped_units: list[dict[str, Any]] = Field(default_factory=list)
    error: str = ""


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _verify_candidate_quote(inspected_text: str, quote: str) -> tuple[bool, str]:
    q = quote.strip()
    if not q:
        return False, ""
    if _norm_ws(q) in _norm_ws(inspected_text):
        return True, q
    return False, ""


def _location_resolves(store: Store, source_id: int, loc: str) -> bool:
    loc = loc.strip()
    if not loc:
        return False
    try:
        return resolve_location(store, source_id, loc) is not None
    except (ValueError, IndexError):  # a malformed location is simply not located
        return False


def _gather_library_context(
    store: Store,
    source: Any,
    location_or_section: str,
    query: str,
    question: str,
) -> tuple[str, str, list[str]]:
    """Collect bounded text for a library source."""
    warnings: list[str] = []
    cite_key = str(source["cite_key"] or source["key"])
    excerpts: list[str] = []
    depths: list[str] = []

    if location_or_section and location_or_section.strip().lower() != "toc":
        loc_res = _read_location(
            store, cite_key, location_or_section, radius=3, max_tokens=16000
        )
        if "error" not in loc_res and loc_res.get("text"):
            excerpts.append(
                f"[Section / location: {loc_res.get('resolved', location_or_section)}]"
                f"\n{loc_res['text']}"
            )
            depths.append(f"location:{loc_res.get('resolved', location_or_section)}")
        else:
            warnings.append(
                f"Could not resolve location {location_or_section!r} directly; "
                "falling back to in-source search."
            )

    search_q = query.strip() or question.strip()
    if search_q and not excerpts:
        hits = search(store, search_q, kind="text", sources=[cite_key], limit=4)
        seen_spans: set[str] = set()
        for hit in hits[:2]:
            loc = str(hit.get("location") or "")
            if not loc or loc in seen_spans:
                continue
            seen_spans.add(loc)
            loc_res = _read_location(store, cite_key, loc, radius=2, max_tokens=8000)
            if "error" not in loc_res and loc_res.get("text"):
                excerpts.append(
                    f"[Hit near {loc_res.get('resolved', loc)}]\n{loc_res['text']}"
                )
        if excerpts:
            depths.append(f"targeted hits ({len(excerpts)})")

    if not excerpts:
        head = _read_location(store, cite_key, "seq:1", radius=8, max_tokens=10000)
        if "error" not in head and head.get("text"):
            excerpts.append(f"[Opening passage]\n{head['text']}")
            depths.append("opening blocks")

    return (
        "\n\n---\n\n".join(excerpts),
        ", ".join(depths),
        warnings,
    )


DEEP_READ_TOC_BUDGET_BYTES = 4_000
DEEP_READ_TOC_MAX_ENTRIES = 60


def _headings_to_toc(
    headings: list[dict[str, Any]],
) -> list[dict[str, str]]:
    return [
        {"heading": str(h.get("title") or ""), "location": str(h.get("location") or "")}
        for h in headings
        if h.get("title")
    ]


def _toc(store: Store, cite_key: str) -> tuple[list[dict[str, str]], int, bool]:
    res = _read_location(
        store, cite_key, "toc", radius=0, max_tokens=MAX_TOOL_OUTPUT_TOKENS
    )
    if "error" in res:
        return [], 0, False
    headings = [
        h for h in res.get("headings", []) if isinstance(h, dict) and h.get("title")
    ]
    selected, truncated = _compact_toc_headings(headings)
    toc = _headings_to_toc(selected)
    return (
        toc,
        int(res.get("total_headings") or len(headings)),
        truncated or bool(res.get("truncated")),
    )


def _compact_toc_headings(
    headings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Keep parts and chapters before subsections, within a small TOC budget.

    The TOC is orientation, not evidence. Fill by level from shallow to deep,
    preserving source order within each level. Stop at the first heading that
    would exceed the byte or entry budget; the caller can ask for the full TOC
    separately.
    """

    def toc_bytes(selected: list[dict[str, Any]]) -> int:
        return len(
            json.dumps(_headings_to_toc(selected), ensure_ascii=False).encode("utf-8")
        )

    selected: list[dict[str, Any]] = []
    for level in sorted({int(h.get("level") or 1) for h in headings}):
        for heading in (h for h in headings if int(h.get("level") or 1) == level):
            candidate = [*selected, heading]
            if (
                len(candidate) > DEEP_READ_TOC_MAX_ENTRIES
                or toc_bytes(candidate) > DEEP_READ_TOC_BUDGET_BYTES
            ):
                selected.sort(key=lambda h: h["seq"])
                return selected, True
            selected.append(heading)
    selected.sort(key=lambda h: h["seq"])
    return selected, False


DEEP_READ_MAX_PASSAGES = 8
WARNING_MAX_BYTES = 500
WARNING_MAX_COUNT = 10
CONTENT_RESERVE_BYTES = 6_000


def _clamp_bytes(value: str, limit: int) -> str:
    raw = value.encode("utf-8")
    if len(raw) <= limit:
        return value
    return raw[:limit].decode("utf-8", errors="ignore").rstrip() + " [...]"


def _bound_warnings(warnings: list[str]) -> None:
    """Keep warning lists short enough to leave room for the reading."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for warning in warnings:
        text = str(warning or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        clipped, _omitted = clip_tool_text(text, limit_bytes=WARNING_MAX_BYTES)
        cleaned.append(clipped)
    # Truncation notices are the ones the agent must see; keep them first.
    priority = [
        warning
        for warning in cleaned
        if any(
            word in warning.casefold()
            for word in ("truncat", "shorten", "omit", "returned")
        )
    ]
    rest = [warning for warning in cleaned if warning not in priority]
    cleaned = priority + rest
    if len(cleaned) > WARNING_MAX_COUNT:
        extra = len(cleaned) - WARNING_MAX_COUNT
        cleaned = cleaned[: WARNING_MAX_COUNT - 1] + [
            f"{extra} more warnings omitted; ask for a narrower chapter or range."
        ]
    warnings[:] = cleaned


def _bound_deep_read_payload(
    payload: DeepReadPayload,
    warnings: list[str],
    *,
    provenance: Provenance,
) -> DeepReadPayload:
    """Keep the serialized ToolResult below the shared tool-output budget."""
    _bound_warnings(warnings)
    for field in (
        "target",
        "target_kind",
        "cite_key",
        "source_key",
        "candidate_id",
        "title",
        "read_depth",
        "access",
        "error",
        "next",
    ):
        setattr(
            payload,
            field,
            _clamp_bytes(str(getattr(payload, field) or ""), 2_000),
        )

    def size() -> int:
        return tool_result_bytes(
            ToolResult(provenance=provenance, data=payload, warnings=warnings)
        )

    if payload.table_of_contents_truncated:
        payload.next = payload.next or (
            "Ask for a specific chapter to get the rest of the outline."
        )
        warnings.append(
            "The table of contents was shortened; ask for a specific chapter."
        )
        _bound_warnings(warnings)

    original_passages = len(payload.passages)
    payload.passages = payload.passages[:DEEP_READ_MAX_PASSAGES]
    payload.passages_truncated = original_passages - len(payload.passages)

    original_claims = len(payload.claims)
    dropped_claims = 0
    dropped_caveats = 0
    summary_cut = False
    budget = MAX_TOOL_OUTPUT_BYTES - CONTENT_RESERVE_BYTES

    def trim_one() -> bool:
        nonlocal dropped_claims, dropped_caveats, summary_cut
        # Keep summary and claims as long as possible: cut passages, the TOC,
        # then secondary material before claims.
        if payload.passages:
            payload.passages.pop()
            payload.passages_truncated += 1
            return True
        if payload.table_of_contents:
            payload.table_of_contents.pop()
            payload.table_of_contents_truncated = True
            return True
        if payload.caveats:
            payload.caveats.pop()
            dropped_caveats += 1
            return True
        if payload.further_reading:
            payload.further_reading.pop()
            return True
        if payload.skipped_units:
            payload.skipped_units.pop()
            return True
        if payload.attempts:
            payload.attempts.pop()
            return True
        if payload.summary and not summary_cut:
            summary_cut = True
            overflow = size() - budget + 500
            limit = max(2_000, len(payload.summary.encode("utf-8")) - overflow)
            payload.summary, _omitted = clip_tool_text(
                payload.summary,
                limit_bytes=limit,
                hint="Ask for a narrower chapter or location.",
            )
            return True
        if payload.claims:
            payload.claims.pop()
            dropped_claims += 1
            return True
        return False

    while size() > budget and trim_one():
        pass

    if payload.passages_truncated:
        payload.next = (
            "Ask for a specific chapter or location to get the remaining passages."
        )
        warnings.append(
            f"Returned {len(payload.passages)} of {original_passages} passages; "
            "ask for a specific chapter or location for the rest."
        )
    if payload.table_of_contents_truncated:
        payload.next = payload.next or (
            "Ask for a specific chapter to get the rest of the outline."
        )
        warnings.append(
            "The table of contents was shortened; ask for a specific chapter."
        )
    if dropped_claims:
        payload.next = payload.next or "Ask for a narrower chapter or range."
        warnings.append(
            f"Returned {len(payload.claims)} of {original_claims} claims; "
            "ask for a narrower chapter."
        )
    if dropped_caveats:
        warnings.append(
            f"{dropped_caveats} caveat(s) were omitted to fit the output budget."
        )
    if summary_cut:
        warnings.append("The summary was shortened to fit the output budget.")
    _bound_warnings(warnings)

    # Safety net for unexpected fields (for example a very long attempts list).
    # This should not run after the reserved-budget pass above.
    final_cut = False
    while size() > MAX_TOOL_OUTPUT_BYTES:
        final_cut = True
        if payload.attempts:
            payload.attempts.pop()
        elif payload.table_of_contents:
            payload.table_of_contents.pop()
            payload.table_of_contents_truncated = True
        elif payload.passages:
            payload.passages.pop()
            payload.passages_truncated += 1
        elif payload.caveats:
            payload.caveats.pop()
        elif payload.further_reading:
            payload.further_reading.pop()
        elif payload.skipped_units:
            payload.skipped_units.pop()
        elif payload.claims:
            payload.claims.pop()
        elif payload.summary:
            payload.summary = ""
        else:
            warnings[:] = warnings[:2]
            break
    if final_cut:
        payload.next = payload.next or "Ask for a narrower chapter or range."
        warnings.append("The result was shortened to fit the output limit.")
        _bound_warnings(warnings)
    return payload


def _digest_reading(
    store: Store,
    source: Any,
    raw: dict[str, Any],
    warnings: list[str],
) -> tuple[list[DeepReadPassage], list[DeepReadClaim]]:
    """Check one reading's quotations and claim locations against the source."""
    cite_key = str(source["cite_key"] or source["key"])
    passages: list[DeepReadPassage] = []
    for item in raw.get("passages", []):
        loc = str(item.get("location", "")).strip()
        quote = str(item.get("quote", "")).strip()
        rel = str(item.get("relevance", "")).strip()
        if not quote:
            if loc:
                passages.append(
                    DeepReadPassage(
                        location=loc,
                        quote="",
                        relevance=rel,
                        verified=False,
                        match_note="location_only",
                    )
                )
            continue
        vq = verify_quote(store, cite_key, quote, loc or None)
        status = vq.get("status", "not_found")
        if status in {"exact", "near", "elsewhere"}:
            passages.append(
                DeepReadPassage(
                    location=str(vq.get("location") or loc),
                    quote=str(vq.get("actual_wording") or quote),
                    relevance=rel,
                    verified=True,
                    match_note=status,
                )
            )
        else:
            warnings.append(
                f"Dropped unverified quotation from deep_read output at {loc!r}."
            )
    claims = [
        DeepReadClaim(
            claim=str(c.get("claim", "")).strip(),
            evidence=str(c.get("evidence", "")).strip(),
            location=str(c.get("location", "")).strip(),
            location_ok=_location_resolves(
                store, source["id"], str(c.get("location", ""))
            ),
        )
        for c in raw.get("claims", [])
        if str(c.get("claim", "")).strip()
    ]
    return passages, claims


def _strings_of(raw: dict[str, Any], key: str) -> list[str]:
    return [str(x).strip() for x in raw.get(key, []) if str(x).strip()]


_STOPWORDS = {"what", "when", "where", "which", "about", "does", "this", "that", "with"}


def _select_units(
    project: Project, store: Store, source: Any, query_text: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int] | None:
    """Choose which units of a book to read for a question.

    Returns (chosen, skipped, total_units), each unit as {"n", "unit", "score"},
    or None when the book has no cached unit readings (no card built yet).
    Units are scored by search hits that land inside them and by how much of the
    question their cached summary and claims share.
    """
    limits = project.limits
    units = make_units(
        store.blocks(source["id"]),
        limits.unit_min_tokens,
        limits.unit_max_tokens,
        limits.single_unit_tokens,
    )
    rows = {
        r["unit_no"]: r
        for r in store.conn.execute(
            "SELECT unit_no, first_block, last_block, output_json FROM units "
            "WHERE source_id=?",
            (source["id"],),
        )
    }
    cached: dict[int, dict[str, Any]] = {}
    for n, unit in enumerate(units):
        row = rows.get(n)
        if (
            row
            and row["first_block"] == unit["first_block"]
            and row["last_block"] == unit["last_block"]
        ):
            cached[n] = json.loads(row["output_json"])
    if not cached:
        return None

    hits: list[dict[str, Any]] = []
    if query_text:
        try:
            hits = search(
                store,
                query_text,
                kind="text",
                sources=[str(source["cite_key"] or source["key"])],
                limit=15,
            )
        except (ValueError, RuntimeError):
            hits = []  # embeddings unavailable: rely on the cached summaries
    words = {
        w
        for w in re.findall(r"[a-z0-9]{4,}", query_text.lower())
        if w not in _STOPWORDS
    }
    scored = []
    for n, unit in enumerate(units):
        in_unit = sum(
            1
            for h in hits
            if unit["first_block"] <= h["first_block"] <= unit["last_block"]
        )
        reading = cached.get(n, {})
        text = " ".join(
            [
                unit["title"],
                str(reading.get("summary", "")),
                " ".join(str(c.get("claim", "")) for c in reading.get("claims", [])),
            ]
        ).lower()
        overlap = sum(1 for w in words if w in text)
        scored.append({"n": n, "unit": unit, "score": 3 * in_unit + overlap})
    ranked = sorted(scored, key=lambda s: (-s["score"], s["n"]))

    chosen: list[dict[str, Any]] = []
    spent = 0
    for item in ranked:
        if len(chosen) >= limits.deep_read_max_units:
            break
        # The best unit is always read. Others only if the question or a search
        # actually points at them, so unrelated units do not fill the slots.
        if chosen and item["score"] <= 0:
            break
        cost = estimate_tokens(marked_text(item["unit"]["blocks"]))
        # The best unit is always read, however long; others must fit.
        if chosen and spent + cost > limits.deep_read_max_tokens:
            continue
        chosen.append(item)
        spent += cost
    chosen.sort(key=lambda s: s["n"])
    chosen_ns = {c["n"] for c in chosen}
    skipped = [s for s in ranked if s["n"] not in chosen_ns][:5]
    return chosen, skipped, len(units)


def _deep_read_units(
    project: Project,
    store: Store,
    source: Any,
    target: str,
    question: str,
    chosen: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    total: int,
    warnings: list[str],
    toc: list[dict[str, str]] | None = None,
    toc_total: int = 0,
    toc_truncated: bool = False,
) -> ToolResult[DeepReadPayload]:
    """Read each chosen unit in full, then combine the readings in code."""
    cite_key = str(source["cite_key"] or target)
    source_key = str(source["key"] or "")
    title = str(source["title"] or cite_key)
    toc = list(toc or [])
    toc_total = toc_total or len(toc)
    passages: list[DeepReadPassage] = []
    claims: list[DeepReadClaim] = []
    summaries: list[str] = []
    caveats: list[str] = []
    further: list[str] = []

    def read_unit(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        unit = item["unit"]
        excerpt_block = render_xml_block(
            "primary_source_excerpt",
            marked_text(unit["blocks"]),
            origin=Origin.PRIMARY_SOURCE_EXCERPT.value,
            epistemic_status=EpistemicStatus.VERIFIED_QUOTE.value,
            voice=VoiceOwner.SOURCE_AUTHOR.value,
            source_key=source_key,
            loc=unit["loc_label"],
        )
        toc_note = (
            f"\nTable of contents:\n{json.dumps(toc, ensure_ascii=False)}"
            if toc
            else ""
        )
        user_msg = (
            f"Target source: {title} (cite_key={cite_key}, source_key={source_key})\n"
            f"Question: {question or 'Summarize the argument and key passages.'}\n"
            f"Unit {item['n'] + 1} of {total}: {unit['title']} "
            f"({unit['loc_label']}){toc_note}\n\n{excerpt_block}"
        )
        raw = chat_json(
            project,
            load_prompt("deep_read"),
            user_msg,
            DEEP_READ_SCHEMA,
            stage="reading",
        )
        return item, raw

    # The model calls are slow and independent, so make them together; checking
    # what they return uses the database connection, so that stays in this thread.
    readings: list[tuple[dict[str, Any], dict[str, Any]]] = []
    failed: list[tuple[dict[str, Any], Exception]] = []
    for index, outcome in sorted(
        map_model_calls(project, read_unit, chosen), key=lambda pair: pair[0]
    ):
        if isinstance(outcome, Exception):
            failed.append((chosen[index], outcome))
        else:
            readings.append(outcome)
    if not readings:
        raise failed[0][1]
    for item, exc in failed:
        unit = item["unit"]
        warnings.append(f"Could not read {unit['title']} ({unit['loc_label']}): {exc}")
    for item, raw in readings:
        unit = item["unit"]
        got_passages, got_claims = _digest_reading(store, source, raw, warnings)
        passages += got_passages
        claims += got_claims
        summary = str(raw.get("summary", "")).strip()
        if summary:
            summaries.append(
                summary
                if len(readings) == 1
                else f"{unit['title']} ({unit['loc_label']}): {summary}"
            )
        for text in _strings_of(raw, "caveats"):
            if text not in caveats:
                caveats.append(text)
        for text in _strings_of(raw, "further_reading"):
            if text not in further:
                further.append(text)
    claims.sort(key=lambda c: not c.location_ok)
    read_items = [item for item, _raw in readings]
    read = "; ".join(
        f"{item['unit']['title']} ({item['unit']['loc_label']})" for item in read_items
    )
    skipped = [*skipped, *(item for item, _exc in failed)]
    payload = DeepReadPayload(
        target=target,
        target_kind="library",
        cite_key=cite_key,
        source_key=source_key,
        title=title,
        read_depth=(
            f"units {', '.join(str(item['n'] + 1) for item in read_items)} "
            f"of {total}: {read}"
        ),
        summary="\n".join(summaries),
        claims=claims,
        passages=passages,
        caveats=caveats,
        further_reading=further,
        table_of_contents=toc,
        table_of_contents_total=toc_total,
        table_of_contents_truncated=toc_truncated,
        skipped_units=[
            {
                "unit_no": s["n"] + 1,
                "title": s["unit"]["title"],
                "loc": s["unit"]["loc_label"],
            }
            for s in skipped
        ],
    )
    provenance = _library_provenance(source_key)
    return ToolResult(
        provenance=provenance,
        data=_bound_deep_read_payload(payload, warnings, provenance=provenance),
        warnings=warnings,
    )


def _library_provenance(source_key: str) -> Provenance:
    # The summary and claims are the reading model's words, so the result as a
    # whole is a pipeline summary, whatever its passages are.
    return pipeline_summary_provenance(
        stage="reading",
        source_key=source_key,
        warning=(
            "Reading-model synthesis of the passages listed. Only passages with "
            "verified=True are the source's own words; the summary and claims "
            "are the model's reading."
        ),
    )


def _deep_read_library(
    project: Project,
    store: Store,
    source: Any,
    target: str,
    location_or_section: str,
    query: str,
    question: str,
) -> ToolResult[DeepReadPayload]:
    cite_key = str(source["cite_key"] or target)
    source_key = str(source["key"] or "")
    title = str(source["title"] or cite_key)
    if is_metadata_only(source):
        message = read_unavailable_message(cite_key)
        provenance = pipeline_summary_provenance(
            stage="reading", source_key=source_key, warning=message
        )
        warnings = [message]
        payload = DeepReadPayload(
            target=target,
            target_kind="library",
            cite_key=cite_key,
            source_key=source_key,
            title=title,
            read_depth="none",
            error=message,
        )
        return ToolResult(
            provenance=provenance,
            data=_bound_deep_read_payload(payload, warnings, provenance=provenance),
            warnings=warnings,
        )

    warnings: list[str] = []
    toc, toc_total, toc_truncated = _toc(store, cite_key)
    wanted = location_or_section.strip().lower()
    if not wanted or wanted == "toc":
        # A broad question: read the chapters the cached readings and a search
        # point to, rather than two snippets.
        picked = _select_units(project, store, source, (query or question).strip())
        if picked is not None:
            chosen, skipped, total = picked
            return _deep_read_units(
                project,
                store,
                source,
                target,
                question,
                chosen,
                skipped,
                total,
                [],
                toc,
                toc_total,
                toc_truncated,
            )
        warnings.append(
            "No card yet; read only search hits. Run refresh_card for a fuller read."
        )

    context_text, depth, gather_warnings = _gather_library_context(
        store, source, location_or_section, query, question
    )
    warnings += gather_warnings
    if not context_text.strip():
        payload = DeepReadPayload(
            target=target,
            target_kind="library",
            cite_key=cite_key,
            source_key=source_key,
            title=title,
            read_depth="none",
            table_of_contents=toc,
            table_of_contents_total=toc_total,
            table_of_contents_truncated=toc_truncated,
            error=f"No readable passages found for {cite_key}.",
        )
        provenance = pipeline_summary_provenance(
            stage="reading",
            source_key=source_key,
            warning="Nothing could be read, so nothing here is the source's own "
            "wording.",
        )
        return ToolResult(
            provenance=provenance,
            data=_bound_deep_read_payload(payload, warnings, provenance=provenance),
            warnings=warnings,
        )

    excerpt_block = render_xml_block(
        "primary_source_excerpt",
        context_text,
        origin=Origin.PRIMARY_SOURCE_EXCERPT.value,
        epistemic_status=EpistemicStatus.VERIFIED_QUOTE.value,
        voice=VoiceOwner.SOURCE_AUTHOR.value,
        source_key=source_key,
    )
    toc_note = (
        f"\nTable of contents:\n{json.dumps(toc, ensure_ascii=False)}" if toc else ""
    )
    user_msg = (
        f"Target source: {title} (cite_key={cite_key}, source_key={source_key})\n"
        f"Question: {question or 'Summarize the argument and key passages.'}\n"
        f"Requested section/location: {location_or_section or '(auto)'}\n"
        f"{toc_note}\n\n{excerpt_block}"
    )
    raw = chat_json(
        project,
        load_prompt("deep_read"),
        user_msg,
        DEEP_READ_SCHEMA,
        stage="reading",
    )
    verified_passages, claims = _digest_reading(store, source, raw, warnings)
    # Claims whose location checks out come first; none are dropped.
    claims.sort(key=lambda c: not c.location_ok)
    payload = DeepReadPayload(
        target=target,
        target_kind="library",
        cite_key=cite_key,
        source_key=source_key,
        title=title,
        read_depth=depth,
        summary=str(raw.get("summary", "")).strip(),
        claims=claims,
        passages=verified_passages,
        caveats=_strings_of(raw, "caveats"),
        further_reading=_strings_of(raw, "further_reading"),
        table_of_contents=toc,
        table_of_contents_total=toc_total,
        table_of_contents_truncated=toc_truncated,
    )
    provenance = _library_provenance(source_key)
    return ToolResult(
        provenance=provenance,
        data=_bound_deep_read_payload(payload, warnings, provenance=provenance),
        warnings=warnings,
    )


def _pick_candidate_sections(
    toc: list[dict[str, Any]],
    location_or_section: str,
    query: str,
    question: str,
) -> list[str]:
    headings = [str(row.get("heading", "")) for row in toc if row.get("heading")]
    if not headings:
        return []
    if location_or_section:
        wanted = location_or_section.strip().lower()
        matches = [h for h in headings if wanted in h.lower()]
        if matches:
            return matches[:2]
    terms = [
        w
        for w in re.findall(r"[a-z0-9]{4,}", (query + " " + question).lower())
        if w
        not in {
            "what",
            "when",
            "where",
            "which",
            "about",
            "does",
            "this",
            "that",
        }
    ]
    if terms:
        matched = sorted(
            (
                (sum(1 for t in terms if t in h.lower()), h)
                for h in headings
                if any(t in h.lower() for t in terms)
            ),
            key=lambda pair: pair[0],
            reverse=True,
        )
        if matched:
            return [h for _, h in matched[:2]]
    return [headings[0]]


def _deep_read_candidate(
    project: Project,
    ref: str,
    target: str,
    location_or_section: str,
    query: str,
    question: str,
) -> ToolResult[DeepReadPayload]:
    profile = cand.read_candidate(project, ref)
    cid = str(profile.get("candidate_id", ""))
    meta = profile.get("metadata") or {}
    title = str(meta.get("title") or ref)
    toc = list(profile.get("table_of_contents") or [])
    toc_total = int(profile.get("table_of_contents_total") or len(toc))
    toc_truncated = bool(profile.get("table_of_contents_truncated"))
    warnings: list[str] = []

    # If the candidate turns out to be in the library already, prefer the library path.
    if profile.get("in_library"):
        s = Store(project)
        try:
            src = s.source(str(profile["in_library"]))
            if src is not None and not is_metadata_only(src):
                return _deep_read_library(
                    project, s, src, target, location_or_section, query, question
                )
        finally:
            s.close()

    excerpts: list[str] = []
    depth = str(profile.get("read_depth") or "abstract only")
    if depth == "full text" and profile.get("text"):
        excerpts.append(str(profile["text"]))
    elif depth.startswith("profile"):
        chosen = _pick_candidate_sections(toc, location_or_section, query, question)
        for heading in chosen:
            sec = cand.read_candidate_section(project, cid, heading, max_tokens=16000)
            if "error" not in sec and sec.get("text"):
                excerpts.append(f"[Section: {sec['heading']}]\n{sec['text']}")
                depth = f"candidate section: {sec['heading']}"
        if not excerpts:
            if profile.get("opening_section"):
                excerpts.append(f"[Opening section]\n{profile['opening_section']}")
            if profile.get("closing_section"):
                excerpts.append(f"[Closing section]\n{profile['closing_section']}")
    else:
        abstract = str(profile.get("abstract") or meta.get("abstract") or "").strip()
        if abstract:
            excerpts.append(f"[Abstract only]\n{abstract}")
        warnings.append(
            "No open full text was retrieved for this candidate; "
            "grounded in abstract only."
        )

    inspected_text = "\n\n---\n\n".join(excerpts)
    access = str(profile.get("access") or "")
    attempts = list(profile.get("attempts") or [])
    if not inspected_text.strip():
        payload = DeepReadPayload(
            target=target,
            target_kind="external_candidate",
            candidate_id=cid,
            title=title,
            read_depth=depth,
            table_of_contents=toc,
            table_of_contents_total=toc_total,
            table_of_contents_truncated=toc_truncated,
            access=access,
            attempts=attempts,
            error=(
                f"Full text for candidate {ref!r} was fetched but could not be read."
                if access.startswith("full text fetched")
                else (
                    f"No free copy found for candidate {ref!r}; "
                    "only metadata is available."
                    if access.startswith("no free copy")
                    else (
                        f"No readable text or abstract available for candidate {ref!r}."
                    )
                )
            ),
            next=(
                "Try a different URL or the DOI/OpenAlex record, then call "
                "read_candidate for metadata."
            ),
        )
        provenance = candidate_provenance()
        return ToolResult(
            provenance=provenance,
            data=_bound_deep_read_payload(payload, warnings, provenance=provenance),
            warnings=warnings,
        )

    cand_block = render_xml_block(
        "external_candidate_excerpt",
        inspected_text,
        origin=Origin.EXTERNAL_CANDIDATE.value,
        epistemic_status=EpistemicStatus.UNVERIFIED.value,
        voice=VoiceOwner.EXTERNAL.value,
        candidate_id=cid,
    )
    toc_note = (
        f"\nCandidate table of contents:\n{json.dumps(toc, ensure_ascii=False)}"
        if toc
        else ""
    )
    user_msg = (
        f"External candidate (not yet in Zotero): {title}\n"
        f"DOI: {profile.get('doi', '')} | URL: {profile.get('url', '')}\n"
        f"Question: {question or 'Summarize the argument and key passages.'}\n"
        f"Requested section: {location_or_section or '(auto)'}\n"
        f"{toc_note}\n\n{cand_block}"
    )
    raw = chat_json(
        project,
        load_prompt("deep_read"),
        user_msg,
        DEEP_READ_SCHEMA,
        stage="reading",
    )

    verified_passages: list[DeepReadPassage] = []
    for item in raw.get("passages", []):
        loc = str(item.get("location", "")).strip()
        quote = str(item.get("quote", "")).strip()
        rel = str(item.get("relevance", "")).strip()
        if not quote:
            verified_passages.append(
                DeepReadPassage(
                    location=loc,
                    relevance=rel,
                    verified=False,
                    origin=Origin.EXTERNAL_CANDIDATE.value,
                )
            )
            continue
        ok, exact = _verify_candidate_quote(inspected_text, quote)
        if ok:
            verified_passages.append(
                DeepReadPassage(
                    location=loc,
                    quote=exact,
                    relevance=rel,
                    verified=True,
                    match_note="exact_in_excerpt",
                    origin=Origin.EXTERNAL_CANDIDATE.value,
                )
            )
        else:
            warnings.append(
                f"Dropped unverified candidate quote at {loc!r} not found verbatim."
            )

    claims = [
        DeepReadClaim(
            claim=str(c.get("claim", "")).strip(),
            evidence=str(c.get("evidence", "")).strip(),
            location=str(c.get("location", "")).strip(),
        )
        for c in raw.get("claims", [])
        if str(c.get("claim", "")).strip()
    ]
    payload = DeepReadPayload(
        target=target,
        target_kind="external_candidate",
        candidate_id=cid,
        title=title,
        read_depth=depth,
        summary=str(raw.get("summary", "")).strip(),
        claims=claims,
        passages=verified_passages,
        caveats=[str(x).strip() for x in raw.get("caveats", []) if str(x).strip()],
        further_reading=[
            str(x).strip() for x in raw.get("further_reading", []) if str(x).strip()
        ],
        table_of_contents=toc,
        table_of_contents_total=toc_total,
        table_of_contents_truncated=toc_truncated,
        access=access,
        attempts=attempts,
    )
    prov = candidate_provenance(
        warning=(
            "External candidate reading via [models].reading; source is not yet in "
            "Zotero library and remains UNVERIFIED external material."
        )
    )
    prov.model_stage = "reading"
    return ToolResult(
        provenance=prov,
        data=_bound_deep_read_payload(payload, warnings, provenance=prov),
        warnings=warnings,
    )


def deep_read(
    project: Project,
    target: str,
    location_or_section: str = "",
    query: str = "",
    question: str = "",
) -> ToolResult[DeepReadPayload]:
    """Bounded reading of an indexed library source OR an external candidate."""
    target_clean = target.strip()
    if not target_clean:
        provenance = candidate_provenance()
        payload = DeepReadPayload(
            target="",
            target_kind="unknown",
            error=(
                "deep_read requires a target (cite_key, candidate_id C*, or DOI/URL)."
            ),
        )
        warnings: list[str] = []
        return ToolResult(
            provenance=provenance,
            data=_bound_deep_read_payload(payload, warnings, provenance=provenance),
            warnings=warnings,
        )

    s = Store(project)
    try:
        source = s.source(target_clean)
        if source is not None:
            return _deep_read_library(
                project, s, source, target_clean, location_or_section, query, question
            )
    finally:
        s.close()

    # Check recorded candidate IDs (C*) or DOI/URL refs in CommitmentsStore.
    found_cand = CommitmentsStore(project).find_candidate(
        target_clean, aliases=cand.candidate_aliases(project, target_clean)
    )
    ref = str(found_cand["ref"]) if found_cand else target_clean
    if ref.startswith("source:"):
        s = Store(project)
        try:
            source = s.source(ref.removeprefix("source:"))
            if source is not None:
                return _deep_read_library(
                    project,
                    s,
                    source,
                    target_clean,
                    location_or_section,
                    query,
                    question,
                )
        finally:
            s.close()
    return _deep_read_candidate(
        project, ref, target_clean, location_or_section, query, question
    )
