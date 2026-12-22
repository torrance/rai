"""Internal bounded deep_read engine for library sources and external candidates.

Replaces the external ``reader`` subagent so primary agents (``peer`` and
``critic``) can ask targeted reading questions against long books or long
external candidates using ``[models].reading`` with automatic quote verification
and strict typed ``ToolResult`` provenance envelopes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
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
    clamp_bytes,
    clip_tool_text,
    next_call,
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
from .search import (
    _location_error,
    locate,
    read_from_match,
    resolve_location,
    search,
)
from .search import read_location as _read_location
from .store import Store, is_metadata_only, loc_label, read_unavailable_message
from .verify import verify_quote

DEEP_READ_PASSAGES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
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
    "required": ["passages", "caveats", "further_reading"],
}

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
    # Internal source ordering/grouping keys; never serialized.
    block_seq: int | None = Field(default=None, exclude=True)
    block_end_seq: int | None = Field(default=None, exclude=True)


class DeepReadClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    evidence: str = ""
    location: str = ""
    # Whether the claimed location exists in a library source. It says nothing
    # about whether the claim is true or whether evidence is verbatim wording.
    location_resolves: bool = False
    # True only when evidence matches the supplied excerpt verbatim, ignoring
    # case and whitespace differences.
    evidence_verified: bool = False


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
    coverage: dict[str, Any] = Field(default_factory=dict)
    # Internal continuation cursor when a dropped group starts inside the last
    # kept group's block span; never serialized.
    next_block_seq: int | None = Field(default=None, exclude=True)
    # A concrete next step when the payload had to be cut.
    next: str = ""
    # What the candidate fetch found, so a failure is not mistaken for a paywall.
    access: str = ""
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    # Units the question pointed to but that were not read, roughly best first;
    # units that failed to read are appended, so the agent can ask for more.
    skipped_units: list[dict[str, Any]] = Field(default_factory=list)
    error: str = ""


@dataclass
class _GatheredContext:
    text: str
    depth: str
    warnings: list[str]
    coverage: dict[str, Any] = field(default_factory=dict)
    evidence_parts: tuple[str, ...] = ()
    clip_consumed_first_block: bool = False
    resume_seq: int | None = None
    shown_span: tuple[int, int] | None = None
    requested_start_seq: int | None = None
    requested_end_seq: int | None = None
    error: str = ""


def _context_max_bytes(project: Project) -> int:
    # estimate_tokens counts characters//4; this byte guard is conservative for
    # multibyte text and coverage.truncated reports any earlier stop honestly.
    return max(MAX_TOOL_OUTPUT_BYTES, project.limits.unit_max_tokens * 4)


def _coverage_depth(coverage: dict[str, Any], fallback: str) -> str:
    section = str(coverage.get("section") or fallback)
    start = coverage.get("start_para")
    end = coverage.get("end_para")
    total = coverage.get("total_paras")
    if start is not None and end is not None:
        span = f"paras {start}-{end}"
        if total is not None:
            span += f" of {total}"
        text = f"{section}, {span}"
    elif coverage.get("start_page") is not None:
        text = f"{section}, pages {coverage['start_page']}-{coverage.get('end_page')}"
    else:
        text = section
    if coverage.get("truncated"):
        text += " (truncated)"
    return f"location:{text}"


def _coverage_summary(coverage: dict[str, Any], fallback: str) -> str:
    text = _coverage_depth(coverage, fallback).removeprefix("location:")
    return text


def _as_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _norm_ws(text: str) -> str:
    """Lowercase and collapse whitespace for excerpt-local comparisons."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _verify_candidate_quote(
    evidence_parts: list[str] | tuple[str, ...], quote: str
) -> tuple[bool, str]:
    q = quote.strip()
    if not q:
        return False, ""
    normalized_quote = _norm_ws(q)
    if any(normalized_quote in _norm_ws(part) for part in evidence_parts if part):
        return True, q
    return False, ""


def _evidence_in_normalized(evidence: str, normalized_excerpt: str) -> bool:
    text = _norm_ws(evidence)
    return bool(text and normalized_excerpt and text in normalized_excerpt)


def _evidence_in_parts(evidence: str, normalized_parts: list[str]) -> bool:
    return any(_evidence_in_normalized(evidence, part) for part in normalized_parts)


def _filter_clipped_passages(
    passages: list[DeepReadPassage],
    evidence_parts: tuple[str, ...],
    warnings: list[str],
) -> list[DeepReadPassage]:
    contiguous_excerpt = _norm_ws(" ".join(evidence_parts))
    kept = [
        passage
        for passage in passages
        if not passage.quote or _norm_ws(passage.quote) in contiguous_excerpt
    ]
    if len(kept) != len(passages):
        warnings.append(
            "Dropped quotation from a clip-consumed excerpt block that was not "
            "fully supplied."
        )
    return kept


def _location_resolves(store: Store, source_id: int, loc: str) -> bool:
    loc = loc.strip()
    if not loc:
        return False
    try:
        return resolve_location(store, source_id, loc) is not None
    except (ValueError, IndexError):  # a malformed location is simply not located
        return False


def _effective_max_passages(passage_only: bool, requested: int) -> int:
    if not passage_only:
        return DEEP_READ_MAX_PASSAGES
    if requested <= 0:
        return DEEP_READ_PASSAGE_ONLY_DEFAULT
    return max(1, min(requested, DEEP_READ_PASSAGE_ONLY_MAX))


def _context_notice(notice: str) -> str:
    return notice.replace(
        "see next/resume_at.",
        "the remaining range was not supplied to the reading model.",
    )


def _gather_library_context(
    store: Store,
    source: Any,
    location: str,
    query: str,
    question: str,
    *,
    max_tokens: int,
    max_bytes: int,
) -> _GatheredContext:
    """Collect bounded text and coverage for a library source."""
    warnings: list[str] = []
    cite_key = str(source["cite_key"] or source["key"])
    excerpts: list[str] = []
    evidence_parts: list[str] = []
    depths: list[str] = []

    def read_context(
        context_location: str, *, radius: int, max_tokens: int
    ) -> tuple[dict[str, Any], Any]:
        match = locate(store, source["id"], context_location)
        if match.span is None:
            return {
                "error": _location_error(
                    store, cite_key, source, context_location, match
                )
            }, None
        return read_from_match(
            store,
            source,
            match,
            requested=context_location,
            radius=radius,
            max_tokens=max_tokens,
            max_bytes=max_bytes,
        )

    if location and location.casefold() != "toc":
        match = locate(store, source["id"], location)
        if match.span is None:
            error = _location_error(store, cite_key, source, location, match)
            return _GatheredContext("", "none", [error], error=error)
        loc_res, read_meta = read_from_match(
            store,
            source,
            match,
            requested=location,
            radius=0,
            max_tokens=max_tokens,
            max_bytes=max_bytes,
        )
        if "error" in loc_res or not loc_res.get("text"):
            error = str(loc_res.get("error") or f"No readable text at {location!r}.")
            return _GatheredContext("", "none", [error], error=error)
        coverage = dict(loc_res.get("coverage") or {})
        section = str(coverage.get("section") or location)
        excerpts.append(f"[Section: {section}]\n{loc_res['text']}")
        evidence_parts.extend(read_meta.evidence_parts)
        if loc_res.get("notice"):
            warnings.append(_context_notice(str(loc_res["notice"])))
        return _GatheredContext(
            text="\n\n---\n\n".join(excerpts),
            depth=_coverage_depth(coverage, section),
            warnings=warnings,
            coverage=coverage,
            evidence_parts=tuple(evidence_parts),
            clip_consumed_first_block=read_meta.clip_consumed_first_block,
            resume_seq=read_meta.resume_seq,
            shown_span=read_meta.shown_span,
            requested_start_seq=match.span[0],
            requested_end_seq=match.span[1],
        )

    search_q = query.strip() or question.strip()
    coverage: dict[str, Any] = {}
    if search_q:
        hits = search(store, search_q, kind="text", sources=[cite_key], limit=4)
        seen_spans: set[str] = set()
        hit_locations: list[str] = []
        hit_truncated = False
        hit_failed = 0
        for hit in hits[:2]:
            hit_loc = str(hit.get("location") or "")
            if not hit_loc or hit_loc in seen_spans:
                continue
            seen_spans.add(hit_loc)
            loc_res, read_meta = read_context(hit_loc, radius=2, max_tokens=8000)
            if "error" not in loc_res and loc_res.get("text"):
                shown_loc = str(
                    (loc_res.get("coverage") or {}).get("section") or hit_loc
                )
                excerpts.append(f"[Hit near {shown_loc}]\n{loc_res['text']}")
                if read_meta is not None:
                    evidence_parts.extend(read_meta.evidence_parts)
                hit_locations.append(shown_loc)
                if loc_res.get("truncated"):
                    hit_truncated = True
                if loc_res.get("notice"):
                    warnings.append(_context_notice(str(loc_res["notice"])))
            else:
                hit_failed += 1
                detail = str(loc_res.get("error") or "no readable text")
                warnings.append(f"Could not read search hit {hit_loc!r}: {detail}")
        if excerpts:
            depths.append(f"targeted hits ({len(excerpts)})")
            coverage = {
                "mode": "search_hits",
                "hits": hit_locations,
                "hits_read": len(excerpts),
                "hits_failed": hit_failed,
                "truncated": hit_truncated or hit_failed > 0,
            }
    if not excerpts:
        head, head_meta = read_context("seq:1", radius=8, max_tokens=10000)
        if "error" not in head and head.get("text"):
            excerpts.append(f"[Opening passage]\n{head['text']}")
            if head_meta is not None:
                evidence_parts.extend(head_meta.evidence_parts)
            depths.append("opening blocks")
            coverage = {
                "mode": "opening",
                "truncated": bool(head.get("truncated")),
            }
            if head.get("notice"):
                warnings.append(_context_notice(str(head["notice"])))
    return _GatheredContext(
        text="\n\n---\n\n".join(excerpts),
        depth=", ".join(depths),
        warnings=warnings,
        coverage=coverage,
        evidence_parts=tuple(evidence_parts),
    )


DEEP_READ_TOC_BUDGET_BYTES = 4_000
DEEP_READ_TOC_MAX_ENTRIES = 60


def _headings_to_toc(
    headings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    toc: list[dict[str, Any]] = []
    for h in headings:
        if not h.get("title"):
            continue
        entry: dict[str, Any] = {
            "heading": str(h.get("title") or ""),
            "location": str(h.get("location") or ""),
        }
        if h.get("paragraphs"):
            entry["paragraphs"] = int(h["paragraphs"])
        if h.get("para_range"):
            entry["para_range"] = str(h["para_range"])
        toc.append(entry)
    return toc


def _toc(store: Store, cite_key: str) -> tuple[list[dict[str, Any]], int, bool]:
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
DEEP_READ_PASSAGE_ONLY_DEFAULT = 30
DEEP_READ_PASSAGE_ONLY_MAX = 100
WARNING_MAX_BYTES = 500
WARNING_MAX_COUNT = 10
CONTENT_RESERVE_BYTES = 6_000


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


def _passage_groups(
    passages: list[DeepReadPassage],
) -> list[tuple[int | None, list[DeepReadPassage]]]:
    groups: list[tuple[int | None, list[DeepReadPassage]]] = []
    for passage in passages:
        key = passage.block_seq
        if groups and key is not None and groups[-1][0] == key:
            groups[-1][1].append(passage)
        else:
            groups.append((key, [passage]))
    return groups


def _sort_passages(payload: DeepReadPayload) -> None:
    if any(p.block_seq is not None for p in payload.passages):
        payload.passages.sort(
            key=lambda p: (
                p.block_seq is None,
                p.block_seq if p.block_seq is not None else 0,
            )
        )


def _first_dropped_block_seq(
    passages: list[DeepReadPassage],
) -> int | None:
    seqs = [p.block_seq for p in passages if p.block_seq is not None]
    return min(seqs) if seqs else None


def _merge_next_block_seq(payload: DeepReadPayload, seq: int | None) -> None:
    if seq is None:
        return
    if payload.next_block_seq is None or seq < payload.next_block_seq:
        payload.next_block_seq = seq


def _pop_last_passage_group(payload: DeepReadPayload) -> bool:
    if not payload.passages:
        return False
    groups = _passage_groups(payload.passages)
    last_group = groups[-1][1]
    dropped_seq = _first_dropped_block_seq(last_group)
    for _ in last_group:
        payload.passages.pop()
        payload.passages_truncated += 1
    _merge_next_block_seq(payload, dropped_seq)
    return True


def _bound_coverage(coverage: dict[str, Any]) -> dict[str, Any]:
    if not coverage:
        return coverage
    bounded = dict(coverage)
    for key in ("section", "requested", "unmatched_location"):
        if key in bounded:
            bounded[key] = clamp_bytes(str(bounded[key] or ""), 300)
    for key in ("hits", "sections", "selected", "failed_sections"):
        value = bounded.get(key)
        if isinstance(value, list):
            bounded[key] = [clamp_bytes(str(item), 200) for item in value[:20]]
            if len(coverage.get(key) or []) > 20:
                bounded[f"{key}_truncated"] = True
    return bounded


def _bound_deep_read_payload(
    payload: DeepReadPayload,
    warnings: list[str],
    *,
    provenance: Provenance,
    max_passages: int = DEEP_READ_MAX_PASSAGES,
    continuation_fn: Callable[[DeepReadPayload], str] | None = None,
) -> DeepReadPayload:
    """Keep the serialized ToolResult below the shared tool-output budget."""
    _bound_warnings(warnings)
    for field_name in (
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
            field_name,
            clamp_bytes(str(getattr(payload, field_name) or ""), 2_000, " [...]"),
        )
    if payload.coverage:
        payload.coverage = _bound_coverage(payload.coverage)

    def size() -> int:
        return tool_result_bytes(
            ToolResult(provenance=provenance, data=payload, warnings=warnings)
        )

    total_passages = len(payload.passages) + payload.passages_truncated
    _sort_passages(payload)
    groups = _passage_groups(payload.passages)
    kept: list[DeepReadPassage] = []
    first_dropped: int | None = None
    for index, (_key, group) in enumerate(groups):
        if kept and len(kept) + len(group) > max_passages:
            for _later_key, later_group in groups[index:]:
                seq = _first_dropped_block_seq(later_group)
                if seq is not None and (first_dropped is None or seq < first_dropped):
                    first_dropped = seq
            break
        kept.extend(group)
    payload.passages = kept
    payload.passages_truncated = max(0, total_passages - len(kept))
    _merge_next_block_seq(payload, first_dropped)

    def refresh_passage_warning(*, clear: bool = False) -> None:
        if clear:
            warnings[:] = [
                warning
                for warning in warnings
                if not (warning.startswith("Returned ") and "passages" in warning)
            ]
        if not payload.passages_truncated:
            return
        returned = len(payload.passages)
        if payload.next:
            warnings.append(
                f"Returned {returned} of {total_passages} passages; see next."
            )
        else:
            payload.next = (
                "Ask for a specific chapter or location to get the remaining passages."
            )
            warnings.append(
                f"Returned {returned} of {total_passages} passages; "
                "ask for a specific chapter or location for the rest."
            )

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
            _pop_last_passage_group(payload)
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
        if payload.coverage:
            for key in ("hits", "sections", "selected", "failed_sections"):
                value = payload.coverage.get(key)
                if isinstance(value, list) and value:
                    value.pop()
                    return True
            payload.coverage = {}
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

    if continuation_fn is not None:
        continuation = continuation_fn(payload)
        if continuation:
            payload.next = continuation

    refresh_passage_warning()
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
            _pop_last_passage_group(payload)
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
        elif payload.coverage:
            payload.coverage = {}
        else:
            warnings[:] = warnings[:2]
            break
    if final_cut:
        if continuation_fn is not None:
            payload.next = continuation_fn(payload) or payload.next
        refresh_passage_warning(clear=True)
        payload.next = payload.next or "Ask for a narrower chapter or range."
        warnings.append("The result was shortened to fit the output limit.")
        _bound_warnings(warnings)
        while size() > MAX_TOOL_OUTPUT_BYTES:
            if payload.coverage:
                payload.coverage = {}
            elif payload.attempts:
                payload.attempts.pop()
            elif payload.table_of_contents:
                payload.table_of_contents.pop()
                payload.table_of_contents_truncated = True
            elif payload.passages:
                _pop_last_passage_group(payload)
                payload.next = (
                    continuation_fn(payload) if continuation_fn is not None else ""
                ) or payload.next
                refresh_passage_warning(clear=True)
                _bound_warnings(warnings)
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
            elif warnings:
                warnings.pop()
            elif payload.next:
                payload.next = ""
            else:
                break
    return payload


def _digest_reading(
    store: Store,
    source: Any,
    raw: dict[str, Any],
    warnings: list[str],
    *,
    evidence_parts: tuple[str, ...] = (),
    restrict_span: tuple[int, int] | None = None,
) -> tuple[list[DeepReadPassage], list[DeepReadClaim]]:
    """Check one reading's quotations and claim locations against the source."""
    cite_key = str(source["cite_key"] or source["key"])
    passages: list[DeepReadPassage] = []
    for item in raw.get("passages", []):
        loc = _as_text(item.get("location"))
        quote = _as_text(item.get("quote"))
        rel = _as_text(item.get("relevance"))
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
        vq = verify_quote(
            store,
            cite_key,
            quote,
            loc or None,
            with_block_seq=True,
            restrict_span=restrict_span,
        )
        status = vq.get("status", "not_found")
        if status in {"exact", "near", "elsewhere"}:
            passages.append(
                DeepReadPassage(
                    location=str(vq.get("location") or loc),
                    quote=str(vq.get("actual_wording") or quote),
                    relevance=rel,
                    verified=True,
                    match_note=status,
                    block_seq=vq.get("block_seq"),
                    block_end_seq=vq.get("end_block_seq"),
                )
            )
        elif restrict_span is not None:
            warnings.append(
                "Dropped unverified quotation (not found in the requested range) "
                f"from deep_read output at {loc!r}."
            )
        else:
            warnings.append(
                f"Dropped unverified quotation from deep_read output at {loc!r}."
            )
    normalized_parts = [_norm_ws(part) for part in evidence_parts if part]
    claims = []
    for c in raw.get("claims", []):
        claim = _as_text(c.get("claim"))
        if not claim:
            continue
        evidence = _as_text(c.get("evidence"))
        location = _as_text(c.get("location"))
        claims.append(
            DeepReadClaim(
                claim=claim,
                evidence=evidence,
                location=location,
                location_resolves=_location_resolves(store, source["id"], location),
                evidence_verified=_evidence_in_parts(evidence, normalized_parts),
            )
        )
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


def _select_passage_page(
    passages: list[DeepReadPassage], max_passages: int
) -> tuple[list[DeepReadPassage], int, list[int]]:
    """Return source-block-ordered passages, remaining count, and group sizes."""
    known: dict[int, list[DeepReadPassage]] = {}
    unresolved: list[DeepReadPassage] = []
    for passage in passages:
        if passage.block_seq is None:
            unresolved.append(passage)
        else:
            known.setdefault(passage.block_seq, []).append(passage)
    groups = [known[seq] for seq in sorted(known)] + [
        [passage] for passage in unresolved
    ]
    selected: list[DeepReadPassage] = []
    sizes: list[int] = []
    for group in groups:
        if selected and len(selected) + len(group) > max_passages:
            break
        selected.extend(group)
        sizes.append(len(group))
    return selected, len(passages) - len(selected), sizes


def _deep_read_next_location(
    store: Store, source_id: int, resume_at: str, requested_end_seq: int | None
) -> str:
    span = resolve_location(store, source_id, resume_at)
    if span is None:
        return resume_at
    first, last = span
    if requested_end_seq is not None:
        last = max(last, requested_end_seq)
    blocks = store.blocks(source_id, first, last)
    if not blocks:
        return f"seq:{first}-{last}"
    chapters = {b["chapter"] for b in blocks if b["chapter"] is not None}
    paths = {str(b["heading_path"] or "") for b in blocks if b["heading_path"]}
    if (
        len(chapters) <= 1
        and len(paths) <= 1
        and not any(b["page_label"] for b in blocks)
    ):
        label = loc_label(blocks)
        if label and locate(store, source_id, label).span == (first, last):
            return label
    return f"seq:{first}-{last}"


def _make_continuation_fn(
    store: Store,
    source_id: int,
    *,
    target: str,
    query: str,
    question: str,
    requested_end_seq: int | None,
    resume_seq: int | None,
    passage_only: bool,
    max_passages: int,
) -> Callable[[DeepReadPayload], str]:
    def deep_read_call(next_loc: str) -> str:
        kwargs: dict[str, Any] = {
            "target": target,
            "location_or_section": next_loc,
            "query": query or None,
            "question": question or None,
        }
        fallback = f"Call deep_read with location_or_section={next_loc!r}"
        if passage_only:
            kwargs["passage_only"] = True
            kwargs["max_passages"] = max_passages
            fallback += f", passage_only=True, max_passages={max_passages}"
        return next_call("deep_read", fallback=fallback, **kwargs)

    def continuation(payload: DeepReadPayload) -> str:
        if payload.passages_truncated:
            if not payload.passages:
                if resume_seq is not None and requested_end_seq is not None:
                    if resume_seq <= requested_end_seq:
                        loc = _deep_read_next_location(
                            store,
                            source_id,
                            f"seq:{resume_seq}-{requested_end_seq}",
                            requested_end_seq,
                        )
                        return deep_read_call(loc)
                return (
                    "No passage fit the output budget; request a narrower "
                    "paragraph range."
                )
            last = payload.passages[-1]
            if last.block_seq is None:
                return (
                    "Remaining passages had no placed source block range; "
                    "narrow the requested section or paragraph range."
                )
            last_group_seq = last.block_seq
            ends = [
                p.block_end_seq if p.block_end_seq is not None else p.block_seq
                for p in payload.passages
                if p.block_seq == last_group_seq
            ]
            last_group_end = max(int(x) for x in ends if x is not None)
            next_seq = last_group_end + 1
            if payload.next_block_seq is not None:
                next_seq = min(next_seq, payload.next_block_seq)
            end = requested_end_seq if requested_end_seq is not None else last_group_end
            if next_seq > end:
                if requested_end_seq is not None:
                    return (
                        "No further source block range remains; some remaining "
                        "passages had no placed block range or the requested range "
                        "is exhausted."
                    )
                return (
                    "No further source block range remains for the returned passages."
                )
            next_loc = _deep_read_next_location(
                store, source_id, f"seq:{next_seq}-{end}", end
            )
            return deep_read_call(next_loc)
        if resume_seq is not None and requested_end_seq is not None:
            if resume_seq > requested_end_seq:
                return (
                    "No further source range remains; the requested range is exhausted."
                )
            next_loc = _deep_read_next_location(
                store,
                source_id,
                f"seq:{resume_seq}-{requested_end_seq}",
                requested_end_seq,
            )
            return deep_read_call(next_loc)
        return ""

    return continuation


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
    toc: list[dict[str, Any]] | None = None,
    toc_total: int = 0,
    toc_truncated: bool = False,
    passage_only: bool = False,
    max_passages: int = DEEP_READ_MAX_PASSAGES,
) -> ToolResult[DeepReadPayload]:
    """Read each chosen unit in full, then combine the readings in code."""
    cite_key = str(source["cite_key"] or target)
    source_key = str(source["key"] or "")
    title = str(source["title"] or cite_key)
    toc = list(toc or [])
    if passage_only:
        toc = []
        toc_total = 0
        toc_truncated = False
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
        question_text = question or (
            "Extract every passage that answers the question."
            if passage_only
            else "Summarize the argument and key passages."
        )
        user_msg = (
            f"Target source: {title} (cite_key={cite_key}, source_key={source_key})\n"
            f"Question: {question_text}\n"
            f"Section: {unit['title']}\n"
            f"Unit {item['n'] + 1} of {total}: {unit['title']} "
            f"({unit['loc_label']}){toc_note}\n\n{excerpt_block}"
        )
        raw = chat_json(
            project,
            load_prompt("deep_read_passages" if passage_only else "deep_read"),
            user_msg,
            DEEP_READ_PASSAGES_SCHEMA if passage_only else DEEP_READ_SCHEMA,
            stage="reading",
        )
        return item, raw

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
        evidence_parts = tuple(str(block["text"]) for block in unit["blocks"])
        seqs = [int(block["seq"]) for block in unit["blocks"]]
        restrict_span: tuple[int, int] | None = (min(seqs), max(seqs)) if seqs else None
        got_passages, got_claims = _digest_reading(
            store,
            source,
            raw,
            warnings,
            evidence_parts=evidence_parts,
            restrict_span=restrict_span,
        )
        passages += got_passages
        if not passage_only:
            claims += got_claims
            summary = _as_text(raw.get("summary"))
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
    claims.sort(key=lambda c: not c.location_resolves)
    if passage_only:
        passages = [p for p in passages if p.verified and p.quote.strip()]
        passages, remaining, _sizes = _select_passage_page(passages, max_passages)
        passages_truncated = remaining
    else:
        passages_truncated = 0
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
        summary="" if passage_only else "\n".join(summaries),
        claims=[] if passage_only else claims,
        passages=passages,
        passages_truncated=passages_truncated,
        caveats=caveats,
        further_reading=further,
        table_of_contents=toc,
        table_of_contents_total=toc_total if not passage_only else 0,
        table_of_contents_truncated=toc_truncated if not passage_only else False,
        coverage={
            "mode": "units",
            "units_read": len(read_items),
            "units_total": total,
            "truncated": bool(skipped or failed or passages_truncated),
        },
        skipped_units=[
            {
                "unit_no": s["n"] + 1,
                "title": s["unit"]["title"],
                "loc": s["unit"]["loc_label"],
            }
            for s in skipped
        ],
    )
    if passage_only and payload.passages_truncated and not payload.next:
        payload.next = (
            "Re-run with a specific location_or_section to read the remaining passages."
        )
    provenance = _library_provenance(source_key)
    return ToolResult(
        provenance=provenance,
        data=_bound_deep_read_payload(
            payload,
            warnings,
            provenance=provenance,
            max_passages=max_passages,
        ),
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
            "verified=True are rai-verified source wording; the summary and claims "
            "are the model's reading. claims[].location_resolves only confirms that "
            "the claimed location exists; claims[].evidence matches the supplied "
            "excerpt verbatim (ignoring case/whitespace) only when "
            "evidence_verified=True, otherwise it is unverified model commentary."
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
    *,
    passage_only: bool = False,
    max_passages: int = DEEP_READ_MAX_PASSAGES,
) -> ToolResult[DeepReadPayload]:
    cite_key = str(source["cite_key"] or target)
    source_key = str(source["key"] or "")
    title = str(source["title"] or cite_key)
    location = (location_or_section or "").strip()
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
    targeted = bool(location and location.casefold() != "toc")
    toc: list[dict[str, Any]] = []
    toc_total = 0
    toc_truncated = False
    if not targeted and not passage_only:
        toc, toc_total, toc_truncated = _toc(store, cite_key)
    if not targeted:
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
                warnings,
                toc,
                toc_total,
                toc_truncated,
                passage_only=passage_only,
                max_passages=max_passages,
            )
        warnings.append(
            "No card yet; read only search hits. Run refresh_card for a fuller read."
        )

    gathered = _gather_library_context(
        store,
        source,
        location,
        query,
        question,
        max_tokens=project.limits.unit_max_tokens,
        max_bytes=_context_max_bytes(project),
    )
    warnings += gathered.warnings
    if gathered.error:
        payload = DeepReadPayload(
            target=target,
            target_kind="library",
            cite_key=cite_key,
            source_key=source_key,
            title=title,
            read_depth="none",
            coverage=gathered.coverage,
            table_of_contents=[] if (targeted or passage_only) else toc,
            table_of_contents_total=0 if (targeted or passage_only) else toc_total,
            table_of_contents_truncated=(
                False if (targeted or passage_only) else toc_truncated
            ),
            error=gathered.error,
        )
        provenance = pipeline_summary_provenance(
            stage="reading",
            source_key=source_key,
            warning=(
                "Nothing could be read, so nothing here is the source's own wording."
            ),
        )
        return ToolResult(
            provenance=provenance,
            data=_bound_deep_read_payload(
                payload, warnings, provenance=provenance, max_passages=max_passages
            ),
            warnings=warnings,
        )
    if not gathered.text.strip():
        payload = DeepReadPayload(
            target=target,
            target_kind="library",
            cite_key=cite_key,
            source_key=source_key,
            title=title,
            read_depth="none",
            coverage=gathered.coverage,
            table_of_contents=[] if (targeted or passage_only) else toc,
            table_of_contents_total=0 if (targeted or passage_only) else toc_total,
            table_of_contents_truncated=(
                False if (targeted or passage_only) else toc_truncated
            ),
            error=f"No readable passages found for {cite_key}.",
        )
        provenance = pipeline_summary_provenance(
            stage="reading",
            source_key=source_key,
            warning=(
                "Nothing could be read, so nothing here is the source's own wording."
            ),
        )
        return ToolResult(
            provenance=provenance,
            data=_bound_deep_read_payload(
                payload, warnings, provenance=provenance, max_passages=max_passages
            ),
            warnings=warnings,
        )

    excerpt_block = render_xml_block(
        "primary_source_excerpt",
        gathered.text,
        origin=Origin.PRIMARY_SOURCE_EXCERPT.value,
        epistemic_status=EpistemicStatus.VERIFIED_QUOTE.value,
        voice=VoiceOwner.SOURCE_AUTHOR.value,
        source_key=source_key,
    )
    question_text = question or (
        "Extract every passage that answers the question."
        if passage_only
        else "Summarize the argument and key passages."
    )
    if targeted:
        section = str(gathered.coverage.get("section") or location)
        coverage_summary = _coverage_summary(gathered.coverage, section)
        user_msg = (
            f"Target source: {title} (cite_key={cite_key}, source_key={source_key})\n"
            f"Question: {question_text}\n"
            f"Section: {section}\n"
            f"Coverage: {coverage_summary}\n\n{excerpt_block}"
        )
    else:
        toc_note = (
            f"\nTable of contents:\n{json.dumps(toc, ensure_ascii=False)}"
            if toc and not passage_only
            else ""
        )
        user_msg = (
            f"Target source: {title} (cite_key={cite_key}, source_key={source_key})\n"
            f"Question: {question_text}\n"
            "Requested section/location: (auto)\n"
            f"{toc_note}\n\n{excerpt_block}"
        )
    raw = chat_json(
        project,
        load_prompt("deep_read_passages" if passage_only else "deep_read"),
        user_msg,
        DEEP_READ_PASSAGES_SCHEMA if passage_only else DEEP_READ_SCHEMA,
        stage="reading",
    )
    restrict_span = (
        gathered.shown_span
        if targeted and gathered.shown_span is not None
        else (
            (gathered.requested_start_seq, gathered.requested_end_seq)
            if targeted
            and gathered.requested_start_seq is not None
            and gathered.requested_end_seq is not None
            else None
        )
    )
    verified_passages, claims = _digest_reading(
        store,
        source,
        raw,
        warnings,
        evidence_parts=gathered.evidence_parts,
        restrict_span=restrict_span,
    )
    if targeted and restrict_span is not None:
        a, b = restrict_span
        verified_passages = [
            p for p in verified_passages if p.block_seq is None or a <= p.block_seq <= b
        ]
    if gathered.clip_consumed_first_block:
        verified_passages = _filter_clipped_passages(
            verified_passages, gathered.evidence_parts, warnings
        )
    next_block_seq: int | None = None
    if passage_only:
        verified_passages = [
            p for p in verified_passages if p.verified and p.quote.strip()
        ]
        all_verified = verified_passages
        verified_passages, remaining, _sizes = _select_passage_page(
            all_verified, max_passages
        )
        selected_ids = {id(p) for p in verified_passages}
        next_block_seq = _first_dropped_block_seq(
            [p for p in all_verified if id(p) not in selected_ids]
        )
        passages_truncated = remaining
        summary = ""
        claims = []
    else:
        passages_truncated = 0
        summary = _as_text(raw.get("summary"))
        claims.sort(key=lambda c: not c.location_resolves)
    payload = DeepReadPayload(
        target=target,
        target_kind="library",
        cite_key=cite_key,
        source_key=source_key,
        title=title,
        read_depth=gathered.depth,
        summary=summary,
        claims=claims,
        passages=verified_passages,
        passages_truncated=passages_truncated,
        caveats=_strings_of(raw, "caveats"),
        further_reading=_strings_of(raw, "further_reading"),
        coverage=gathered.coverage,
        next_block_seq=next_block_seq,
        table_of_contents=[] if (targeted or passage_only) else toc,
        table_of_contents_total=0 if (targeted or passage_only) else toc_total,
        table_of_contents_truncated=(
            False if (targeted or passage_only) else toc_truncated
        ),
    )
    continuation_fn = None
    if targeted:
        continuation_fn = _make_continuation_fn(
            store,
            source["id"],
            target=target,
            query=query,
            question=question,
            requested_end_seq=gathered.requested_end_seq,
            resume_seq=gathered.resume_seq,
            passage_only=passage_only,
            max_passages=max_passages,
        )
    provenance = _library_provenance(source_key)
    return ToolResult(
        provenance=provenance,
        data=_bound_deep_read_payload(
            payload,
            warnings,
            provenance=provenance,
            max_passages=max_passages,
            continuation_fn=continuation_fn,
        ),
        warnings=warnings,
    )


def _candidate_location_matched(toc: list[dict[str, Any]], location: str) -> bool:
    wanted = location.strip().lower()
    return any(
        wanted in str(row.get("heading", "")).lower()
        for row in toc
        if row.get("heading")
    )


def _pick_candidate_sections(
    toc: list[dict[str, Any]],
    location_or_section: str,
    query: str,
    question: str,
    warnings: list[str] | None = None,
) -> list[str]:
    headings = [str(row.get("heading", "")) for row in toc if row.get("heading")]
    if not headings:
        if location_or_section and warnings is not None:
            warnings.append(
                f"Location {location_or_section!r} did not match any candidate "
                "section heading; the candidate has no section headings."
            )
        return []
    if location_or_section:
        wanted = location_or_section.strip().lower()
        matches = [h for h in headings if wanted in h.lower()]
        if matches:
            return matches[:2]
        if warnings is not None:
            shown = ", ".join(headings[:10])
            more = ", ..." if len(headings) > 10 else ""
            warnings.append(
                f"Location {location_or_section!r} did not match any candidate "
                f"section heading; available headings: {shown}{more}."
            )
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
    *,
    passage_only: bool = False,
    max_passages: int = DEEP_READ_MAX_PASSAGES,
) -> ToolResult[DeepReadPayload]:
    profile = cand.read_candidate(project, ref)
    cid = str(profile.get("candidate_id", ""))
    meta = profile.get("metadata") or {}
    title = str(meta.get("title") or ref)
    location = (location_or_section or "").strip()
    targeted = bool(location and location.casefold() != "toc")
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
                    project,
                    s,
                    src,
                    target,
                    location,
                    query,
                    question,
                    passage_only=passage_only,
                    max_passages=max_passages,
                )
        finally:
            s.close()

    excerpts: list[str] = []
    evidence_parts: list[str] = []
    depth = str(profile.get("read_depth") or "abstract only")
    chosen_sections: list[str] = []
    coverage: dict[str, Any] = {}
    if depth == "full text" and profile.get("text"):
        excerpts.append(str(profile["text"]))
        evidence_parts.append(str(profile["text"]))
        coverage = {
            "mode": "candidate_full_text",
            "truncated": bool(profile.get("truncated")),
        }
    elif depth.startswith("profile"):
        chosen_sections = _pick_candidate_sections(
            toc, location if targeted else "", query, question, warnings
        )
        read_sections: list[str] = []
        failed_sections: list[str] = []
        section_truncated = False
        for heading in chosen_sections:
            sec = cand.read_candidate_section(project, cid, heading, max_tokens=16000)
            if "error" not in sec and sec.get("text"):
                excerpts.append(f"[Section: {sec['heading']}]\n{sec['text']}")
                evidence_parts.append(str(sec["text"]))
                read_sections.append(str(sec.get("heading") or heading))
                if sec.get("truncated"):
                    section_truncated = True
                depth = f"candidate section: {sec['heading']}"
            else:
                failed_sections.append(heading)
                detail = str(sec.get("error") or "no text returned")
                warnings.append(
                    f"Could not read candidate section {heading!r}: {detail}"
                )
        if read_sections:
            coverage = {
                "mode": "candidate_sections",
                "sections": read_sections,
                "selected": chosen_sections,
                "failed_sections": failed_sections,
                "truncated": section_truncated or bool(failed_sections),
            }
        if not excerpts:
            fallback_used = False
            if profile.get("opening_section"):
                excerpts.append(f"[Opening section]\n{profile['opening_section']}")
                evidence_parts.append(str(profile["opening_section"]))
                fallback_used = True
            if profile.get("closing_section"):
                excerpts.append(f"[Closing section]\n{profile['closing_section']}")
                evidence_parts.append(str(profile["closing_section"]))
                fallback_used = True
            coverage = {
                "mode": "candidate_fallback" if fallback_used else "candidate_sections",
                "sections_read": [],
                "selected": chosen_sections,
                "failed_sections": failed_sections,
                "truncated": bool(failed_sections),
            }
    else:
        abstract = str(profile.get("abstract") or meta.get("abstract") or "").strip()
        if abstract:
            excerpts.append(f"[Abstract only]\n{abstract}")
            evidence_parts.append(abstract)
            coverage = {
                "mode": "candidate_abstract",
                "truncated": bool(profile.get("truncated")),
            }
        warnings.append(
            "No open full text was retrieved for this candidate; "
            "grounded in abstract only."
        )

    if targeted and coverage.get("mode") in {
        "candidate_sections",
        "candidate_fallback",
    }:
        matched = _candidate_location_matched(toc, location)
        coverage["location_matched"] = matched
        if not matched:
            coverage["unmatched_location"] = location
    include_toc = bool(toc) and not passage_only and not targeted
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
            coverage=coverage,
            table_of_contents=toc if include_toc else [],
            table_of_contents_total=toc_total if include_toc else 0,
            table_of_contents_truncated=toc_truncated if include_toc else False,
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
            data=_bound_deep_read_payload(
                payload, warnings, provenance=provenance, max_passages=max_passages
            ),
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
    question_text = question or (
        "Extract every passage that answers the question."
        if passage_only
        else "Summarize the argument and key passages."
    )
    if targeted:
        mode = str(coverage.get("mode") or "")
        if mode == "candidate_sections":
            section = ", ".join(coverage.get("sections") or []) or location
        elif mode == "candidate_full_text":
            section = "full candidate text"
        elif mode == "candidate_abstract":
            section = "abstract only"
        elif mode == "candidate_fallback":
            section = f"{location} unavailable; opening/closing fallback"
        else:
            section = location
        cov_text = mode.replace("_", " ")
        if coverage.get("truncated"):
            cov_text += " (truncated)"
        failed_sections = coverage.get("failed_sections") or []
        if failed_sections:
            cov_text += f"; failed sections: {', '.join(failed_sections)}"
        section_block = f"Section: {section}\nCoverage: {cov_text}\n"
    else:
        section_block = "Requested section: (auto)\n"
    toc_note = (
        f"\nCandidate table of contents:\n{json.dumps(toc, ensure_ascii=False)}"
        if include_toc
        else ""
    )
    user_msg = (
        f"External candidate (not yet in Zotero): {title}\n"
        f"DOI: {profile.get('doi', '')} | URL: {profile.get('url', '')}\n"
        f"Question: {question_text}\n"
        f"{section_block}"
        f"{toc_note}\n\n{cand_block}"
    )
    raw = chat_json(
        project,
        load_prompt("deep_read_passages" if passage_only else "deep_read"),
        user_msg,
        DEEP_READ_PASSAGES_SCHEMA if passage_only else DEEP_READ_SCHEMA,
        stage="reading",
    )

    verified_passages: list[DeepReadPassage] = []
    for item in raw.get("passages", []):
        loc = _as_text(item.get("location"))
        quote = _as_text(item.get("quote"))
        rel = _as_text(item.get("relevance"))
        if not quote:
            if not passage_only:
                verified_passages.append(
                    DeepReadPassage(
                        location=loc,
                        relevance=rel,
                        verified=False,
                        origin=Origin.EXTERNAL_CANDIDATE.value,
                    )
                )
            continue
        ok, exact = _verify_candidate_quote(evidence_parts, quote)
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

    normalized_parts = [_norm_ws(part) for part in evidence_parts if part]
    claims = []
    for c in raw.get("claims", []):
        claim = _as_text(c.get("claim"))
        if not claim:
            continue
        evidence = _as_text(c.get("evidence"))
        claims.append(
            DeepReadClaim(
                claim=claim,
                evidence=evidence,
                location=_as_text(c.get("location")),
                location_resolves=False,
                evidence_verified=_evidence_in_parts(evidence, normalized_parts),
            )
        )
    if passage_only:
        verified_passages, remaining, _sizes = _select_passage_page(
            verified_passages, max_passages
        )
        passages_truncated = remaining
        summary = ""
        claims = []
    else:
        passages_truncated = 0
        summary = _as_text(raw.get("summary"))
    payload = DeepReadPayload(
        target=target,
        target_kind="external_candidate",
        candidate_id=cid,
        title=title,
        read_depth=depth,
        summary=summary,
        claims=claims,
        passages=verified_passages,
        passages_truncated=passages_truncated,
        caveats=[str(x).strip() for x in raw.get("caveats", []) if str(x).strip()],
        further_reading=[
            str(x).strip() for x in raw.get("further_reading", []) if str(x).strip()
        ],
        table_of_contents=toc if include_toc else [],
        table_of_contents_total=toc_total if include_toc else 0,
        table_of_contents_truncated=toc_truncated if include_toc else False,
        coverage=coverage,
        access=access,
        attempts=attempts,
    )
    prov = candidate_provenance(
        warning=(
            "External candidate reading via [models].reading; source is not yet in "
            "Zotero library and remains UNVERIFIED external material. Only passages "
            "with verified=True match the inspected excerpt verbatim (ignoring "
            "case/whitespace), and only in the inspected excerpt—not verified "
            "against an ingested library source. The summary and claims are the "
            "reading model's reading. Candidate claims have location_resolves=False "
            "(no library source to resolve against); claims[].evidence matches the "
            "inspected excerpt verbatim (ignoring case/whitespace) only when "
            "evidence_verified=True, otherwise it is unverified model commentary."
        )
    )
    prov.model_stage = "reading"
    return ToolResult(
        provenance=prov,
        data=_bound_deep_read_payload(
            payload, warnings, provenance=prov, max_passages=max_passages
        ),
        warnings=warnings,
    )


def deep_read(
    project: Project,
    target: str,
    location_or_section: str = "",
    query: str = "",
    question: str = "",
    *,
    passage_only: bool = False,
    max_passages: int = 0,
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

    effective_max = _effective_max_passages(passage_only, max_passages)

    s = Store(project)
    try:
        source = s.source(target_clean)
        if source is not None:
            return _deep_read_library(
                project,
                s,
                source,
                target_clean,
                location_or_section,
                query,
                question,
                passage_only=passage_only,
                max_passages=effective_max,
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
                    passage_only=passage_only,
                    max_passages=effective_max,
                )
        finally:
            s.close()
    return _deep_read_candidate(
        project,
        ref,
        target_clean,
        location_or_section,
        query,
        question,
        passage_only=passage_only,
        max_passages=effective_max,
    )
