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
from .config import Project
from .llm import chat_json, load_prompt
from .memory import CommitmentsStore, source_notes
from .provenance import (
    EpistemicStatus,
    Origin,
    ToolResult,
    VoiceOwner,
    candidate_provenance,
    pipeline_summary_provenance,
    render_xml_block,
)
from .search import read_location as _read_location
from .search import resolve_location, search
from .store import Store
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
    # Working notes that already discuss this source (K* ids, agent synthesis
    # unless the note is the writer's).
    related_notes: list[str] = Field(default_factory=list)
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
) -> tuple[str, str, list[dict[str, Any]], list[str]]:
    """Collect bounded text and outline for a library source."""
    warnings: list[str] = []
    cite_key = str(source["cite_key"] or source["key"])
    toc_res = _read_location(store, cite_key, "toc", radius=0, max_tokens=4000)
    toc = list(toc_res.get("sections", [])) if "error" not in toc_res else []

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
        ", ".join(depths) or "outline only",
        toc,
        warnings,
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

    context_text, depth, toc, warnings = _gather_library_context(
        store, source, location_or_section, query, question
    )
    if not context_text.strip():
        payload = DeepReadPayload(
            target=target,
            target_kind="library",
            cite_key=cite_key,
            source_key=source_key,
            title=title,
            read_depth="none",
            table_of_contents=toc,
            error=f"No readable passages found for {cite_key}.",
        )
        return ToolResult(
            provenance=pipeline_summary_provenance(
                stage="reading",
                source_key=source_key,
                warning="Nothing could be read, so nothing here is the source's own "
                "wording.",
            ),
            data=payload,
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
        think=True,
        stage="reading",
    )

    verified_passages: list[DeepReadPassage] = []
    for item in raw.get("passages", []):
        loc = str(item.get("location", "")).strip()
        quote = str(item.get("quote", "")).strip()
        rel = str(item.get("relevance", "")).strip()
        if not quote:
            if loc:
                verified_passages.append(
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
            verified_passages.append(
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
        caveats=[str(x).strip() for x in raw.get("caveats", []) if str(x).strip()],
        further_reading=[
            str(x).strip() for x in raw.get("further_reading", []) if str(x).strip()
        ],
        table_of_contents=toc,
        related_notes=[n.id for n in source_notes(project, cite_key)][:5],
    )
    # The summary and claims are the reading model's words, so the result as a
    # whole is a pipeline summary, whatever its passages are.
    prov = pipeline_summary_provenance(
        stage="reading",
        source_key=source_key,
        warning=(
            "Reading-model synthesis of the passages listed. Only passages with "
            "verified=True are the source's own words; the summary and claims "
            "are the model's reading."
        ),
    )
    return ToolResult(provenance=prov, data=payload, warnings=warnings)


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
    warnings: list[str] = []

    # If the candidate turns out to be in the library already, prefer the library path.
    if profile.get("in_library"):
        s = Store(project)
        try:
            src = s.source(str(profile["in_library"]))
            if src is not None:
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
    if not inspected_text.strip():
        payload = DeepReadPayload(
            target=target,
            target_kind="external_candidate",
            candidate_id=cid,
            title=title,
            read_depth=depth,
            table_of_contents=toc,
            error=f"No readable text or abstract available for candidate {ref!r}.",
        )
        return ToolResult(
            provenance=candidate_provenance(), data=payload, warnings=warnings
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
        think=True,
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
    )
    prov = candidate_provenance(
        warning=(
            "External candidate reading via [models].reading; source is not yet in "
            "Zotero library and remains UNVERIFIED external material."
        )
    )
    prov.model_stage = "reading"
    return ToolResult(provenance=prov, data=payload, warnings=warnings)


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
        return ToolResult(
            provenance=candidate_provenance(),
            data=DeepReadPayload(
                target="",
                target_kind="unknown",
                error=(
                    "deep_read requires a target "
                    "(cite_key, candidate_id C*, or DOI/URL)."
                ),
            ),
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
    found_cand = CommitmentsStore(project).find_candidate(target_clean)
    ref = str(found_cand["ref"]) if found_cand else target_clean
    return _deep_read_candidate(
        project, ref, target_clean, location_or_section, query, question
    )
