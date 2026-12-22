"""Check that a quoted passage really appears in a source, and where."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from rapidfuzz import fuzz

from .locate import resolve_location, resolve_location_parts, widen
from .store import Store, citation, loc_label

NEAR_THRESHOLD = 95.0
NEAREST_THRESHOLD = 70.0
MIN_NEAREST = 12
ELISION = re.compile(r"\s*(?:\.{3,}|\u2026)\s*")

_TRANSLATE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u2026": "...",
    }
)


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def _joined(blocks: list[Any]) -> tuple[str, list[tuple[int, int]]]:
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for i, b in enumerate(blocks):
        t = normalise(b["text"])
        parts.append(t)
        spans.append((pos, i))
        pos += len(t) + 1
    return " ".join(parts), spans


def _block_at(spans: list[tuple[int, int]], offset: int) -> int:
    index = 0
    for start, i in spans:
        if start <= offset:
            index = i
        else:
            break
    return index


def _elided_span(text: str, q: str) -> tuple[int, int] | None:
    """Find a continuous source span the quote matches apart from omitted words.

    Writers often quote around a mid-sentence attribution ("X," Name says,
    "Y") without marking the omission. The words are in the source, but the
    quote is not verbatim, so ``partial_ratio`` can fall below the near
    threshold. Returning the actual span lets the caller correct the quote
    instead of wrongly concluding the passage is absent.
    """
    if len(q) < 40:
        return None
    # Explicit ellipses are the writer marking the omission: verify each
    # segment appears in order and return the whole span.
    segments = [s.strip() for s in ELISION.split(q) if s.strip()]
    if len(segments) >= 2:
        start = end = None
        pos = 0
        for segment in segments:
            at = text.find(segment, pos)
            if at < 0:
                break
            if start is None:
                start = at
            end = at + len(segment)
            pos = end
        else:
            if start is not None and end is not None and end - start <= 2000:
                return start, end
    # An unmarked omission: a verbatim prefix and suffix with a small gap
    # between them in the source. The same words can occur elsewhere (a
    # bibliography, a repeated phrase), so try every occurrence of each prefix
    # until one has the suffix close behind it.
    for length in range(min(len(q), 400), 7, -1):
        prefix = q[:length]
        at = text.find(prefix)
        occurrences = 0
        while at >= 0 and occurrences < 100:
            occurrences += 1
            for suffix_length in range(min(len(q) - length, 400), 23, -1):
                suffix = q[-suffix_length:]
                suffix_at = text.find(suffix, at + length)
                if suffix_at < 0:
                    continue
                gap = suffix_at - (at + length)
                if (
                    0 < gap <= 80
                    and length + suffix_length >= 40
                    and length + suffix_length >= 0.5 * len(q)
                ):
                    return at, suffix_at + len(suffix)
                # A shorter suffix starts later, so the gap only grows.
                break
            at = text.find(prefix, at + 1)
    return None


def _snap(text: str, start: int, end: int) -> tuple[int, int]:
    """Grow a span to word boundaries so the nearest text can be re-quoted."""
    if start > 0 and not text[start - 1].isspace():
        # The fuzzy alignment began inside a word; skip the clipped fragment.
        while start < len(text) and not text[start].isspace():
            start += 1
        while start < len(text) and text[start].isspace():
            start += 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return start, end


def _search(blocks: list[Any], quote: str) -> dict[str, Any]:
    text, spans = _joined(blocks)
    q = normalise(quote).strip("\"' ")
    if not q or not text:
        return {"status": "none", "nearest": None}
    matched = q
    at = text.find(q)
    if at < 0:
        # Writers often include or omit a final full stop inside the quotation.
        trimmed = q.rstrip(".,;:")
        if trimmed != q:
            at = text.find(trimmed)
            matched = trimmed
    if at >= 0:
        end = at + len(matched)
        i = _block_at(spans, at)
        j = _block_at(spans, max(at, end - 1))
        return {
            "status": "exact",
            "block": blocks[i],
            "end_block": blocks[j],
            "blocks": blocks[i : j + 1],
            "actual": None,
        }
    span = _elided_span(text, q)
    if span:
        start, end = span
        i = _block_at(spans, start)
        j = _block_at(spans, max(start, end - 1))
        return {
            "status": "near",
            "block": blocks[i],
            "end_block": blocks[j],
            "blocks": blocks[i : j + 1],
            "actual": text[start:end],
        }
    alignment = fuzz.partial_ratio_alignment(q, text)
    if alignment and alignment.score >= NEAR_THRESHOLD:
        actual = text[alignment.dest_start : alignment.dest_end]
        i = _block_at(spans, alignment.dest_start)
        j = _block_at(spans, max(alignment.dest_start, alignment.dest_end - 1))
        return {
            "status": "near",
            "block": blocks[i],
            "end_block": blocks[j],
            "blocks": blocks[i : j + 1],
            "actual": actual,
        }
    nearest = None
    if alignment and alignment.score >= NEAREST_THRESHOLD:
        start, end = _snap(text, alignment.dest_start, alignment.dest_end)
        if end - start >= MIN_NEAREST:
            index = _block_at(spans, start)
            nearest = {
                "block": blocks[index],
                "actual": text[start:end],
                "score": alignment.score,
            }
    return {"status": "none", "nearest": nearest}


def verify_quote(
    store: Store,
    source_ref: str | int,
    quote: str,
    loc: str | None = None,
    *,
    with_block_seq: bool = False,
    restrict_span: tuple[int, int] | None = None,
) -> dict[str, Any]:
    source = store.source(source_ref)
    if source is None:
        return {"status": "not_found", "error": f"No source matches {source_ref!r}."}
    sid = source["id"]

    def matched(found: dict[str, Any], status: str, loc_text: str) -> dict[str, Any]:
        result: dict[str, Any] = {
            "status": status,
            "citation": citation(source, loc_text),
            "location": loc_text,
            "actual_wording": found.get("actual"),
        }
        if with_block_seq:
            result["block_seq"] = int(found["block"]["seq"])
            end_block = found.get("end_block") or found["block"]
            result["end_block_seq"] = int(end_block["seq"])
        return result

    if restrict_span is not None:
        blocks = store.blocks(sid, restrict_span[0], restrict_span[1])
        found = _search(blocks, quote)
        if found["status"] != "none":
            where = loc_label(found.get("blocks") or [found["block"]])
            return matched(found, found["status"], where)
        return {
            "status": "not_found",
            "advice": (
                "The wording is not verbatim inside the requested range. "
                "Check the range with read_location before concluding absence."
            ),
        }

    if loc:
        parts = resolve_location_parts(store, sid, loc)
        if parts is None:
            parts = [span] if (span := resolve_location(store, sid, loc)) else []
        for part_span in parts:
            first, last = widen(store, sid, *part_span, radius=1)
            found = _search(store.blocks(sid, first, last), quote)
            if found["status"] != "none":
                where = loc_label(found.get("blocks") or [found["block"]])
                return matched(found, found["status"], where)
    blocks = store.blocks(sid)
    found = _search(blocks, quote)
    if found["status"] == "none":
        nearest = found.get("nearest")
        result = {
            "status": "not_found",
            "advice": (
                "The wording is not verbatim in this source. The passage may "
                "still be present with a different start point or an omitted "
                "clause: check it with read_location and quote exactly, marking "
                "any omission with an ellipsis. Do not conclude it is absent "
                "from not_found alone."
            ),
        }
        if nearest:
            where = loc_label([nearest["block"]])
            result.update(
                overlap=round(float(nearest["score"]), 1),
                nearest_match=nearest["actual"],
                nearest_location=where,
                nearest_citation=citation(source, where),
            )
            result["advice"] = (
                "The wording is not verbatim. The closest passage is at "
                f"{where}: {nearest['actual']!r}. Check it with read_location "
                "and quote exactly, marking any omission with an ellipsis."
            )
        return result
    where = loc_label(found.get("blocks") or [found["block"]])
    status = "elsewhere" if loc else found["status"]
    result = matched(found, status, where)
    result["match"] = found["status"]
    return result
