"""Bounds for MCP tool results.

OpenCode cuts a tool result at 51,200 UTF-8 bytes. Rai stays below that so
the agent receives a complete JSON document with a visible truncation note
and a next step, rather than a cut-off tail.

``MAX_TOOL_OUTPUT_*`` are the internal ceilings (deep_read, the reading
pipeline, the CLI). ``AGENT_MAX_*`` is what the agent sees from the paged
read tools: lower, because every result is resent on every later model
call, not only to stay under OpenCode's cut-off.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from .provenance import Provenance, ToolResult

# Leave headroom for the ToolResult envelope and OpenCode's own metadata.
MAX_TOOL_OUTPUT_BYTES = 40_000
# Conservative proxy for code paths that still budget in estimated tokens.
MAX_TOOL_OUTPUT_TOKENS = 9_000

AGENT_MAX_BYTES = 20_000
AGENT_MAX_TOKENS = 4_000


def clamp_bytes(value: str, limit_bytes: int, suffix: str = "") -> str:
    """Clamp ``value`` to at most ``limit_bytes`` UTF-8 bytes, including suffix."""
    raw = value.encode("utf-8")
    if len(raw) <= limit_bytes:
        return value
    suffix_bytes = suffix.encode("utf-8")
    if len(suffix_bytes) >= limit_bytes:
        return suffix_bytes[:limit_bytes].decode("utf-8", errors="ignore")
    budget = limit_bytes - len(suffix_bytes)
    prefix = raw[:budget].decode("utf-8", errors="ignore").rstrip()
    return prefix + suffix


def clip_tool_text(
    text: str,
    *,
    limit_bytes: int = MAX_TOOL_OUTPUT_BYTES,
    hint: str = "",
) -> tuple[str, int]:
    """Cut ``text`` at a line boundary and append a visible note.

    Returns the clipped text and the number of omitted UTF-8 bytes. The
    returned text, including the marker, is never longer than ``limit_bytes``.
    """
    raw = text.encode("utf-8")
    if len(raw) <= limit_bytes:
        return text, 0

    # Leave room for the marker; the exact digits are added after the cut.
    cut = raw[: max(0, limit_bytes - 180)].decode("utf-8", errors="ignore")
    for separator in ("\n\n", "\n", ". "):
        position = cut.rfind(separator)
        if position >= len(cut) // 2:
            cut = cut[:position].rstrip()
            break
    else:
        cut = cut.rstrip()

    omitted = len(raw) - len(cut.encode("utf-8"))
    marker = f"\n\n[... truncated: {omitted} bytes"
    marker += f"; {hint}]" if hint else "]"
    while len((cut + marker).encode("utf-8")) > limit_bytes and cut:
        cut = cut[:-1]
        omitted = len(raw) - len(cut.encode("utf-8"))
        marker = f"\n\n[... truncated: {omitted} bytes"
        marker += f"; {hint}]" if hint else "]"
    return cut + marker, omitted


def next_call(tool: str, *, fallback: str, **kwargs: object) -> str:
    """Render an exact follow-up call, or ``fallback`` if it is too long.

    Only ``None`` values are omitted (``''`` is kept, since a required
    argument such as ``heading=''`` must not vanish); callers pass unset
    optional arguments as ``None``. If the rendered call exceeds 1,000
    UTF-8 bytes (a very long query or source list), return ``fallback``:
    a plain-words cursor that contains no user text, so continuation
    never silently disappears.
    """
    args = ", ".join(f"{k}={v!r}" for k, v in kwargs.items() if v is not None)
    call = f"{tool}({args})"
    return call if len(call.encode("utf-8")) <= 1_000 else fallback


def slice_page(text: str, char_offset: int, limit_bytes: int) -> tuple[str, int]:
    """Longest lossless page of ``text[char_offset:]`` that fits ``limit_bytes``.

    Returns ``(page, next_offset)``; ``next_offset == len(text)`` when the page
    reaches the end. Never drops or strips characters, so consecutive pages
    concatenate to the original. Prefers to end after a newline in the second
    half of the page. If not even one character fits, takes one anyway
    (progress beats the limit).
    """
    char_offset = max(0, char_offset)
    rest = text[char_offset:]
    if not rest:
        return "", len(text)
    if len(rest.encode("utf-8")) <= limit_bytes:
        return rest, len(text)
    if limit_bytes < len(rest[0].encode("utf-8")):
        page = rest[:1]
    else:
        # Dropping an incomplete trailing sequence is lossless: that
        # character starts the next page.
        page = rest.encode("utf-8")[:limit_bytes].decode("utf-8", errors="ignore")
        newline = page.rfind("\n")
        if newline >= len(page) // 2:
            page = page[: newline + 1]
    return page, char_offset + len(page)


def page_text(
    text: str,
    *,
    char_offset: int,
    limit_bytes: int,
    next_hint: Callable[[int], str],
) -> str:
    """Return one lossless page of ``text`` starting at ``char_offset``.

    ``next_hint(next_offset)`` renders the follow-up call for the footer, whose
    size is reserved inside ``limit_bytes`` (sampled at the maximal offset).
    Pages concatenate to the original text exactly (footer excluded).
    """
    char_offset = max(0, char_offset)
    if char_offset >= len(text):
        return ""
    page, next_offset = slice_page(text, char_offset, limit_bytes)
    if next_offset >= len(text):
        return page

    digits = len(str(len(text)))
    sample_hint = next_hint(len(text))
    reserve = len(f"\n\n[... {'9' * digits} characters remain; {sample_hint}]".encode())
    page, _ = slice_page(text, char_offset, limit_bytes - reserve)

    def render(page_: str) -> str:
        next_offset_ = char_offset + len(page_)
        remaining = len(text) - next_offset_
        hint = next_hint(next_offset_)
        return f"{page_}\n\n[... {remaining} characters remain; {hint}]"

    out = render(page)
    # A hint crossing next_call's fallback threshold the other way can bust the
    # sampled reserve; trim trailing characters (they start the next page).
    while len(page) > 1 and len(out.encode("utf-8")) > limit_bytes:
        page = page[:-1]
        out = render(page)
    return out


def json_bytes(value: Any) -> int:
    """Serialized UTF-8 byte length of a JSON-serializable object or model."""
    if isinstance(value, BaseModel):
        return len(value.model_dump_json().encode("utf-8"))
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def tool_result_bytes(result: ToolResult) -> int:
    """The fully serialized size, including provenance and warnings."""
    return json_bytes(result)


def payload_bytes(
    data: Any,
    *,
    provenance: Provenance | None = None,
    warnings: Sequence[str] = (),
) -> int:
    """UTF-8 byte length of ``data``, optionally wrapped in a ``ToolResult``."""
    if provenance is not None:
        return json_bytes(
            ToolResult(provenance=provenance, data=data, warnings=list(warnings))
        )
    return json_bytes(data)


def bound_json_lists(
    data: dict[str, Any],
    list_keys: Sequence[str],
    *,
    budget_bytes: int,
    provenance: Provenance | None = None,
    sample_warnings: Sequence[str] = (),
) -> dict[str, int]:
    """Trim tail items from ``list_keys`` in order until ``data`` fits ``budget_bytes``.

    Returns ``{key: omitted_count}`` for keys that had at least one item removed.
    """

    def fits() -> bool:
        return (
            payload_bytes(data, provenance=provenance, warnings=sample_warnings)
            <= budget_bytes
        )

    if fits():
        return {}
    omitted: dict[str, int] = {}
    for key in list_keys:
        items = list(data.get(key) or [])
        if not items:
            continue
        original = len(items)
        while items and not fits():
            items.pop()
            data[key] = items
        data[key] = items
        if len(items) < original:
            omitted[key] = original - len(items)
    return omitted


def bound_tool_payload(
    data: dict[str, Any],
    *,
    budget_bytes: int,
    list_keys: Sequence[str] = (),
    text_keys: Sequence[str] = (),
    text_hint: str = "",
    min_text_bytes: int = 512,
    provenance: Provenance | None = None,
    sample_warnings: Sequence[str] = (),
) -> dict[str, int]:
    """Trim ``list_keys`` then clamp ``text_keys`` until ``data`` fits ``budget_bytes``.

    Returns ``{key: omitted_count}`` for list keys that were shortened.
    """
    omitted = bound_json_lists(
        data,
        list_keys,
        budget_bytes=budget_bytes,
        provenance=provenance,
        sample_warnings=sample_warnings,
    )
    for key in text_keys:
        current_bytes = payload_bytes(
            data, provenance=provenance, warnings=sample_warnings
        )
        if current_bytes <= budget_bytes:
            break
        value = str(data.get(key) or "")
        if not value:
            continue
        overflow = current_bytes - budget_bytes + 500
        limit = max(min_text_bytes, len(value.encode("utf-8")) - overflow)
        data[key], _ = clip_tool_text(value, limit_bytes=limit, hint=text_hint)
    return omitted
