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

from collections.abc import Callable

from .provenance import ToolResult

# Leave headroom for the ToolResult envelope and OpenCode's own metadata.
MAX_TOOL_OUTPUT_BYTES = 40_000
# Conservative proxy for code paths that still budget in estimated tokens.
MAX_TOOL_OUTPUT_TOKENS = 9_000

AGENT_MAX_BYTES = 20_000
AGENT_MAX_TOKENS = 4_000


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


def page_text(
    text: str,
    *,
    char_offset: int,
    limit_bytes: int,
    next_hint: Callable[[int], str],
) -> str:
    """Return one lossless page of ``text`` starting at ``char_offset``.

    ``next_hint(next_offset)`` renders the follow-up call for the footer.
    The reserve is sized at the maximal offset; if an actual hint is
    longer than sampled, trailing page characters are trimmed until the
    footer fits.
    Pages concatenate to the original text exactly (footer excluded):
    no stripping, no dropped characters. The footer's size is reserved
    inside ``limit_bytes`` at its maximal size (digit counts of
    ``len(text)``). If even one character does not fit, one character is
    taken anyway — progress beats the byte limit.
    """
    char_offset = max(0, char_offset)
    if char_offset >= len(text):
        return ""
    rest = text[char_offset:]
    if len(rest.encode("utf-8")) <= limit_bytes:
        return rest

    digits = len(str(len(text)))
    sample_hint = next_hint(len(text))
    reserve = len(f"\n\n[... {'9' * digits} characters remain; {sample_hint}]".encode())
    usable = limit_bytes - reserve
    first_char_bytes = len(rest[0].encode("utf-8"))
    if usable < first_char_bytes:
        page = rest[:1]
    else:
        raw = rest.encode("utf-8")[:usable]
        # Dropping an incomplete trailing sequence is lossless: that
        # character starts the next page (next_offset excludes it).
        page = raw.decode("utf-8", errors="ignore")
        newline = page.rfind("\n")
        if newline >= len(page) // 2:
            page = page[: newline + 1]

    def render(page_text_: str) -> str:
        next_offset = char_offset + len(page_text_)
        remaining = len(text) - next_offset
        hint = next_hint(next_offset)
        return f"{page_text_}\n\n[... {remaining} characters remain; {hint}]"

    out = render(page)
    # The sampled reserve assumes hint length grows with the offset; a hint
    # crossing next_call's fallback threshold the other way busts it. Trim
    # trailing characters (they start the next page, so still lossless)
    # until the actual footer fits, down to the one-character floor.
    while len(page) > 1 and len(out.encode("utf-8")) > limit_bytes:
        page = page[:-1]
        out = render(page)
    return out


def tool_result_bytes(result: ToolResult) -> int:
    """The fully serialized size, including provenance and warnings."""
    return len(result.model_dump_json().encode("utf-8"))
