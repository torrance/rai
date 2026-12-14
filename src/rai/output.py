"""Bounds for MCP tool results.

OpenCode cuts a tool result at 51,200 UTF-8 bytes. Rai stays below that so
the agent receives a complete JSON document with a visible truncation note
and a next step, rather than a cut-off tail.
"""

from __future__ import annotations

from .provenance import ToolResult

# Leave headroom for the ToolResult envelope and OpenCode's own metadata.
MAX_TOOL_OUTPUT_BYTES = 40_000
# Conservative proxy for code paths that still budget in estimated tokens.
MAX_TOOL_OUTPUT_TOKENS = 9_000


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


def tool_result_bytes(result: ToolResult) -> int:
    """The fully serialized size, including provenance and warnings."""
    return len(result.model_dump_json().encode("utf-8"))
