"""The shared byte budget for MCP tool results."""

from __future__ import annotations

from rai.output import MAX_TOOL_OUTPUT_BYTES, clip_tool_text


def test_clip_tool_text_bounds_multibyte_text_and_reports_omission():
    text = "猫" * 30_000
    clipped, omitted = clip_tool_text(text, hint="Ask for a narrower range.")
    raw = clipped.encode("utf-8")
    assert len(raw) <= MAX_TOOL_OUTPUT_BYTES
    assert omitted > 0
    assert "truncated" in clipped
    assert "narrower range" in clipped


def test_clip_tool_text_leaves_short_text_alone():
    text = "A short passage."
    assert clip_tool_text(text) == (text, 0)


def test_clip_tool_text_cuts_at_a_line_boundary_when_possible():
    text = "\n".join(f"paragraph {n}: " + "x" * 200 for n in range(500))
    clipped, omitted = clip_tool_text(text, limit_bytes=1_000)
    assert len(clipped.encode("utf-8")) <= 1_000
    assert omitted > 0
    assert clipped.startswith("paragraph 0:")
