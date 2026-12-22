"""The shared byte budget for MCP tool results."""

from __future__ import annotations

import re

from rai.output import (
    AGENT_MAX_BYTES,
    AGENT_MAX_TOKENS,
    MAX_TOOL_OUTPUT_BYTES,
    clip_tool_text,
    next_call,
    page_text,
    slice_page,
)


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


def test_agent_caps_sit_below_internal_ceilings():
    assert AGENT_MAX_BYTES == 20_000
    assert AGENT_MAX_TOKENS == 4_000
    assert MAX_TOOL_OUTPUT_BYTES == 40_000


def test_next_call_omits_only_none():
    call = next_call(
        "tool",
        fallback="fallback",
        keep_empty="",
        keep_zero=0,
        keep_false=False,
        drop=None,
    )
    assert call == "tool(keep_empty='', keep_zero=0, keep_false=False)"


def test_next_call_falls_back_when_rendered_call_is_too_long():
    fallback = "repeat your call with offset=10"
    assert next_call("tool", fallback=fallback, query="x" * 2_000) == fallback
    short = next_call("tool", fallback=fallback, query="x" * 10)
    assert short == "tool(query='xxxxxxxxxx')"


def test_next_call_boundary_exactly_1000_bytes_is_kept():
    # len("t(q='')") == 7, so 993 x's render to exactly 1,000 bytes.
    assert len(next_call("t", fallback="F", q="x" * 993).encode()) == 1_000
    assert next_call("t", fallback="F", q="x" * 993) != "F"
    assert next_call("t", fallback="F", q="x" * 994) == "F"
    # Byte length, not character length: 331 three-byte chars == 1,000 bytes.
    assert next_call("t", fallback="F", q="漢" * 331) != "F"
    assert next_call("t", fallback="F", q="漢" * 332) == "F"


def _pages(text: str, limit_bytes: int) -> list[str]:
    """Follow page_text footers, returning page contents without footers."""
    pages = []
    offset = 0
    while offset < len(text):
        out = page_text(
            text,
            char_offset=offset,
            limit_bytes=limit_bytes,
            next_hint=lambda n: f"page({n})",
        )
        assert out, "page_text made no progress"
        marker = out.rfind("\n\n[... ")
        if marker < 0:
            pages.append(out)
            break
        pages.append(out[:marker])
        match = re.search(r"page\((\d+)\)\]", out[marker:])
        assert match is not None
        offset = int(match.group(1))
    return pages


def test_page_text_concatenated_pages_equal_the_text():
    cases = [
        "\n".join(f"paragraph {n}: " + "word " * 20 for n in range(50)),
        "漢字のテキストです。" * 200,
        "😀emoji and text " * 200,
        "x" * 5_000,
    ]
    for text in cases:
        pages = _pages(text, limit_bytes=250)
        assert "".join(pages) == text
        for page in pages[:-1]:
            assert "\n\n[... " not in page


def test_page_text_pages_fit_the_limit():
    text = "word " * 5_000
    offset = 0
    while offset < len(text):
        out = page_text(
            text,
            char_offset=offset,
            limit_bytes=200,
            next_hint=lambda n: f"page({n})",
        )
        assert len(out.encode("utf-8")) <= 200
        marker = out.rfind("\n\n[... ")
        if marker < 0:
            break
        offset = int(re.search(r"page\((\d+)\)\]", out[marker:]).group(1))


def test_page_text_offset_past_end_and_negative():
    assert page_text("abc", char_offset=3, limit_bytes=100, next_hint=str) == ""
    assert page_text("abc", char_offset=99, limit_bytes=100, next_hint=str) == ""
    assert page_text("abc", char_offset=-5, limit_bytes=100, next_hint=str) == "abc"


def test_page_text_progress_with_tiny_limit():
    out = page_text(
        "abcdefghijklmnop",
        char_offset=0,
        limit_bytes=10,
        next_hint=lambda n: "a very long hint that exceeds the limit",
    )
    # One character of progress, even though the footer busts the limit.
    assert out.startswith("a\n\n[... 15 characters remain;")
    out2 = page_text(
        "abcdefghijklmnop",
        char_offset=1,
        limit_bytes=10,
        next_hint=lambda n: "a very long hint that exceeds the limit",
    )
    assert out2.startswith("b\n\n[... 14 characters remain;")


def test_page_text_prefers_ending_after_a_newline_in_second_half():
    text = ("x" * 29 + "\n") * 20
    out = page_text(
        text, char_offset=0, limit_bytes=200, next_hint=lambda n: f"page({n})"
    )
    page = out[: out.rfind("\n\n[... ")]
    assert page.endswith("\n")


def test_page_text_hint_crossing_fallback_threshold_still_fits():
    # At the sampled maximal offset the hint falls back to a short string,
    # but at the actual offset the full ~1,000-byte call is emitted; the
    # reserve alone would bust the limit, so page_text must trim.
    def hint(n: int) -> str:
        return next_call("tool", fallback=f"fb{n}", query="x" * 972, offset=n)

    out = page_text("y" * 200_000, char_offset=0, limit_bytes=20_000, next_hint=hint)
    assert len(out.encode("utf-8")) <= 20_000


def test_page_text_tiny_limit_progresses_one_multibyte_character():
    out = page_text(
        "漢字漢字漢字",
        char_offset=0,
        limit_bytes=10,
        next_hint=lambda n: "a very long hint that exceeds the limit",
    )
    assert out.startswith("漢\n\n[... 5 characters remain;")


def test_page_text_zero_limit_still_progresses():
    out = page_text(
        "abcdef", char_offset=0, limit_bytes=0, next_hint=lambda n: f"page({n})"
    )
    assert out.startswith("a\n\n[... 5 characters remain;")


def test_page_text_maximal_digit_footer_reserve():
    text = "x" * 100_000
    out = page_text(
        text, char_offset=0, limit_bytes=300, next_hint=lambda n: f"page({n})"
    )
    assert len(out.encode("utf-8")) <= 300
    assert re.search(r"\[\.\.\. 99\d{3} characters remain; page\(\d+\)\]", out)


def test_slice_page_pages_concatenate_exactly():
    text = ("héllo wörld\n" * 50) + "漢字" * 100 + "😀" * 30
    pages, offset = [], 0
    while True:
        page, offset = slice_page(text, offset, 97)
        pages.append(page)
        if offset >= len(text):
            break
    assert "".join(pages) == text
    assert all(len(p.encode("utf-8")) <= 97 for p in pages)


def test_slice_page_takes_one_character_when_nothing_fits():
    assert slice_page("😀abc", 0, 1) == ("😀", 1)


def test_slice_page_past_the_end_is_empty():
    assert slice_page("abc", 10, 5) == ("", 3)
    assert slice_page("abc", -4, 100) == ("abc", 3)


def test_clamp_bytes_respects_limit_and_oversized_suffix():
    from rai.output import clamp_bytes

    assert clamp_bytes("abc", 10) == "abc"
    assert clamp_bytes("a" * 20, 10, " [...]") == "a" * 4 + " [...]"
    assert len(clamp_bytes("a" * 20, 5, "long-suffix").encode()) <= 5
    assert len(clamp_bytes("漢" * 20, 10).encode("utf-8")) <= 10


def test_bound_json_lists_and_bound_tool_payload():
    from rai.output import bound_json_lists, bound_tool_payload, payload_bytes
    from rai.provenance import candidate_provenance

    data = {"a": ["x" * 200 for _ in range(10)], "b": ["y" * 200 for _ in range(5)]}
    omitted = bound_json_lists(data, ("a", "b"), budget_bytes=1_200)
    assert omitted["a"] > 0
    assert payload_bytes(data) <= 1_200

    prov = candidate_provenance()
    wrapped = {"items": ["z" * 200 for _ in range(8)], "text": "t" * 5_000}
    omitted2 = bound_tool_payload(
        wrapped,
        budget_bytes=2_000,
        list_keys=("items",),
        text_keys=("text",),
        text_hint="narrow",
        provenance=prov,
        sample_warnings=("note",),
    )
    assert omitted2 == {"items": 8}
    assert wrapped["items"] == []
    assert "truncated" in wrapped["text"]
    assert payload_bytes(wrapped, provenance=prov, warnings=("note",)) <= 2_000
