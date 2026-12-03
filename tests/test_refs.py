"""Canonical reference keys shared by memory and the candidate cache."""

from rai.refs import ref_key


def test_ref_key_normalises_doi_openalex_and_urls():
    assert {
        ref_key("https://doi.org/10.1/ABC"),
        ref_key("doi:10.1/abc"),
        ref_key("10.1/abc"),
    } == {"doi:10.1/abc"}
    assert ref_key("W1") == ref_key("https://openalex.org/w1") == "openalex:W1"
    assert ref_key("https://openalex.org/W1/") == "openalex:W1"
    assert ref_key("openalex:W1") == "openalex:W1"
    assert ref_key("https://example.org/work/") == "https://example.org/work"
    assert ref_key("  ") == ""
