"""Canonical reference keys shared by memory and the candidate cache."""

from rai.refs import is_isbn, isbn13, isbns_from_field, ref_key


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
    assert ref_key("source:zotero:AbC") == "source:zotero:AbC"
    assert ref_key("  ") == ""


def test_isbn13_normalises_and_converts_isbn_10():
    assert isbn13("0306406152") == "9780306406157"
    assert isbn13("0-306-40615-2") == "9780306406157"
    assert isbn13("9780306406157") == "9780306406157"
    assert isbn13("0-9728196-4-9") == "9780972819640"
    assert isbn13("080442957X") == "9780804429573"
    assert isbn13("9780972819640") == "9780972819640"
    assert isbn13("978-0-9728196-4-0") == "9780972819640"
    assert isbn13("  ISBN 978-0-9728196-4-0  ") == "9780972819640"
    assert isbn13("9780972819641") == ""
    assert isbn13("0306406153") == ""
    assert isbn13("not an isbn") == ""
    assert is_isbn("9780972819640")
    assert not is_isbn("9780972819641")


def test_isbns_from_field_keeps_every_valid_isbn():
    assert isbns_from_field("978-0-9728196-4-0") == ["9780972819640"]
    assert isbns_from_field("0306406152 978-0-9728196-4-0") == [
        "9780306406157",
        "9780972819640",
    ]
    assert isbns_from_field("9780972819641") == []


def test_ref_key_recognises_isbn_forms():
    assert (
        ref_key("9780972819640")
        == ref_key("ISBN 978-0-9728196-4-0")
        == "isbn:9780972819640"
    )
    assert ref_key("0306406152") == "isbn:9780306406157"
