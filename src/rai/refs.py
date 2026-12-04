"""Canonical forms for external work identifiers.

DOIs, OpenAlex work IDs, ISBNs and ordinary URLs are the references rai stores
for candidate works. Memory and the candidate cache must agree on when two of
them name the same work.
"""

from __future__ import annotations

import re

_ISBN_PREFIX = re.compile(r"^(?:urn:)?isbn(?:-1[03])?[:\s]*", re.IGNORECASE)


def isbn13(value: str) -> str:
    """The ISBN-13 for an ISBN-10 or ISBN-13 (any hyphens or spaces), or ''."""
    s = _ISBN_PREFIX.sub("", (value or "").strip())
    s = re.sub(r"[\s\-]", "", s).upper()
    if re.fullmatch(r"\d{9}[\dX]", s):
        total = sum((10 - i) * int(c) for i, c in enumerate(s[:9]))
        total += 10 if s[9] == "X" else int(s[9])
        if total % 11:
            return ""
        core = "978" + s[:9]
    elif re.fullmatch(r"97[89]\d{10}", s):
        if sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(s)) % 10:
            return ""
        return s
    else:
        return ""
    check = (
        10 - sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(core)) % 10
    ) % 10
    return core + str(check)


def is_isbn(value: str) -> bool:
    return bool(isbn13(value))


def isbns_from_field(value: str) -> list[str]:
    """Every valid ISBN in a Zotero ISBN field ('0262019000 9780262019002')."""
    out: list[str] = []
    for part in re.split(r"[\s,;]+", value or ""):
        code = isbn13(part)
        if code and code not in out:
            out.append(code)
    return out


def normalise_doi(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^doi:\s*", "", value, flags=re.IGNORECASE)
    return value.lower()


def is_doi(value: str) -> bool:
    return bool(re.match(r"^10\.\d+/\S+$", normalise_doi(value)))


def normalise_openalex_id(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^https?://openalex\.org/", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^openalex:\s*", "", value, flags=re.IGNORECASE)
    return value.strip("/").upper()


def is_openalex_id(value: str) -> bool:
    return bool(re.fullmatch(r"W\d+", normalise_openalex_id(value)))


def ref_key(ref: str) -> str:
    """Canonical form: 'source:<key>', 'doi:…', 'openalex:…', 'isbn:…', or a URL."""
    ref = (ref or "").strip()
    if not ref:
        return ""
    if ref.startswith("source:"):
        return ref
    if is_doi(ref):
        return "doi:" + normalise_doi(ref).lower()
    if is_openalex_id(ref):
        return "openalex:" + normalise_openalex_id(ref).upper()
    code = isbn13(ref)
    if code:
        return "isbn:" + code
    return ref.rstrip("/").lower()
