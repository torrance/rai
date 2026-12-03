"""Canonical forms for external work identifiers.

DOIs, OpenAlex work IDs and ordinary URLs are the references rai stores for
candidate works. Memory and the candidate cache must agree on when two of them
name the same work.
"""

from __future__ import annotations

import re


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
    """One canonical form per identifier: 'doi:10.x/y', 'openalex:W123', or a URL."""
    ref = (ref or "").strip()
    if not ref:
        return ""
    if is_doi(ref):
        return "doi:" + normalise_doi(ref).lower()
    if is_openalex_id(ref):
        return "openalex:" + normalise_openalex_id(ref).upper()
    return ref.rstrip("/").lower()
