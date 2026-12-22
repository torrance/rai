"""External scholarly HTTP clients (OpenAlex, Unpaywall, arXiv) and fetch helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import httpx

from .refs import is_doi, is_openalex_id, normalise_doi, normalise_openalex_id

UA = "rai/0.1 (non-fiction research harness; mailto:{email})"
OPENALEX_BASE = "https://api.openalex.org"


def _client() -> httpx.Client:
    email = os.environ.get("UNPAYWALL_EMAIL", "unknown@example.org")
    return httpx.Client(
        timeout=60,
        follow_redirects=True,
        headers={"User-Agent": UA.format(email=email)},
    )


def _oa_params(**extra: Any) -> dict[str, Any]:
    return {k: v for k, v in extra.items() if v is not None}


def _oa_headers() -> dict[str, str]:
    if key := os.environ.get("OPENALEX_API_KEY"):
        return {"Authorization": f"Bearer {key}"}
    return {}


def _redact_secrets(text: str) -> str:
    redacted = re.sub(r"api_key=[^&\s'\"]+", "api_key=[REDACTED]", text)
    redacted = re.sub(r"email=[^&\s'\"]+", "email=[REDACTED]", redacted)
    for var in ("OPENALEX_API_KEY", "UNPAYWALL_EMAIL"):
        if secret := os.environ.get(var):
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    positions = [(i, word) for word, idx in inverted.items() for i in idx]
    return " ".join(w for _, w in sorted(positions))


def _oa_urls(w: dict[str, Any]) -> list[str]:
    oa_urls = []
    for loc in [w.get("best_oa_location") or {}, *(w.get("locations") or [])]:
        for k in ("pdf_url", "landing_page_url"):
            if loc.get(k) and loc.get("is_oa"):
                oa_urls.append(loc[k])
    top_oa = (w.get("open_access") or {}).get("oa_url")
    if top_oa:
        oa_urls.append(top_oa)
    return list(dict.fromkeys(oa_urls))


def _summarise_openalex_work(w: dict[str, Any]) -> dict[str, Any]:
    primary = (w.get("primary_location") or {}).get("source") or {}
    doi = normalise_doi(str(w.get("doi") or "")) if w.get("doi") else ""
    raw_id = str(w.get("id") or "")
    oa_id = normalise_openalex_id(raw_id) if raw_id else ""
    oa_urls = _oa_urls(w)
    landing = (w.get("primary_location") or {}).get("landing_page_url") or ""
    url = (
        f"https://doi.org/{doi}"
        if doi
        else (landing or (f"https://openalex.org/{oa_id}" if oa_id else ""))
    )
    return {
        "openalex_id": oa_id,
        "doi": doi,
        "url": url,
        "title": w.get("display_name") or w.get("title") or "",
        "authors": [
            a["author"]["display_name"]
            for a in w.get("authorships", [])[:8]
            if (a.get("author") or {}).get("display_name")
        ],
        "year": w.get("publication_year"),
        "type": w.get("type", ""),
        "venue": primary.get("display_name", ""),
        "peer_reviewed_venue": primary.get("type") == "journal",
        "cited_by_count": w.get("cited_by_count"),
        "is_retracted": w.get("is_retracted", False),
        "is_oa": (w.get("open_access") or {}).get("is_oa", False),
        "oa_urls": oa_urls,
        "abstract": _abstract(w.get("abstract_inverted_index")),
    }


def openalex(client: httpx.Client, doi: str) -> dict[str, Any] | None:
    resp = client.get(
        f"{OPENALEX_BASE}/works/doi:{doi}",
        params=_oa_params(),
        headers=_oa_headers(),
    )
    if resp.status_code != 200:
        return None
    return _summarise_openalex_work(resp.json())


def unpaywall(client: httpx.Client, doi: str) -> list[str]:
    email = os.environ.get("UNPAYWALL_EMAIL")
    if not email:
        return []
    resp = client.get(f"https://api.unpaywall.org/v2/{doi}", params={"email": email})
    if resp.status_code != 200:
        return []
    data = resp.json()
    urls = []
    for loc in [data.get("best_oa_location") or {}, *(data.get("oa_locations") or [])]:
        for k in ("url_for_pdf", "url"):
            if loc.get(k):
                urls.append(loc[k])
    return list(dict.fromkeys(urls))


def _arxiv_pdf(ref: str) -> str | None:
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([\w.\-/]+?)(?:v\d+)?(?:\.pdf)?$", ref)
    if not m:
        m = re.search(r"10\.48550/arxiv\.([\w.\-]+)", ref, re.IGNORECASE)
    return f"https://arxiv.org/pdf/{m.group(1)}" if m else None


def _fetch(
    client: httpx.Client, url: str, folder: Path
) -> tuple[Path | None, dict[str, Any]]:
    attempt: dict[str, Any] = {
        "url": url,
        "status": "",
        "http_status": 0,
        "detail": "",
    }
    try:
        resp = client.get(url)
    except httpx.HTTPError as exc:
        attempt["status"] = "http_error"
        attempt["detail"] = f"{type(exc).__name__}: {_redact_secrets(str(exc))}"
        return None, attempt
    attempt["http_status"] = resp.status_code
    if resp.status_code != 200:
        attempt["status"] = "http_error"
        attempt["detail"] = f"HTTP {resp.status_code}"
        return None, attempt
    if not resp.content:
        attempt["status"] = "empty_text"
        attempt["detail"] = "empty response body"
        return None, attempt
    ctype = resp.headers.get("content-type", "")
    if "pdf" in ctype or resp.content[:5] == b"%PDF-":
        path = folder / "source.pdf"
    elif "html" in ctype or "text" in ctype:
        path = folder / "source.html"
    else:
        attempt["status"] = "empty_text"
        attempt["detail"] = f"unsupported content type: {ctype or 'unknown'}"
        return None, attempt
    path.write_bytes(resp.content)
    attempt["status"] = "fetched"
    return path, attempt


def _fetch_openalex_work(
    client: httpx.Client,
    *,
    doi: str = "",
    openalex_id: str = "",
    search_query: str = "",
) -> dict[str, Any] | None:
    if openalex_id and is_openalex_id(openalex_id):
        norm_id = normalise_openalex_id(openalex_id)
        resp = client.get(
            f"{OPENALEX_BASE}/works/{norm_id}",
            params=_oa_params(),
            headers=_oa_headers(),
        )
        if resp.status_code == 200:
            return resp.json()
    if doi and is_doi(doi):
        norm_doi = normalise_doi(doi)
        resp = client.get(
            f"{OPENALEX_BASE}/works/doi:{norm_doi}",
            params=_oa_params(),
            headers=_oa_headers(),
        )
        if resp.status_code == 200:
            return resp.json()
    if search_query.strip():
        resp = client.get(
            f"{OPENALEX_BASE}/works",
            params=_oa_params(search=search_query.strip(), **{"per-page": 3}),
            headers=_oa_headers(),
        )
        if resp.status_code == 200:
            results = resp.json().get("results") or []
            if results:
                return results[0]
    return None


def _extract_embedded_ref(url: str) -> tuple[str, str]:
    """Return (doi, openalex_id) embedded in a URL string if any."""
    if not url:
        return ("", "")
    doi_match = re.search(r"(10\.\d+/\S+)", url)
    oa_match = re.search(r"openalex\.org/(W\d+)", url, re.IGNORECASE)
    return (
        normalise_doi(doi_match.group(1)) if doi_match else "",
        oa_match.group(1).upper() if oa_match else "",
    )
