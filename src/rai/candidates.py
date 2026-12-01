"""Reading candidate works: metadata, open full text, profiles, the queue.

Metadata comes from OpenAlex (DOI lookups are free with a free key). Full text
is looked for in OpenAlex's open-access locations, then Unpaywall, then arXiv.
Everything fetched is cached under ``<project>/.rai/candidates/`` and kept
separate from the library.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from .config import Project, estimate_tokens
from .extract import extract, extract_html_string
from .memory import CANDIDATE_FIELDS, CommitmentsStore
from .provenance import ToolResult, candidate_provenance
from .store import Store, now

UA = "rai/0.1 (non-fiction research harness; mailto:{email})"
OPENALEX_BASE = "https://api.openalex.org"


def normalise_doi(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^doi:\s*", "", value, flags=re.IGNORECASE)
    return value.lower()


def is_doi(value: str) -> bool:
    return bool(re.match(r"^10\.\d{4,9}/\S+$", normalise_doi(value)))


def _normalise_openalex_id(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^https?://openalex\.org/", "", value, flags=re.IGNORECASE)
    return value.upper()


def _is_openalex_id(value: str) -> bool:
    return bool(re.fullmatch(r"W\d+", _normalise_openalex_id(value)))


def candidate_id(ref: str) -> str:
    key = normalise_doi(ref) if is_doi(ref) else ref.strip().lower()
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _client() -> httpx.Client:
    email = os.environ.get("UNPAYWALL_EMAIL", "unknown@example.org")
    return httpx.Client(
        timeout=60,
        follow_redirects=True,
        headers={"User-Agent": UA.format(email=email)},
    )


def _oa_params(**extra: Any) -> dict[str, Any]:
    params: dict[str, Any] = {k: v for k, v in extra.items() if v is not None}
    if key := os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = key
    return params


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
    oa_id = _normalise_openalex_id(raw_id) if raw_id else ""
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


def _fetch(client: httpx.Client, url: str, folder: Path) -> Path | None:
    try:
        resp = client.get(url)
    except httpx.HTTPError:
        return None
    if resp.status_code != 200 or not resp.content:
        return None
    ctype = resp.headers.get("content-type", "")
    if "pdf" in ctype or resp.content[:5] == b"%PDF-":
        path = folder / "source.pdf"
    elif "html" in ctype or "text" in ctype:
        path = folder / "source.html"
    else:
        return None
    path.write_bytes(resp.content)
    return path


def _assign_pdf_headings(path: Path, blocks: list[dict]) -> None:
    """PyMuPDF text has no headings; borrow them from the PDF outline."""
    try:
        import pymupdf

        with pymupdf.open(path) as doc:
            toc = doc.get_toc()
    except Exception:  # noqa: BLE001
        return
    starts = sorted((page, title) for level, title, page in toc if level <= 2)
    for b in blocks:
        current = ""
        for page, title in starts:
            if page <= (b.get("page_index") or 0):
                current = title
        b["heading_path"] = current


def _sections(blocks: list[dict]) -> list[dict]:
    sections: list[dict] = []
    for b in blocks:
        name = (b.get("heading_path") or "Untitled").split(" > ")[0]
        if not sections or sections[-1]["heading"] != name:
            sections.append({"heading": name, "blocks": []})
        sections[-1]["blocks"].append(b)
    return sections


def _text(blocks: list[dict], max_tokens: int | None = None) -> str:
    out, used = [], 0
    last_page = None
    for b in blocks:
        line = b["text"]
        if b.get("page_label") and b["page_label"] != last_page:
            line = f"[p. {b['page_label']}] {line}"
            last_page = b["page_label"]
        used += estimate_tokens(line)
        if max_tokens and used > max_tokens:
            out.append("[... truncated]")
            break
        out.append(line)
    return "\n\n".join(out)


def _previous_decision(
    project: Project, ref: str, data: dict[str, Any]
) -> dict[str, str] | None:
    found = CommitmentsStore(project).find_candidate(
        data.get("doi") or data.get("url") or ref
    )
    if found is None:
        return None
    return {"id": found["id"], "status": found["status"], "note": found["note"]}


def read_candidate(
    project: Project, ref: str, max_tokens: int | None = None
) -> dict[str, Any]:
    max_tokens = max_tokens or project.limits.candidate_max_tokens
    cid = candidate_id(ref)
    folder = project.candidates_dir / cid
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "candidate.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
    else:
        data = _build_candidate(project, ref, folder, cid)
        cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    store = Store(project)
    in_library = store.source_by_doi_or_url(data.get("doi", ""), data.get("url", ""))
    store.close()
    header = {
        "candidate_id": cid,
        "metadata": data["metadata"],
        "doi": data.get("doi", ""),
        "url": data.get("url", ""),
        "in_library": in_library["cite_key"] if in_library else None,
        "previous_decision": _previous_decision(project, ref, data),
        "full_text_source": data.get("text_url"),
    }
    blocks = data.get("blocks", [])
    if not blocks:
        return {
            **header,
            "read_depth": "abstract only",
            "access": "no free copy found; may need library access",
            "abstract": data["metadata"].get("abstract", ""),
        }
    total = sum(estimate_tokens(b["text"]) for b in blocks)
    if total <= max_tokens:
        return {
            **header,
            "read_depth": "full text",
            "tokens": total,
            "text": _text(blocks),
        }
    sections = _sections(blocks)
    toc = [
        {
            "heading": s["heading"],
            "tokens": sum(estimate_tokens(b["text"]) for b in s["blocks"]),
        }
        for s in sections
    ]
    intro = _text(sections[0]["blocks"], max_tokens // 4)
    conclusion = (
        _text(sections[-1]["blocks"], max_tokens // 4) if len(sections) > 1 else ""
    )
    return {
        **header,
        "read_depth": "profile (text too long to return whole)",
        "tokens": total,
        "abstract": data["metadata"].get("abstract", ""),
        "table_of_contents": toc,
        "opening_section": intro,
        "closing_section": conclusion,
        "next_step": "Call read_candidate_section with a heading from the table "
        "of contents to read more.",
    }


def _build_candidate(project: Project, ref: str, folder: Path, cid: str) -> dict:
    data: dict[str, Any] = {"ref": ref, "fetched": now()}
    urls: list[str] = []
    with _client() as client:
        if is_doi(ref):
            doi = normalise_doi(ref)
            data["doi"] = doi
            meta = openalex(client, doi) or {}
            data["metadata"] = meta or {"note": "not found in OpenAlex"}
            urls += meta.get("oa_urls", [])
            urls += unpaywall(client, doi)
        else:
            data["url"] = ref
            data["metadata"] = {}
            urls.append(ref)
        if arxiv := _arxiv_pdf(ref):
            urls.insert(0, arxiv)
        urls.sort(key=lambda u: 0 if u.lower().endswith(".pdf") or "/pdf" in u else 1)
        for url in dict.fromkeys(urls):
            path = _fetch(client, url, folder)
            if path is None:
                continue
            if path.suffix == ".pdf":
                result = extract(path, pdf_engine="pymupdf")
                _assign_pdf_headings(path, result.blocks)
            else:
                result = extract_html_string(path.read_text("utf-8", errors="replace"))
                for k, v in result.metadata.items():
                    data["metadata"].setdefault(k, v)
            if result.blocks and result.status != "needs_ocr":
                data["text_url"] = url
                data["blocks"] = result.blocks
                break
    return data


def read_candidate_section(
    project: Project, cid: str, heading: str, max_tokens: int = 20000
) -> dict[str, Any]:
    cache = project.candidates_dir / cid / "candidate.json"
    if not cache.exists():
        return {"error": f"No cached candidate {cid}. Call read_candidate first."}
    data = json.loads(cache.read_text(encoding="utf-8"))
    sections = _sections(data.get("blocks", []))
    wanted = heading.strip().lower()
    for s in sections:
        if wanted in s["heading"].lower():
            return {
                "candidate_id": cid,
                "heading": s["heading"],
                "text": _text(s["blocks"], max_tokens),
            }
    return {
        "error": f"No section matching {heading!r}.",
        "headings": [s["heading"] for s in sections],
    }


READING_LIST_FIELDS = (
    ("Serves", "serves"),
    ("Claim", "claim"),
    ("Evidence", "evidence"),
    ("Standing", "standing"),
    ("Fit", "fit"),
    ("Read depth", "read_depth"),
    ("Access", "access"),
    ("Verdict", "verdict"),
)


def render_reading_list(project: Project) -> Path:
    """Write reports/reading-list.md from proposed works and your decisions."""
    items = CommitmentsStore(project).candidates()
    lines = [
        "# Reading list",
        "",
        "Written by the agents from the works they proposed and your decisions. "
        "This is a candidate list, not a record of what you have read: reading "
        "status lives in the ledger and only ever records the writer's reading. "
        "Don't edit "
        'this file: tell the agents in chat ("shortlist C3", "skip C5") and it '
        "updates. To read a source, add it to Zotero (Connector, or 'Add item by "
        "identifier'), then run `rai refresh`.",
        "",
    ]
    for title, status in (
        ("Shortlisted", "shortlisted"),
        ("Proposed", "proposed"),
        ("Dismissed", "dismissed"),
    ):
        group = [c for c in items if c["status"] == status]
        lines += [f"## {title} ({len(group)})", ""]
        for c in group:
            if status == "dismissed":
                note = f" ({c['note']})" if c["note"] else ""
                lines.append(f"- {c['id']}: {c['title']}{note}")
                continue
            lines += [f"### {c['id']}: {c['title']}", f"- Reference: {c['ref']}"]
            lines += [
                f"- {label}: {str(c.get(key, '')).strip() or '-'}"
                for label, key in READING_LIST_FIELDS
            ]
            if c["note"]:
                lines.append(f"- Your note: {c['note']}")
            lines.append("")
        lines.append("")
    path = project.reading_list
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def save_candidate(
    project: Project, entry: dict[str, Any], *, agent: str = ""
) -> dict[str, Any]:
    """Record a proposed work (unless it's a duplicate) and refresh the list."""
    result = CommitmentsStore(project).propose_candidate(entry, agent=agent)
    render_reading_list(project)
    result["list"] = project.rel(project.reading_list)
    return result


CANDIDATE_REQUIRED = ("url_or_doi", *CANDIDATE_FIELDS)


def save_candidates(
    project: Project, entries: list[dict[str, Any]], *, agent: str = ""
) -> dict[str, Any]:
    """Record several assessed works in one call, reporting each result."""
    if not entries:
        return {"ok": False, "error": "No candidates supplied."}
    results: list[dict[str, Any]] = []
    saved = duplicates = errors = 0
    for entry in entries:
        if not isinstance(entry, dict):
            results.append({"ok": False, "error": "Each candidate must be an object."})
            errors += 1
            continue
        missing = [
            field
            for field in CANDIDATE_REQUIRED
            if not str(entry.get(field, "")).strip()
        ]
        if missing:
            results.append(
                {
                    "ok": False,
                    "error": "Missing required fields: " + ", ".join(missing) + ".",
                    "title": str(entry.get("title", "")).strip(),
                }
            )
            errors += 1
            continue
        result = CommitmentsStore(project).propose_candidate(entry, agent=agent)
        if result.get("ok"):
            saved += 1
        elif result.get("duplicate"):
            duplicates += 1
        else:
            errors += 1
        results.append(result)
    if results:
        render_reading_list(project)
    path = project.rel(project.reading_list)
    for result in results:
        result["list"] = path
    return {
        "ok": True,
        "saved": saved,
        "duplicates": duplicates,
        "errors": errors,
        "results": results,
        "list": path,
    }


def _fetch_openalex_work(
    client: httpx.Client,
    *,
    doi: str = "",
    openalex_id: str = "",
    search_query: str = "",
) -> dict[str, Any] | None:
    if openalex_id and _is_openalex_id(openalex_id):
        norm_id = _normalise_openalex_id(openalex_id)
        resp = client.get(f"{OPENALEX_BASE}/works/{norm_id}", params=_oa_params())
        if resp.status_code == 200:
            return resp.json()
    if doi and is_doi(doi):
        norm_doi = normalise_doi(doi)
        resp = client.get(
            f"{OPENALEX_BASE}/works/doi:{norm_doi}", params=_oa_params()
        )
        if resp.status_code == 200:
            return resp.json()
    if search_query.strip():
        resp = client.get(
            f"{OPENALEX_BASE}/works",
            params=_oa_params(search=search_query.strip(), **{"per-page": 3}),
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
    doi_match = re.search(r"(10\.\d{4,9}/\S+)", url)
    oa_match = re.search(r"openalex\.org/(W\d+)", url, re.IGNORECASE)
    return (
        normalise_doi(doi_match.group(1)) if doi_match else "",
        oa_match.group(1).upper() if oa_match else "",
    )


def _resolve_seed_work(
    project: Project,
    client: httpx.Client,
    target: str,
) -> tuple[dict[str, Any] | None, dict[str, str]]:
    """Resolve library cite_key, C* candidate, DOI, or OpenAlex ID to a work."""
    raw = target.strip()
    context: dict[str, str] = {"target": raw, "resolved_from": "external"}
    doi = ""
    openalex_id = ""
    search_query = ""

    store = Store(project)
    try:
        src = store.source(raw)
    finally:
        store.close()
    if src is not None:
        context = {
            "target": raw,
            "resolved_from": "library",
            "cite_key": str(src["cite_key"] or ""),
            "source_key": str(src["key"] or ""),
        }
        doi = str(src["doi"] or "")
        url_doi, oa_id = _extract_embedded_ref(str(src["url"] or ""))
        doi = doi or url_doi
        openalex_id = oa_id
        search_query = str(src["title"] or "")
    else:
        cand_row = CommitmentsStore(project).find_candidate(raw)
        if cand_row is not None:
            ref = str(cand_row["ref"] or "")
            context = {
                "target": raw,
                "resolved_from": "candidate",
                "candidate_id": str(cand_row["id"]),
            }
            if is_doi(ref):
                doi = normalise_doi(ref)
            elif _is_openalex_id(ref):
                openalex_id = _normalise_openalex_id(ref)
            else:
                doi, openalex_id = _extract_embedded_ref(ref)
            search_query = str(cand_row["title"] or "")
        elif is_doi(raw):
            doi = normalise_doi(raw)
        elif _is_openalex_id(raw):
            openalex_id = _normalise_openalex_id(raw)
        else:
            doi, openalex_id = _extract_embedded_ref(raw)
            if not doi and not openalex_id:
                search_query = raw

    work = _fetch_openalex_work(
        client,
        doi=doi,
        openalex_id=openalex_id,
        search_query=search_query,
    )
    return work, context


def _annotate_citation_work(
    raw_work: dict[str, Any],
    store: Store,
    commitments: CommitmentsStore,
) -> dict[str, Any]:
    summary = _summarise_openalex_work(raw_work)
    doi = summary["doi"]
    url = summary["url"]
    in_lib = store.source_by_doi_or_url(doi, url)
    if in_lib is None:
        for alt_url in summary["oa_urls"]:
            in_lib = store.source_by_doi_or_url("", alt_url)
            if in_lib is not None:
                break
    cand = commitments.find_candidate(doi or url)
    previous = (
        {"id": cand["id"], "status": cand["status"], "note": cand["note"]}
        if cand is not None
        else None
    )
    return {
        "openalex_id": summary["openalex_id"],
        "doi": doi,
        "url": url,
        "title": summary["title"],
        "authors": summary["authors"],
        "year": summary["year"],
        "venue": summary["venue"],
        "cited_by_count": summary["cited_by_count"],
        "is_oa": summary["is_oa"],
        "oa_url": summary["oa_urls"][0] if summary["oa_urls"] else "",
        "abstract": summary["abstract"],
        "in_library": (
            str(in_lib["cite_key"] or in_lib["id"]) if in_lib is not None else None
        ),
        "previous_decision": previous,
    }


def _norm_direction(direction: str) -> str:
    raw = direction.strip().lower()
    if raw in {"both", ""}:
        return "both"
    if raw in {"backward", "references", "cited"}:
        return "backward"
    if raw in {"forward", "cited_by", "citing"}:
        return "forward"
    return ""


def trace_citations(
    project: Project,
    target: str,
    direction: str = "both",
    limit: int = 10,
) -> ToolResult[dict[str, Any]]:
    """Trace backward (references) and/or forward (citing) works via OpenAlex."""
    norm_dir = _norm_direction(direction)
    if not norm_dir:
        err = (
            f"Unknown direction {direction!r}. "
            "Use 'backward', 'forward', or 'both'."
        )
        return ToolResult(
            provenance=candidate_provenance(),
            data={"ok": False, "error": err},
            warnings=[err],
        )

    capped = max(1, min(int(limit or 10), 25))
    warnings: list[str] = []
    # What a library source cites and who in the library cites it, from its own
    # footnotes and bibliography: OpenAlex is thin on monographs and chapters.
    from .references import local_graph

    local = local_graph(project, target, limit=capped) or {}

    def without_openalex(err: str) -> ToolResult[dict[str, Any]]:
        # OpenAlex could not help, but the library's own references still can.
        return ToolResult(
            provenance=candidate_provenance(),
            data=(
                {"ok": True, "target": target, "openalex_error": err, **local}
                if local
                else {"ok": False, "target": target, "error": err}
            ),
            warnings=[err],
        )

    try:
        with _client() as client:
            seed_raw, context = _resolve_seed_work(project, client, target)
            if seed_raw is None:
                err = f"Could not resolve {target!r} in OpenAlex."
                if local:
                    return without_openalex(err)
                return ToolResult(
                    provenance=candidate_provenance(),
                    data={"ok": False, "seed": context, "error": err},
                    warnings=[err],
                )

            seed_summary = _summarise_openalex_work(seed_raw)
            seed_oa_id = seed_summary["openalex_id"]

            ref_urls = [str(r) for r in (seed_raw.get("referenced_works") or []) if r]
            references_total = len(ref_urls)
            backward_raw: list[dict[str, Any]] = []
            if norm_dir in {"backward", "both"} and ref_urls:
                ref_ids = [
                    _normalise_openalex_id(r)
                    for r in ref_urls
                    if _is_openalex_id(_normalise_openalex_id(r))
                ][:capped]
                if ref_ids:
                    resp = client.get(
                        f"{OPENALEX_BASE}/works",
                        params=_oa_params(
                            filter=f"openalex_id:{'|'.join(ref_ids)}",
                            **{"per-page": len(ref_ids)},
                        ),
                    )
                    if resp.status_code == 200:
                        backward_raw = resp.json().get("results") or []
                    else:
                        warnings.append(
                            "OpenAlex backward references lookup returned "
                            f"HTTP {resp.status_code}."
                        )

            forward_raw: list[dict[str, Any]] = []
            cited_by_total = seed_summary["cited_by_count"] or 0
            if norm_dir in {"forward", "both"} and seed_oa_id:
                resp = client.get(
                    f"{OPENALEX_BASE}/works",
                    params=_oa_params(
                        filter=f"cites:{seed_oa_id}",
                        sort="cited_by_count:desc",
                        **{"per-page": capped},
                    ),
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    forward_raw = payload.get("results") or []
                    meta_count = (payload.get("meta") or {}).get("count")
                    if isinstance(meta_count, int):
                        cited_by_total = meta_count
                else:
                    warnings.append(
                        "OpenAlex forward citations lookup returned "
                        f"HTTP {resp.status_code}."
                    )
    except httpx.HTTPError as exc:
        err = f"OpenAlex citation trace failed: {exc}"
        if local:
            return without_openalex(err)
        return ToolResult(
            provenance=candidate_provenance(),
            data={"ok": False, "target": target, "error": err},
            warnings=[err],
        )

    store = Store(project)
    commitments = CommitmentsStore(project)
    try:
        backward = sorted(
            (
                _annotate_citation_work(w, store, commitments)
                for w in backward_raw
            ),
            key=lambda item: int(item.get("cited_by_count") or 0),
            reverse=True,
        )
        forward = [
            _annotate_citation_work(w, store, commitments)
            for w in forward_raw
        ]
    finally:
        store.close()

    return ToolResult(
        provenance=candidate_provenance(),
        data={
            "ok": True,
            "direction": norm_dir,
            "limit": capped,
            "seed": {
                **context,
                "openalex_id": seed_oa_id,
                "doi": seed_summary["doi"],
                "title": seed_summary["title"],
                "authors": seed_summary["authors"],
                "year": seed_summary["year"],
                "venue": seed_summary["venue"],
                "cited_by_count": seed_summary["cited_by_count"],
                "references_total": references_total,
                "cited_by_total": cited_by_total,
            },
            "backward_references": backward,
            "forward_citations": forward,
            **local,
        },
        warnings=warnings,
    )

