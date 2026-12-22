"""Tests for OpenAlex forward and backward citation-graph snowballing."""

from __future__ import annotations

import json

import anyio
import httpx
import numpy as np

from rai import candidates, scholarly_api
from rai.memory import CommitmentsStore
from rai.output import MAX_TOOL_OUTPUT_BYTES, tool_result_bytes
from rai.server import make_server
from rai.store import Store


def _oa_work(
    oa_id: str,
    title: str,
    *,
    doi: str = "",
    year: int = 2022,
    cited_by_count: int = 10,
    referenced_works: list[str] | None = None,
    oa_url: str = "",
) -> dict:
    return {
        "id": f"https://openalex.org/{oa_id}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "display_name": title,
        "publication_year": year,
        "type": "article",
        "cited_by_count": cited_by_count,
        "is_retracted": False,
        "authorships": [{"author": {"display_name": "A. Scholar"}}],
        "primary_location": {
            "source": {"display_name": "Sociology Quarterly", "type": "journal"},
            "landing_page_url": oa_url or f"https://openalex.org/{oa_id}",
        },
        "open_access": {"is_oa": bool(oa_url), "oa_url": oa_url or None},
        "best_oa_location": ({"is_oa": True, "pdf_url": oa_url} if oa_url else {}),
        "referenced_works": referenced_works or [],
        "abstract_inverted_index": {"Labour": [0], "platforms": [1]},
    }


def _seed_library_source(project, cite_key: str, doi: str, title: str) -> None:
    store = Store(project)
    try:
        store.write_source(
            meta={
                "key": f"zotero:{cite_key.upper()}",
                "cite_key": cite_key,
                "doi": doi,
                "title": title,
                "authors": ["S. Seed"],
                "year": "2020",
                "kind": "article",
            },
            blocks=[{"seq": 0, "text": "Opening paragraph.", "page_index": 0}],
            chunks=[
                {
                    "first_block": 0,
                    "last_block": 0,
                    "heading_path": "",
                    "text": "Opening paragraph.",
                    "loc_label": "p. 1",
                }
            ],
            vectors=np.zeros((1, project.models.embedding_dims), dtype=np.float32),
        )
    finally:
        store.close()


def test_trace_citations_from_library_seed_annotates_local_matches(
    project, monkeypatch, fake_ollama
):
    _seed_library_source(project, "seed2020", "10.1000/seed", "Platform Control")
    _seed_library_source(project, "classic2001", "10.1000/classic", "Old Theory")
    candidates.save_candidate(
        project,
        {
            "title": "Newer Critique",
            "url_or_doi": "10.1000/fwd1",
            "serves": "q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "abstract",
            "access": "open",
            "verdict": "skip: off-topic",
        },
        status="dismissed",
        note="about Germany",
    )

    seed_work = _oa_work(
        "W100",
        "Platform Control",
        doi="10.1000/seed",
        year=2020,
        cited_by_count=45,
        referenced_works=[
            "https://openalex.org/W10",
            "https://openalex.org/W11",
        ],
    )
    ref_in_lib = _oa_work(
        "W10", "Old Theory", doi="10.1000/classic", year=2001, cited_by_count=200
    )
    ref_new = _oa_work(
        "W11",
        "Adjacent Precedent",
        doi="10.1000/adj",
        year=2015,
        cited_by_count=80,
        oa_url="https://example.org/adj.pdf",
    )
    fwd_dismissed = _oa_work(
        "W200", "Newer Critique", doi="10.1000/fwd1", year=2023, cited_by_count=18
    )
    fwd_new = _oa_work(
        "W201",
        "Fresh Reply",
        doi="10.1000/fwd2",
        year=2024,
        cited_by_count=12,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        if path == "/works/doi:10.1000/seed":
            return httpx.Response(200, json=seed_work)
        if path == "/works" and "openalex_id:W10|W11" in params.get("filter", ""):
            return httpx.Response(200, json={"results": [ref_new, ref_in_lib]})
        if path == "/works" and params.get("filter") == "cites:W100":
            return httpx.Response(
                200,
                json={
                    "meta": {"count": 45},
                    "results": [fwd_dismissed, fwd_new],
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )

    res = candidates.trace_citations(project, "seed2020", direction="both", limit=5)
    assert res.provenance.origin == "external_candidate"
    assert res.provenance.epistemic_status == "unverified"
    assert res.data["ok"] is True
    assert res.data["seed"]["resolved_from"] == "library"
    assert res.data["seed"]["cite_key"] == "seed2020"
    assert res.data["seed"]["references_total"] == 2
    assert res.data["seed"]["cited_by_total"] == 45

    backward = res.data["backward_references"]
    assert [b["title"] for b in backward] == ["Old Theory", "Adjacent Precedent"]
    assert backward[0]["in_library"] == "classic2001"
    assert backward[1]["in_library"] is None
    assert backward[1]["oa_url"] == "https://example.org/adj.pdf"

    forward = res.data["forward_citations"]
    assert [f["title"] for f in forward] == ["Newer Critique", "Fresh Reply"]
    assert forward[0]["previous_decision"]["status"] == (
        "The writer asked not to see this again (C1)"
    )
    assert forward[0]["previous_decision"]["note"] == "about Germany"
    assert forward[1]["previous_decision"] is None


def test_trace_citations_supports_candidate_id_direction_and_mcp_tool(
    project, monkeypatch
):
    CommitmentsStore(project).add_candidate(
        {
            "title": "Candidate Seed",
            "url_or_doi": "10.1000/cseed",
            "verdict": "read in full",
        },
        status="shortlisted",
    )
    seed_work = _oa_work(
        "W500",
        "Candidate Seed",
        doi="10.1000/cseed",
        referenced_works=["https://openalex.org/W50"],
    )
    ref_work = _oa_work("W50", "Cited Anchor", doi="10.1000/anchor")

    seen_filters: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if request.url.path == "/works/doi:10.1000/cseed":
            return httpx.Response(200, json=seed_work)
        if request.url.path == "/works":
            seen_filters.append(params.get("filter", ""))
            return httpx.Response(200, json={"results": [ref_work]})
        return httpx.Response(404)

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )

    server = make_server(project)
    raw = anyio.run(
        lambda: server.call_tool(
            "trace_citations",
            {"target": "C1", "direction": "backward", "limit": 3},
        )
    )
    payload = json.loads(raw.content[0].text)
    assert payload["provenance"]["origin"] == "external_candidate"
    assert payload["data"]["seed"]["resolved_from"] == "candidate"
    assert payload["data"]["seed"]["candidate_id"] == "C1"
    assert len(payload["data"]["backward_references"]) == 1
    assert payload["data"]["forward_citations"] == []
    assert seen_filters == ["openalex_id:W50"]


def test_trace_citations_handles_openalex_id_and_invalid_direction(
    project, monkeypatch
):
    bad = candidates.trace_citations(project, "W999", direction="sideways")
    assert bad.data["ok"] is False
    assert "Unknown direction" in bad.data["error"]
    assert bad.warnings

    work = _oa_work("W999", "Direct ID Work", referenced_works=[])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works/W999":
            return httpx.Response(200, json=work)
        if request.url.path == "/works":
            return httpx.Response(200, json={"meta": {"count": 0}, "results": []})
        return httpx.Response(404)

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )

    good = candidates.trace_citations(
        project, "https://openalex.org/W999", direction="forward"
    )
    assert good.data["ok"] is True
    assert good.data["seed"]["openalex_id"] == "W999"
    assert good.data["backward_references"] == []
    assert good.data["forward_citations"] == []


def test_trace_citations_bounds_large_lists_and_abstracts(
    project, monkeypatch, fake_ollama
):
    _seed_library_source(project, "seed2020", "10.1000/seed", "Platform Control")
    refs = [f"https://openalex.org/W{n}" for n in range(1_000, 1_025)]
    seed = _oa_work(
        "W100", "Platform Control", doi="10.1000/seed", referenced_works=refs
    )

    def long_work(number: int) -> dict:
        work = _oa_work(
            f"W{number}",
            f"Work {number}",
            doi=f"10.1000/w{number}",
            year=2015,
            cited_by_count=number,
        )
        work["abstract_inverted_index"] = {"word": list(range(2_000))}
        return work

    backward = [long_work(n) for n in range(1_000, 1_025)]
    forward = [long_work(n) for n in range(2_000, 2_025)]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works/doi:10.1000/seed":
            return httpx.Response(200, json=seed)
        params = dict(request.url.params)
        if request.url.path == "/works" and "openalex_id:" in params.get("filter", ""):
            return httpx.Response(200, json={"results": backward})
        if request.url.path == "/works" and params.get("filter", "").startswith(
            "cites:"
        ):
            return httpx.Response(
                200, json={"meta": {"count": 500}, "results": forward}
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )

    res = candidates.trace_citations(project, "seed2020", direction="both", limit=25)
    assert res.data["ok"] is True
    assert res.data["truncated"] is True
    assert res.data["omitted"]
    assert res.data["next"]
    assert tool_result_bytes(res) <= MAX_TOOL_OUTPUT_BYTES
    shown = res.data["backward_references"] + res.data["forward_citations"]
    assert shown
    assert all(len(work["abstract"]) <= 610 for work in shown)


def test_openalex_uses_bearer_header_and_never_sends_key_to_other_hosts(
    project, monkeypatch, tmp_path
):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    assert scholarly_api._oa_headers() == {}

    monkeypatch.setenv("OPENALEX_API_KEY", "secret-oa-token")
    monkeypatch.setenv("UNPAYWALL_EMAIL", "writer@example.org")
    with scholarly_api._client() as default_client:
        assert "authorization" not in default_client.headers

    seen: list[httpx.Request] = []
    seed = _oa_work(
        "W1", "OpenAlex Paper", referenced_works=["https://openalex.org/W2"]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "api.openalex.org":
            if request.url.path == "/works" and (
                "openalex_id:" in request.url.params.get("filter", "")
                or request.url.params.get("filter", "").startswith("cites:")
            ):
                return httpx.Response(200, json={"meta": {"count": 0}, "results": []})
            return httpx.Response(200, json=seed)
        if request.url.host == "api.unpaywall.org":
            return httpx.Response(
                200, json={"best_oa_location": None, "oa_locations": []}
            )
        return httpx.Response(
            200, content=b"<html>hi</html>", headers={"content-type": "text/html"}
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        scholarly_api.openalex(client, "10.1000/test")
        scholarly_api._fetch_openalex_work(client, openalex_id="W1")
        scholarly_api._fetch_openalex_work(client, doi="10.1000/test")
        scholarly_api._fetch_openalex_work(client, search_query="test")
        scholarly_api.unpaywall(client, "10.1000/test")
        scholarly_api._fetch(client, "https://publisher.example.org/paper", tmp_path)

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = candidates.trace_citations(project, "W1", direction="both", limit=5)
    assert res.data["ok"] is True

    oa_reqs = [r for r in seen if r.url.host == "api.openalex.org"]
    other_reqs = [r for r in seen if r.url.host != "api.openalex.org"]
    assert len(oa_reqs) >= 6 and other_reqs
    for req in oa_reqs:
        assert req.headers.get("authorization") == "Bearer secret-oa-token"
        assert "api_key" not in req.url.params
        assert "secret-oa-token" not in str(req.url)
    for req in other_reqs:
        assert "authorization" not in req.headers


def test_http_errors_redact_api_key_secrets(project, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENALEX_API_KEY", "secret-oa-token")

    def boom_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            "failed for https://api.openalex.org/works?api_key=other-key "
            "with secret-oa-token",
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(boom_handler)) as client:
        path, attempt = scholarly_api._fetch(
            client, "https://publisher.example.org/paper", tmp_path
        )
    assert path is None
    assert "secret-oa-token" not in attempt["detail"]
    assert "other-key" not in attempt["detail"]
    assert "[REDACTED]" in attempt["detail"]

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(boom_handler)),
    )
    res = candidates.trace_citations(project, "10.1000/seed")
    assert res.data["ok"] is False
    assert "secret-oa-token" not in res.data["error"]
    assert "other-key" not in res.data["error"]
    assert "[REDACTED]" in res.data["error"]
