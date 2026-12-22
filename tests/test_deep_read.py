"""Tests for internal bounded deep_read (library sources & external candidates)."""

from __future__ import annotations

import json
import re
import threading

import anyio
import pytest

import rai.deep_read as dr
from rai.chunk import make_units
from rai.ingest import ingest_local
from rai.memory import CommitmentsStore
from rai.output import tool_result_bytes
from rai.provenance import EpistemicStatus, Origin, ToolResult, VoiceOwner
from rai.server import make_server
from rai.store import Store

from .conftest import SAMPLE


def _chosen_units(count):
    return [
        {
            "n": i,
            "unit": {
                "title": f"U{i + 1}",
                "loc_label": f"p. {i + 1}",
                "blocks": [
                    {
                        "seq": i,
                        "kind": "paragraph",
                        "text": f"Text {i}",
                        "page_index": i,
                    }
                ],
            },
            "score": 0,
        }
        for i in range(count)
    ]


def _ingest_sample(project):
    (project.sources_local_dir / "riders.md").write_text(SAMPLE)
    (project.sources_local_dir / "riders.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: writer2024\n"
    )
    ingest_local(project, say=lambda _: None)


def test_deep_read_library_verifies_quotes_and_drops_fabricated(
    project, fake_ollama, monkeypatch
):
    _ingest_sample(project)
    seen = {}

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        seen["stage"] = stage
        seen["system"] = system
        seen["user"] = user
        return {
            "summary": "Rider flexibility is illusory under algorithmic dispatch.",
            "claims": [
                {
                    "claim": "Workers face tight ratings pressure.",
                    "evidence": "Flexibility is largely illusory for full-time riders.",
                    "location": "para 3",
                }
            ],
            "passages": [
                {
                    "location": "para 3",
                    "quote": "flexibility is largely illusory",
                    "relevance": "Core finding on flexibility.",
                },
                {
                    "location": "para 1",
                    "quote": "completely invented quotation that is nowhere in text",
                    "relevance": "Should be dropped.",
                },
            ],
            "caveats": ["Single-city sample."],
            "further_reading": ["Read concluding section."],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    result = dr.deep_read(
        project,
        target="writer2024",
        query="flexibility",
        question="Does dispatch constrain rider autonomy?",
    )
    assert seen["stage"] == "reading"
    assert "<epistemic_boundary>" in seen["system"]
    assert 'origin="primary_source_excerpt"' in seen["user"]
    # The summary and claims are the reading model's words, not the source's.
    assert result.provenance.origin == Origin.PIPELINE_SUMMARY
    assert result.provenance.epistemic_status == EpistemicStatus.ORIENTATION_ONLY
    assert result.provenance.voice == VoiceOwner.PIPELINE_MODEL
    assert result.provenance.model_stage == "reading"
    assert result.provenance.source_key == result.data.source_key
    assert "verified=True" in (result.provenance.warning or "")
    assert result.data.target_kind == "library"
    assert len(result.data.passages) == 1
    # Only a verified passage carries the source's own voice, per item.
    assert result.data.passages[0].origin == "primary_source_excerpt"
    assert result.data.passages[0].verified is True
    assert "largely illusory" in result.data.passages[0].quote
    assert any("Dropped unverified quotation" in w for w in result.warnings)


def test_deep_read_long_external_candidate_by_candidate_id(project, monkeypatch):
    CommitmentsStore(project).add_candidate(
        {
            "title": "Algorithmic Management at Scale",
            "url_or_doi": "10.1234/long-paper",
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "profile",
            "access": "open",
            "verdict": "read sections: Methods",
        },
        status="shortlisted",
    )

    def fake_read_candidate(proj, ref, max_tokens=None):
        assert ref == "10.1234/long-paper"
        return {
            "candidate_id": "cand1234",
            "metadata": {"title": "Algorithmic Management at Scale"},
            "doi": "10.1234/long-paper",
            "url": "",
            "in_library": None,
            "read_depth": "profile (text too long to return whole)",
            "table_of_contents": [
                {"heading": "Introduction", "tokens": 2000},
                {"heading": "2. Surge Pricing and Worker Risk", "tokens": 5000},
                {"heading": "Conclusion", "tokens": 1500},
            ],
            "opening_section": "Opening words.",
            "closing_section": "Closing words.",
        }

    picked_sections = []

    def fake_read_section(proj, cid, heading, max_tokens=20000):
        picked_sections.append((cid, heading))
        return {
            "candidate_id": cid,
            "heading": heading,
            "text": (
                "Surge pricing transfers idle time risk directly onto drivers "
                "during low-demand windows."
            ),
        }

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        assert stage == "reading"
        assert 'origin="external_candidate"' in user
        return {
            "summary": "Surge pricing shifts demand risk onto drivers.",
            "claims": [
                {
                    "claim": "Surge pricing transfers idle-time risk.",
                    "evidence": "Stated in section 2.",
                    "location": "2. Surge Pricing and Worker Risk",
                }
            ],
            "passages": [
                {
                    "location": "2. Surge Pricing and Worker Risk",
                    "quote": "Surge pricing transfers idle time risk directly",
                    "relevance": "Supports risk-shift thesis.",
                },
                {
                    "location": "2. Surge Pricing and Worker Risk",
                    "quote": "hallucinated line absent from section",
                    "relevance": "Should be dropped.",
                },
            ],
            "caveats": ["Preprint / un-ingested external candidate."],
            "further_reading": ["Conclusion"],
        }

    monkeypatch.setattr(dr.cand, "read_candidate", fake_read_candidate)
    monkeypatch.setattr(dr.cand, "read_candidate_section", fake_read_section)
    monkeypatch.setattr(dr, "chat_json", fake_chat_json)

    res = dr.deep_read(
        project,
        target="C1",
        query="surge pricing",
        question="How does surge pricing redistribute risk?",
    )
    assert picked_sections == [("cand1234", "2. Surge Pricing and Worker Risk")]
    assert res.provenance.origin == Origin.EXTERNAL_CANDIDATE
    assert res.provenance.epistemic_status == EpistemicStatus.UNVERIFIED
    assert res.provenance.voice == VoiceOwner.EXTERNAL
    assert res.data.target_kind == "external_candidate"
    assert res.data.candidate_id == "cand1234"
    assert len(res.data.passages) == 1
    assert res.data.passages[0].verified is True
    assert res.data.claims[0].location_resolves is False
    assert res.data.claims[0].evidence_verified is False
    # A passage from a candidate is external text, never "primary source".
    assert res.data.passages[0].origin == "external_candidate"
    assert any("Dropped unverified candidate quote" in w for w in res.warnings)


def test_candidate_deep_read_bounds_output_and_keeps_toc_status(project, monkeypatch):
    CommitmentsStore(project).add_candidate(
        {
            "title": "Algorithmic Management at Scale",
            "url_or_doi": "10.1234/big-paper",
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "profile",
            "access": "open",
            "verdict": "read sections",
        },
        status="shortlisted",
    )

    def fake_read_candidate(proj, ref, max_tokens=None):
        return {
            "candidate_id": "cand1234",
            "metadata": {"title": "Algorithmic Management at Scale"},
            "doi": "10.1234/big-paper",
            "url": "",
            "in_library": None,
            "read_depth": "profile",
            "table_of_contents": [{"heading": "Surge Pricing", "tokens": 100}],
            "table_of_contents_total": 5000,
            "table_of_contents_truncated": True,
            "opening_section": "Surge pricing transfers risk.",
            "closing_section": "",
        }

    def fake_read_section(proj, cid, heading, max_tokens=20000):
        return {
            "candidate_id": cid,
            "heading": heading,
            "text": "Surge pricing transfers risk.",
        }

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "Surge pricing shifts demand risk onto drivers.",
            "claims": [],
            "passages": [
                {
                    "location": "Surge Pricing",
                    "quote": "Surge pricing transfers risk",
                    "relevance": "x" * 3_000,
                }
                for _ in range(30)
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr.cand, "read_candidate", fake_read_candidate)
    monkeypatch.setattr(dr.cand, "read_candidate_section", fake_read_section)
    monkeypatch.setattr(dr, "chat_json", fake_chat_json)

    res = dr.deep_read(
        project,
        target="C1",
        query="surge pricing",
        question="How does surge pricing redistribute risk?",
    )
    assert res.data.target_kind == "external_candidate"
    assert res.data.passages_truncated > 0
    assert res.data.table_of_contents_truncated is True
    assert res.data.next
    assert tool_result_bytes(res) <= dr.MAX_TOOL_OUTPUT_BYTES


def test_candidate_deep_read_error_names_the_fetch_attempts(project, monkeypatch):
    CommitmentsStore(project).add_candidate(
        {
            "title": "Unreadable Paper",
            "url_or_doi": "10.1234/unreadable",
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "abstract",
            "access": "open",
            "verdict": "read",
        },
        status="shortlisted",
    )
    monkeypatch.setattr(
        dr.cand,
        "read_candidate",
        lambda *args, **kwargs: {
            "candidate_id": "cand1234",
            "metadata": {"title": "Unreadable Paper"},
            "doi": "10.1234/unreadable",
            "url": "",
            "in_library": None,
            "read_depth": "abstract only",
            "table_of_contents": [],
            "abstract": "",
            "access": "full text fetched but not readable",
            "attempts": [
                {
                    "url": "https://example.org/paper.pdf",
                    "status": "unreadable_pdf",
                    "http_status": 200,
                    "detail": "no extractable text",
                }
            ],
        },
    )

    res = dr.deep_read(project, target="C1", question="What does it argue?")
    assert res.data.access == "full text fetched but not readable"
    assert res.data.attempts[0]["status"] == "unreadable_pdf"
    assert "fetched but could not be read" in res.data.error
    assert res.data.next
    assert res.data.target_kind == "external_candidate"


def test_candidate_deep_read_says_when_no_free_copy_exists(project, monkeypatch):
    CommitmentsStore(project).add_candidate(
        {
            "title": "Paywalled Paper",
            "url_or_doi": "10.1234/paywalled",
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "abstract",
            "access": "closed",
            "verdict": "read",
        },
        status="shortlisted",
    )
    monkeypatch.setattr(
        dr.cand,
        "read_candidate",
        lambda *args, **kwargs: {
            "candidate_id": "cand1234",
            "metadata": {"title": "Paywalled Paper"},
            "doi": "10.1234/paywalled",
            "url": "",
            "in_library": None,
            "read_depth": "abstract only",
            "table_of_contents": [],
            "abstract": "",
            "access": "no free copy found; may need library access",
            "attempts": [
                {
                    "url": "https://example.org/paywalled",
                    "status": "http_error",
                    "http_status": 403,
                    "detail": "HTTP 403",
                }
            ],
        },
    )

    res = dr.deep_read(project, target="C1", question="What does it argue?")
    assert res.data.access.startswith("no free copy")
    assert "No free copy found" in res.data.error
    assert res.data.next


def test_deep_read_candidate_source_ref_uses_the_library(
    project, fake_ollama, monkeypatch
):
    _ingest_sample(project)
    from rai import candidates as cand

    cand.save_candidate(
        project,
        {
            "title": "Riders",
            "url_or_doi": "writer2024",
            "serves": "q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "full text",
            "access": "library",
            "verdict": "read in full",
        },
        status="shortlisted",
    )

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "Grounded in library text.",
            "claims": [],
            "passages": [
                {
                    "location": "para 3",
                    "quote": "flexibility is largely illusory",
                    "relevance": "Exact match in library.",
                }
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(project, target="C1", question="Main argument?")
    assert res.data.target_kind == "library"
    assert res.data.cite_key == "writer2024"
    assert not res.data.error


def test_deep_read_candidate_delegates_to_library_when_in_library(
    project, fake_ollama, monkeypatch
):
    _ingest_sample(project)

    def fake_read_candidate(proj, ref, max_tokens=None):
        return {
            "candidate_id": "abc",
            "metadata": {"title": "Riders"},
            "doi": ref,
            "in_library": "writer2024",
            "read_depth": "full text",
            "text": "should not be used",
        }

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        assert "primary_source_excerpt" in user
        return {
            "summary": "Grounded in library text.",
            "claims": [],
            "passages": [
                {
                    "location": "para 3",
                    "quote": "flexibility is largely illusory",
                    "relevance": "Exact match in library.",
                }
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr.cand, "read_candidate", fake_read_candidate)
    monkeypatch.setattr(dr, "chat_json", fake_chat_json)

    res = dr.deep_read(project, target="10.9999/in-lib", question="Main argument?")
    assert res.data.target_kind == "library"
    assert res.data.cite_key == "writer2024"
    assert res.provenance.origin == Origin.PIPELINE_SUMMARY
    assert res.data.passages[0].origin == "primary_source_excerpt"

    res2 = dr.deep_read(
        project,
        target="10.9999/in-lib",
        question="Main argument?",
        passage_only=True,
        max_passages=2,
    )
    assert res2.data.target_kind == "library"
    assert res2.data.summary == "" and res2.data.claims == []
    assert res2.data.table_of_contents == []
    assert len(res2.data.passages) == 1


def test_deep_read_missing_target_and_mcp_tool(project, fake_ollama, monkeypatch):
    res = dr.deep_read(project, target="   ")
    assert "requires a target" in res.data.error

    _ingest_sample(project)
    monkeypatch.setattr(
        dr,
        "chat_json",
        lambda *a, **k: {
            "summary": "Brief synthesis.",
            "claims": [],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        },
    )
    server = make_server(project)
    raw = anyio.run(
        lambda: server.call_tool(
            "deep_read",
            {"target": "writer2024", "question": "What is the thesis?"},
        )
    )
    envelope = json.loads(raw.content[0].text)
    assert envelope["provenance"]["origin"] == "pipeline_summary"
    assert envelope["provenance"]["voice"] == "pipeline_model"
    assert envelope["data"]["summary"] == "Brief synthesis."


def test_deep_read_claims_say_whether_their_location_resolves(
    project, fake_ollama, monkeypatch
):
    _ingest_sample(project)

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [
                {"claim": "Invented place", "evidence": "e", "location": "p. 999"},
                {"claim": "Real place", "evidence": "e", "location": "para 3"},
                {"claim": "No place", "evidence": "e", "location": ""},
                {"claim": "Malformed", "evidence": "e", "location": "seq:oops"},
            ],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(project, target="writer2024", question="Anything?")
    by_claim = {c.claim: c.location_resolves for c in res.data.claims}
    assert by_claim == {
        "Real place": True,
        "Invented place": False,
        "No place": False,
        "Malformed": False,
    }
    # Located claims come first and none are dropped.
    assert res.data.claims[0].claim == "Real place"
    assert len(res.data.claims) == 4


def test_deep_read_toc_keeps_parts_and_chapters_within_its_budget(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:toc', 'Book', 'big2024')"
    )
    source_id = cur.lastrowid
    rows = []
    seq = 0
    for part in range(5):
        part_title = f"Part {part + 1}"
        rows.append((source_id, seq, "heading", part_title, part_title, str(seq + 1)))
        seq += 1
        for chapter in range(20):
            title = f"Chapter {part + 1}.{chapter + 1}"
            path = f"{part_title} > {title}"
            rows.append((source_id, seq, "heading", path, title, str(seq + 1)))
            seq += 1
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, page_label) "
        "VALUES(?,?,?,?,?,?)",
        rows,
    )
    store.conn.commit()

    toc, total, truncated = dr._toc(store, "big2024")
    assert total == 105
    assert truncated is True
    assert len(toc) <= dr.DEEP_READ_TOC_MAX_ENTRIES
    assert len(json.dumps(toc, ensure_ascii=False).encode("utf-8")) <= (
        dr.DEEP_READ_TOC_BUDGET_BYTES
    )
    titles = [entry["heading"] for entry in toc]
    assert all(f"Part {n}" in titles for n in range(1, 6))
    assert sum(title.startswith("Chapter ") for title in titles) < 100
    # The kept entries remain in source order, not grouped by level.
    assert titles.index("Part 1") < titles.index("Chapter 1.1")
    assert titles.index("Chapter 1.1") < titles.index("Part 2")

    payload = dr.DeepReadPayload(
        target="big2024",
        target_kind="library",
        table_of_contents=toc,
        table_of_contents_total=total,
        table_of_contents_truncated=truncated,
    )
    warnings: list[str] = []
    provenance = dr._library_provenance("big2024")
    bounded = dr._bound_deep_read_payload(payload, warnings, provenance=provenance)
    assert bounded.table_of_contents_truncated is True
    assert bounded.next
    assert any("table of contents" in warning.lower() for warning in warnings)
    store.close()


def test_deep_read_toc_byte_budget_can_bind_before_the_entry_limit(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:long', 'Long', 'l')"
    )
    source_id = cur.lastrowid
    rows = [
        (source_id, 0, "heading", "Part 1", "Part 1", "1"),
        (source_id, 1, "heading", "Part 2", "Part 2", "2"),
    ]
    for n in range(20):
        title = f"Chapter {n}: " + "x" * 300
        rows.append(
            (source_id, n + 2, "heading", f"Part 1 > {title}", title, str(n + 3))
        )
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, page_label) "
        "VALUES(?,?,?,?,?,?)",
        rows,
    )
    store.conn.commit()

    toc, total, truncated = dr._toc(store, "l")
    assert total == 22
    assert truncated is True
    assert 0 < len(toc) < 20
    assert len(json.dumps(toc, ensure_ascii=False).encode("utf-8")) <= (
        dr.DEEP_READ_TOC_BUDGET_BYTES
    )
    store.close()


def test_deep_read_toc_keeps_a_small_outline_whole(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:small', 'Small', 's')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, page_label) "
        "VALUES(?,?,?,?,?,?)",
        [
            (source_id, 0, "heading", "Part 1", "Part 1", "1"),
            (source_id, 1, "heading", "Part 1 > Chapter 1", "Chapter 1", "2"),
            (source_id, 2, "heading", "Part 1 > Chapter 1 > Section", "Section", "3"),
        ],
    )
    store.conn.commit()

    toc, total, truncated = dr._toc(store, "s")
    assert total == 3
    assert truncated is False
    assert [entry["heading"] for entry in toc] == ["Part 1", "Chapter 1", "Section"]
    store.close()


def test_deep_read_toc_flat_fallback_takes_the_first_entries(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:flat', 'Flat', 'f')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, page_label) "
        "VALUES(?,?,?,?,?,?)",
        [
            (source_id, n, "heading", f"Heading {n}", f"Heading {n}", str(n + 1))
            for n in range(100)
        ],
    )
    store.conn.commit()

    toc, total, truncated = dr._toc(store, "f")
    assert total == 100
    assert truncated is True
    assert len(toc) == dr.DEEP_READ_TOC_MAX_ENTRIES
    assert [entry["heading"] for entry in toc] == [
        f"Heading {n}" for n in range(dr.DEEP_READ_TOC_MAX_ENTRIES)
    ]
    store.close()


def test_deep_read_payload_is_bounded_by_the_shared_output_budget():
    payload = dr.DeepReadPayload(
        target="book2024",
        target_kind="library",
        summary="A summary.",
        passages=[
            dr.DeepReadPassage(
                location="p. 1",
                quote="x" * 2_000,
                relevance="relevance",
                verified=True,
            )
            for _ in range(60)
        ],
        table_of_contents=[
            {
                "heading": f"Chapter {n}: A reasonably long heading",
                "location": f"p. {n}",
            }
            for n in range(1_500)
        ],
    )
    warnings: list[str] = []
    provenance = dr._library_provenance("book2024")
    bounded = dr._bound_deep_read_payload(payload, warnings, provenance=provenance)
    assert bounded.passages_truncated > 0
    assert bounded.table_of_contents_truncated is True
    assert len(bounded.table_of_contents) < 1_500
    assert bounded.next
    result = ToolResult(provenance=provenance, data=bounded, warnings=warnings)
    assert tool_result_bytes(result) <= dr.MAX_TOOL_OUTPUT_BYTES
    assert warnings


def test_deep_read_payload_keeps_summary_and_claims_inside_the_budget():
    payload = dr.DeepReadPayload(
        target="book2024",
        target_kind="library",
        summary="s" * 50_000,
        claims=[
            dr.DeepReadClaim(
                claim="c" * 2_000,
                evidence="e" * 2_000,
                location="p. 1",
            )
            for _ in range(60)
        ],
    )
    warnings: list[str] = []
    provenance = dr._library_provenance("book2024")
    bounded = dr._bound_deep_read_payload(payload, warnings, provenance=provenance)
    assert len(bounded.claims) < 60
    assert bounded.claims
    assert len(bounded.summary) < 50_000
    assert bounded.next
    assert any("claims" in warning for warning in warnings)
    assert any("summary" in warning for warning in warnings)
    result = ToolResult(provenance=provenance, data=bounded, warnings=warnings)
    assert tool_result_bytes(result) <= dr.MAX_TOOL_OUTPUT_BYTES

    only_summary = dr.DeepReadPayload(
        target="book2024", target_kind="library", summary="s" * 50_000
    )
    warnings = []
    bounded_summary = dr._bound_deep_read_payload(
        only_summary, warnings, provenance=provenance
    )
    result = ToolResult(provenance=provenance, data=bounded_summary, warnings=warnings)
    assert tool_result_bytes(result) <= dr.MAX_TOOL_OUTPUT_BYTES
    assert bounded_summary.summary


def test_deep_read_payload_bounds_attempts_and_reports_a_cut_toc():
    payload = dr.DeepReadPayload(
        target="C1",
        target_kind="external_candidate",
        summary="A summary.",
        table_of_contents=[{"heading": "Chapter 1", "location": "p. 1"}],
        table_of_contents_truncated=True,
        attempts=[
            {
                "url": f"https://example.org/{n}",
                "status": "unreadable_pdf",
                "http_status": 200,
                "detail": "x" * 5_000,
            }
            for n in range(50)
        ],
    )
    warnings: list[str] = []
    provenance = dr.candidate_provenance()
    bounded = dr._bound_deep_read_payload(payload, warnings, provenance=provenance)
    assert len(bounded.attempts) < 50
    assert bounded.table_of_contents_truncated is True
    assert bounded.next
    assert any("table of contents" in warning.lower() for warning in warnings)
    result = ToolResult(provenance=provenance, data=bounded, warnings=warnings)
    assert tool_result_bytes(result) <= dr.MAX_TOOL_OUTPUT_BYTES


def test_deep_read_payload_with_only_a_cut_toc_still_gets_a_next_step():
    payload = dr.DeepReadPayload(
        target="book2024",
        target_kind="library",
        summary="A summary.",
        table_of_contents_truncated=True,
    )
    warnings: list[str] = []
    provenance = dr._library_provenance("book2024")
    bounded = dr._bound_deep_read_payload(payload, warnings, provenance=provenance)
    assert bounded.next
    assert any("table of contents" in warning.lower() for warning in warnings)
    result = ToolResult(provenance=provenance, data=bounded, warnings=warnings)
    assert tool_result_bytes(result) <= dr.MAX_TOOL_OUTPUT_BYTES


def test_deep_read_with_nothing_to_read_does_not_claim_source_voice(
    project, fake_ollama, monkeypatch
):
    _ingest_sample(project)
    monkeypatch.setattr(
        dr,
        "_gather_library_context",
        lambda *a, **k: dr._GatheredContext("", "none", []),
    )
    res = dr.deep_read(project, target="writer2024", question="Anything?")
    assert res.data.error
    assert res.provenance.origin == Origin.PIPELINE_SUMMARY
    assert res.provenance.voice != VoiceOwner.SOURCE_AUTHOR


# Broad questions read the right chapters ---------------------------------------
CHAPTERS = {
    1: ("Chapter One", "Platforms recruit riders with promises of flexible hours."),
    2: (
        "Chapter Two",
        "Customer ratings determine which riders receive the best shifts.",
    ),
    3: (
        "Chapter Three",
        "Deactivation without appeal is the central disciplinary tool.",
    ),
    4: ("Chapter Four", "Collective organising remains rare among delivery riders."),
    5: ("Chapter Five", "Regulators have begun to classify riders as employees."),
}
SUMMARIES = {
    1: "Recruitment and the language of flexibility.",
    2: "How customer ratings gate access to shifts.",
    3: "Deactivation as the main disciplinary mechanism.",
    4: "Why collective organising is hard.",
    5: "Regulatory change and employee status.",
}


TITLE_TO_NUMBER = {title: k for k, (title, _) in CHAPTERS.items()}
# The book's own title is a tiny section that merges into the first chapter.
TITLE_TO_NUMBER["A book on riders"] = 1


def _book(project, *, cache=True, **limits):
    project.limits.chunk_min_tokens = 5
    project.limits.chunk_max_tokens = 30  # small passages, so hits fall in one chapter
    text = "# A book on riders\n\n" + "\n\n".join(
        f"# {title}\n\n{sentence}\n\nSome further discussion follows here to give the "
        "chapter a little body for the reader."
        for title, sentence in CHAPTERS.values()
    )
    (project.sources_local_dir / "book.md").write_text(text)
    (project.sources_local_dir / "book.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: book2024\n"
    )
    ingest_local(project, say=lambda _: None)
    project.limits.single_unit_tokens = 20
    project.limits.unit_min_tokens = 5
    for key, value in limits.items():
        setattr(project.limits, key, value)
    store = Store(project)
    source = store.source("book2024")
    units = make_units(
        store.blocks(source["id"]),
        project.limits.unit_min_tokens,
        project.limits.unit_max_tokens,
        project.limits.single_unit_tokens,
    )
    assert len(units) >= 5, [u["title"] for u in units]
    if cache:
        for n, unit in enumerate(units):
            number = TITLE_TO_NUMBER.get(unit["title"], 0)
            output = {
                "summary": SUMMARIES.get(number, "Front matter."),
                "claims": [{"claim": SUMMARIES.get(number, ""), "location": ""}],
            }
            store.conn.execute(
                "INSERT INTO units(source_id, unit_no, first_block, last_block, title, "
                "output_json, prompt_version, model) VALUES(?,?,?,?,?,?,?,?)",
                (
                    source["id"],
                    n,
                    unit["first_block"],
                    unit["last_block"],
                    unit["title"],
                    json.dumps(output),
                    "x",
                    "m",
                ),
            )
        store.conn.commit()
    store.close()
    return units


class Reader:
    """A stand-in reading model that answers for whichever unit it is shown."""

    def __init__(self):
        self.users: list[str] = []

    def __call__(self, proj, system, user, schema, *, stage="reading"):
        self.users.append(user)
        match = re.search(r"Unit \d+ of \d+: (Chapter [A-Za-z]+)", user)
        number = TITLE_TO_NUMBER.get(match.group(1)) if match else 0
        quote = CHAPTERS.get(number, ("", ""))[1]
        return {
            "summary": f"Reading of chapter {number}.",
            "claims": [
                {
                    "claim": f"Claim {number} (invented place)",
                    "evidence": "e",
                    "location": "p. 999",
                },
                {"claim": f"Claim {number}", "evidence": "e", "location": "seq:1"},
            ],
            "passages": [
                {"location": "", "quote": quote, "relevance": f"Chapter {number}."},
                {"location": "", "quote": "an invented quotation", "relevance": "x"},
            ],
            "caveats": ["Single case study."],
            "further_reading": [f"Read on from chapter {number}."],
        }


def test_a_broad_question_reads_the_chapters_it_points_to(
    project, fake_ollama, monkeypatch
):
    _book(project, deep_read_max_units=2)
    reader = Reader()
    monkeypatch.setattr(dr, "chat_json", reader)
    res = dr.deep_read(
        project,
        target="book2024",
        question="How does deactivation and customer ratings work?",
    )
    data = res.data
    assert len(reader.users) == 2
    assert all("Table of contents:" in user for user in reader.users)
    assert "Chapter Three" in reader.users[1] or "Chapter Three" in reader.users[0]
    unit_lines = [
        line
        for user in reader.users
        for line in user.splitlines()
        if line.startswith("Unit ")
    ]
    assert len(unit_lines) == 2
    assert all(
        "Chapter One" not in line and "Chapter Four" not in line for line in unit_lines
    )
    assert data.read_depth.startswith("units ") and "Chapter Two" in data.read_depth
    assert "Chapter Three" in data.read_depth and " of " in data.read_depth
    assert 1 <= len(data.skipped_units) <= 5
    assert {s["title"] for s in data.skipped_units}.isdisjoint(
        {"Chapter Two", "Chapter Three"}
    )
    assert all({"unit_no", "title", "loc"} <= set(s) for s in data.skipped_units)
    # Combined in unit order, with the checked passages of each chapter.
    assert [p.quote for p in data.passages if p.verified] == [
        CHAPTERS[2][1],
        CHAPTERS[3][1],
    ]
    assert data.caveats == ["Single case study."]  # de-duplicated across units
    assert "Chapter Two" in data.summary and "Chapter Three" in data.summary
    assert "Reading of chapter 2." in data.summary
    assert data.table_of_contents
    assert any(h["heading"] == "Chapter Two" for h in data.table_of_contents)
    assert data.table_of_contents_total >= len(data.table_of_contents)
    assert data.coverage["mode"] == "units"
    assert data.coverage["units_read"] == 2 and data.coverage["units_total"] > 2
    assert data.coverage["truncated"] is True
    # Claims whose location resolves come first.
    assert data.claims[0].location_resolves and not data.claims[-1].location_resolves
    assert res.provenance.origin == "pipeline_summary"
    assert any("Dropped unverified quotation" in w for w in res.warnings)


def test_the_token_budget_limits_how_much_is_read(project, fake_ollama, monkeypatch):
    _book(project, deep_read_max_units=5, deep_read_max_tokens=1)
    reader = Reader()
    monkeypatch.setattr(dr, "chat_json", reader)
    res = dr.deep_read(project, target="book2024", question="deactivation")
    # The best unit is always read; nothing else fits the budget.
    assert len(reader.users) == 1 and "Chapter Three" in reader.users[0]
    assert res.data.read_depth.startswith("units 3 of")
    assert len(res.data.skipped_units) == 4  # five units, one read


def test_a_book_without_cached_readings_falls_back_with_a_warning(
    project, fake_ollama, monkeypatch
):
    _book(project, cache=False)
    reader = Reader()
    monkeypatch.setattr(dr, "chat_json", reader)
    res = dr.deep_read(project, target="book2024", question="deactivation")
    assert any("No card yet" in w for w in res.warnings)
    assert len(reader.users) == 1
    assert not res.data.skipped_units
    assert "units" not in res.data.read_depth.split(":")[0]


def test_readings_cached_for_different_blocks_are_not_trusted(
    project, fake_ollama, monkeypatch
):
    _book(project)
    store = Store(project)
    store.conn.execute("UPDATE units SET last_block = last_block + 1000")
    store.conn.commit()
    store.close()
    monkeypatch.setattr(dr, "chat_json", Reader())
    res = dr.deep_read(project, target="book2024", question="deactivation")
    assert any("No card yet" in w for w in res.warnings)


def test_an_explicit_location_keeps_the_single_read(project, fake_ollama, monkeypatch):
    _book(project)
    reader = Reader()
    monkeypatch.setattr(dr, "chat_json", reader)
    res = dr.deep_read(
        project,
        target="book2024",
        location_or_section="Chapter Two",
        question="ratings",
    )
    assert len(reader.users) == 1 and "Chapter Two" in reader.users[0]
    assert "Table of contents:" not in reader.users[0]
    assert "Section: Chapter Two" in reader.users[0]
    assert "Coverage:" in reader.users[0]
    assert res.data.read_depth.startswith("location:")
    assert not res.data.skipped_units
    assert not any("No card yet" in w for w in res.warnings)
    assert res.data.table_of_contents == []
    assert res.data.table_of_contents_total == 0
    assert res.data.coverage["mode"] == "location"
    assert res.data.coverage["section"] == "Chapter Two"


def test_units_are_read_together_not_one_after_another(
    project, fake_ollama, monkeypatch
):
    import threading

    _book(project, deep_read_max_units=2)
    # Each reading waits for the other: if they ran one after the other, the first
    # would time out waiting and the read would fail.
    rendezvous = threading.Barrier(2, timeout=10)
    inner = Reader()

    def together(*args, **kwargs):
        rendezvous.wait()
        return inner(*args, **kwargs)

    monkeypatch.setattr(dr, "chat_json", together)
    res = dr.deep_read(
        project,
        target="book2024",
        question="How does deactivation and customer ratings work?",
    )
    assert len(inner.users) == 2 and not res.data.error
    assert [p.quote for p in res.data.passages if p.verified] == [
        CHAPTERS[2][1],
        CHAPTERS[3][1],
    ]


def test_units_the_question_does_not_point_at_do_not_fill_the_slots(
    project, fake_ollama, monkeypatch
):
    _book(project, deep_read_max_units=5, deep_read_max_tokens=10**6)
    monkeypatch.setattr(dr, "search", lambda *a, **k: [])  # only the summaries speak
    reader = Reader()
    monkeypatch.setattr(dr, "chat_json", reader)
    res = dr.deep_read(project, target="book2024", question="deactivation")
    assert len(reader.users) == 1 and "Chapter Three" in reader.users[0]
    assert len(res.data.skipped_units) == 4

    # With nothing pointing anywhere, only the first unit is read.
    reader.users.clear()
    res = dr.deep_read(project, target="book2024", question="zzzz qqqq")
    assert len(reader.users) == 1 and res.data.read_depth.startswith("units 1 of")


def test_the_default_token_budget_lets_several_long_units_fit(project):
    limits = project.limits
    assert limits.deep_read_max_tokens >= 2 * limits.unit_max_tokens


def test_deep_read_still_chooses_chapters_when_the_embedding_service_is_down(
    project, fake_ollama, monkeypatch
):
    _book(project, deep_read_max_units=2)

    def down(*args, **kwargs):
        raise RuntimeError("Ollama embeddings failed: ConnectError")

    monkeypatch.setattr("rai.search.embed_query", down)
    reader = Reader()
    monkeypatch.setattr(dr, "chat_json", reader)
    res = dr.deep_read(
        project,
        target="book2024",
        question="How does deactivation and customer ratings work?",
    )
    assert not res.data.error
    assert res.data.read_depth.startswith("units ")
    # With no meaning-based hits the cached summaries still point at the chapters.
    assert "Chapter Two" in res.data.read_depth
    assert "Chapter Three" in res.data.read_depth
    assert len(reader.users) == 2


def test_deep_read_units_respect_unit_read_workers(project, monkeypatch):
    project.limits.unit_read_workers = 2
    store = Store(project)
    source = {
        "id": 1,
        "cite_key": "book2024",
        "key": "zotero:book2024",
        "title": "A Book",
    }
    chosen = _chosen_units(3)
    started = threading.Barrier(3, timeout=0.5)
    lock = threading.Lock()
    active = peak = 0

    def reader(proj, system, user, schema, *, stage="reading"):
        nonlocal active, peak
        match = re.search(r"Unit (\d+) of 3", user)
        assert match is not None
        number = int(match.group(1))
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            started.wait()
        except threading.BrokenBarrierError:
            pass
        with lock:
            active -= 1
        return {
            "summary": f"unit {number}",
            "claims": [],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", reader)
    result = dr._deep_read_units(
        project, store, source, "book2024", "question", chosen, [], 3, []
    )
    assert peak == 2
    assert "unit 1" in result.data.summary
    assert "unit 3" in result.data.summary
    store.close()


def test_deep_read_keeps_good_units_when_one_fails(project, monkeypatch):
    store = Store(project)
    source = {
        "id": 1,
        "cite_key": "book2024",
        "key": "zotero:book2024",
        "title": "A Book",
    }

    def reader(proj, system, user, schema, *, stage="reading"):
        match = re.search(r"Unit (\d+) of 3", user)
        assert match is not None
        number = int(match.group(1))
        if number == 2:
            raise RuntimeError("unit two failed")
        return {
            "summary": f"unit {number}",
            "claims": [],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", reader)
    result = dr._deep_read_units(
        project, store, source, "book2024", "question", _chosen_units(3), [], 3, []
    )
    assert "unit 1" in result.data.summary
    assert "unit 3" in result.data.summary
    assert "unit 2" not in result.data.summary
    assert any(
        "Could not read U2 (p. 2): unit two failed" in warning
        for warning in result.warnings
    )
    assert result.data.read_depth.startswith("units 1, 3 of 3")
    assert "U2" not in result.data.read_depth
    assert [unit["unit_no"] for unit in result.data.skipped_units].count(2) == 1
    store.close()


def test_deep_read_raises_when_all_chosen_units_fail(project, monkeypatch):
    store = Store(project)
    source = {
        "id": 1,
        "cite_key": "book2024",
        "key": "zotero:book2024",
        "title": "A Book",
    }

    def reader(proj, system, user, schema, *, stage="reading"):
        match = re.search(r"Unit (\d+) of 3", user)
        assert match is not None
        raise RuntimeError(f"unit {match.group(1)} failed")

    monkeypatch.setattr(dr, "chat_json", reader)
    with pytest.raises(RuntimeError, match="unit 1 failed"):
        dr._deep_read_units(
            project, store, source, "book2024", "question", _chosen_units(3), [], 3, []
        )
    store.close()


def test_deep_read_explicit_missing_location_makes_no_model_or_search_call(
    project, fake_ollama, monkeypatch
):
    _ingest_sample(project)

    def fail(*_args, **_kwargs):
        raise AssertionError("must not be called")

    monkeypatch.setattr(dr, "chat_json", fail)
    monkeypatch.setattr(dr, "search", fail)
    res = dr.deep_read(
        project,
        target="writer2024",
        location_or_section="no such place",
        question="anything",
    )
    assert res.data.error
    assert "Couldn't find location" in res.data.error
    assert res.data.read_depth == "none"


def test_deep_read_explicit_location_reports_coverage_and_next(
    project, fake_ollama, monkeypatch
):
    _book(project)
    project.limits.unit_max_tokens = 1
    seen: list[str] = []

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        seen.append(user)
        return {
            "summary": "s",
            "claims": [],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="book2024",
        location_or_section="Chapter Two",
        question="ratings",
    )
    assert len(seen) == 1
    assert "Section: Chapter Two" in seen[0]
    assert "Coverage:" in seen[0]
    assert "Table of contents:" not in seen[0]
    assert " (truncated)" in res.data.read_depth
    assert res.data.coverage["truncated"] is True
    assert "deep_read(" in res.data.next
    assert res.data.table_of_contents == []


def test_candidate_unmatched_location_warns_and_failed_section_coverage(
    project, monkeypatch
):
    warnings: list[str] = []
    assert dr._pick_candidate_sections(
        [{"heading": "Introduction"}, {"heading": "Conclusion"}],
        "Missing Heading",
        "",
        "",
        warnings,
    )
    assert any("did not match" in w for w in warnings)

    CommitmentsStore(project).add_candidate(
        {
            "title": "Broken Sections",
            "url_or_doi": "10.1234/broken",
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "profile",
            "access": "open",
            "verdict": "read",
        },
        status="shortlisted",
    )

    def fake_read_candidate(proj, ref, max_tokens=None):
        return {
            "candidate_id": "cand1",
            "metadata": {"title": "Broken Sections"},
            "doi": "10.1234/broken",
            "url": "",
            "in_library": None,
            "read_depth": "profile",
            "table_of_contents": [{"heading": "Other Heading", "tokens": 10}],
            "table_of_contents_total": 100,
            "table_of_contents_truncated": False,
            "opening_section": "Opening fallback text.",
            "closing_section": "",
        }

    def fake_read_section(*_args, **_kwargs):
        return {"error": "No section matching 'Missing Heading'."}

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "Fallback summary.",
            "claims": [],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr.cand, "read_candidate", fake_read_candidate)
    monkeypatch.setattr(dr.cand, "read_candidate_section", fake_read_section)
    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="C1",
        location_or_section="Missing Heading",
        question="anything",
    )
    assert res.data.coverage["mode"] == "candidate_fallback"
    assert res.data.coverage["sections_read"] == []
    assert res.data.coverage["location_matched"] is False
    assert res.data.coverage["unmatched_location"] == "Missing Heading"
    assert any("Could not read candidate section" in w for w in res.warnings)


def test_deep_read_malformed_seq_and_whitespace_location_paths(
    project, fake_ollama, monkeypatch
):
    _ingest_sample(project)

    def fail(*_args, **_kwargs):
        raise AssertionError("must not be called")

    with monkeypatch.context() as m:
        m.setattr(dr, "chat_json", fail)
        m.setattr(dr, "search", fail)
        malformed = dr.deep_read(
            project,
            target="writer2024",
            location_or_section="seq:-5",
            question="anything",
        )
    assert malformed.data.error and malformed.data.read_depth == "none"

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "Broad summary.",
            "claims": [],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    broad = dr.deep_read(
        project,
        target="writer2024",
        location_or_section="   ",
        question="anything",
    )
    assert not broad.data.error
    assert broad.data.table_of_contents
    assert broad.data.coverage["mode"] in {"search_hits", "opening"}
    assert broad.data.read_depth != "location:none"


def test_deep_read_page_source_reports_page_read_depth(project, monkeypatch):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:pages', 'P', 'pages')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, page_index, page_label) "
        "VALUES(?,?,?,?,?,?)",
        [
            (source_id, 0, "paragraph", "Page one.", 0, "1"),
            (source_id, 1, "paragraph", "Page two.", 1, "2"),
        ],
    )
    store.conn.commit()

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(project, target="pages", location_or_section="pp. 1-2")
    assert res.data.coverage["start_page"] == "1"
    assert res.data.coverage["end_page"] == "2"
    assert "pages 1-2" in res.data.read_depth
    store.close()


def test_headings_to_toc_preserves_paragraph_metadata():
    toc = dr._headings_to_toc(
        [
            {
                "title": "Chapter 1",
                "location": "Chapter 1",
                "paragraphs": 3,
                "para_range": "1-3",
            }
        ]
    )
    assert toc == [
        {
            "heading": "Chapter 1",
            "location": "Chapter 1",
            "paragraphs": 3,
            "para_range": "1-3",
        }
    ]


def test_bound_deep_read_payload_bounds_huge_coverage_and_keeps_core(project):
    from rai.provenance import pipeline_summary_provenance

    payload = dr.DeepReadPayload(
        target="book",
        target_kind="library",
        summary="summary",
        claims=[dr.DeepReadClaim(claim="claim", location_resolves=True)],
        coverage={
            "mode": "search_hits",
            "section": "S" * 5_000,
            "requested": "Q" * 5_000,
            "hits": ["h" * 5_000] * 100,
            "sections": ["x" * 5_000] * 100,
            "selected": ["s" * 5_000] * 100,
            "failed_sections": ["f" * 5_000] * 100,
            "unmatched_location": "u" * 5_000,
        },
        caveats=["c" * 5_000] * 50,
    )
    warnings: list[str] = []
    provenance = pipeline_summary_provenance(stage="reading", source_key="k")
    bounded = dr._bound_deep_read_payload(payload, warnings, provenance=provenance)
    assert (
        tool_result_bytes(
            ToolResult(provenance=provenance, data=bounded, warnings=warnings)
        )
        <= dr.MAX_TOOL_OUTPUT_BYTES
    )
    assert len(bounded.coverage["section"].encode("utf-8")) <= 300
    assert len(bounded.coverage["hits"]) <= 20
    assert len(bounded.coverage["sections"]) <= 20
    assert len(bounded.coverage["unmatched_location"].encode("utf-8")) <= 300
    assert bounded.coverage["hits_truncated"] is True
    assert bounded.summary == "summary" and len(bounded.claims) == 1


def test_candidate_targeted_location_omits_toc_and_reports_partial_failures(
    project, monkeypatch
):
    CommitmentsStore(project).add_candidate(
        {
            "title": "Study Paper",
            "url_or_doi": "10.1234/study",
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "profile",
            "access": "open",
            "verdict": "read sections",
        },
        status="shortlisted",
    )

    def fake_read_candidate(proj, ref, max_tokens=None):
        return {
            "candidate_id": "cand-study",
            "metadata": {"title": "Study Paper"},
            "doi": "10.1234/study",
            "url": "",
            "in_library": None,
            "read_depth": "profile",
            "table_of_contents": [
                {"heading": "Study A", "tokens": 100},
                {"heading": "Study B", "tokens": 100},
            ],
            "opening_section": "Opening fallback.",
            "closing_section": "",
        }

    def fake_read_section(proj, cid, heading, max_tokens=20000):
        if heading == "Study B":
            return {"error": "section unavailable"}
        return {"candidate_id": cid, "heading": heading, "text": "Study A text."}

    users: list[str] = []

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        users.append(user)
        return {
            "summary": "s",
            "claims": [],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr.cand, "read_candidate", fake_read_candidate)
    monkeypatch.setattr(dr.cand, "read_candidate_section", fake_read_section)
    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="C1",
        location_or_section="Study",
        question="anything",
    )
    assert res.data.coverage["mode"] == "candidate_sections"
    assert res.data.coverage["sections"] == ["Study A"]
    assert res.data.coverage["failed_sections"] == ["Study B"]
    assert res.data.coverage["truncated"] is True
    assert res.data.coverage["location_matched"] is True
    assert "unmatched_location" not in res.data.coverage
    assert res.data.table_of_contents == [] and res.data.table_of_contents_total == 0
    assert "Candidate table of contents:" not in users[-1]
    assert "Section: Study A" in users[-1]
    assert "failed sections: Study B" in users[-1]

    toc_read = dr.deep_read(
        project,
        target="C1",
        location_or_section="toc",
        question="anything",
    )
    assert toc_read.data.table_of_contents
    assert "Candidate table of contents:" in users[-1]


def test_deep_read_next_location_round_trips_or_falls_back_to_seq(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:next', 'N', 'next')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        [
            (source_id, seq, "paragraph", "Chapter 1", f"One {seq}.", 2, seq + 1)
            for seq in range(5)
        ]
        + [(source_id, 5, "paragraph", "Chapter 2", "Two.", 3, 1)],
    )
    store.conn.commit()
    label = dr._deep_read_next_location(store, source_id, "seq:1-3", 3)
    assert label == "Chapter 1, paras 2-4"
    assert dr.locate(store, source_id, label).span == (1, 3)
    cross = dr._deep_read_next_location(store, source_id, "seq:3-5", 5)
    assert cross == "seq:3-5"
    store.close()


def test_claim_evidence_verified_checks_supplied_excerpt(
    project, fake_ollama, monkeypatch
):
    _book(project)
    seen: list[str] = []

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        seen.append(user)
        return {
            "summary": "s",
            "claims": [
                {
                    "claim": "exact",
                    "evidence": "ratings determine",
                    "location": "Chapter Two",
                },
                {
                    "claim": "not exact",
                    "evidence": "not in this supplied excerpt",
                    "location": "Chapter Two",
                },
                {
                    "claim": "real elsewhere",
                    "evidence": (
                        "Deactivation without appeal is the central disciplinary tool."
                    ),
                    "location": "Chapter Three",
                },
                {
                    "claim": "normalized",
                    "evidence": "  CUSTOMER   RATINGS determine ",
                    "location": "Chapter Two",
                },
                {
                    "claim": "section marker",
                    "evidence": "Section: Chapter Two",
                    "location": "Chapter Two",
                },
                {
                    "claim": "location marker",
                    "evidence": "Chapter Two, para 1",
                    "location": "Chapter Two",
                },
                {"claim": "empty", "evidence": "", "location": "Chapter Two"},
                {"claim": "spaces", "evidence": "   ", "location": "Chapter Two"},
                {"claim": "null", "evidence": None, "location": "Chapter Two"},
            ],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="book2024",
        location_or_section="Chapter Two",
        question="ratings",
    )
    by_claim = {c.claim: c for c in res.data.claims}
    assert by_claim["exact"].location_resolves is True
    assert by_claim["exact"].evidence_verified is True
    assert by_claim["not exact"].location_resolves is True
    assert by_claim["not exact"].evidence_verified is False
    assert by_claim["real elsewhere"].location_resolves is True
    assert by_claim["real elsewhere"].evidence_verified is False
    assert by_claim["normalized"].evidence_verified is True
    for name in (
        "section marker",
        "location marker",
        "empty",
        "spaces",
        "null",
    ):
        assert by_claim[name].evidence_verified is False
    warning = res.provenance.warning or ""
    assert "verified=True are rai-verified source wording" in warning
    assert "model's reading" in warning
    assert "matches the supplied excerpt verbatim" in warning
    assert "unverified model commentary" in warning
    # A candidate claim's evidence is checked against the inspected excerpt only.
    CommitmentsStore(project).add_candidate(
        {
            "title": "Excerpt Check",
            "url_or_doi": "10.1234/excerpt-check",
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "profile",
            "access": "open",
            "verdict": "read",
        },
        status="shortlisted",
    )

    def fake_read_candidate(proj, ref, max_tokens=None):
        return {
            "candidate_id": "cand-exc",
            "metadata": {"title": "Excerpt Check"},
            "doi": "10.1234/excerpt-check",
            "url": "",
            "in_library": None,
            "read_depth": "profile",
            "table_of_contents": [{"heading": "Methods"}],
            "opening_section": "Original passage wording.",
            "closing_section": "",
        }

    def fake_read_section(*_args, **_kwargs):
        return {"heading": "Methods", "text": "Original passage wording."}

    def cand_chat(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [
                {
                    "claim": "exact",
                    "evidence": "Original passage wording",
                    "location": "Methods",
                },
                {
                    "claim": "not exact",
                    "evidence": "Stated elsewhere",
                    "location": "Methods",
                },
                {
                    "claim": "marker",
                    "evidence": "Section: Methods",
                    "location": "Methods",
                },
                {"claim": "separator", "evidence": "---", "location": "Methods"},
                {
                    "claim": "normalized",
                    "evidence": "ORIGINAL   PASSAGE   WORDING",
                    "location": "Methods",
                },
                {"claim": "null", "evidence": None, "location": "Methods"},
            ],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr.cand, "read_candidate", fake_read_candidate)
    monkeypatch.setattr(dr.cand, "read_candidate_section", fake_read_section)
    monkeypatch.setattr(dr, "chat_json", cand_chat)
    cand = dr.deep_read(
        project, target="C1", location_or_section="Methods", question="anything"
    )
    by_claim = {c.claim: c for c in cand.data.claims}
    assert by_claim["exact"].location_resolves is False
    assert by_claim["exact"].evidence_verified is True
    assert by_claim["not exact"].evidence_verified is False
    assert by_claim["normalized"].evidence_verified is True
    for name in ("marker", "separator", "null"):
        assert by_claim[name].evidence_verified is False
    warning = cand.provenance.warning or ""
    assert "UNVERIFIED external material" in warning
    assert "reading model's reading" in warning
    assert "location_resolves=False" in warning
    assert "inspected excerpt" in warning
    assert "unverified model commentary" in warning


def test_claim_null_evidence_is_not_stringified_into_a_match(project, monkeypatch):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:nullsrc', 'N', 'nullsrc')"
    )
    source_id = cur.lastrowid
    store.conn.execute(
        "INSERT INTO blocks(source_id, seq, kind, text, para) "
        "VALUES(?, 0, 'paragraph', 'None of the above.', 1)",
        (source_id,),
    )
    store.conn.commit()

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": None,
            "claims": [
                {"claim": "null evidence", "evidence": None, "location": "seq:0"}
            ],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(project, target="nullsrc", location_or_section="seq:0")
    assert res.data.summary == ""
    claim = res.data.claims[0]
    assert claim.evidence == ""
    assert claim.evidence_verified is False
    store.close()


def test_claim_evidence_outside_truncated_excerpt_is_not_verified(
    project, fake_ollama, monkeypatch
):
    _book(project)
    project.limits.unit_max_tokens = 1

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [
                {
                    "claim": "tail",
                    "evidence": "Some further discussion follows",
                    "location": "Chapter Two",
                }
            ],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="book2024",
        location_or_section="Chapter Two",
        question="ratings",
    )
    assert res.data.coverage["truncated"] is True
    assert res.data.claims[0].evidence_verified is False


def test_unit_claims_verify_against_raw_unit_text_not_markers(
    project, fake_ollama, monkeypatch
):
    _book(project)

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "reading",
            "claims": [
                {
                    "claim": "raw",
                    "evidence": "Customer ratings determine",
                    "location": "",
                },
                {"claim": "marker", "evidence": "para 2", "location": ""},
            ],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="book2024",
        question="customer ratings determine shifts",
    )
    raw_claims = [c for c in res.data.claims if c.claim == "raw"]
    marker_claims = [c for c in res.data.claims if c.claim == "marker"]
    assert raw_claims and any(c.evidence_verified for c in raw_claims)
    assert marker_claims and all(not c.evidence_verified for c in marker_claims)


def test_claim_evidence_clipped_tail_of_first_block_is_not_verified(
    project, monkeypatch
):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:clipclaim', 'C', 'clipclaim')"
    )
    source_id = cur.lastrowid
    store.conn.execute(
        "INSERT INTO blocks(source_id, seq, kind, text, para) "
        "VALUES(?, 0, 'paragraph', ?, 1)",
        (source_id, "prefix " + "x" * 2_000 + " secret tail"),
    )
    store.conn.commit()

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [
                {
                    "claim": "tail",
                    "evidence": "secret tail",
                    "location": "seq:0",
                }
            ],
            "passages": [
                {
                    "location": "seq:0",
                    "quote": "secret tail",
                    "relevance": "hidden tail",
                }
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    project.limits.unit_max_tokens = 1
    res = dr.deep_read(project, target="clipclaim", location_or_section="seq:0")
    assert res.data.coverage["truncated"] is True
    assert res.data.claims[0].evidence_verified is False
    assert res.data.passages == []
    assert any("clip-consumed excerpt block" in w for w in res.warnings)
    store.close()


def test_candidate_claim_evidence_cannot_stitch_two_excerpts(project, monkeypatch):
    CommitmentsStore(project).add_candidate(
        {
            "title": "Two Parts",
            "url_or_doi": "10.1234/two-parts",
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "profile",
            "access": "open",
            "verdict": "read",
        },
        status="shortlisted",
    )

    def fake_read_candidate(proj, ref, max_tokens=None):
        return {
            "candidate_id": "cand-two",
            "metadata": {"title": "Two Parts"},
            "doi": "10.1234/two-parts",
            "url": "",
            "in_library": None,
            "read_depth": "profile",
            "table_of_contents": [
                {"heading": "Study A", "tokens": 10},
                {"heading": "Study B", "tokens": 10},
            ],
            "opening_section": "",
            "closing_section": "",
        }

    def fake_read_section(proj, cid, heading, max_tokens=20000):
        text = "Alpha ends" if heading == "Study A" else "Beta starts"
        return {"candidate_id": cid, "heading": heading, "text": text}

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [
                {
                    "claim": "within",
                    "evidence": "Alpha ends",
                    "location": "Study A",
                },
                {
                    "claim": "stitched",
                    "evidence": "ends Beta",
                    "location": "Study A",
                },
            ],
            "passages": [],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr.cand, "read_candidate", fake_read_candidate)
    monkeypatch.setattr(dr.cand, "read_candidate_section", fake_read_section)
    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project, target="C1", location_or_section="Study", question="anything"
    )
    by_claim = {c.claim: c for c in res.data.claims}
    assert by_claim["within"].evidence_verified is True
    assert by_claim["stitched"].evidence_verified is False


def test_deep_read_passage_only_filters_caps_and_builds_next(
    project, fake_ollama, monkeypatch
):
    _book(project)
    seen: dict[str, object] = {}

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        seen["system"] = system
        seen["user"] = user
        seen["schema"] = schema
        return {
            "passages": [
                {
                    "location": "",
                    "quote": CHAPTERS[2][1],
                    "relevance": "ratings",
                },
                {
                    "location": "",
                    "quote": "Some further discussion follows here",
                    "relevance": "more",
                },
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="book2024",
        location_or_section="Chapter Two",
        question="ratings",
        passage_only=True,
        max_passages=1,
    )
    assert "extraction sub-routine" in str(seen["system"])
    assert "Table of contents:" not in str(seen["user"])
    assert "Summarize" not in str(seen["user"])
    assert res.data.summary == "" and res.data.claims == []
    assert len(res.data.passages) == 1
    assert res.data.passages[0].verified is True
    assert res.data.passages_truncated == 1
    assert "passage_only=True" in res.data.next
    assert "location_or_section='para " in res.data.next
    assert "max_passages=1" in res.data.next
    assert res.data.table_of_contents == [] and res.data.table_of_contents_total == 0


def test_bound_payload_sorts_groups_and_preserves_truncated_count(project):
    from rai.provenance import pipeline_summary_provenance

    payload = dr.DeepReadPayload(
        target="book",
        target_kind="library",
        passages=[
            dr.DeepReadPassage(
                location="p. 10",
                quote="b",
                verified=True,
                block_seq=10,
                block_end_seq=12,
            ),
            dr.DeepReadPassage(
                location="p. 5", quote="a", verified=True, block_seq=5, block_end_seq=5
            ),
            dr.DeepReadPassage(
                location="p. 10",
                quote="c",
                verified=True,
                block_seq=10,
                block_end_seq=10,
            ),
        ],
    )
    warnings: list[str] = []
    provenance = pipeline_summary_provenance(stage="reading", source_key="k")
    bounded = dr._bound_deep_read_payload(
        payload,
        warnings,
        provenance=provenance,
        max_passages=2,
        continuation_fn=lambda p: "exact-next",
    )
    assert [p.block_seq for p in bounded.passages] == [5]
    assert bounded.passages_truncated == 2
    assert bounded.next == "exact-next"
    assert any("see next" in w for w in warnings)
    assert bounded.passages[0].quote == "a"


def test_continuation_uses_last_group_end_and_falls_back_for_heading_only(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:cont', 'C', 'cont')"
    )
    sid = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text) "
        "VALUES(?,?,?,?,?)",
        [(sid, seq, "paragraph", "Chapter 1", f"t{seq}") for seq in range(21)],
    )
    store.conn.commit()
    payload = dr.DeepReadPayload(
        target="cont",
        target_kind="library",
        passages=[
            dr.DeepReadPassage(
                location="Chapter 1",
                quote="a",
                verified=True,
                block_seq=5,
                block_end_seq=7,
            ),
            dr.DeepReadPassage(
                location="Chapter 1",
                quote="b",
                verified=True,
                block_seq=5,
                block_end_seq=5,
            ),
        ],
        passages_truncated=1,
    )
    cont = dr._make_continuation_fn(
        store,
        sid,
        target="cont",
        query="",
        question="q",
        requested_end_seq=20,
        resume_seq=None,
        passage_only=True,
        max_passages=4,
    )
    nxt = cont(payload)
    assert "seq:8-20" in nxt
    assert "passage_only=True" in nxt and "max_passages=4" in nxt

    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:head', 'H', 'head')"
    )
    hid = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        [
            (hid, 0, "heading", "Chapter 1", "Chapter 1", 1, None),
            (hid, 1, "paragraph", "Chapter 1", "body", 1, 1),
        ],
    )
    store.conn.commit()
    # seq:0-0 is only the heading; returning 'Chapter 1' would widen the span.
    assert dr._deep_read_next_location(store, hid, "seq:0-0", 0) == "seq:0-0"
    store.close()


def test_broad_passage_only_skips_toc_and_whitespace_means_broad(
    project, fake_ollama, monkeypatch
):
    _book(project)

    def fail_toc(*_args, **_kwargs):
        raise AssertionError("broad passage_only should not fetch TOC")

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "passages": [
                {
                    "location": "",
                    "quote": CHAPTERS[3][1],
                    "relevance": "deactivation",
                }
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "_toc", fail_toc)
    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="book2024",
        location_or_section="   ",
        question="deactivation",
        passage_only=True,
    )
    assert not res.data.error
    assert res.data.table_of_contents == []
    assert res.data.passages and res.data.summary == ""


def _passage_source(project, *, key, count, heading="Chapter 1", chapter=2):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES(?, ?, ?)",
        (key, "P", key),
    )
    source_id = cur.lastrowid
    rows = [
        (
            source_id,
            seq,
            "paragraph",
            heading,
            f"Sentence number {seq + 1} is here.",
            chapter,
            seq + 1,
        )
        for seq in range(count)
    ]
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        rows,
    )
    store.conn.commit()
    return store, source_id


def test_deep_read_synthesis_cap_ignores_max_passages_and_passage_filters(
    project, monkeypatch
):
    assert dr._effective_max_passages(False, 0) == 8
    assert dr._effective_max_passages(False, 50) == 8
    assert dr._effective_max_passages(True, -5) == 30
    assert dr._effective_max_passages(True, 0) == 30
    assert dr._effective_max_passages(True, 1) == 1
    assert dr._effective_max_passages(True, 1_000) == 100

    store, _source_id = _passage_source(project, key="tenpassages", count=10)

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [],
            "passages": [
                {
                    "location": f"Chapter 1, para {i + 1}",
                    "quote": f"Sentence number {i + 1} is here.",
                    "relevance": "r",
                }
                for i in range(10)
            ]
            + [
                {
                    "location": "",
                    "quote": "not in the source",
                    "relevance": "bad",
                },
                {"location": "Chapter 1, para 1", "quote": "", "relevance": "empty"},
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    synthesis = dr.deep_read(
        project,
        target="tenpassages",
        location_or_section="Chapter 1",
        question="sentences",
        max_passages=50,
    )
    assert len(synthesis.data.passages) == 8
    assert synthesis.data.passages_truncated == 3
    assert synthesis.data.next

    selected = dr.deep_read(
        project,
        target="tenpassages",
        location_or_section="Chapter 1",
        question="sentences",
        passage_only=True,
        max_passages=2,
    )
    assert selected.data.summary == "" and selected.data.claims == []
    assert len(selected.data.passages) == 2
    assert all(p.verified and p.quote for p in selected.data.passages)
    assert selected.data.passages_truncated == 8
    assert (
        "passage_only=True" in selected.data.next
        and "max_passages=2" in selected.data.next
    )
    store.close()


def test_deep_read_explicit_repeated_quote_stays_in_requested_range(
    project, monkeypatch
):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:repeat', 'R', 'repeat')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        [
            (
                source_id,
                0,
                "paragraph",
                "Chapter 2",
                "A refrain repeated here. Other chapter wording.",
                2,
                1,
            ),
            (source_id, 1, "paragraph", "Chapter 3", "A refrain repeated here.", 3, 1),
        ],
    )
    store.conn.commit()

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [],
            "passages": [
                {
                    "location": "",
                    "quote": "A refrain repeated here.",
                    "relevance": "inside range",
                },
                {
                    "location": "",
                    "quote": "Other chapter wording.",
                    "relevance": "outside range",
                },
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="repeat",
        location_or_section="Chapter 3",
        question="refrain",
    )
    assert len(res.data.passages) == 1
    assert res.data.passages[0].block_seq == 1
    assert any("not found in the requested range" in w for w in res.warnings)
    store.close()


def test_deep_read_candidate_and_broad_passage_only_semantics(
    project, fake_ollama, monkeypatch
):
    # Candidate passage_only filters/caps verified passages and has prose next.
    CommitmentsStore(project).add_candidate(
        {
            "title": "Passage Candidate",
            "url_or_doi": "10.1234/passage-candidate",
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "profile",
            "access": "open",
            "verdict": "read",
        },
        status="shortlisted",
    )

    def fake_read_candidate(proj, ref, max_tokens=None):
        return {
            "candidate_id": "cand-pass",
            "metadata": {"title": "Passage Candidate"},
            "doi": "10.1234/passage-candidate",
            "url": "",
            "in_library": None,
            "read_depth": "profile",
            "table_of_contents": [{"heading": "Methods"}],
            "opening_section": "",
            "closing_section": "",
        }

    def fake_read_section(proj, cid, heading, max_tokens=20000):
        return {
            "candidate_id": cid,
            "heading": heading,
            "text": "First exact quote. Second exact quote.",
        }

    def cand_chat(proj, system, user, schema, *, stage="reading"):
        return {
            "passages": [
                {
                    "location": "Methods",
                    "quote": "First exact quote",
                    "relevance": "one",
                },
                {
                    "location": "Methods",
                    "quote": "Second exact quote",
                    "relevance": "two",
                },
                {
                    "location": "Methods",
                    "quote": "invented quote",
                    "relevance": "bad",
                },
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr.cand, "read_candidate", fake_read_candidate)
    monkeypatch.setattr(dr.cand, "read_candidate_section", fake_read_section)
    monkeypatch.setattr(dr, "chat_json", cand_chat)
    cand = dr.deep_read(
        project,
        target="C1",
        location_or_section="Methods",
        question="quotes",
        passage_only=True,
        max_passages=1,
    )
    assert cand.data.summary == "" and cand.data.claims == []
    assert cand.data.table_of_contents == [] and cand.data.table_of_contents_total == 0
    assert len(cand.data.passages) == 1
    assert cand.data.passages_truncated == 1
    assert cand.data.next and "deep_read(" not in cand.data.next

    # Broad unit passage_only applies a global cap and keeps skipped_units.
    _book(project, deep_read_max_units=2)
    reader = Reader()
    monkeypatch.setattr(dr, "chat_json", reader)
    broad = dr.deep_read(
        project,
        target="book2024",
        question="How does deactivation and customer ratings work?",
        passage_only=True,
        max_passages=1,
    )
    assert broad.data.summary == "" and broad.data.claims == []
    assert (
        broad.data.table_of_contents == [] and broad.data.table_of_contents_total == 0
    )
    assert len(broad.data.passages) == 1
    assert broad.data.passages_truncated == 1
    assert broad.data.skipped_units
    assert "location_or_section" in broad.data.next


def test_bound_payload_preserves_preselected_truncation_and_groups(project):
    from rai.provenance import pipeline_summary_provenance

    payload = dr.DeepReadPayload(
        target="book",
        target_kind="library",
        passages=[
            dr.DeepReadPassage(location="p. 1", quote="a", block_seq=1),
            dr.DeepReadPassage(location="p. 1", quote="b", block_seq=1),
        ],
        passages_truncated=5,
    )
    warnings: list[str] = []
    provenance = pipeline_summary_provenance(stage="reading", source_key="k")
    bounded = dr._bound_deep_read_payload(payload, warnings, provenance=provenance)
    assert len(bounded.passages) == 2
    assert bounded.passages_truncated == 5

    payload = dr.DeepReadPayload(
        target="book",
        target_kind="library",
        passages=[
            dr.DeepReadPassage(
                location="p. 1",
                quote="q" * 8_000,
                block_seq=group,
                block_end_seq=group,
            )
            for group in (1, 2, 3)
            for _ in range(2)
        ],
    )
    warnings = []
    bounded = dr._bound_deep_read_payload(payload, warnings, provenance=provenance)
    assert (
        tool_result_bytes(
            ToolResult(provenance=provenance, data=bounded, warnings=warnings)
        )
        <= dr.MAX_TOOL_OUTPUT_BYTES
    )
    kept_seqs = [p.block_seq for p in bounded.passages]
    assert kept_seqs and kept_seqs.count(1) in {0, 2}
    assert kept_seqs.count(2) in {0, 2}
    assert kept_seqs.count(3) in {0, 2}
    assert bounded.passages_truncated == 6 - len(bounded.passages)


def test_bound_payload_final_safety_keeps_continuation_within_budget(project):
    from rai.provenance import pipeline_summary_provenance

    payload = dr.DeepReadPayload(
        target="book",
        target_kind="library",
        attempts=[{"detail": "x" * 40_000}],
        passages=[
            dr.DeepReadPassage(location="p. 1", quote="a", block_seq=1),
            dr.DeepReadPassage(location="p. 2", quote="b", block_seq=2),
        ],
    )
    warnings: list[str] = []
    provenance = pipeline_summary_provenance(stage="reading", source_key="k")
    next_text = "deep_read(target='book', location_or_section='seq:2-999')" + "x" * 900
    bounded = dr._bound_deep_read_payload(
        payload,
        warnings,
        provenance=provenance,
        continuation_fn=lambda payload: next_text,
    )
    assert (
        tool_result_bytes(
            ToolResult(provenance=provenance, data=bounded, warnings=warnings)
        )
        <= dr.MAX_TOOL_OUTPUT_BYTES
    )
    assert bounded.passages_truncated >= 0


def test_passage_only_continuation_does_not_skip_group_inside_multiblock_quote(
    project, monkeypatch
):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:overlap', 'O', 'overlap')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        [
            (source_id, 0, "paragraph", "Chapter 1", "Alpha beta.", 2, 1),
            (source_id, 1, "paragraph", "Chapter 1", "Gamma delta.", 2, 2),
            (source_id, 2, "paragraph", "Chapter 1", "Epsilon.", 2, 3),
        ],
    )
    store.conn.commit()

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "passages": [
                {
                    "location": "Chapter 1, paras 1-2",
                    "quote": "Alpha beta. Gamma delta.",
                    "relevance": "spanning",
                },
                {
                    "location": "Chapter 1, para 2",
                    "quote": "Gamma delta.",
                    "relevance": "inside span",
                },
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project,
        target="overlap",
        location_or_section="Chapter 1",
        question="delta",
        passage_only=True,
        max_passages=1,
    )
    assert len(res.data.passages) == 1
    assert res.data.passages_truncated == 1
    assert "Chapter 1, paras 2-3" in res.data.next
    assert "para 3" not in res.data.next.split("location_or_section=")[-1]
    store.close()


def test_truncated_explicit_read_restricts_quotes_to_shown_blocks(project, monkeypatch):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:shownspan', 'S', 'shownspan')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        [
            (source_id, 0, "paragraph", "Chapter 1", "Visible text.", 2, 1),
            (
                source_id,
                1,
                "paragraph",
                "Chapter 1",
                "Unread tail phrase.",
                2,
                2,
            ),
        ],
    )
    store.conn.commit()

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [],
            "passages": [
                {
                    "location": "Chapter 1, para 1",
                    "quote": "Visible text",
                    "relevance": "shown",
                },
                {
                    "location": "Chapter 1, para 2",
                    "quote": "Unread tail phrase",
                    "relevance": "not shown",
                },
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    project.limits.unit_max_tokens = 1
    res = dr.deep_read(
        project,
        target="shownspan",
        location_or_section="Chapter 1",
        question="phrase",
    )
    assert res.data.coverage["truncated"] is True
    assert len(res.data.passages) == 1
    assert res.data.passages[0].quote == "Visible text"
    assert any("not found in the requested range" in w for w in res.warnings)
    store.close()


def test_toc_and_passage_truncation_next_prefers_passages(project):
    from rai.provenance import pipeline_summary_provenance

    payload = dr.DeepReadPayload(
        target="book",
        target_kind="library",
        table_of_contents=[{"heading": "Chapter 1", "location": "Chapter 1"}],
        table_of_contents_truncated=True,
        passages=[
            dr.DeepReadPassage(location="p. 1", quote="q", block_seq=seq)
            for seq in range(10)
        ],
    )
    warnings: list[str] = []
    provenance = pipeline_summary_provenance(stage="reading", source_key="k")
    bounded = dr._bound_deep_read_payload(payload, warnings, provenance=provenance)
    assert len(bounded.passages) == 8
    assert bounded.passages_truncated == 2
    assert "remaining passages" in bounded.next
    assert "rest of the outline" not in bounded.next
    assert any("table of contents was shortened" in w for w in warnings)
    assert any("Returned 8 of 10 passages" in w for w in warnings)


def test_clipped_passage_filter_keeps_cross_block_quote_and_location_only():
    passages = [
        dr.DeepReadPassage(location="seq:1", quote="starts more", verified=True),
        dr.DeepReadPassage(location="seq:1", quote="", verified=False),
        dr.DeepReadPassage(location="seq:0", quote="hidden tail", verified=True),
    ]
    warnings: list[str] = []
    kept = dr._filter_clipped_passages(
        passages, ("Beta starts", "more words"), warnings
    )
    assert [p.quote for p in kept] == ["starts more", ""]
    assert any("clip-consumed excerpt block" in w for w in warnings)


def test_clipped_first_block_library_read_keeps_cross_block_quote(project, monkeypatch):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:clipex', 'C', 'clipex')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        [
            (source_id, 1, "paragraph", "Chapter 1", "Beta starts.", 2, 1),
            (source_id, 2, "paragraph", "Chapter 1", "more words.", 2, 2),
        ],
    )
    store.conn.commit()
    context = dr._GatheredContext(
        text="[Section: Chapter 1]\nBeta starts.\n\nmore words.",
        depth="location:Chapter 1",
        warnings=[],
        coverage={"mode": "location", "section": "Chapter 1"},
        evidence_parts=("Beta starts.", "more words."),
        clip_consumed_first_block=True,
        shown_span=(1, 2),
        requested_start_seq=1,
        requested_end_seq=2,
    )
    monkeypatch.setattr(dr, "_gather_library_context", lambda *a, **k: context)

    def fake_chat_json(proj, system, user, schema, *, stage="reading"):
        return {
            "summary": "s",
            "claims": [],
            "passages": [
                {
                    "location": "Chapter 1",
                    "quote": "Beta starts. more words.",
                    "relevance": "cross-block",
                },
                {
                    "location": "Chapter 1",
                    "quote": "",
                    "relevance": "location only",
                },
            ],
            "caveats": [],
            "further_reading": [],
        }

    monkeypatch.setattr(dr, "chat_json", fake_chat_json)
    res = dr.deep_read(
        project, target="clipex", location_or_section="Chapter 1", question="q"
    )
    assert [p.quote for p in res.data.passages] == [
        "Beta starts. more words.",
        "",
    ]
    store.close()


def test_digest_reading_populates_block_end_seq_for_multiblock_quote(
    project, monkeypatch
):
    store = Store(project)
    try:
        cur = store.conn.execute(
            "INSERT INTO sources(key, title, cite_key) VALUES('local:mb', 'MB', 'mb')"
        )
        sid = cur.lastrowid
        store.conn.executemany(
            "INSERT INTO blocks(source_id, seq, kind, heading_path, text, page_index, "
            "para) VALUES(?,?,?,?,?,?,?)",
            [
                (sid, 0, "paragraph", "Chapter 1", "First sentence starts here.", 1, 1),
                (sid, 1, "paragraph", "Chapter 1", "Second sentence ends here.", 1, 2),
                (sid, 2, "paragraph", "Chapter 1", "Third paragraph follows.", 1, 3),
            ],
        )
        store.conn.commit()
        monkeypatch.setattr(
            dr,
            "chat_json",
            lambda *a, **k: {
                "passages": [
                    {
                        "location": "Chapter 1",
                        "quote": (
                            "First sentence starts here. Second sentence ends here."
                        ),
                        "relevance": "spans two blocks",
                    },
                    {
                        "location": "Chapter 1",
                        "quote": "Third paragraph follows.",
                        "relevance": "next block",
                    },
                ],
                "caveats": [],
                "further_reading": [],
            },
        )
        res = dr.deep_read(
            project,
            target="mb",
            location_or_section="Chapter 1",
            question="q",
            passage_only=True,
            max_passages=1,
        )
        assert len(res.data.passages) == 1
        assert res.data.passages[0].block_seq == 0
        assert res.data.passages[0].block_end_seq == 1
        assert res.data.next is not None
        assert "location_or_section='para 3'" in res.data.next
    finally:
        store.close()


def test_deep_read_units_rejects_quote_from_another_unit(project, monkeypatch):
    store = Store(project)
    try:
        cur = store.conn.execute(
            "INSERT INTO sources(key, title, cite_key) "
            "VALUES('local:units', 'Units', 'units')"
        )
        sid = cur.lastrowid
        store.conn.executemany(
            "INSERT INTO blocks(source_id, seq, kind, heading_path, text, page_index, "
            "para) VALUES(?,?,?,?,?,?,?)",
            [
                (sid, 0, "paragraph", "Chapter 1", "Alpha inside unit one.", 1, 1),
                (sid, 1, "paragraph", "Chapter 2", "Omega outside unit one.", 2, 1),
            ],
        )
        store.conn.commit()
        source = store.source("units")
        unit_blocks = store.blocks(sid, 0, 0)
        chosen = [
            {
                "n": 0,
                "unit": {
                    "title": "Chapter 1",
                    "loc_label": "p. 1",
                    "first_block": 0,
                    "last_block": 0,
                    "blocks": unit_blocks,
                },
            }
        ]
        monkeypatch.setattr(
            dr,
            "chat_json",
            lambda *a, **k: {
                "summary": "s",
                "claims": [],
                "passages": [
                    {
                        "location": "p. 1",
                        "quote": "Alpha inside unit one.",
                        "relevance": "in unit",
                    },
                    {
                        "location": "p. 2",
                        "quote": "Omega outside unit one.",
                        "relevance": "from unit two",
                    },
                ],
                "caveats": [],
                "further_reading": [],
            },
        )
        res = dr._deep_read_units(
            project, store, source, "units", "q", chosen, [], total=2, warnings=[]
        )
        assert [p.quote for p in res.data.passages] == ["Alpha inside unit one."]
        assert any("not found in the requested range" in w for w in res.warnings)
    finally:
        store.close()


def test_deep_read_single_block_source_opens_at_seq_zero(
    project, fake_ollama, monkeypatch
):
    note = project.sources_local_dir / "tiny.md"
    note.write_text("A single concise paragraph about autonomy.", encoding="utf-8")
    (project.sources_local_dir / "tiny.md.yaml").write_text(
        "title: Tiny\nauthors: [A. Author]\nyear: 2025\ncite_key: tiny2025\n",
        encoding="utf-8",
    )
    ingest_local(project, say=lambda _: None)

    monkeypatch.setattr(dr, "search", lambda *a, **k: [])
    monkeypatch.setattr(
        dr,
        "chat_json",
        lambda *a, **k: {
            "summary": "Short note on autonomy.",
            "claims": [],
            "passages": [
                {
                    "location": "para 1",
                    "quote": "A single concise paragraph about autonomy.",
                    "relevance": "Only block in the source.",
                }
            ],
            "caveats": [],
            "further_reading": [],
        },
    )
    res = dr.deep_read(project, target="tiny2025", question="What does it say?")
    assert res.data.coverage["mode"] == "opening"
    assert len(res.data.passages) == 1
    assert "autonomy" in res.data.passages[0].quote
