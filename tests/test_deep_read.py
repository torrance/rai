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
    by_claim = {c.claim: c.location_ok for c in res.data.claims}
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
    monkeypatch.setattr(dr, "_gather_library_context", lambda *a, **k: ("", "none", []))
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
    # Claims whose location resolves come first.
    assert data.claims[0].location_ok and not data.claims[-1].location_ok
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
    assert "Table of contents:" in reader.users[0]
    assert res.data.read_depth.startswith("location:")
    assert not res.data.skipped_units
    assert not any("No card yet" in w for w in res.warnings)
    assert res.data.table_of_contents
    assert any(h["heading"] == "Chapter Two" for h in res.data.table_of_contents)
    assert res.data.table_of_contents_total >= len(res.data.table_of_contents)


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
