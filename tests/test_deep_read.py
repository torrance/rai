"""Tests for internal bounded deep_read (library sources & external candidates)."""

from __future__ import annotations

import json

import anyio

import rai.deep_read as dr
from rai.ingest import ingest_local
from rai.memory import CommitmentsStore
from rai.provenance import EpistemicStatus, Origin, VoiceOwner
from rai.server import make_server

from .conftest import SAMPLE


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

    def fake_chat_json(proj, system, user, schema, *, think=True, stage="reading"):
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
    assert '<epistemic_boundary>' in seen["system"]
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
    CommitmentsStore(project).propose_candidate(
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
        }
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

    def fake_chat_json(proj, system, user, schema, *, think=True, stage="reading"):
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

    def fake_chat_json(proj, system, user, schema, *, think=True, stage="reading"):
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

    def fake_chat_json(proj, system, user, schema, *, think=True, stage="reading"):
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


def test_deep_read_with_nothing_to_read_does_not_claim_source_voice(
    project, fake_ollama, monkeypatch
):
    _ingest_sample(project)
    monkeypatch.setattr(
        dr, "_gather_library_context", lambda *a, **k: ("", "none", [], [])
    )
    res = dr.deep_read(project, target="writer2024", question="Anything?")
    assert res.data.error
    assert res.provenance.origin == Origin.PIPELINE_SUMMARY
    assert res.provenance.voice != VoiceOwner.SOURCE_AUTHOR
