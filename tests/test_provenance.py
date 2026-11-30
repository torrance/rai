"""Tests for the typed provenance envelope and XML serialization boundary."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from rai.provenance import (
    EpistemicStatus,
    Origin,
    Provenance,
    SourceCitation,
    ToolResult,
    VoiceOwner,
    agent_memory_provenance,
    candidate_provenance,
    pipeline_summary_provenance,
    primary_excerpt_provenance,
    render_xml_block,
    writer_prose_provenance,
    writer_record_provenance,
)


def test_provenance_forbids_unknown_fields():
    with pytest.raises(ValidationError):
        Provenance(
            origin=Origin.WRITER_RECORD,
            epistemic_status=EpistemicStatus.AUTHORITATIVE,
            voice=VoiceOwner.WRITER,
            bogus="nope",  # type: ignore[call-arg]
        )


def test_provenance_factories_produce_distinct_boundaries():
    writer = writer_prose_provenance()
    assert writer.origin == Origin.WRITER_PROSE
    assert writer.epistemic_status == EpistemicStatus.AUTHORITATIVE
    assert writer.voice == VoiceOwner.WRITER

    record = writer_record_provenance(source_key="zotero:ABC")
    assert record.origin == Origin.WRITER_RECORD
    assert record.source_key == "zotero:ABC"

    summary = pipeline_summary_provenance(stage="summarising", source_key="zotero:ABC")
    assert summary.origin == Origin.PIPELINE_SUMMARY
    assert summary.epistemic_status == EpistemicStatus.ORIENTATION_ONLY
    assert summary.voice == VoiceOwner.PIPELINE_MODEL
    assert summary.model_stage == "summarising"
    assert summary.warning

    excerpt = primary_excerpt_provenance(source_key="zotero:ABC", verified=True)
    assert excerpt.epistemic_status == EpistemicStatus.VERIFIED_QUOTE
    assert excerpt.voice == VoiceOwner.SOURCE_AUTHOR
    assert excerpt.verified_at is not None

    mem = agent_memory_provenance()
    assert mem.origin == Origin.AGENT_MEMORY
    assert mem.voice == VoiceOwner.RESEARCH_AGENT

    cand = candidate_provenance()
    assert cand.origin == Origin.EXTERNAL_CANDIDATE
    assert cand.epistemic_status == EpistemicStatus.UNVERIFIED
    assert cand.voice == VoiceOwner.EXTERNAL


def test_tool_result_serializes_json_and_xml_envelope():
    cit = SourceCitation(
        source_key="zotero:K1",
        cite_key="weber1922",
        quote="Exact quote here.",
        loc="p. 14",
        verified=True,
    )
    res = ToolResult(
        provenance=primary_excerpt_provenance(source_key="zotero:K1", verified=True),
        data={"citation": cit.model_dump()},
        warnings=["check edition page numbering"],
    )
    as_json = json.loads(res.to_json())
    assert as_json["provenance"]["origin"] == "primary_source_excerpt"
    assert as_json["provenance"]["epistemic_status"] == "verified_quote"
    assert as_json["data"]["citation"]["source_key"] == "zotero:K1"

    xml = res.to_xml_envelope(tag="deep_read_result", cite_key="weber1922")
    assert 'origin="primary_source_excerpt"' in xml
    assert 'epistemic_status="verified_quote"' in xml
    assert 'voice="source_author"' in xml
    assert 'cite_key="weber1922"' in xml
    assert "<warning>check edition page numbering</warning>" in xml
    assert "</deep_read_result>" in xml


def test_render_xml_block_escapes_attributes():
    block = render_xml_block(
        "note",
        "Line 1\nLine 2",
        provenance=pipeline_summary_provenance(),
        title='A "quoted" & <special> title',
    )
    assert 'origin="pipeline_summary"' in block
    assert 'title="A &quot;quoted&quot; &amp; &lt;special&gt; title"' in block
    assert "Line 1\nLine 2" in block
