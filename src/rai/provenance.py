"""Typed provenance boundary and serialization envelopes.

Every piece of text, record, or tool payload crossing into a prompt or MCP tool
response carries explicit provenance metadata answering three distinct
questions:
  1. Origin: where did this come from?
  2. Epistemic status: is it authoritative writer state, a verified verbatim
     quote, a lossy pipeline orientation summary, or unverified agent memory?
  3. Voice: whose voice/judgement does this text represent?
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from html import escape
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Origin(StrEnum):
    WRITER_PROSE = "writer_prose"
    WRITER_RECORD = "writer_record"
    PRIMARY_SOURCE_EXCERPT = "primary_source_excerpt"
    PIPELINE_SUMMARY = "pipeline_summary"
    AGENT_MEMORY = "agent_memory"
    EXTERNAL_CANDIDATE = "external_candidate"
    PROJECT_SPEC = "project_spec"
    HARNESS = "harness"
    CONVERSATION_HISTORY = "conversation_history"
    HISTORY_DIGEST = "history_digest"


class EpistemicStatus(StrEnum):
    AUTHORITATIVE = "authoritative"
    VERIFIED_QUOTE = "verified_quote"
    UNVERIFIED = "unverified"
    ORIENTATION_ONLY = "orientation_only"
    SYNTHESIS = "synthesis"
    HISTORICAL = "historical"


class VoiceOwner(StrEnum):
    WRITER = "writer"
    SOURCE_AUTHOR = "source_author"
    PIPELINE_MODEL = "pipeline_model"
    RESEARCH_AGENT = "research_agent"
    EXTERNAL = "external"
    MIXED = "mixed"


class Author(StrEnum):
    """Who actually wrote a durable record (as opposed to who recorded it)."""

    WRITER = "writer"
    PEER = "peer"
    CRITIC = "critic"
    AGENT = "agent"  # an agent, unknown which (none was named)
    PIPELINE = "pipeline"  # a pipeline stage; the stage goes in model_stage
    HARNESS = "harness"  # deterministic rai text


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    origin: Origin
    epistemic_status: EpistemicStatus
    voice: VoiceOwner
    source_key: str | None = None
    model_stage: str | None = None
    verified_at: str | None = None
    warning: str | None = None

    def xml_attrs(self) -> dict[str, str]:
        attrs: dict[str, str] = {
            "origin": self.origin.value,
            "epistemic_status": self.epistemic_status.value,
            "voice": self.voice.value,
        }
        if self.source_key:
            attrs["source_key"] = self.source_key
        if self.model_stage:
            attrs["model_stage"] = self.model_stage
        if self.verified_at:
            attrs["verified_at"] = self.verified_at
        if self.warning:
            attrs["warning"] = self.warning
        return attrs


class SourceCitation(BaseModel):
    """A structured primary-source citation tied to an immutable source_key."""

    model_config = ConfigDict(extra="forbid")

    source_key: str
    cite_key: str = ""
    quote: str = ""
    loc: str = ""
    verified: bool = False
    match_note: str = ""


class ToolResult[T](BaseModel):
    """Enforced serialization boundary for structured data returned to agents."""

    model_config = ConfigDict(extra="forbid")

    provenance: Provenance
    data: T
    warnings: list[str] = Field(default_factory=list)

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    def to_xml_envelope(self, tag: str = "tool_result", **extra_attrs: str) -> str:
        attrs = {**self.provenance.xml_attrs(), **extra_attrs}
        body_parts: list[str] = []
        if self.warnings:
            warnings_xml = "\n".join(
                f"  <warning>{escape(w)}</warning>" for w in self.warnings
            )
            body_parts.append(f"<warnings>\n{warnings_xml}\n</warnings>")
        payload_json = (
            self.data.model_dump_json(indent=2)
            if isinstance(self.data, BaseModel)
            else __import__("json").dumps(self.data, indent=2, ensure_ascii=False)
        )
        body_parts.append(payload_json)
        return render_xml_block(tag, "\n".join(body_parts), **attrs)


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def render_xml_block(
    tag: str,
    content: str,
    *,
    provenance: Provenance | None = None,
    **attrs: Any,
) -> str:
    """Wrap ``content`` in an XML element with escaped attributes."""
    merged: dict[str, str] = {}
    if provenance is not None:
        merged.update(provenance.xml_attrs())
    for k, v in attrs.items():
        if v is not None and v != "":
            merged[k] = str(v)
    attr_str = "".join(f' {k}="{escape(v, quote=True)}"' for k, v in merged.items())
    inner = content.strip("\n")
    if not inner:
        return f"<{tag}{attr_str} />"
    return f"<{tag}{attr_str}>\n{inner}\n</{tag}>"


# Maintainer note (agents do not read this file): the agent-facing wording lives
# in templates/project/AGENTS.md ("Say it like this"). Keep the two consistent.
# Strings here are addressed to nobody, so they never say "you" or "your".

# Written into rendered map files.
CORPUS_MAP_PROVENANCE = (
    "Generated by rai's corpus-map builder from source cards and summaries. "
    "This is a model's reading of the writer's library. It is not the "
    "writer's own map of the field, and it is not a record of the writer's "
    "knowledge. The overview, themes, debates, coverage ratings, lineage and "
    "gaps are the summarising model's assessments. Only \"What is in the "
    "library\" is a factual inventory. Coverage ratings are a model's "
    "assessment of the library's contents, not a record of what the writer "
    "has read. Reading status is recorded separately in the ledger."
)

MANUSCRIPT_MAP_PROVENANCE = (
    "Generated by rai from chapter notes. This is a model's reading of the "
    "writer's drafts, not the writer's own account of them. The argument "
    "line, file summaries, glossary meanings, promises and overlaps are the "
    "model's paraphrases. Glossary meanings are written by the model: the "
    "chapter notes record only where each term appears. Check anything that "
    "matters against the draft itself."
)

CHAPTER_NOTE_PROVENANCE = (
    "A model's summary of this draft file. It is not the writer's own words. "
    "Check it against the draft before relying on it."
)

# Used in the briefing. Warnings are XML attributes: no apostrophes.
BRIEF_DRAFT_MAP_WARNING = (
    "A model summary of the drafts. Orientation only. The writer did not "
    "write this summary, and it is not what the writer knows."
)
BRIEF_LIBRARY_WARNING = (
    "A model reading of the library. Orientation only. It is not a map the "
    "writer made and not a record of what the writer knows."
)
# Element content: apostrophes are fine.
BRIEF_COVERAGE_PREFIX = (
    "Model estimate of the library's contents. It does not record what the "
    "writer has read: "
)
BRIEF_THEMES_PREFIX = "Theme names assigned by the model (orientation only): "
BRIEF_DRAFT_MAP_LEAD = "Model summaries of each draft file (orientation only):"


def writer_record_provenance(*, source_key: str | None = None) -> Provenance:
    return Provenance(
        origin=Origin.WRITER_RECORD,
        epistemic_status=EpistemicStatus.AUTHORITATIVE,
        voice=VoiceOwner.WRITER,
        source_key=source_key,
    )


def writer_prose_provenance() -> Provenance:
    return Provenance(
        origin=Origin.WRITER_PROSE,
        epistemic_status=EpistemicStatus.AUTHORITATIVE,
        voice=VoiceOwner.WRITER,
    )


def primary_excerpt_provenance(
    *,
    source_key: str | None = None,
    verified: bool = True,
) -> Provenance:
    return Provenance(
        origin=Origin.PRIMARY_SOURCE_EXCERPT,
        epistemic_status=(
            EpistemicStatus.VERIFIED_QUOTE if verified else EpistemicStatus.UNVERIFIED
        ),
        voice=VoiceOwner.SOURCE_AUTHOR,
        source_key=source_key,
        verified_at=utc_now() if verified else None,
    )


def pipeline_summary_provenance(
    *,
    stage: str = "summarising",
    source_key: str | None = None,
    warning: str | None = (
        "Lossy machine orientation summary generated by a pipeline model, "
        "not the writer's words or a substitute for primary passages."
    ),
) -> Provenance:
    return Provenance(
        origin=Origin.PIPELINE_SUMMARY,
        epistemic_status=EpistemicStatus.ORIENTATION_ONLY,
        voice=VoiceOwner.PIPELINE_MODEL,
        source_key=source_key,
        model_stage=stage,
        warning=warning,
    )


def agent_memory_provenance(
    *,
    epistemic_status: EpistemicStatus = EpistemicStatus.SYNTHESIS,
    source_key: str | None = None,
    warning: str | None = None,
) -> Provenance:
    """An AI agent's words, such as the Critic's objections."""
    return Provenance(
        origin=Origin.AGENT_MEMORY,
        epistemic_status=epistemic_status,
        voice=VoiceOwner.RESEARCH_AGENT,
        source_key=source_key,
        warning=warning,
    )


def history_provenance() -> Provenance:
    return Provenance(
        origin=Origin.CONVERSATION_HISTORY,
        epistemic_status=EpistemicStatus.HISTORICAL,
        voice=VoiceOwner.MIXED,
        warning=(
            "Earlier conversations. Each item says who said it and when. The "
            "writer's words show what they thought then; agents' words are "
            "suggestions that may be wrong. Neither proves anything about a source."
        ),
    )


def digest_provenance() -> Provenance:
    return Provenance(
        origin=Origin.HISTORY_DIGEST,
        epistemic_status=EpistemicStatus.ORIENTATION_ONLY,
        voice=VoiceOwner.PIPELINE_MODEL,
        model_stage="summarising",
        warning="A model's summary of a session: an index, not a record.",
    )


def provenance_for(
    author: str,
    *,
    confirmed_by_writer: bool,
    stage: str | None = None,
    source_key: str | None = None,
) -> Provenance:
    """Provenance of a record, derived from who authored it.

    A record is the writer's only if the writer authored it and confirmed it.
    Where a record happens to be stored, or which function wrote it, says
    nothing about whose words it holds.
    """
    if author == Author.WRITER and confirmed_by_writer:
        return writer_record_provenance(source_key=source_key)
    if author == Author.PIPELINE:
        return pipeline_summary_provenance(
            stage=stage or "pipeline", source_key=source_key
        )
    if confirmed_by_writer:
        # The writer looked at an agent's text and agreed with it. That is an
        # endorsement, not authorship: it is still the agent's synthesis.
        return agent_memory_provenance(
            source_key=source_key,
            warning="Agent synthesis, reviewed by the writer",
        )
    return agent_memory_provenance(source_key=source_key)


def candidate_provenance(*, warning: str | None = None) -> Provenance:
    return Provenance(
        origin=Origin.EXTERNAL_CANDIDATE,
        epistemic_status=EpistemicStatus.UNVERIFIED,
        voice=VoiceOwner.EXTERNAL,
        warning=warning
        or (
            "External discovery record not yet in the writer's library; "
            "treat bibliographic metadata and abstract as unverified until ingested."
        ),
    )
