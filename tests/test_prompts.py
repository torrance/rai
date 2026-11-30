"""Tests for the Context-First Prompt Contract and XML ContextCompiler."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from rai.brief import ContextCompiler, build_brief
from rai.config import PROMPT_DIR, PROMPT_VERSION
from rai.tending import TendOperation, TendPlan, save_pending_tend_plan

EXPECTED_PROMPTS = {
    "card_unit",
    "card_combine",
    "card_merge",
    "card_relevance",
    "chapter_note",
    "corpus_theme",
    "corpus_map",
    "deep_read",
    "manuscript_map",
    "tend_plan",
}


def test_prompt_version_is_bumped():
    assert PROMPT_VERSION == "5"


def test_every_prompt_follows_context_first_contract():
    found = {p.stem for p in PROMPT_DIR.glob("*.md")}
    assert found == EXPECTED_PROMPTS
    for path in sorted(PROMPT_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        assert "<pipeline_context>" in text and "</pipeline_context>" in text, path.name
        assert "<domain_glossary>" in text and "</domain_glossary>" in text, path.name
        assert "<epistemic_boundary>" in text and "</epistemic_boundary>" in text, (
            path.name
        )


def test_context_compiler_produces_well_formed_xml_with_pending_tend(project):
    save_pending_tend_plan(
        project,
        TendPlan(
            plan_id="TP1",
            trigger="wrap",
            operations=[
                TendOperation(
                    op_id="op1",
                    action="create_node",
                    rationale="Capture emerging debate.",
                    title="Market power vs exchange",
                    abstract="Core distinction.",
                )
            ],
        ),
    )
    xml_text = build_brief(project)
    root = ET.fromstring(xml_text)
    assert root.tag == "session_briefing"
    children = {child.tag: child for child in root}
    assert {
        "how_to_read",
        "writer_thesis",
        "draft_map",
        "library_inventory",
        "writer_reading_log",
        "state",
        "working_memory",
        "pending_tend_plan",
        "where_to_look",
    }.issubset(children)
    assert children["writer_thesis"].attrib["origin"] == "writer_prose"
    assert children["draft_map"].attrib["origin"] == "pipeline_summary"
    assert (
        children["library_inventory"].attrib["epistemic_status"] == "orientation_only"
    )
    assert children["writer_reading_log"].attrib["voice"] == "writer"
    assert children["pending_tend_plan"].attrib["count"] == "1"
    assert ContextCompiler(project).compile() == xml_text
