"""Tests for the Context-First Prompt Contract and XML ContextCompiler."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET

from rai import llm
from rai.brief import ContextCompiler, build_brief
from rai.config import PROMPT_DIR, PROMPT_VERSION
from rai.tending import TendOperation, TendPlan, save_pending_tend_plan

EXPECTED_PROMPTS = {
    "card_unit",
    "card_unit_primary",
    "card_combine",
    "card_merge",
    "card_relevance",
    "chapter_note",
    "corpus_theme",
    "corpus_map",
    "deep_read",
    "manuscript_map",
    "tend_plan",
    "wrap_recover",
}


def test_every_artefact_prompt_exists_and_none_is_forgotten():
    named = {name for names in llm.ARTEFACT_PROMPTS.values() for name in names}
    assert named <= EXPECTED_PROMPTS
    # Prompts no stored artefact is built from: editing them invalidates nothing.
    assert EXPECTED_PROMPTS - named == {"deep_read", "tend_plan", "wrap_recover"}


def test_legacy_table_covers_every_artefact_that_existed_then():
    assert set(llm.LEGACY_PROMPT_VERSIONS) == {PROMPT_VERSION}
    legacy = set(llm.LEGACY_PROMPT_VERSIONS[PROMPT_VERSION])
    # Primary-source cards did not exist: anything built before them is stale.
    assert set(llm.ARTEFACT_PROMPTS) - legacy == {"unit_primary", "card_primary"}
    assert legacy <= set(llm.ARTEFACT_PROMPTS)


def test_prompt_version_depends_only_on_the_named_prompts(tmp_path, monkeypatch):
    copy = tmp_path / "prompts"
    shutil.copytree(PROMPT_DIR, copy)
    monkeypatch.setattr(llm, "PROMPT_DIR", copy)
    before = {kind: llm.artefact_prompt_version(kind) for kind in llm.ARTEFACT_PROMPTS}
    assert all(v.startswith(f"{PROMPT_VERSION}:") for v in before.values())

    with (copy / "tend_plan.md").open("a", encoding="utf-8") as fh:
        fh.write("\nA tuning edit.\n")
    assert {k: llm.artefact_prompt_version(k) for k in before} == before

    with (copy / "card_merge.md").open("a", encoding="utf-8") as fh:
        fh.write("\nA tuning edit.\n")
    after = {k: llm.artefact_prompt_version(k) for k in before}
    assert {k for k in before if after[k] != before[k]} == {"card", "card_primary"}


def test_prompt_current_accepts_legacy_only_while_prompts_are_unchanged(
    tmp_path, monkeypatch
):
    copy = tmp_path / "prompts"
    shutil.copytree(PROMPT_DIR, copy)
    monkeypatch.setattr(llm, "PROMPT_DIR", copy)
    monkeypatch.setattr(
        llm,
        "LEGACY_PROMPT_VERSIONS",
        {"5": {k: llm.artefact_prompt_version(k) for k in llm.ARTEFACT_PROMPTS}},
    )
    assert llm.prompt_current("5", "card")
    assert not llm.prompt_current(None, "card")
    assert not llm.prompt_current("old", "card")
    assert llm.prompt_current(llm.artefact_prompt_version("card"), "card")

    (copy / "card_unit.md").write_text("changed\n", encoding="utf-8")
    assert not llm.prompt_current("5", "card")
    assert not llm.prompt_current("5", "unit")
    assert llm.prompt_current("5", "project_note")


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
    project.project_md.write_text(
        "# T\n\n## Thesis\nPlatforms are less flexible than claimed.\n"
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


def test_prompt_glossaries_only_name_things_the_stage_handles():
    internal = (
        "CommitmentsStore",
        "KnowledgeStore",
        "KnowledgeNode",
        "Plane 1",
        "Plane 2",
        "TendPlan",
        "[models]",
        "ruiz2021platform",
    )
    stages = ("chapter_note", "tend_plan", "deep_read", "corpus_map", "corpus_theme")
    for name in stages:
        text = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
        for word in internal:
            assert word not in text, (name, word)


def test_a_library_read_before_the_optional_fields_is_not_re_read():
    # What a project built at 4e95988 stored: the old global version.
    for kind in ("unit", "card"):
        assert llm.prompt_current(PROMPT_VERSION, kind), kind
    assert llm.prompt_current("5:49afbdd85a", "unit")
    assert llm.prompt_current("5:79d6fb2019", "card")
    # Substantive changes, and artefacts that did not exist, do rebuild.
    rebuilt = ("project_note", "corpus_map", "chapter", "unit_primary", "card_primary")
    for kind in rebuilt:
        assert not llm.prompt_current(PROMPT_VERSION, kind), kind
    assert not llm.prompt_current("5:something-else", "unit")
    # The rule: compatible versions are only ever listed for what was read.
    assert set(llm.COMPATIBLE_PROMPT_VERSIONS) == {"unit", "card"}
    assert llm.artefact_prompt_version("unit") not in {"5:49afbdd85a"}  # it did change


def test_the_tending_prompt_gives_one_rule_about_citations():
    text = (PROMPT_DIR / "tend_plan.md").read_text(encoding="utf-8")
    # One rule, not two that overlap: the planner writes no citations at all.
    assert "Do not write citations or quotations at all" in text
    assert "Cite only" not in text


def test_bumping_the_global_version_rebuilds_even_what_is_compatible(monkeypatch):
    # Today: a library read at 4e95988 is accepted.
    assert llm.prompt_current("5:49afbdd85a", "unit")
    assert llm.prompt_current("5", "card")
    assert llm.prompt_current("5:79d6fb2019", "card")

    # Bump the lever: nothing built under version 5 is current any more, however
    # compatible its prompts were, and nothing is accepted through the legacy table.
    monkeypatch.setattr(llm, "PROMPT_VERSION", "6")
    assert not llm.prompt_current("5:49afbdd85a", "unit")
    assert not llm.prompt_current("5:79d6fb2019", "card")
    assert not llm.prompt_current("5", "card")
    assert not llm.prompt_current("5", "unit")
    assert not llm.prompt_current("5", "project_note")
    # What is built after the bump is current, and compatible versions of the new
    # global version would be honoured.
    assert llm.prompt_current(llm.artefact_prompt_version("unit"), "unit")
    assert llm.artefact_prompt_version("unit").startswith("6:")
    monkeypatch.setitem(
        llm.COMPATIBLE_PROMPT_VERSIONS, "unit", {"6:abc", "5:49afbdd85a"}
    )
    assert llm.prompt_current("6:abc", "unit")
    assert not llm.prompt_current("5:49afbdd85a", "unit")
