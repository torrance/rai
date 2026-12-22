"""Tests for the Context-First Prompt Contract and XML ContextCompiler."""

from __future__ import annotations

import json
import re
import shutil
import xml.etree.ElementTree as ET

from rai import brief as brief_module
from rai import llm, manuscript
from rai.brief import BUDGET_TOKENS, ContextCompiler, build_brief
from rai.config import PROMPT_DIR, PROMPT_VERSION, estimate_tokens
from rai.provenance import (
    BRIEF_COVERAGE_PREFIX,
    BRIEF_LIBRARY_WARNING,
    BRIEF_THEMES_PREFIX,
)

EXPECTED_PROMPTS = {
    "card_unit",
    "card_unit_primary",
    "card_combine",
    "card_merge",
    "card_relevance",
    "corpus_theme",
    "corpus_map",
    "deep_read",
    "deep_read_passages",
    "history_digest",
}


def test_every_artefact_prompt_exists_and_none_is_forgotten():
    named = {name for names in llm.ARTEFACT_PROMPTS.values() for name in names}
    assert named <= EXPECTED_PROMPTS
    # Prompts no stored artefact is built from: editing them invalidates nothing.
    assert EXPECTED_PROMPTS - named == {"deep_read", "deep_read_passages"}


def test_prompt_version_depends_only_on_the_named_prompts(tmp_path, monkeypatch):
    copy = tmp_path / "prompts"
    shutil.copytree(PROMPT_DIR, copy)
    monkeypatch.setattr(llm, "PROMPT_DIR", copy)
    before = {kind: llm.artefact_prompt_version(kind) for kind in llm.ARTEFACT_PROMPTS}
    assert all(v.startswith(f"{PROMPT_VERSION}:") for v in before.values())

    with (copy / "card_merge.md").open("a", encoding="utf-8") as fh:
        fh.write("\nA tuning edit.\n")
    after = {k: llm.artefact_prompt_version(k) for k in before}
    assert {k for k in before if after[k] != before[k]} == {"card", "card_primary"}


def test_every_prompt_follows_context_first_contract():
    found = {p.stem for p in PROMPT_DIR.glob("*.md")}
    assert found == EXPECTED_PROMPTS
    for path in sorted(PROMPT_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        assert "<pipeline_context>" in text and "</pipeline_context>" in text, path.name
        assert "<domain_glossary>" in text and "</domain_glossary>" in text, path.name
        if path.stem == "history_digest":
            # Its Section 4.1 text states the boundaries under <rules>.
            continue
        assert "<epistemic_boundary>" in text and "</epistemic_boundary>" in text, (
            path.name
        )


def test_context_compiler_produces_well_formed_xml(project):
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
        "where_to_look",
    }.issubset(children)
    assert children["writer_thesis"].attrib["origin"] == "writer_prose"
    assert children["draft_map"].attrib["origin"] == "harness"
    assert "warning" not in children["draft_map"].attrib
    assert "voice" not in children["draft_map"].attrib
    assert children["library_inventory"].attrib["origin"] == "harness"
    assert "epistemic_status" not in children["library_inventory"].attrib
    assert "voice" not in children["library_inventory"].attrib
    assert children["writer_reading_log"].attrib["voice"] == "writer"
    assert ContextCompiler(project).compile() == xml_text


def _mapped_project(project) -> None:
    project.project_md.write_text("# T\n\n## Thesis\nPlatforms are less flexible.\n")
    project.corpus_dir.mkdir(parents=True, exist_ok=True)
    project.drafts_dir.mkdir(parents=True, exist_ok=True)
    (project.corpus_dir / "map.json").write_text(
        json.dumps(
            {
                "inventory": "2 sources: 2 books.",
                "n_cards": 2,
                "overview": "The library is strong on one question.",
                "themes": [{"name": "Theme A"}],
                "debates": [],
                "coverage": [],
                "lineage": [],
                "gaps": [],
            }
        )
    )
    draft = project.drafts_dir / "intro.md"
    draft.write_text("# Intro\n\nA paragraph.\n")
    manuscript.build_manuscript(project, say=lambda _: None)


def test_brief_labels_model_prose_and_harness_separately(project):
    _mapped_project(project)
    text = build_brief(project)
    root = ET.fromstring(text)
    children = {child.tag: child for child in root}
    draft = children["draft_map"]
    library = children["library_inventory"]
    assert draft.attrib["origin"] == "harness"
    assert "warning" not in draft.attrib
    assert "Deterministic draft index" in (draft.text or "")
    assert library.attrib["origin"] == "pipeline_summary"
    assert library.attrib["epistemic_status"] == "orientation_only"
    assert library.attrib["warning"] == BRIEF_LIBRARY_WARNING
    inventory = next(child for child in library if child.tag == "inventory")
    assert inventory.attrib["origin"] == "harness"
    coverage = next(child for child in library if child.tag == "coverage_assessment")
    themes = next(child for child in library if child.tag == "themes")
    assert "origin" not in coverage.attrib and "warning" not in coverage.attrib
    assert "origin" not in themes.attrib and "warning" not in themes.attrib
    assert BRIEF_COVERAGE_PREFIX in (coverage.text or "")
    assert BRIEF_THEMES_PREFIX in (themes.text or "")
    assert text.count("warning=") == 1
    assert "Lossy machine orientation summary" not in text


def test_brief_labels_unmapped_drafts_as_harness(project):
    project.drafts_dir.mkdir(parents=True, exist_ok=True)
    project.drafts_dir.joinpath("intro.md").write_text("# Intro\n\nText.\n")
    root = ET.fromstring(build_brief(project))
    draft = next(child for child in root if child.tag == "draft_map")
    assert draft.attrib["origin"] == "harness"
    assert "warning" not in draft.attrib


def test_draft_map_stays_harness_when_shrunk(project, monkeypatch):
    _mapped_project(project)
    monkeypatch.setattr(brief_module, "BUDGET_TOKENS", 1)
    root = ET.fromstring(build_brief(project))
    draft = next(child for child in root if child.tag == "draft_map")
    assert draft.attrib["origin"] == "harness"
    assert "warning" not in draft.attrib
    assert '(more in read_notes("draft_index"))' in (draft.text or "")
    assert not [child for child in draft if child.tag == "draft"]


def test_brief_labels_an_inventory_only_map_as_harness(project):
    project.corpus_dir.mkdir(parents=True, exist_ok=True)
    (project.corpus_dir / "map.json").write_text(
        json.dumps(
            {
                "inventory": "2 sources: 2 books.",
                "n_cards": 2,
                "overview": "",
                "themes": [],
                "debates": [],
                "coverage": [],
                "lineage": [],
                "gaps": [],
            }
        )
    )
    root = ET.fromstring(build_brief(project))
    library = next(child for child in root if child.tag == "library_inventory")
    assert library.attrib["origin"] == "harness"
    assert "warning" not in library.attrib
    assert "epistemic_status" not in library.attrib
    assert "voice" not in library.attrib
    inventory = next(child for child in library if child.tag == "inventory")
    assert "origin" not in inventory.attrib


def test_brief_carries_today_and_stays_stable_within_a_day(project, monkeypatch):
    monkeypatch.setattr(brief_module, "_today", lambda: "2026-01-02")
    text = build_brief(project)
    root = ET.fromstring(text)
    assert root.attrib["today"] == "2026-01-02"
    assert ContextCompiler(project).compile() == text


def test_brief_budget_and_provenance_constants_stay_small(project):
    _mapped_project(project)
    text = build_brief(project)
    assert estimate_tokens(text) <= BUDGET_TOKENS
    constants = (
        BRIEF_LIBRARY_WARNING,
        BRIEF_COVERAGE_PREFIX,
        BRIEF_THEMES_PREFIX,
    )
    # All brief additions measured ~159 tokens, against the 160-token allowance.
    # The constants alone sum well under the bound; attribute names add the rest.
    assert sum(estimate_tokens(value) for value in constants) <= 110


def test_brief_provenance_constants_never_address_the_reader():
    from rai import provenance

    for name in dir(provenance):
        if name.endswith(("_PROVENANCE", "_WARNING", "_PREFIX", "_LEAD")):
            value = getattr(provenance, name)
            assert not re.search(r"\byou(?:r|rs|rself)?\b", value, re.I), name


def test_prompt_glossaries_only_name_things_the_stage_handles():
    internal = (
        "CommitmentsStore",
        "Plane 1",
        "Plane 2",
        "TendPlan",
        "[models]",
        "ruiz2021platform",
    )
    stages = ("deep_read", "deep_read_passages", "corpus_map", "corpus_theme")
    for name in stages:
        text = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
        for word in internal:
            assert word not in text, (name, word)


def test_an_artefact_is_current_only_at_its_exact_prompt_version(monkeypatch):
    version = llm.artefact_prompt_version("unit")
    assert llm.prompt_current(version, "unit")
    assert not llm.prompt_current(None, "unit")
    assert not llm.prompt_current("5", "unit")
    assert not llm.prompt_current(llm.artefact_prompt_version("card"), "unit")
    # Bumping the global version makes everything built before it stale.
    monkeypatch.setattr(llm, "PROMPT_VERSION", "99")
    assert not llm.prompt_current(version, "unit")
    assert llm.prompt_current(llm.artefact_prompt_version("unit"), "unit")


def test_card_unit_prompts_only_advertise_single_block_markers():
    for name in ("card_unit", "card_unit_primary"):
        text = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
        assert "seq:N" in text and "seq:12" in text
        assert "seq:A-B" not in text and "seq:12-15" not in text


def test_brief_project_notes_xml_valid_and_shrinks_under_budget(project, monkeypatch):
    project.project_md.write_text(
        "# T\n\n"
        "## Thesis\nPlatforms are less flexible.\n\n"
        "## Active focus (current phase)\n" + ("focus word " * 300) + "\n",
        encoding="utf-8",
    )
    normal = ET.fromstring(build_brief(project))
    notes = next(child for child in normal if child.tag == "project_notes")
    assert notes.attrib["origin"] == "writer_prose"
    assert "## Active focus (current phase)" in (notes.text or "")

    monkeypatch.setattr(brief_module, "BUDGET_TOKENS", 1)
    shrunk_root = ET.fromstring(build_brief(project))
    shrunk_notes = next(child for child in shrunk_root if child.tag == "project_notes")
    body = (shrunk_notes.text or "").strip()
    assert len(body) <= 600
    assert body.endswith("…")
