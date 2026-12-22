"""The briefing's general content."""

from __future__ import annotations

from typer.testing import CliRunner

from rai.brief import build_brief
from rai.cli import app
from rai.memory import CommitmentsStore

runner = CliRunner()


def test_cli_show_is_not_clipped(project, monkeypatch):
    import rai.cli as cli_module

    huge = "\n".join(f"line {n}" for n in range(5_000))
    monkeypatch.setattr(cli_module, "read_notes", lambda *a, **k: huge)
    result = runner.invoke(app, ["--project", str(project.root), "show", "decisions"])
    assert result.exit_code == 0
    assert huge in result.output


def test_the_template_thesis_is_not_presented_as_the_writers(project):
    text = build_brief(project)
    assert "has no thesis yet (it still has the template text)" in text
    assert "One paragraph: what you intend to argue" not in text
    project.project_md.write_text("# T\n\n## Thesis\nRiders are not free.\n")
    text = build_brief(project)
    assert "Riders are not free." in text
    import re as _re

    assert _re.search(r'<writer_thesis [^>]*origin="writer_prose"', text)


def test_a_rebuild_with_no_change_is_byte_identical(project):
    CommitmentsStore(project).record_decision("Keep the Weber comparison")
    assert build_brief(project) == build_brief(project)


def test_the_briefing_lists_every_open_question_with_its_id(project):
    project.project_md.write_text(
        "# T\n\n## Thesis\nT.\n\n## Open questions\n"
        "- [q-autonomy] How free are riders?\n- Who is deactivated?\n"
    )
    text = build_brief(project)
    assert '<question id="q-autonomy">\nHow free are riders?\n</question>' in text
    assert '<question id="Q2">\nWho is deactivated?\n</question>' in text
    assert "<open_questions " in text and 'origin="writer_prose"' in text


def test_unresolved_objections_come_first_when_the_draft_has_changed(project):
    cs = CommitmentsStore(project)
    (project.drafts_dir / "a.md").write_text("# A\n\nOne.\n")
    (project.drafts_dir / "b.md").write_text("# B\n\nTwo.\n")
    cs.raise_objections("drafts/a.md", [{"paras": "1", "summary": "Quiet one"}])
    cs.raise_objections("drafts/b.md", [{"paras": "1", "summary": "Loud one"}])
    cs.raise_objections("drafts/a.md", [{"paras": "2", "summary": "Dismissed one"}])
    cs.resolve_objection("O3", "dismissed")
    (project.drafts_dir / "b.md").write_text("# B\n\nTwo, changed.\n")
    text = build_brief(project)
    assert "<unresolved_objections " in text
    assert text.index("Loud one") < text.index("Quiet one")
    assert "Dismissed one" not in text
    assert 'draft_changed="yes"' in text


def test_the_brief_says_its_long_warning_once_not_on_every_block(project):
    text = build_brief(project)
    assert text.count("Lossy machine orientation summary") == 0
    assert text.count("warning=") == 0
    assert text.count('<how_to_read origin="harness">') == 1


def test_rai_open_rebuilds_the_briefing_and_reports_what_changed(
    project, monkeypatch, tmp_path
):
    import rai.cli as cli

    monkeypatch.chdir(tmp_path)
    started: list = []
    monkeypatch.setattr(cli, "_opencode_info", lambda: (True, 2, "2.0.0"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/opencode")
    monkeypatch.setattr(cli.os, "execv", lambda binary, args: started.append(binary))
    spawned: list[bool] = []

    def fake_spawn(spawn_project):
        # The freeze must already have happened when the background job starts.
        spawned.append(
            spawn_project.brief_frozen_path.read_text()
            == spawn_project.brief_path.read_text()
        )

    monkeypatch.setattr("rai.history_digest.spawn_background", fake_spawn)
    project.brief_path.parent.mkdir(parents=True, exist_ok=True)
    project.brief_path.write_text("STALE BRIEF")
    project.brief_frozen_path.write_text("STALE FROZEN")
    out = runner.invoke(app, ["--project", str(project.root), "open"])
    assert out.exit_code == 0 and started == ["/bin/opencode"]
    assert "<session_briefing" in project.brief_path.read_text()
    assert project.brief_frozen_path.read_text() == project.brief_path.read_text()
    assert spawned == [True]
    assert "No earlier session in the history." in out.output


def test_build_brief_seeds_frozen_once_without_overwriting(project):
    assert not project.brief_frozen_path.exists()
    first = build_brief(project)
    assert project.brief_frozen_path.read_text(encoding="utf-8") == first

    project.brief_frozen_path.write_text("FROZEN SNAPSHOT", encoding="utf-8")
    CommitmentsStore(project).record_decision(
        "Keep the Weber comparison.", agent="peer"
    )
    live = build_brief(project)
    assert "Keep the Weber comparison." in live
    assert project.brief_frozen_path.read_text(encoding="utf-8") == "FROZEN SNAPSHOT"


def test_build_brief_freeze_overwrites_stale_snapshot(project):
    live = build_brief(project)
    project.brief_frozen_path.write_text("STALE", encoding="utf-8")
    out = build_brief(project, freeze=True)
    assert out == live
    assert project.brief_frozen_path.read_text(encoding="utf-8") == live


def test_brief_excludes_writer_notes_from_reading_progress_denominator(
    project, fake_ollama
):
    from rai.ingest import ingest_local
    from rai.status import compute

    (project.sources_local_dir / "book.md").write_text("# Book\n\nBody.\n")
    (project.sources_local_dir / "book.md.yaml").write_text(
        "cite_key: book2024\nrole: primary\n"
    )
    (project.sources_local_dir / "notes.md").write_text("# Notes\n\nDraft thoughts.\n")
    (project.sources_local_dir / "notes.md.yaml").write_text(
        "cite_key: notes2024\nrole: writer_notes\n"
    )
    ingest_local(project, say=lambda _: None)

    status = compute(project)
    assert status.sources == 2
    assert status.writer_notes == 1
    assert status.literature_sources == 1

    CommitmentsStore(project).set_reading_status("book2024", "read")
    text = build_brief(project)
    assert "2 sources indexed." in text
    assert "Writer only: 1 of 1 read or studied" in text


def test_cli_brief_only_freezes_when_requested(project):
    build_brief(project)
    project.brief_frozen_path.write_text("FROZEN", encoding="utf-8")
    CommitmentsStore(project).record_decision("New decision after open.", agent="peer")

    r1 = runner.invoke(app, ["--project", str(project.root), "brief"])
    assert r1.exit_code == 0, r1.output
    assert "Wrote .rai/brief.md" in r1.output
    assert "brief-frozen.md" not in r1.output
    assert "New decision after open." in project.brief_path.read_text(encoding="utf-8")
    assert project.brief_frozen_path.read_text(encoding="utf-8") == "FROZEN"

    r2 = runner.invoke(app, ["--project", str(project.root), "brief", "--freeze"])
    assert r2.exit_code == 0, r2.output
    assert "Wrote .rai/brief.md and .rai/brief-frozen.md" in r2.output
    assert project.brief_frozen_path.read_text(
        encoding="utf-8"
    ) == project.brief_path.read_text(encoding="utf-8")


def test_server_after_record_leaves_frozen_snapshot_untouched(project):
    from rai.server import _after_record

    build_brief(project)
    project.brief_frozen_path.write_text("FROZEN", encoding="utf-8")
    CommitmentsStore(project).record_decision("Mid-session decision.", agent="peer")
    _after_record(project)
    assert "Mid-session decision." in project.brief_path.read_text(encoding="utf-8")
    assert project.brief_frozen_path.read_text(encoding="utf-8") == "FROZEN"


def test_custom_project_sections_reach_brief_and_relevance_spec_without_outline(
    project,
):
    from rai.cards import relevance_spec

    scope_section = (
        "## Scope notes\nCore scope.\n\n"
        "### Included detail\nKeep nested under Scope notes."
    )
    project.project_md.write_text(
        "# T\n\n"
        "## Thesis\nCentral thesis.\n\n"
        "## Active focus (current phase)\nDrafting chapter 3 on mutual aid.\n\n"
        f"{scope_section}\n\n"
        "## Reader\nPolitical theorists.\n\n"
        "## Outline\n1. Secret outline item\n\n### Part I\nNested outline detail.\n\n"
        "## Open questions\n- How does mutual aid scale?\n",
        encoding="utf-8",
    )
    spec = relevance_spec(project)
    assert "## Active focus (current phase)\nDrafting chapter 3 on mutual aid." in spec
    assert scope_section in spec
    assert "## Reader\nPolitical theorists." in spec
    assert "Secret outline item" not in spec
    assert "Part I" not in spec
    assert "Nested outline detail" not in spec

    brief_text = build_brief(project)
    assert '<project_notes origin="writer_prose"' in brief_text
    assert "## Active focus (current phase)\nDrafting chapter 3 on mutual aid." in (
        brief_text
    )
    assert scope_section in brief_text
    assert "## Reader\nPolitical theorists." in brief_text
    assert "Secret outline item" not in brief_text
    assert "Part I" not in brief_text
    assert "Nested outline detail" not in brief_text
    assert brief_text.index("<open_questions") < brief_text.index("<project_notes")

    project.project_md.write_text(
        "# T\n\n## Thesis\nCentral thesis.\n\n## Outline\n1. Only outline\n",
        encoding="utf-8",
    )
    assert "<project_notes" not in build_brief(project)


def test_nested_open_questions_around_1200_chars_are_not_clipped_in_brief(project):
    bullets = [
        f"  - Sub-question {i}: " + " ".join(f"detail{i}_{j}" for j in range(12))
        for i in range(1, 12)
    ]
    block = "- For each utopia:\n" + "\n".join(bullets)
    assert len(block) >= 1100
    project.project_md.write_text(
        f"# T\n\n## Thesis\nT.\n\n## Open questions\n{block}\n",
        encoding="utf-8",
    )
    brief_text = build_brief(project)
    assert "Sub-question 11:" in brief_text
    assert "detail11_11" in brief_text
    assert (
        "…" not in brief_text.split("<open_questions")[1].split("</open_questions>")[0]
    )
