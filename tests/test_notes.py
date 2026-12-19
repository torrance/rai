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
    project.brief_path.parent.mkdir(parents=True, exist_ok=True)
    project.brief_path.write_text("STALE BRIEF")
    out = runner.invoke(app, ["--project", str(project.root), "open"])
    assert out.exit_code == 0 and started == ["/bin/opencode"]
    assert "<session_briefing" in project.brief_path.read_text()
    assert "No earlier session in the history." in out.output
