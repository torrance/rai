"""`rai sync` follows settings and newer templates without losing your edits."""

import shutil

import pytest
from typer.testing import CliRunner

from rai import jsonc
from rai.config import TEMPLATE_DIR, load_project
from rai.render import _load_records, _save_records, _sha, sync_project

ASSISTANT = ".opencode/agents/peer.md"
runner = CliRunner()


@pytest.fixture
def newer_template(tmp_path, monkeypatch):
    """A copy of the template, as a later version of rai might ship it."""
    copy = tmp_path / "template"
    shutil.copytree(TEMPLATE_DIR, copy)
    monkeypatch.setattr("rai.render.TEMPLATE_DIR", copy)
    return copy


def assistant(project):
    return project.root / ASSISTANT


def add_line(path, line):
    path.write_text(path.read_text() + f"\n{line}\n")


def test_an_untouched_file_follows_a_newer_template(project, newer_template):
    add_line(newer_template / ASSISTANT, "A new rule.")
    assert ASSISTANT in sync_project(project, check=True).drift
    assert ASSISTANT in sync_project(project).written
    assert "A new rule." in assistant(project).read_text()
    assert sync_project(project, check=True).drift == []


def test_your_edit_is_kept_when_nothing_new_arrives(project):
    add_line(assistant(project), "My own rule.")
    result = sync_project(project)
    assert ASSISTANT in result.kept and not result.conflicts
    assert "My own rule." in assistant(project).read_text()
    assert not assistant(project).with_name("peer.md.rai-new").exists()
    assert sync_project(project, check=True).drift == []


def test_your_edit_and_a_newer_template_conflict(project, newer_template):
    add_line(assistant(project), "My own rule.")
    add_line(newer_template / ASSISTANT, "Upstream rule.")
    result = sync_project(project)
    assert ASSISTANT in result.conflicts
    mine = assistant(project).read_text()
    assert "My own rule." in mine and "Upstream rule." not in mine
    beside = assistant(project).with_name("peer.md.rai-new").read_text()
    assert "Upstream rule." in beside
    assert ASSISTANT in sync_project(project, check=True).drift  # until you merge


def test_a_model_change_updates_only_the_model_line_of_an_edited_agent(project):
    add_line(assistant(project), "My own rule.")
    add_line(
        project.root / "rai.toml", '[models]\nresearch = "opencode-go/mine"'
    )
    project = load_project(project.root)
    result = sync_project(project)
    text = assistant(project).read_text()
    assert 'model: "opencode-go/mine"' in text and "My own rule." in text
    assert ASSISTANT in result.written and ASSISTANT not in result.conflicts
    assert not assistant(project).with_name("peer.md.rai-new").exists()


def test_a_deleted_agent_stays_deleted_until_forced(project):
    assistant(project).unlink()
    assert ASSISTANT in sync_project(project).kept
    assert not assistant(project).exists()
    sync_project(project, force=True)
    assert assistant(project).exists()


def test_an_old_generated_file_loses_its_provider_block(project):
    path = project.root / "opencode.jsonc"
    old = path.read_text().replace(
        '  "default_agent"',
        '  "providers": {"ollama": {"package": "old"}},\n  "default_agent"',
        1,
    )
    path.write_text(old)
    records = _load_records(project)
    records["opencode.jsonc"] = {"sha": _sha(old), "body": ""}
    _save_records(project, records)
    assert "providers" in jsonc.load(path)
    assert "opencode.jsonc" in sync_project(project, check=True).drift
    sync_project(project)
    assert "providers" not in jsonc.load(path)


def test_changing_the_ollama_host_does_not_change_opencode_files(project):
    add_line(project.root / "rai.toml", '[ollama]\nhost = "127.0.0.1:11435"')
    project = load_project(project.root)
    assert sync_project(project, check=True).drift == []


def test_a_project_from_an_earlier_version_gets_new_files_beside_its_own(project):
    (project.state_dir / "sync.json").unlink()  # no record of what rai wrote
    assistant(project).write_text("an old-style agent\n")
    result = sync_project(project)
    assert ASSISTANT in result.conflicts
    assert assistant(project).read_text() == "an old-style agent\n"
    assert assistant(project).with_name("peer.md.rai-new").exists()
    sync_project(project, force=True)  # the way to accept everything
    assert "You are the Peer" in assistant(project).read_text()
    assert not assistant(project).with_name("peer.md.rai-new").exists()
    assert sync_project(project, check=True).drift == []


# Agent files rai stopped shipping -------------------------------------------------
RETIRED = ".opencode/agents/scout.md"


def retire(project, text, *, record_text=None):
    """Plant a file rai once wrote and no longer ships (as after an upgrade)."""
    path = project.root / RETIRED
    path.write_text(text)
    records = _load_records(project)
    records[RETIRED] = {
        "sha": _sha(record_text if record_text is not None else text),
        "body": "",
    }
    _save_records(project, records)
    return path




def _layout(tmp_path, monkeypatch):
    """A writing folder with the harness in it, one project beside it, one inside it
    and one in rai/projects/."""
    import rai.cli as cli

    writing = tmp_path / "writing"
    harness = writing / "rai"
    (harness / "projects").mkdir(parents=True)
    monkeypatch.setattr(cli, "HARNESS_ROOT", harness)
    monkeypatch.setattr(cli, "PROJECTS_DIR", harness / "projects")
    return writing, harness


def test_sync_all_finds_projects_beside_inside_and_under_the_harness(
    tmp_path, monkeypatch
):
    import rai.cli as cli

    writing, harness = _layout(tmp_path, monkeypatch)
    for where in (writing / "essay", harness / "scratch", harness / "projects" / "old"):
        where.mkdir(parents=True)
        (where / "rai.toml").write_text("")
    (writing / "not-a-project").mkdir()
    synced: list[str] = []

    def fake_sync(project, force=False, check=False):
        synced.append(project.root.name)
        from rai.render import SyncResult

        return SyncResult()

    monkeypatch.setattr(cli, "sync_project", fake_sync)
    monkeypatch.setattr(
        cli, "load_project", lambda root=None: type(
            "P", (), {"root": root, "name": root.name}
        )()
    )
    out = runner.invoke(cli.app, ["sync", "--all"])
    assert out.exit_code == 0, out.output
    assert sorted(synced) == ["essay", "old", "scratch"]


def test_sync_all_with_nothing_to_find_says_so_and_succeeds(tmp_path, monkeypatch):
    import rai.cli as cli

    _layout(tmp_path, monkeypatch)
    out = runner.invoke(cli.app, ["sync", "--all"])
    assert out.exit_code == 0
    assert "No projects found beside or inside the rai folder." in out.output
