"""The post-commit hook refreshes notes after a commit that touches drafts/."""

import shutil
import subprocess
import time

import pytest
from typer.testing import CliRunner

from rai.cli import app

pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="git missing")
runner = CliRunner()


def git(root, *args):
    base = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*base, *args], check=True, capture_output=True, text=True)


def log_text(root):
    paths = [root / ".rai" / "logs" / name for name in ("hook.out", "hook.log")]
    return "\n".join(path.read_text() for path in paths if path.exists())


def wait_for_log(root, fragment, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if fragment in log_text(root):
            return True
        time.sleep(0.2)
    return False


def test_hook_runs_rai_only_after_commits_that_touch_drafts(tmp_path):
    root = tmp_path / "p"
    assert runner.invoke(app, ["new", "p", "--path", str(root)]).exit_code == 0
    # Have the hook run `echo` in place of rai, so the test needs no model.
    toml = root / "rai.toml"
    toml.write_text(toml.read_text() + '\n[opencode]\nrai_command = ["echo", "ran"]\n')
    assert runner.invoke(app, ["--project", str(root), "sync"]).exit_code == 0
    hook = (root / ".githooks" / "post-commit").read_text()
    assert hook.count("RAI_LOG_NAME=hook.log") == 2

    git(root, "add", "-A")
    git(root, "commit", "-m", "first commit, which includes drafts/")
    assert wait_for_log(root, "ran --project . brief"), "hook didn't run on commit 1"
    assert "ran --project . manuscript" in log_text(root)
    after_first = log_text(root)

    (root / "project.md").write_text("# Changed\n")  # not a draft
    git(root, "add", "-A")
    git(root, "commit", "-m", "notes only")
    time.sleep(1.5)
    assert log_text(root) == after_first, "hook ran for a commit without drafts"

    (root / "drafts" / "intro.md").write_text("# Intro\n\nText.\n")
    git(root, "add", "-A")
    git(root, "commit", "-m", "a draft")
    deadline = time.monotonic() + 15
    while log_text(root) == after_first and time.monotonic() < deadline:
        time.sleep(0.2)
    assert log_text(root).count("ran --project . manuscript") == 2


def test_hook_uses_configured_drafts_dir(tmp_path):
    root = tmp_path / "p"
    assert runner.invoke(app, ["new", "p", "--path", str(root)]).exit_code == 0
    toml = root / "rai.toml"
    toml.write_text(
        toml.read_text().replace('dir = "drafts"', 'dir = "chapters"', 1)
        + '\n[opencode]\nrai_command = ["echo", "ran"]\n'
    )
    assert runner.invoke(app, ["--project", str(root), "sync"]).exit_code == 0
    hook = (root / ".githooks" / "post-commit").read_text()
    assert "DRAFTS='chapters/'" in hook

    # Commit containing drafts/ (not chapters/) must not trigger the hook.
    git(root, "add", "-A")
    git(root, "commit", "-m", "initial commit with drafts/ only")
    time.sleep(1.5)
    assert log_text(root) == "", "hook ran for drafts/ instead of chapters/"

    (root / "chapters").mkdir(exist_ok=True)
    (root / "chapters" / "ch1.md").write_text("# Chapter 1\n\nBody.\n")
    git(root, "add", "-A")
    git(root, "commit", "-m", "add chapter")
    assert wait_for_log(root, "ran --project . brief"), "hook didn't run on chapters/"
    assert "ran --project . manuscript" in log_text(root)
