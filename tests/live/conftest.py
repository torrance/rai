"""Fixtures for the live suite: your real project, or a scratch one."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from rai import config as config_module
from rai.cli import app
from rai.config import (
    CHAT_STAGES,
    Project,
    find_project_root,
    load_env,
    load_project,
    ollama_host,
    opencode_go_key,
)
from rai.render import sync_project


def _make_project_env_ambient() -> None:
    """Keep the selected project's env when fixtures create scratch projects."""
    for key, level in list(config_module._ENV_FILE_LEVEL.items()):
        if level == config_module._ENV_PROJECT:
            config_module._ENV_FILE_LEVEL.pop(key, None)
            config_module._ENV_FILE_VALUE.pop(key, None)
    config_module._ENV_PROJECT_ROOT = None


@pytest.fixture(scope="session", autouse=True)
def _env(request):
    path = request.config.getoption("--live-project")
    root = find_project_root(Path(path)) if path else None
    load_env(root)
    if root is not None:
        _make_project_env_ambient()


@pytest.fixture(scope="session")
def live_project(request) -> Project | None:
    path = request.config.getoption("--live-project")
    if not path:
        return None
    project = load_project(Path(path))
    _make_project_env_ambient()
    return project


@pytest.fixture(scope="session")
def scratch_project(tmp_path_factory, live_project) -> Project:
    """A fresh project from the template, with the live project's settings."""
    root = tmp_path_factory.mktemp("live") / "scratch"
    args = ["new", "scratch", "--path", str(root), "--no-git"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    if live_project is not None:
        source = live_project.root / "rai.toml"
        if source.exists():
            (root / "rai.toml").write_text(source.read_text(encoding="utf-8"))
    project = load_project(root)
    sync_project(project)
    return project


@pytest.fixture(scope="session")
def project(live_project, scratch_project) -> Project:
    """Settings under test: the real project if given, else the scratch one."""
    return live_project or scratch_project


@pytest.fixture(scope="session")
def ollama(project):
    client = httpx.Client(base_url=ollama_host(project), timeout=None)
    try:
        client.get("/api/version", timeout=5).raise_for_status()
    except httpx.HTTPError as exc:
        pytest.fail(
            f"Ollama isn't reachable at {ollama_host(project)}: {exc}. Check the "
            "port forward and [ollama] host (`rai config` shows what is in force)."
        )
    return client


def need_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        pytest.skip(f"{name} isn't set in the global rai env or a project .env")
    return value


def need_model_key(project: Project, *stages: str) -> None:
    """Skip if chat stages need an OpenCode Go credential that isn't set.

    Embeddings run on Ollama and need no key; passing ``embedding`` is a test bug.
    """
    non_chat = [stage for stage in stages if stage not in CHAT_STAGES]
    if non_chat:
        raise ValueError(
            f"need_model_key applies only to chat stages; got {non_chat}"
        )
    if stages and not opencode_go_key():
        pytest.skip(
            f"OpenCode Go is needed for {', '.join(stages)}; set "
            "OPENCODE_API_KEY or OPENCODE_GO_API_KEY, or run "
            "`rai --project <dir> selftest` so its .env is loaded"
        )


def advise(message: str) -> None:
    """A non-fatal finding, shown in pytest's warnings summary."""
    warnings.warn(message, UserWarning, stacklevel=2)
