"""Fixtures for the live suite: your real project, or a scratch one."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from rai.cli import app
from rai.config import (
    MODEL_STAGES,
    Project,
    load_env,
    load_project,
    ollama_host,
    opencode_go_key,
    parse_ref,
)
from rai.render import sync_project


@pytest.fixture(scope="session", autouse=True)
def _env():
    load_env()


@pytest.fixture(scope="session")
def live_project(request) -> Project | None:
    path = request.config.getoption("--live-project")
    return load_project(Path(path)) if path else None


@pytest.fixture(scope="session")
def scratch_project(tmp_path_factory, live_project) -> Project:
    """A fresh project from the template, with the live project's settings."""
    root = tmp_path_factory.mktemp("live") / "scratch"
    args = ["new", "scratch", "--path", str(root), "--no-git"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    if live_project is not None:
        for name in ("rai.toml", "config.local.toml"):
            source = live_project.root / name
            if source.exists():
                (root / name).write_text(source.read_text(encoding="utf-8"))
    project = load_project(root)
    sync_project(project)
    return project


@pytest.fixture(scope="session")
def project(live_project, scratch_project) -> Project:
    """Settings under test: the real project if given, else the scratch one."""
    return live_project or scratch_project


@pytest.fixture(scope="session")
def ollama(project):
    local = [
        stage
        for stage in MODEL_STAGES
        if parse_ref(getattr(project.models, stage)).provider == "ollama"
    ]
    if not local:
        pytest.skip("all stages use OpenCode Go")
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
        pytest.skip(f"{name} isn't set in the harness .env")
    return value


def need_model_key(project: Project, *stages: str) -> None:
    """Skip if any stage needs an OpenCode Go credential that isn't set."""
    remote = [
        stage
        for stage in stages
        if parse_ref(getattr(project.models, stage)).provider == "opencode-go"
    ]
    if remote and not opencode_go_key():
        pytest.skip(
            f"OpenCode Go is needed for {', '.join(remote)}; set "
            "OPENCODE_API_KEY or OPENCODE_GO_API_KEY, or run "
            "`rai --project <dir> selftest` so its .env is loaded"
        )


def advise(message: str) -> None:
    """A non-fatal finding, shown in pytest's warnings summary."""
    warnings.warn(message, UserWarning, stacklevel=2)
