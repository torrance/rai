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
    CHAT_STAGES,
    Project,
    find_project_root,
    load_env,
    load_project,
    ollama_host,
    parse_agent_ref,
    parse_ref,
)
from rai.providers import ProviderError, provider_for
from rai.render import sync_project


@pytest.fixture(scope="session", autouse=True)
def _env(request):
    path = request.config.getoption("--live-project")
    root = find_project_root(Path(path)) if path else None
    load_env(root)


@pytest.fixture(scope="session")
def live_project(request) -> Project | None:
    path = request.config.getoption("--live-project")
    if not path:
        return None
    return load_project(Path(path))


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
    """Skip if a chat stage's provider needs a credential that isn't set."""
    non_chat = [stage for stage in stages if stage not in CHAT_STAGES]
    if non_chat:
        raise ValueError(f"need_model_key applies only to chat stages; got {non_chat}")
    missing: dict[str, tuple[str, ...]] = {}
    for stage in stages:
        ref = parse_ref(getattr(project.models, stage), field=f"[models] {stage}")
        provider = provider_for(ref, field=f"[models] {stage}")
        try:
            provider.api_key()
        except ProviderError:
            missing[provider.label] = provider.key_envs
    if missing:
        needed = ", ".join(
            f"{label} ({' or '.join(envs)})" for label, envs in sorted(missing.items())
        )
        verb = "is" if len(missing) == 1 else "are"
        pytest.skip(
            f"{needed} {verb} needed for {', '.join(stages)}; set one of those "
            "variables, or run `rai --project <dir> selftest` so its .env is loaded"
        )


def need_agent_models(project: Project) -> None:
    """Skip if Peer or Critic names a model OpenCode cannot currently reach."""
    from rai.opencode_sessions import OpenCodeUnavailable, available_models

    try:
        available = available_models(project)
    except OpenCodeUnavailable as exc:
        pytest.skip(f"OpenCode's model list is unavailable: {exc}")
    missing = [
        ref
        for ref in (
            parse_agent_ref(project.agents.peer, field="[agents] peer"),
            parse_agent_ref(project.agents.critic, field="[agents] critic"),
        )
        if ref.base not in available
    ]
    if missing:
        pytest.skip(
            "OpenCode cannot reach "
            + ", ".join(str(ref) for ref in missing)
            + "; connect the provider in OpenCode or run `rai sync`"
        )


def advise(message: str) -> None:
    """A non-fatal finding, shown in pytest's warnings summary."""
    warnings.warn(message, UserWarning, stacklevel=2)
