"""Shared fixtures: a temporary project and stand-ins for Ollama."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rai.cli import app
from rai.config import Project, load_project

DIMS = 1024
TEST_CHAT_MODEL = "opencode-go/test-chat"
TEST_EMBED_MODEL = "ollama/qwen3-embedding:0.6b"


def pytest_addoption(parser):
    group = parser.getgroup("rai live")
    group.addoption("--live", action="store_true", help="Run tests against your setup")
    group.addoption("--slow", action="store_true", help="Include slow live tests")
    group.addoption("--agents", action="store_true", help="Include OpenCode agent runs")
    group.addoption(
        "--live-project",
        default=None,
        help="A real project folder to check (its Zotero scope and config)",
    )


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "live" in item.keywords and not config.getoption("--live"):
            item.add_marker(pytest.mark.skip(reason="live test: pass --live"))
        elif "slow" in item.keywords and not config.getoption("--slow"):
            item.add_marker(pytest.mark.skip(reason="slow live test: pass --slow"))
        elif "agents" in item.keywords and not config.getoption("--agents"):
            item.add_marker(pytest.mark.skip(reason="agent run: pass --agents"))


def fake_vectors(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-words vectors: shared words mean nearby vectors."""
    out = np.zeros((len(texts), DIMS), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            out[i, h % DIMS] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return out / norms


@pytest.fixture(autouse=True)
def _hermetic_config(request, monkeypatch, tmp_path):
    """Fast tests use test models instead of rai's real built-in defaults."""
    from rai import candidates as candidates_module
    from rai import llm as llm_module

    with llm_module._NO_SCHEMA_LOCK:
        llm_module._NO_SCHEMA.clear()
    candidates_module._ALIAS_INDEX.clear()
    snapshot = dict(os.environ)
    try:
        if "live" not in request.keywords:

            def test_defaults(root: Path) -> Project:
                project = Project(root=root)
                project.models.reading = TEST_CHAT_MODEL
                project.models.summarising = TEST_CHAT_MODEL
                project.agents.peer = TEST_CHAT_MODEL
                project.agents.critic = TEST_CHAT_MODEL
                project.models.embedding = TEST_EMBED_MODEL
                project.models.embedding_dims = DIMS
                return project

            monkeypatch.setattr("rai.config.default_project", test_defaults)
            monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
            monkeypatch.delenv("RAI_OLLAMA_HOST", raising=False)
            for name in (
                "OPENCODE_API_KEY",
                "OPENCODE_GO_API_KEY",
                "COMMANDCODE_API_KEY",
                "CMD_API_KEY",
            ):
                monkeypatch.delenv(name, raising=False)
            # No fast test runs the real `opencode`, whatever is installed here;
            # a test that wants sessions fakes the binary.
            monkeypatch.setattr("rai.opencode_sessions._find_binary", lambda: None)
            # No fast test starts the detached history-digest worker.
            monkeypatch.setattr(
                "rai.history_digest.spawn_background", lambda project: None
            )
            # What a test learns about an embedding outage must not follow it on.
            monkeypatch.setattr("rai.embed._FAILED_AT", {})
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


@pytest.fixture
def fake_ollama(monkeypatch):
    def embed_texts(project, texts, *, interactive=False):
        return fake_vectors(list(texts))

    def embed_query(project, query):
        return fake_vectors([query])[0]

    for module in ("rai.embed", "rai.ingest", "rai.cards"):
        monkeypatch.setattr(f"{module}.embed_texts", embed_texts, raising=False)
    monkeypatch.setattr("rai.search.embed_query", embed_query)
    monkeypatch.setattr("rai.history_index.embed_query", embed_query, raising=False)
    return embed_texts


class _HTTPResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


@pytest.fixture
def fake_http(monkeypatch):
    """A URL-aware stand-in for httpx.get, used by doctor tests.

    Tests fill a full URL (when Go and Console must answer differently) or a
    suffix such as ``"/api/tags"`` / ``"/v1/models"``; unset routes raise.
    """
    routes: dict[str, dict] = {
        "/api/tags": {"models": []},
        "/v1/models": {"data": []},
    }

    def get(url, *args, **kwargs):
        if url in routes:
            return _HTTPResponse(routes[url])
        for suffix, payload in routes.items():
            if suffix.startswith("http"):
                continue
            if url.endswith(suffix):
                return _HTTPResponse(payload)
        raise AssertionError(f"unexpected HTTP request in a test: {url}")

    monkeypatch.setattr("httpx.get", get)
    return routes


@pytest.fixture
def project(tmp_path: Path):
    result = CliRunner().invoke(
        app,
        [
            "new",
            "test-project",
            "--path",
            str(tmp_path / "proj"),
            "--no-git",
            "--tag",
            "lit-review",
        ],
    )
    assert result.exit_code == 0, result.output
    return load_project(tmp_path / "proj")


SAMPLE = """# Labour and platforms

## Introduction

Platform work reorganises labour through algorithmic management. Workers
are rated by customers and dispatched by software.

## Evidence

Surveys of delivery riders found that most workers relied on the platform for
the majority of their income, which made deactivation a severe threat.

The authors argue that flexibility is largely illusory for full-time riders.
"""
