"""The wrapper around `opencode session list` and `opencode session export`."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime

import pytest
from typer.testing import CliRunner

import rai.opencode_sessions as oc
from rai.cli import app
from rai.opencode_sessions import (
    OpenCodeUnavailable,
    available_models,
    export_session,
    list_sessions,
    project_sessions,
)

runner = CliRunner()
NOW = datetime(2026, 12, 1, tzinfo=UTC)
T0 = int(datetime(2026, 11, 28, tzinfo=UTC).timestamp() * 1000)


def list_fixture(project):
    return [
        {
            "id": "ses_b",
            "title": "Deactivation",
            "updated": 1764590000000,
            "created": 1764580000000,
            "projectId": "p1",
            "directory": str(project.root),
        },
        {
            "id": "ses_x",
            "title": "Other project",
            "updated": "2026-12-01T09:00:00Z",
            "created": "2026-12-01T08:00:00Z",
            "projectId": "p2",
            "directory": "/elsewhere",
        },
    ]


def export_fixture(project):
    return {
        "info": {
            "id": "ses_b",
            "projectID": "p1",
            "agent": "peer",
            "cost": 0,
            "tokens": {},
            "outcome": "",
            "time": {"created": 1764580000000},
            "title": "Deactivation",
            "location": str(project.root),
        },
        "messages": [
            {
                "id": "m1",
                "time": {"created": 1764580000000},
                "type": "user",
                "text": "Let's drop the Weber comparison from chapter 2.",
                "files": [],
            },
            {
                "id": "m2",
                "time": {"created": 1764580005000},
                "type": "assistant",
                "agent": "peer",
                "model": {"id": "m", "providerID": "p"},
                "content": [
                    {"type": "text", "text": "Recorded.", "native": {}},
                    {
                        "type": "tool",
                        "id": "t1",
                        "name": "rai_record_decision",
                        "executed": True,
                        "native": {},
                        "state": {},
                        "time": {},
                    },
                ],
                "finish": "stop",
                "rawFinish": "",
                "cost": 0,
                "tokens": {},
            },
            {"id": "m3", "time": {"created": 1764580006000}, "type": "idle"},
            {
                "id": "m4",
                "time": {"created": 1764580007000},
                "type": "system",
                "text": "system noise",
            },
        ],
    }


class FakeOpenCode:
    """Stands in for the binary: answers `session list` and `session export <id>`."""

    def __init__(
        self,
        monkeypatch,
        project,
        *,
        listing=None,
        exports=None,
        models=None,
        fail=None,
    ):
        self.calls: list[list[str]] = []
        self.listing = listing if listing is not None else list_fixture(project)
        self.exports = (
            exports if exports is not None else {"ses_b": export_fixture(project)}
        )
        self.models = (
            models
            if models is not None
            else "opencode-go/test-chat\nollama/qwen3.6:27b\n"
        )
        self.fail = fail
        monkeypatch.setattr(oc, "_find_binary", lambda: "/usr/bin/opencode")
        monkeypatch.setattr(oc.subprocess, "run", self.run)

    def run(self, argv, **kwargs):
        self.calls.append(argv[1:])
        assert kwargs["cwd"] and kwargs["env"]["PWD"] == str(kwargs["cwd"])
        if self.fail:
            return subprocess.CompletedProcess(argv, 1, "", self.fail)
        if argv[1:3] == ["session", "list"]:
            assert "--format" in argv and "json" in argv
            return subprocess.CompletedProcess(argv, 0, json.dumps(self.listing), "")
        if argv[1:3] == ["session", "export"]:
            data = self.exports.get(argv[3])
            if data is None:
                return subprocess.CompletedProcess(argv, 1, "", "no such session")
            return subprocess.CompletedProcess(argv, 0, json.dumps(data), "")
        if argv[1:2] == ["models"]:
            return subprocess.CompletedProcess(argv, 0, self.models, "")
        raise AssertionError(argv)


def test_times_may_be_epoch_seconds_milliseconds_or_iso():
    want = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    seconds = want.timestamp()
    assert oc._parse_time(seconds) == want
    assert oc._parse_time(int(seconds * 1000)) == want
    assert oc._parse_time("2026-12-01T09:00:00Z") == want
    assert oc._parse_time("2026-12-01T09:00:00+00:00") == want
    naive = oc._parse_time("2026-12-01T09:00:00")
    assert naive == want and naive.tzinfo is not None
    for junk in (None, "yesterday", True, [], {}):
        assert oc._parse_time(junk) is None


def test_sessions_are_listed_and_filtered_to_this_project(project, monkeypatch):
    fake = FakeOpenCode(monkeypatch, project)
    everything = list_sessions(project)
    assert [s.id for s in everything] == ["ses_b", "ses_x"]
    assert everything[0].updated == datetime.fromtimestamp(1764590000, UTC)
    assert everything[1].updated == datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    assert [s.id for s in project_sessions(project)] == ["ses_b"]
    assert fake.calls[0] == ["session", "list", "--format", "json"]


def test_the_most_recently_updated_session_comes_first(project, monkeypatch):
    listing = [
        {"id": "old", "updated": 1000, "directory": str(project.root)},
        {
            "id": "new",
            "updated": "2026-12-01T00:00:00Z",
            "directory": str(project.root),
        },
        {"id": "undated", "directory": str(project.root)},
    ]
    FakeOpenCode(monkeypatch, project, listing=listing)
    assert [s.id for s in project_sessions(project)] == ["new", "old", "undated"]


def test_a_listing_may_be_wrapped_and_may_follow_a_notice(project, monkeypatch):
    class Wrapped(FakeOpenCode):
        def run(self, argv, **kwargs):
            body = json.dumps({"sessions": list_fixture(project)})
            out = "update available!\n" + body
            return subprocess.CompletedProcess(argv, 0, out, "")

    Wrapped(monkeypatch, project)
    assert [s.id for s in list_sessions(project)] == ["ses_b", "ses_x"]


def test_available_models_reads_the_plain_model_list(project, monkeypatch):
    FakeOpenCode(
        monkeypatch,
        project,
        models=(
            "Loading models...\n"
            "\x1b[32mopencode-go/test-chat\x1b[0m\n"
            "ollama/qwen3.6:27b\n"
            "\n"
            "not a model\n"
            "opencode-go/variant#high\n"
        ),
    )
    assert available_models(project) == {
        "opencode-go/test-chat",
        "ollama/qwen3.6:27b",
    }


def test_export_session_reads_the_object(project, monkeypatch):
    FakeOpenCode(monkeypatch, project)
    data = export_session(project, "ses_b")
    assert data["info"]["id"] == "ses_b" and len(data["messages"]) == 4


def test_a_missing_binary_or_a_failure_is_one_clear_error(project, monkeypatch):
    monkeypatch.setattr(oc, "_find_binary", lambda: None)
    with pytest.raises(OpenCodeUnavailable, match="not on PATH"):
        list_sessions(project)

    FakeOpenCode(monkeypatch, project, fail="database is locked")
    with pytest.raises(OpenCodeUnavailable, match="database is locked"):
        export_session(project, "ses_b")

    FakeOpenCode(monkeypatch, project, exports={})
    with pytest.raises(OpenCodeUnavailable, match="no such session"):
        export_session(project, "nope")


def test_a_timeout_or_garbage_output_is_an_error_not_a_crash(project, monkeypatch):
    monkeypatch.setattr(oc, "_find_binary", lambda: "/usr/bin/opencode")

    def slow(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 20)

    monkeypatch.setattr(oc.subprocess, "run", slow)
    with pytest.raises(OpenCodeUnavailable, match="did not finish"):
        list_sessions(project)

    monkeypatch.setattr(
        oc.subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "no json here", ""),
    )
    with pytest.raises(OpenCodeUnavailable, match="no JSON"):
        list_sessions(project)
    monkeypatch.setattr(
        oc.subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "[1, 2", ""),
    )
    with pytest.raises(OpenCodeUnavailable, match="unreadable"):
        list_sessions(project)


def session(project, sid, updated, title=None):
    return {
        "id": sid,
        "title": title or sid,
        "updated": updated,
        "created": updated - 600000,
        "directory": str(project.root),
    }


def make_export(sid, texts):
    messages = [
        {"type": "user", "text": text, "time": {"created": T0 + n}}
        for n, text in enumerate(texts)
    ]
    return {"info": {"id": sid}, "messages": messages}


def make_listing(project):
    return {
        "listing": [
            session(project, "ses_new", T0 + 3000, "Fresh"),
            session(project, "ses_wrapped", T0 + 2000, "Wrapped"),
            session(project, "ses_smoke", T0 + 1000, "Smoke test"),
            session(project, "ses_old", T0, "Old"),
        ],
        "exports": {
            "ses_new": make_export("ses_new", ["First thought.", "Second thought."]),
            "ses_wrapped": make_export("ses_wrapped", ["a", "b"]),
            "ses_smoke": make_export("ses_smoke", ["hi"]),
            "ses_old": make_export("ses_old", ["An old thought.", "Another."]),
        },
    }


def exports_made(fake):
    return [c[2] for c in fake.calls if c[:2] == ["session", "export"]]


def test_open_ingests_new_sessions_and_mentions_the_cache_without_exporting(
    project, fake_ollama, monkeypatch, tmp_path
):
    import rai.cli as cli

    fake = FakeOpenCode(monkeypatch, project, **make_listing(project))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_opencode_info", lambda: (True, 2, "2.3.2"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/opencode")
    monkeypatch.setattr(cli.os, "execv", lambda binary, args: None)
    first = runner.invoke(app, ["--project", str(project.root), "open"])
    assert "ended without /wrap" not in first.output
    assert sorted(exports_made(fake)) == [
        "ses_new",
        "ses_old",
        "ses_smoke",
        "ses_wrapped",
    ]

    fake.calls.clear()
    out = runner.invoke(app, ["--project", str(project.root), "open"])
    assert out.exit_code == 0, out.output
    assert exports_made(fake) == []  # already ingested: no exports
    assert all(call[:2] == ["session", "list"] for call in fake.calls)


def test_open_stays_quiet_when_opencode_cannot_be_asked(
    project, fake_ollama, monkeypatch, tmp_path
):
    import rai.cli as cli

    FakeOpenCode(monkeypatch, project, fail="boom")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_opencode_info", lambda: (True, 2, "2.3.2"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/opencode")
    monkeypatch.setattr(cli.os, "execv", lambda binary, args: None)
    out = runner.invoke(app, ["--project", str(project.root), "open"])
    assert out.exit_code == 0 and "ended without /wrap" not in out.output


def test_none_of_this_runs_on_the_briefing_path():
    import inspect

    import rai.brief as brief_module
    import rai.server as server_module
    import rai.status as status_module

    for module in (brief_module, status_module):
        assert "unwrapped_sessions" not in inspect.getsource(module)
        assert "cached_unwrapped" not in inspect.getsource(module)
    # The server never asks OpenCode: nothing on the MCP path may.
    assert "opencode_sessions" not in inspect.getsource(server_module)
