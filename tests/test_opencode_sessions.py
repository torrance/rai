"""The wrapper around `opencode session list` and `opencode session export`."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime

import pytest

import rai.opencode_sessions as oc
from rai.opencode_sessions import (
    OpenCodeUnavailable,
    called_wrap,
    current_session_id,
    export_session,
    export_turns,
    list_sessions,
    project_sessions,
)


def list_fixture(project):
    return [
        {"id": "ses_b", "title": "Deactivation", "updated": 1764590000000,
         "created": 1764580000000, "projectId": "p1", "directory": str(project.root)},
        {"id": "ses_x", "title": "Other project", "updated": "2026-12-01T09:00:00Z",
         "created": "2026-12-01T08:00:00Z", "projectId": "p2",
         "directory": "/elsewhere"},
    ]


def export_fixture(project):
    return {
        "info": {"id": "ses_b", "projectID": "p1", "agent": "peer", "cost": 0,
                 "tokens": {}, "outcome": "", "time": {"created": 1764580000000},
                 "title": "Deactivation", "location": str(project.root)},
        "messages": [
            {"id": "m1", "time": {"created": 1764580000000}, "type": "user",
             "text": "Let's drop the Weber comparison from chapter 2.", "files": []},
            {"id": "m2", "time": {"created": 1764580005000}, "type": "assistant",
             "agent": "peer", "model": {"id": "m", "providerID": "p"},
             "content": [
                 {"type": "text", "text": "Recorded.", "native": {}},
                 {"type": "tool", "id": "t1", "name": "rai_record_decision",
                  "executed": True, "native": {}, "state": {}, "time": {}},
             ],
             "finish": "stop", "rawFinish": "", "cost": 0, "tokens": {}},
            {"id": "m3", "time": {"created": 1764580006000}, "type": "idle"},
            {"id": "m4", "time": {"created": 1764580007000}, "type": "system",
             "text": "system noise"},
        ],
    }


class FakeOpenCode:
    """Stands in for the binary: answers `session list` and `session export <id>`."""

    def __init__(self, monkeypatch, project, *, listing=None, exports=None, fail=None):
        self.calls: list[list[str]] = []
        self.listing = listing if listing is not None else list_fixture(project)
        self.exports = exports if exports is not None else {
            "ses_b": export_fixture(project)
        }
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
    assert current_session_id(project) == "ses_b"
    assert fake.calls[0] == ["session", "list", "--format", "json"]


def test_the_most_recently_updated_session_comes_first(project, monkeypatch):
    listing = [
        {"id": "old", "updated": 1000, "directory": str(project.root)},
        {"id": "new", "updated": "2026-12-01T00:00:00Z",
         "directory": str(project.root)},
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


def test_export_turns_keeps_the_conversation_and_marks_tool_calls(project):
    turns = export_turns(export_fixture(project))
    assert [(t.n, t.who) for t in turns] == [(1, "writer"), (2, "agent")]
    assert turns[0].text == "Let's drop the Weber comparison from chapter 2."
    assert turns[1].text == "Recorded.\n[tool call: rai_record_decision]"
    # A user message may carry its text under data.
    nested = {"messages": [{"type": "user", "data": {"text": "Hello"}}]}
    assert export_turns(nested)[0].text == "Hello"
    # Empty turns, and anything else, are skipped.
    quiet = {"messages": [{"type": "user", "text": "  "}, {"type": "idle"},
                          {"type": "assistant", "content": []}, "junk"]}
    assert export_turns(quiet) == []


def test_a_wrap_is_recognised_by_the_tool_call(project):
    data = export_fixture(project)
    assert called_wrap(data) is False
    data["messages"][1]["content"].append(
        {"type": "tool", "id": "t2", "name": "rai_wrap_session", "state": {}}
    )
    assert called_wrap(data) is True
    bare = {"messages": [{"type": "assistant",
                          "content": [{"name": "wrap_session"}]}]}
    assert called_wrap(bare) is True
    # Mentioning it in text is not calling it.
    talk = {"messages": [{"type": "assistant",
                          "content": [{"type": "text", "text": "run wrap_session"}]}]}
    assert called_wrap(talk) is False


def test_export_session_reads_the_object(project, monkeypatch):
    FakeOpenCode(monkeypatch, project)
    data = export_session(project, "ses_b")
    assert data["info"]["id"] == "ses_b" and len(data["messages"]) == 4


def test_a_missing_binary_or_a_failure_is_one_clear_error(project, monkeypatch):
    monkeypatch.setattr(oc, "_find_binary", lambda: None)
    with pytest.raises(OpenCodeUnavailable, match="not on PATH"):
        list_sessions(project)
    assert current_session_id(project) == ""

    FakeOpenCode(monkeypatch, project, fail="database is locked")
    with pytest.raises(OpenCodeUnavailable, match="database is locked"):
        export_session(project, "ses_b")
    assert current_session_id(project) == ""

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
    assert current_session_id(project) == ""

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
    assert current_session_id(project) == ""


# wrap_session records the session it is called from -----------------------------
def wrap(server, **extra):
    import anyio

    raw = anyio.run(
        lambda: server.call_tool(
            "wrap_session",
            {"discussed": "d", "understandings": [], "left_off": "l",
             "agent": "peer", **extra},
        )
    )
    return json.loads(raw.content[0].text)


def test_a_wrap_records_the_session_it_is_called_from(
    project, fake_ollama, monkeypatch
):
    from rai.memory import KnowledgeStore
    from rai.server import make_server

    monkeypatch.setattr("rai.server.current_session_id", lambda p: "ses_b")
    res = wrap(make_server(project))
    assert res["data"]["ok"]
    node = KnowledgeStore(project).node("K1")
    assert node.session == "ses_b"
    assert node.episode["session_inferred"] is True
    episode = KnowledgeStore(project).episodes()[0]
    assert episode["session"] == "ses_b" and episode["session_inferred"] is True


def test_a_wrap_still_succeeds_when_the_session_cannot_be_found(
    project, fake_ollama, monkeypatch
):
    from rai.memory import KnowledgeStore
    from rai.server import make_server

    monkeypatch.setattr("rai.server.current_session_id", lambda p: "")
    assert wrap(make_server(project))["data"]["ok"]
    node = KnowledgeStore(project).node("K1")
    assert node.session == "" and "session_inferred" not in node.episode


def test_a_wrap_survives_opencode_being_missing_or_broken(
    project, fake_ollama, monkeypatch
):
    from rai.memory import KnowledgeStore
    from rai.server import make_server

    # The real inference, with the binary missing, and then with it failing.
    assert wrap(make_server(project))["data"]["ok"]
    FakeOpenCode(monkeypatch, project, fail="database is locked")
    assert wrap(make_server(project))["data"]["ok"]
    assert [n.session for n in KnowledgeStore(project).nodes_state().values()] == [
        "",
        "",
    ]


def test_an_explicit_session_is_kept_and_not_marked_inferred(
    project, fake_ollama, monkeypatch
):
    from rai.memory import KnowledgeStore
    from rai.server import make_server

    def never(p):
        raise AssertionError("must not ask OpenCode when a session is given")

    monkeypatch.setattr("rai.server.current_session_id", never)
    assert wrap(make_server(project), session="ses_given")["data"]["ok"]
    node = KnowledgeStore(project).node("K1")
    assert node.session == "ses_given"
    assert "session_inferred" not in node.episode
