"""The wrapper around `opencode session list` and `opencode session export`."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime, timedelta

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

    def __init__(self, monkeypatch, project, *, listing=None, exports=None, fail=None):
        self.calls: list[list[str]] = []
        self.listing = listing if listing is not None else list_fixture(project)
        self.exports = (
            exports if exports is not None else {"ses_b": export_fixture(project)}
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


def test_export_turns_keeps_the_conversation_and_marks_tool_calls(project):
    turns = export_turns(export_fixture(project))
    assert [(t.n, t.who) for t in turns] == [(1, "writer"), (2, "agent")]
    assert turns[0].text == "Let's drop the Weber comparison from chapter 2."
    assert turns[1].text == "Recorded.\n[tool call: rai_record_decision]"
    # A user message may carry its text under data.
    nested = {"messages": [{"type": "user", "data": {"text": "Hello"}}]}
    assert export_turns(nested)[0].text == "Hello"
    # Empty turns, and anything else, are skipped.
    quiet = {
        "messages": [
            {"type": "user", "text": "  "},
            {"type": "idle"},
            {"type": "assistant", "content": []},
            "junk",
        ]
    }
    assert export_turns(quiet) == []


def test_a_wrap_is_recognised_by_the_tool_call(project):
    data = export_fixture(project)
    assert called_wrap(data) is False
    data["messages"][1]["content"].append(
        {"type": "tool", "id": "t2", "name": "rai_wrap_session", "state": {}}
    )
    assert called_wrap(data) is True
    bare = {"messages": [{"type": "assistant", "content": [{"name": "wrap_session"}]}]}
    assert called_wrap(bare) is True
    # Mentioning it in text is not calling it.
    talk = {
        "messages": [
            {
                "type": "assistant",
                "content": [{"type": "text", "text": "run wrap_session"}],
            }
        ]
    }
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


# wrap_session never asks OpenCode; the link is made afterwards -------------------
def wrap(server, **extra):
    import anyio

    raw = anyio.run(
        lambda: server.call_tool(
            "wrap_session",
            {
                "discussed": "d",
                "understandings": [],
                "left_off": "l",
                "agent": "peer",
                **extra,
            },
        )
    )
    return json.loads(raw.content[0].text)


def test_a_wrap_never_asks_opencode(project, fake_ollama, monkeypatch):
    from rai.memory import KnowledgeStore
    from rai.server import make_server

    # OpenCode is "installed", but any call to it fails the test: a lookup inside a
    # tool call can stall for as long as its timeout.
    monkeypatch.setattr(oc, "_find_binary", lambda: "/usr/bin/opencode")

    def never(*args, **kwargs):
        raise AssertionError("wrap_session must not run opencode")

    monkeypatch.setattr(oc.subprocess, "run", never)
    assert wrap(make_server(project))["data"]["ok"]
    node = KnowledgeStore(project).node("K1")
    assert node.session == "" and "session_inferred" not in node.episode
    import inspect

    import rai.server as server_module

    assert "current_session_id" not in inspect.getsource(server_module)


def test_an_explicit_session_is_kept_and_not_marked_inferred(project, fake_ollama):
    from rai.memory import KnowledgeStore
    from rai.server import make_server

    assert wrap(make_server(project), session="ses_given")["data"]["ok"]
    node = KnowledgeStore(project).node("K1")
    assert node.session == "ses_given"
    assert "session_inferred" not in node.episode


def window_session(sid, minutes_ago_start, minutes_ago_end):
    now = datetime.now(UTC)
    return oc.SessionInfo(
        sid,
        sid,
        now - timedelta(minutes=minutes_ago_start),
        now - timedelta(minutes=minutes_ago_end),
        None,
    )


def fake_project_sessions(monkeypatch, sessions):
    monkeypatch.setattr(oc, "project_sessions", lambda project: sessions)


def test_an_episode_inside_a_session_window_is_linked_afterwards(
    project, fake_ollama, monkeypatch
):
    from rai.memory import KnowledgeStore

    ks = KnowledgeStore(project)
    ks.record_episode("d", [], "l", agent="peer")
    assert oc.recorded_sessions(project) == set()
    # The session started 20 minutes ago and was last updated a minute ago: the
    # episode (made just now) falls inside the window, plus its allowance.
    fake_project_sessions(monkeypatch, [window_session("ses_b", 20, 1)])
    assert oc.link_unrecorded_episodes(project) == 1
    node = ks.node("K1")
    assert node.session == "ses_b" and node.episode["session_inferred"] is True
    assert (node.author, node.recorded_by) == ("peer", "peer")  # untouched
    assert oc.recorded_sessions(project) == {"ses_b"}
    ep = ks.episodes()[0]
    assert ep["session"] == "ses_b" and ep["session_inferred"] is True

    # A second call finds nothing to do, and need not ask OpenCode at all.
    def not_asked(project):
        raise AssertionError("nothing to link: should not ask")

    monkeypatch.setattr(oc, "project_sessions", not_asked)
    assert oc.link_unrecorded_episodes(project) == 0


def test_an_episode_outside_every_window_stays_unlinked(
    project, fake_ollama, monkeypatch
):
    from rai.memory import KnowledgeStore

    ks = KnowledgeStore(project)
    ks.record_episode("d", [], "l", agent="peer")
    fake_project_sessions(
        monkeypatch,
        [window_session("ses_old", 600, 500), window_session("ses_later", -30, -60)],
    )
    assert oc.link_unrecorded_episodes(project) == 0
    assert ks.node("K1").session == ""
    # Just past the end of a session's window (120 s) is outside; just inside is in.
    fake_project_sessions(monkeypatch, [window_session("ses_x", 60, 0.5)])
    assert oc.link_unrecorded_episodes(project) == 1


def test_the_latest_created_of_several_matching_sessions_wins(
    project, fake_ollama, monkeypatch
):
    from rai.memory import KnowledgeStore

    ks = KnowledgeStore(project)
    ks.record_episode("d", [], "l", agent="peer")
    fake_project_sessions(
        monkeypatch,
        [window_session("ses_early", 90, 0), window_session("ses_late", 30, 0)],
    )
    oc.link_unrecorded_episodes(project)
    assert ks.node("K1").session == "ses_late"


def test_a_session_is_not_given_to_a_second_episode_unless_it_is_a_rewrap(
    project, fake_ollama, monkeypatch
):
    from rai.memory import KnowledgeStore

    ks = KnowledgeStore(project)
    ks.record_episode("first", [], "l", agent="peer")
    fake_project_sessions(monkeypatch, [window_session("ses_b", 30, 0)])
    assert oc.link_unrecorded_episodes(project) == 1  # K1 -> ses_b
    # A different, unrelated episode in the same window does not take it.
    ks.record_episode("another", [], "l", agent="critic")
    assert oc.link_unrecorded_episodes(project) == 0
    assert ks.node("K2").session == ""
    # A re-wrap that supersedes K1 can: it is the same conversation, wrapped again.
    ks.record_episode("again", [], "l", agent="peer", replaces="K1")
    assert oc.link_unrecorded_episodes(project) == 1
    assert ks.node("K3").session == "ses_b"
    assert ks.node("K1").lifecycle.value == "superseded"


def test_an_old_episode_is_not_linked(project, fake_ollama, monkeypatch):
    from rai.memory import KnowledgeStore

    ks = KnowledgeStore(project)
    ks.record_episode("d", [], "l", agent="peer")
    # An episode made 40 days ago is not looked at.
    ledger = project.knowledge_path.read_text().splitlines()
    old = json.loads(ledger[0])
    old["ts"] = (datetime.now(UTC) - timedelta(days=40)).isoformat()
    project.knowledge_path.write_text(json.dumps(old) + "\n")
    fake_project_sessions(monkeypatch, [window_session("ses_b", 30, 0)])
    assert oc.link_unrecorded_episodes(project) == 0


def test_link_session_is_checked(project, fake_ollama):
    from rai.memory import KnowledgeStore

    ks = KnowledgeStore(project)
    ks.create_node(title="A note", abstract="a.")
    ks.record_episode("d", [], "l", agent="peer", session="ses_given")
    ks.record_episode("e", [], "l", agent="peer")
    assert "not an episode" in ks.link_session("K1", "ses_x")["error"]
    assert "already linked to ses_given" in ks.link_session("K2", "ses_x")["error"]
    assert not ks.link_session("K9", "ses_x")["ok"]
    assert not ks.link_session("K3", "")["ok"]
    assert ks.link_session("K3", "ses_x", inferred=False)["ok"]
    assert ks.node("K3").episode["session_inferred"] is False
    ks.archive_node("K3")
    assert ks.link_session("K3", "ses_y")["ok"] is False


def test_status_open_and_wrap_link_sessions_so_a_wrapped_one_is_not_reported(
    project, fake_ollama, monkeypatch, tmp_path
):
    import rai.cli as cli
    from rai.memory import KnowledgeStore

    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    listing = [session(project, "ses_wrapped", now_ms - 60_000)]
    listing[0]["created"] = now_ms - 20 * 60_000
    exports = {"ses_wrapped": make_export("ses_wrapped", ["First.", "Second."])}
    fake = FakeOpenCode(monkeypatch, project, listing=listing, exports=exports)
    # The writer wrapped it, but the wrap could not record the session id.
    KnowledgeStore(project).record_episode("d", [], "l", agent="peer")
    out = runner.invoke(app, ["--project", str(project.root), "status"])
    assert out.exit_code == 0, out.output
    assert "ended without /wrap" not in out.output
    assert KnowledgeStore(project).node("K1").session == "ses_wrapped"
    assert (
        "Session: ses_wrapped (inferred)"
        in runner.invoke(
            app, ["--project", str(project.root), "show", "sessions"]
        ).output
    )

    # `rai open` links too, and ingests the session into the history.
    KnowledgeStore(project).record_episode("d2", [], "l", agent="peer", replaces="K1")
    fake.calls.clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_opencode_info", lambda: (True, 2, "2.3.2"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/opencode")
    monkeypatch.setattr(cli.os, "execv", lambda binary, args: None)
    assert runner.invoke(app, ["--project", str(project.root), "open"]).exit_code == 0
    assert KnowledgeStore(project).node("K2").session == "ses_wrapped"
    assert exports_made(fake) == ["ses_wrapped"]

    # So does recovering: a wrapped session is refused as already recorded.
    KnowledgeStore(project).record_episode("d3", [], "l", agent="peer")
    out = wrap_cli(project, "--from-session", "ses_wrapped")
    assert out.exit_code == 1 and "already recorded as" in out.output


def test_the_show_sessions_line_is_absent_for_an_unlinked_episode(project, fake_ollama):
    from rai.notes import read_notes

    ks = KnowledgeStore(project)
    ks.record_episode("d", [], "l", agent="peer", title="Untethered")
    ks.record_episode("e", [], "l", agent="peer", title="Tethered", session="ses_1")
    ks.link_session("K1", "ses_2")
    shown = read_notes(project, "sessions")
    assert "Session: ses_2 (inferred)" in shown
    assert "Session: ses_1\n" in shown + "\n"  # given, not inferred
    ks.record_episode("f", [], "l", agent="peer", title="Third")
    # Only the two linked episodes show a session line; the third shows none.
    assert read_notes(project, "sessions").count("Session:") == 2


# Recovering a session by id, and reporting the ones that ended without /wrap -------
from typer.testing import CliRunner  # noqa: E402

from rai.cli import app  # noqa: E402
from rai.memory import KnowledgeStore  # noqa: E402

runner = CliRunner()

LONG = "I think autonomy is something platforms ration out, and I want to say why. " * 3


def make_export(sid, user_texts, *, wrapped=False, project=None):
    messages = []
    for n, text in enumerate(user_texts):
        messages.append({"id": f"u{n}", "type": "user", "text": text})
        messages.append(
            {
                "id": f"a{n}",
                "type": "assistant",
                "agent": "peer",
                "content": [{"type": "text", "text": f"Reply {n}."}],
            }
        )
    if wrapped:
        messages.append(
            {
                "id": "w",
                "type": "assistant",
                "content": [{"type": "tool", "id": "t", "name": "rai_wrap_session"}],
            }
        )
    return {"info": {"id": sid, "title": sid}, "messages": messages}


def session(project, sid, updated, title=None):
    return {
        "id": sid,
        "title": title or sid,
        "updated": updated,
        "created": updated - 600000,
        "directory": str(project.root),
    }


# Epoch milliseconds, newest first.
T0 = int(datetime(2026, 11, 28, tzinfo=UTC).timestamp() * 1000)
NOW = datetime(2026, 12, 1, tzinfo=UTC)

REPLY = {
    "title": "Recovered session",
    "discussed": "Autonomy and rationing.",
    "understandings": [],
    "left_off": "Redraft chapter 2.",
    "possible_commitments": [],
}


def recovering(monkeypatch):
    monkeypatch.setattr("rai.wrap_recover.chat_json", lambda *a, **k: REPLY)


def wrap_cli(project, *args):
    return runner.invoke(app, ["--project", str(project.root), "wrap", *args])


def test_from_session_records_an_episode_with_that_session(
    project, fake_ollama, monkeypatch
):
    recovering(monkeypatch)
    FakeOpenCode(monkeypatch, project)
    out = wrap_cli(project, "--from-session", "ses_b")
    assert out.exit_code == 0, out.output
    assert "Recorded K1 from 2 turns." in out.output
    node = KnowledgeStore(project).node("K1")
    assert node.session == "ses_b" and node.author == "pipeline"
    assert "session_inferred" not in node.episode


def test_a_session_already_recorded_is_refused(project, fake_ollama, monkeypatch):
    recovering(monkeypatch)
    FakeOpenCode(monkeypatch, project)
    assert wrap_cli(project, "--from-session", "ses_b").exit_code == 0
    again = wrap_cli(project, "--from-session", "ses_b")
    assert again.exit_code == 1 and "already recorded as K1" in again.output
    assert len(KnowledgeStore(project).episodes()) == 1
    # Superseded episodes count too: the session was recorded once.
    KnowledgeStore(project).archive_node("K1")
    assert (
        "already recorded as K1" in wrap_cli(project, "--from-session", "ses_b").output
    )


def test_a_session_that_ran_wrap_is_refused_unless_forced(
    project, fake_ollama, monkeypatch
):
    recovering(monkeypatch)
    wrapped = make_export("ses_w", ["Hello there.", "And again."], wrapped=True)
    FakeOpenCode(
        monkeypatch,
        project,
        listing=[session(project, "ses_w", T0)],
        exports={"ses_w": wrapped},
    )
    out = wrap_cli(project, "--from-session", "ses_w")
    assert out.exit_code == 1 and "ran /wrap; nothing to recover" in out.output
    assert not KnowledgeStore(project).episodes()
    assert wrap_cli(project, "--from-session", "ses_w", "--force").exit_code == 0
    assert KnowledgeStore(project).node("K1").session == "ses_w"


def test_latest_skips_wrapped_trivial_and_recorded_sessions(
    project, fake_ollama, monkeypatch
):
    recovering(monkeypatch)
    listing = [
        session(project, "ses_wrapped", T0 + 5000),
        session(project, "ses_empty", T0 + 4000),
        session(project, "ses_wanted", T0 + 3000),
        session(project, "ses_older", T0 + 2000),
    ]
    exports = {
        "ses_wrapped": make_export("ses_wrapped", ["a", "b"], wrapped=True),
        "ses_empty": {
            "info": {"id": "ses_empty"},
            "messages": [{"type": "idle"}],
        },  # no user turn
        "ses_wanted": make_export("ses_wanted", ["Let's think.", "More."]),
        "ses_older": make_export("ses_older", ["Older.", "And more."]),
    }
    FakeOpenCode(monkeypatch, project, listing=listing, exports=exports)
    out = wrap_cli(project, "--from-session", "latest")
    assert out.exit_code == 0, out.output
    assert KnowledgeStore(project).node("K1").session == "ses_wanted"
    # Run again: the one just recorded is skipped, so the next candidate is chosen.
    assert wrap_cli(project, "--from-session", "latest").exit_code == 0
    assert KnowledgeStore(project).node("K2").session == "ses_older"
    last = wrap_cli(project, "--from-session", "latest")
    assert last.exit_code == 1 and "No session without /wrap" in last.output


def test_an_export_file_works_with_from_file_and_names_its_session(
    project, fake_ollama, monkeypatch, tmp_path
):
    recovering(monkeypatch)
    dump = tmp_path / "t.json"
    dump.write_text(json.dumps(export_fixture(project)))
    out = wrap_cli(project, "--from-file", str(dump))
    assert out.exit_code == 0 and "from 2 turns" in out.output
    assert KnowledgeStore(project).node("K1").session == "ses_b"
    # The same dump again is recognised, and --session overrides the name.
    again = wrap_cli(project, "--from-file", str(dump))
    assert "already recorded as K1" in again.output
    other = wrap_cli(project, "--from-file", str(dump), "--session", "ses_other")
    assert other.exit_code == 0
    assert KnowledgeStore(project).node("K2").session == "ses_other"


def test_exactly_one_source_must_be_given(project, tmp_path):
    neither = wrap_cli(project)
    assert neither.exit_code == 1 and "exactly one" in neither.output
    both = wrap_cli(
        project, "--from-file", str(tmp_path / "x"), "--from-session", "latest"
    )
    assert both.exit_code == 1 and "exactly one" in both.output


def test_without_opencode_from_session_points_at_from_file(project, monkeypatch):
    out = wrap_cli(project, "--from-session", "ses_b")  # no binary (conftest)
    assert out.exit_code == 1
    assert "not on PATH" in out.output
    assert "opencode session export <id> > file.json" in out.output


def make_listing(project):
    return {
        "listing": [
            session(project, "ses_new", T0 + 3000, "Fresh"),
            session(project, "ses_wrapped", T0 + 2000, "Wrapped"),
            session(project, "ses_smoke", T0 + 1000, "Smoke test"),
            session(
                project,
                "ses_old",
                int((NOW.timestamp() - 40 * 86400) * 1000),
                "Too old",
            ),
        ],
        "exports": {
            "ses_new": make_export("ses_new", ["First thought.", "Second thought."]),
            "ses_wrapped": make_export("ses_wrapped", ["a", "b"], wrapped=True),
            "ses_smoke": make_export("ses_smoke", ["hi"]),
            "ses_old": make_export("ses_old", [LONG]),
        },
    }


def exports_made(fake):
    return [c[2] for c in fake.calls if c[:2] == ["session", "export"]]


def test_unwrapped_sessions_skip_wrapped_slight_old_and_recorded_ones(
    project, fake_ollama, monkeypatch
):
    fake = FakeOpenCode(monkeypatch, project, **make_listing(project))
    found = oc.unwrapped_sessions(project, now=NOW)
    assert [s.id for s in found] == ["ses_new"]
    assert sorted(exports_made(fake)) == ["ses_new", "ses_smoke", "ses_wrapped"]
    # One long message counts as substantial (200 characters).
    fake.exports["ses_smoke"] = make_export("ses_smoke", [LONG])
    fake.listing[2]["updated"] += 1  # it changed, so it is looked at again
    assert [s.id for s in oc.unwrapped_sessions(project, now=NOW)] == [
        "ses_new",
        "ses_smoke",
    ]
    # Once recorded on an episode, a session is no longer reported.
    KnowledgeStore(project).record_episode("d", [], "l", session="ses_new")
    assert [s.id for s in oc.unwrapped_sessions(project, now=NOW)] == ["ses_smoke"]


def test_the_cache_is_used_until_a_session_is_updated(
    project, fake_ollama, monkeypatch
):
    fake = FakeOpenCode(monkeypatch, project, **make_listing(project))
    oc.unwrapped_sessions(project, now=NOW)
    cache_file = project.state_dir / "opencode_sessions.json"
    cache = json.loads(cache_file.read_text())
    assert cache["ses_new"]["wrapped"] is False and cache["ses_new"]["substantial"]
    assert cache["ses_wrapped"]["wrapped"] is True
    assert not list(project.state_dir.glob("*.tmp"))  # written atomically

    fake.calls.clear()
    assert [s.id for s in oc.unwrapped_sessions(project, now=NOW)] == ["ses_new"]
    assert exports_made(fake) == []  # nothing changed: no exports at all
    # One session is updated (it was wrapped since): only it is exported again.
    fake.listing[0]["updated"] += 60000
    fake.exports["ses_new"] = make_export(
        "ses_new", ["First.", "Second."], wrapped=True
    )
    assert oc.unwrapped_sessions(project, now=NOW) == []
    assert exports_made(fake) == ["ses_new"]


def test_the_limit_bounds_how_many_sessions_are_exported(
    project, fake_ollama, monkeypatch
):
    listing = [session(project, f"s{n}", T0 + n) for n in range(15)]
    exports = {f"s{n}": make_export(f"s{n}", ["x", "y"]) for n in range(15)}
    fake = FakeOpenCode(monkeypatch, project, listing=listing, exports=exports)
    found = oc.unwrapped_sessions(project, limit=4, now=NOW - timedelta(days=1))
    assert len(found) == 4 and [s.id for s in found] == ["s14", "s13", "s12", "s11"]
    assert len(exports_made(fake)) == 4


def test_a_session_that_cannot_be_exported_is_skipped(
    project, fake_ollama, monkeypatch
):
    data = make_listing(project)
    del data["exports"]["ses_new"]  # `export` fails for it
    FakeOpenCode(monkeypatch, project, **data)
    assert oc.unwrapped_sessions(project, now=NOW) == []


def test_status_lists_the_sessions_that_ended_without_a_wrap(
    project, fake_ollama, monkeypatch
):
    data = make_listing(project)
    FakeOpenCode(monkeypatch, project, **data)
    monkeypatch.setattr(oc, "datetime", _FrozenDatetime)
    out = runner.invoke(app, ["--project", str(project.root), "status"])
    assert out.exit_code == 0, out.output
    assert "1 session(s) ended without /wrap: ses_new (Fresh, 2026-11-28)" in out.output
    assert "Recover with `rai wrap --from-session <id>`." in out.output


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


def test_status_says_nothing_when_opencode_is_unavailable(project, fake_ollama):
    out = runner.invoke(app, ["--project", str(project.root), "status"])
    assert out.exit_code == 0 and "ended without /wrap" not in out.output


def test_open_ingests_new_sessions_and_mentions_the_cache_without_exporting(
    project, fake_ollama, monkeypatch, tmp_path
):
    import rai.cli as cli

    fake = FakeOpenCode(monkeypatch, project, **make_listing(project))
    monkeypatch.setattr(oc, "datetime", _FrozenDatetime)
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

    oc.unwrapped_sessions(project, now=NOW)  # what `rai status` does
    fake.calls.clear()
    out = runner.invoke(app, ["--project", str(project.root), "open"])
    assert out.exit_code == 0, out.output
    assert "1 earlier session(s) ended without /wrap; see `rai status`." in out.output
    assert exports_made(fake) == []  # already ingested: the cache, no exports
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


def test_latest_skips_one_turn_and_still_active_sessions(
    project, fake_ollama, monkeypatch
):
    recovering(monkeypatch)
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    listing = [
        session(project, "ses_active", now_ms - 2 * 60_000),  # two minutes ago
        session(project, "ses_oneline", now_ms - 3_600_000),
        session(project, "ses_real", now_ms - 7_200_000),
    ]
    exports = {
        "ses_active": make_export("ses_active", ["Still going.", "More."]),
        "ses_oneline": make_export("ses_oneline", ["hi"]),
        "ses_real": make_export("ses_real", ["A proper session.", "With two turns."]),
    }
    fake = FakeOpenCode(monkeypatch, project, listing=listing, exports=exports)
    out = wrap_cli(project, "--from-session", "latest")
    assert out.exit_code == 0, out.output
    assert "Skipping ses_active: it was active in the last 10 minutes" in out.output
    assert out.output.count("Skipping") == 1
    assert KnowledgeStore(project).node("K1").session == "ses_real"
    # The active one is not even exported, and naming it still works.
    assert "ses_active" not in exports_made(fake)
    assert wrap_cli(project, "--from-session", "ses_active").exit_code == 0
    assert KnowledgeStore(project).node("K2").session == "ses_active"


def test_a_session_that_will_not_export_does_not_stop_latest(
    project, fake_ollama, monkeypatch
):
    recovering(monkeypatch)
    listing = [
        session(project, "ses_broken", T0 + 5000),
        session(project, "ses_next", T0 + 3000),
    ]
    exports = {"ses_next": make_export("ses_next", ["One thought.", "Two thoughts."])}
    FakeOpenCode(monkeypatch, project, listing=listing, exports=exports)
    out = wrap_cli(project, "--from-session", "latest")  # ses_broken: export fails
    assert out.exit_code == 0, out.output
    assert KnowledgeStore(project).node("K1").session == "ses_next"
