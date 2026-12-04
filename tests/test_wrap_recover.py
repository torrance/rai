"""Recovering a session that ended without /wrap."""

from __future__ import annotations

import json

import anyio
from typer.testing import CliRunner

from rai.cli import app
from rai.memory import CommitmentsStore, KnowledgeStore
from rai.server import make_server
from rai.tending import pending_tend_plan
from rai.wrap_recover import load_transcript, recover_session

runner = CliRunner()

TURNS = [
    {"role": "user", "text": "Let's drop the Weber comparison from chapter 2."},
    {"role": "assistant", "text": "Understood. Weber's thesis fits ch. 3."},
    {"role": "user", "text": "I think autonomy is something platforms ration out."},
    {"role": "assistant", "text": "I will treat the Marx material as settled, then."},
    {"role": "user", "text": "Fine. I've read the Hahnel chapter already."},
]


def write(tmp_path, turns=TURNS, name="session.json"):
    path = tmp_path / name
    path.write_text(json.dumps(turns))
    return path


def fake_model(reply):
    seen = []

    def chat(project, system, user, schema, retries=1, *, stage=""):
        seen.append((stage, user))
        return reply

    chat.seen = seen
    return chat


REPLY = {
    "title": "Dropping Weber from chapter two",
    "discussed": "Weber came out of chapter 2 and autonomy was framed as rationed.",
    "understandings": [
        {
            "text": "Autonomy is rationed by platforms",
            "author": "writer",
            "quote": "autonomy is something platforms ration out",
        },
        {"text": "Weber fits chapter 3", "author": "agent"},
        # Attributed to the writer, but with no words of theirs to show for it,
        # or words they never wrote: recorded as unknown.
        {"text": "Ratings matter most", "author": "writer"},
        {
            "text": "Deactivation is arbitrary",
            "author": "writer",
            "quote": "deactivation is completely arbitrary",
        },
    ],
    "left_off": "Redraft chapter 2 without Weber.",
    "possible_commitments": [
        {"quote": "drop the Weber comparison from chapter 2", "turn": "T1"},
        {"quote": "I've read the Hahnel chapter already", "turn": "T5"},
        # Not the writer's words: the agent said it; and one that was never said.
        {"quote": "treat the Marx material as settled", "turn": "T4"},
        {"quote": "we should abolish the platform", "turn": "T9"},
    ],
}


def test_a_transcript_loads_from_json_lines_and_content_blocks(tmp_path):
    jl = tmp_path / "s.jsonl"
    jl.write_text(
        json.dumps({"role": "user", "content": [{"type": "text", "text": "Hello"}]})
        + "\n"
        + json.dumps({"role": "assistant", "content": "Hi"})
        + "\n\n"
    )
    turns = load_transcript(jl)
    assert [(t.n, t.who, t.text) for t in turns] == [
        (1, "writer", "Hello"),
        (2, "agent", "Hi"),
    ]
    wrapped = tmp_path / "m.json"
    wrapped.write_text(json.dumps({"messages": [{"role": "human", "text": "x"}]}))
    assert load_transcript(wrapped)[0].who == "writer"


def test_recovery_records_a_pipeline_episode_and_only_asks_questions(
    project, fake_ollama, monkeypatch, tmp_path
):
    model = fake_model(REPLY)
    monkeypatch.setattr("rai.wrap_recover.chat_json", model)
    turns = load_transcript(write(tmp_path))
    result = recover_session(project, turns, session="ses_abc")
    assert result["ok"] and result["questions"] == 2
    assert result["dropped_commitments"] == 2
    assert model.seen[0][0] == "summarising" and "[T1 writer]" in model.seen[0][1]

    node = KnowledgeStore(project).node(result["id"])
    assert node.title == "Dropping Weber from chapter two"
    assert (node.author, node.recorded_by, node.session) == (
        "pipeline",
        "wrap_recover",
        "ses_abc",
    )
    assert node.provenance.origin == "pipeline_summary"
    episode = KnowledgeStore(project).episodes()[0]
    assert [(u["text"], u["author"]) for u in episode["understandings_by"]] == [
        ("Autonomy is rationed by platforms", "writer"),
        ("Weber fits chapter 3", "agent"),
        ("Ratings matter most", "unknown"),
        ("Deactivation is arbitrary", "unknown"),
    ]
    assert result["downgraded_understandings"] == 2

    plan = pending_tend_plan(project)
    asks = [op for op in plan.operations if op.action == "ask_writer"]
    assert len(asks) == 2
    assert 'you said: "drop the Weber comparison from chapter 2"' in asks[0].question
    assert 'you said: "I\'ve read the Hahnel chapter already"' in asks[1].question
    for op in asks:
        assert "Marx" not in op.question and "abolish" not in op.question
    # Nothing speaks for the writer until they answer.
    assert CommitmentsStore(project).list_decisions() == []
    assert CommitmentsStore(project).reading_statuses() == {}


def test_running_recovery_twice_does_not_repeat_the_questions(
    project, fake_ollama, monkeypatch, tmp_path
):
    monkeypatch.setattr("rai.wrap_recover.chat_json", fake_model(REPLY))
    turns = load_transcript(write(tmp_path))
    recover_session(project, turns)
    recover_session(project, turns)
    ops = pending_tend_plan(project).operations
    assert len([o for o in ops if o.action == "ask_writer"]) == 2


def test_a_transcript_without_the_writer_is_refused(project, tmp_path):
    turns = load_transcript(write(tmp_path, [{"role": "assistant", "text": "Hello"}]))
    res = recover_session(project, turns)
    assert res["ok"] is False and "no turns from the writer" in res["error"]


def test_the_wrap_command_recovers_from_a_file(
    project, fake_ollama, monkeypatch, tmp_path
):
    monkeypatch.setattr("rai.wrap_recover.chat_json", fake_model(REPLY))
    out = runner.invoke(
        app,
        [
            "--project",
            str(project.root),
            "wrap",
            "--from-file",
            str(write(tmp_path)),
            "--session",
            "ses_1",
        ],
    )
    assert out.exit_code == 0, out.output
    assert "Recorded K1 from 5 turns." in out.output
    assert "2 question(s) wait for you" in out.output
    assert "Redraft chapter 2 without Weber." in project.brief_path.read_text()
    bad = tmp_path / "empty.json"
    bad.write_text("[]")
    assert (
        runner.invoke(
            app, ["--project", str(project.root), "wrap", "--from-file", str(bad)]
        ).exit_code
        == 1
    )


def test_wrap_session_can_record_the_session_id(project, fake_ollama):
    server = make_server(project)
    anyio.run(
        lambda: server.call_tool(
            "wrap_session",
            {
                "discussed": "d",
                "understandings": [],
                "left_off": "l",
                "agent": "peer",
                "session": "ses_xyz",
            },
        )
    )
    assert KnowledgeStore(project).node("K1").session == "ses_xyz"
