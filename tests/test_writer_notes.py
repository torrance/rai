"""The writer's own ideas: authored notes, their sources-local files, `rai note`."""

from __future__ import annotations

import json
import sys

import anyio
from typer.testing import CliRunner

from rai.brief import build_brief
from rai.cli import app
from rai.ingest import ingest_local
from rai.memory import KnowledgeStore
from rai.notes import read_note
from rai.server import make_server
from rai.store import Store

from .conftest import SAMPLE

runner = CliRunner()


def call(server, name, **arguments):
    result = anyio.run(lambda: server.call_tool(name, arguments))
    return json.loads(result.content[0].text)


def test_a_note_the_agent_saves_as_the_writers_needs_their_words(project, fake_ollama):
    server = make_server(project)
    bad = call(server, "save_note", title="Mine", abstract="a.", author="writer")
    assert bad["data"]["ok"] is False and "writer_utterance" in bad["data"]["error"]
    assert KnowledgeStore(project).list_nodes() == []

    ok = call(
        server,
        "save_note",
        title="Autonomy is rationed",
        abstract="Autonomy is something platforms ration.",
        author="writer",
        writer_utterance="I think autonomy is something platforms ration out",
        agent="peer",
    )
    assert ok["data"]["ok"]
    node = KnowledgeStore(project).node(ok["data"]["id"])
    assert node.provenance.origin == "writer_record"
    assert node.provenance.voice == "writer"
    assert (node.author, node.recorded_by, node.confirmed_by_writer) == (
        "writer",
        "peer",
        True,
    )
    text = read_note(project, node.id)
    assert "Author: the writer (voice=writer)" in text
    assert "I think autonomy is something platforms ration out" in text
    hits = call(server, "search_notes", query="autonomy rationed")["data"]
    assert hits[0]["author"] == "writer" and hits[0]["provenance"]["voice"] == "writer"

    # An agent's own synthesis is never the writer's.
    mine = call(server, "save_note", title="Synthesis", abstract="b.", agent="peer")
    other = KnowledgeStore(project).node(mine["data"]["id"])
    assert other.provenance.voice == "research_agent" and other.author == "peer"
    assert "agent synthesis, not the writer's words" in read_note(project, other.id)


def test_agents_may_add_to_a_writers_note_but_not_rewrite_its_abstract(
    project, fake_ollama
):
    server = make_server(project)
    made = call(
        server,
        "save_note",
        title="Mine",
        abstract="My gist.",
        body="My thought.",
        author="writer",
        writer_utterance="my thought",
        agent="peer",
    )["data"]["id"]
    ks = KnowledgeStore(project)

    refused = call(
        server, "revise_note", note_id=made, abstract="Agent's gist.", agent="critic"
    )
    assert refused["data"]["ok"] is False
    assert "writer's own note" in refused["data"]["error"]
    assert ks.node(made).abstract == "My gist."

    added = call(
        server,
        "revise_note",
        note_id=made,
        body="My thought.\n\nAgent aside.",
        agent="critic",
    )
    assert added["data"]["ok"]
    node = ks.node(made)
    assert node.author == "writer" and node.provenance.voice == "writer"
    assert node.recorded_by == "critic" and "Agent aside." in node.body

    told = call(
        server,
        "revise_note",
        note_id=made,
        abstract="Sharper gist.",
        writer_utterance="make the gist sharper",
        agent="peer",
    )
    assert told["data"]["ok"]
    node = ks.node(made)
    assert node.abstract == "Sharper gist." and node.writer_utterance == (
        "make the gist sharper"
    )


def test_session_understandings_keep_whose_idea_they_were(project, fake_ollama):
    server = make_server(project)
    call(
        server,
        "wrap_session",
        discussed="Autonomy.",
        understandings=[
            {"text": "Autonomy is rationed by ratings", "author": "writer"},
            {"text": "Deactivation is the stick", "author": "agent"},
            "A plain string",
        ],
        left_off="Chapter 2.",
        agent="peer",
    )
    ep = KnowledgeStore(project).episodes()[0]
    assert [(u["text"], u["author"]) for u in ep["understandings_by"]] == [
        ("Autonomy is rationed by ratings", "writer"),
        ("Deactivation is the stick", "agent"),
        ("A plain string", "unknown"),
    ]
    assert ep["understandings"][0] == "Autonomy is rationed by ratings"
    brief = build_brief(project)
    after = brief.split("<writer_understandings", 1)[1]
    inner = after.split("</writer_understandings>")[0]
    assert 'voice="writer"' in inner and "Autonomy is rationed by ratings" in inner
    assert "Deactivation is the stick" not in inner
    # The agent's and the unattributed ones stay in the agent-voice block.
    head = brief.split("<writer_understandings", 1)[0]
    assert "Deactivation is the stick" in head and "A plain string" in head
    assert "Writer:" not in brief


def _ingest(project, name, role=None, cite=None, text=SAMPLE):
    (project.sources_local_dir / name).write_text(text)
    side = f"title: {name}\ncite_key: {cite or name.split('.')[0]}\n"
    if role:
        side += f"role: {role}\n"
    (project.sources_local_dir / f"{name}.yaml").write_text(side)


def test_sources_local_writer_notes_are_served_in_the_writers_voice(
    project, fake_ollama
):
    _ingest(project, "fieldnotes.md", role="writer_notes")
    _ingest(
        project,
        "book.md",
        text=SAMPLE.replace("Platform work", "Gig labour"),
    )
    report = ingest_local(project, say=lambda _: None)
    assert report.skipped == []
    store = Store(project)
    roles = {r["cite_key"]: r["role"] for r in store.sources()}
    store.close()
    assert roles == {"fieldnotes": "writer_notes", "book": "secondary"}

    server = make_server(project)
    res = call(server, "search_passages", query="flexibility illusory riders", limit=10)
    by_source = {h["cite_key"]: h for h in res["data"]}
    assert by_source["fieldnotes"]["voice"] == "writer"
    assert by_source["fieldnotes"]["origin"] == "writer_prose"
    assert by_source["book"]["voice"] == "source_author"
    assert "mixed sources" in res["provenance"]["warning"]

    only = call(
        server, "search_passages", query="flexibility illusory", sources=["fieldnotes"]
    )
    assert only["provenance"]["origin"] == "writer_prose"
    assert only["provenance"]["voice"] == "writer"

    read = call(server, "read_location", source="fieldnotes", location="seq:1")
    assert read["provenance"]["origin"] == "writer_prose"
    verified = call(
        server,
        "verify_quote",
        source="fieldnotes",
        quote="flexibility is largely illusory",
    )
    assert verified["provenance"]["voice"] == "writer"
    book = call(server, "read_location", source="book", location="seq:1")
    assert book["provenance"]["voice"] == "source_author"

    cards = call(server, "search_passages", query="x", kind="card")
    assert cards["provenance"]["origin"] == "pipeline_summary"


def test_an_unknown_role_is_reported_and_ignored(project, fake_ollama):
    _ingest(project, "oddly.md", role="diary")
    report = ingest_local(project, say=lambda _: None)
    assert any("unknown role 'diary'" in why for _, why in report.skipped)
    store = Store(project)
    assert store.source("oddly")["role"] == "secondary"
    store.close()


def _editor(tmp_path, body):
    """An $EDITOR that runs a snippet over the file it is given."""
    script = tmp_path / "editor.py"
    script.write_text(
        "import sys, pathlib\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "text = p.read_text()\n"
        f"{body}\n"
        "p.write_text(text)\n"
    )
    return f"{sys.executable} {script}"


def test_rai_note_add_edit_and_archive(project, fake_ollama, tmp_path, monkeypatch):
    args = ["--project", str(project.root), "note"]
    monkeypatch.setenv(
        "EDITOR",
        _editor(
            tmp_path,
            "text = text.replace('title: ', 'title: My own idea', 1)\n"
            "text = text.replace('abstract: ', 'abstract: Ratings ration autonomy.',"
            " 1)\n"
            "text = text.rstrip() + '\\nThe body of my idea.\\n'",
        ),
    )
    out = runner.invoke(app, [*args, "add"])
    assert out.exit_code == 0 and "Saved K1." in out.output
    node = KnowledgeStore(project).node("K1")
    assert node.title == "My own idea" and node.body == "The body of my idea."
    assert (node.author, node.recorded_by) == ("writer", "cli")
    assert node.provenance.voice == "writer"
    assert node.writer_utterance == "The body of my idea."

    # Unchanged file: nothing is recorded.
    monkeypatch.setenv("EDITOR", _editor(tmp_path, "pass"))
    assert "No changes." in runner.invoke(app, [*args, "edit", "K1"]).output
    assert len(KnowledgeStore(project).node_history("K1")) == 1

    monkeypatch.setenv(
        "EDITOR",
        _editor(tmp_path, "text = text.replace('Ratings ration', 'Scores ration')"),
    )
    out = runner.invoke(app, [*args, "edit", "K1"])
    assert out.exit_code == 0 and "Updated K1." in out.output
    node = KnowledgeStore(project).node("K1")
    assert node.abstract == "Scores ration autonomy." and node.author == "writer"
    assert len(KnowledgeStore(project).node_history("K1")) == 2

    # An agent's note the writer edits becomes theirs.
    server = make_server(project)
    agent_note = call(
        server, "save_note", title="Agentic", abstract="Old gist.", agent="peer"
    )["data"]["id"]
    monkeypatch.setenv(
        "EDITOR", _editor(tmp_path, "text = text.replace('Old gist.', 'My gist.')")
    )
    declined = runner.invoke(app, [*args, "edit", agent_note], input="n\n")
    assert declined.exit_code == 0 and "Make this note yours" in declined.output
    kept = KnowledgeStore(project).node(agent_note)
    assert kept.author == "peer" and kept.provenance.voice == "research_agent"
    assert kept.confirmed_by_writer  # their edit endorses it; it is not theirs
    monkeypatch.setenv(
        "EDITOR", _editor(tmp_path, "text = text.replace('My gist.', 'My gist!')")
    )
    assert runner.invoke(app, [*args, "edit", agent_note], input="y\n").exit_code == 0
    edited = KnowledgeStore(project).node(agent_note)
    assert edited.author == "writer" and edited.provenance.voice == "writer"

    out = runner.invoke(app, [*args, "archive", "K1", "--note", "superseded"])
    assert out.exit_code == 0 and "Archived K1." in out.output
    assert KnowledgeStore(project).node("K1").lifecycle.value == "archived"
    assert runner.invoke(app, [*args, "edit", "K99"]).exit_code == 1


def test_rai_note_add_without_a_title_saves_nothing(project, tmp_path, monkeypatch):
    monkeypatch.setenv("EDITOR", _editor(tmp_path, "pass"))
    out = runner.invoke(app, ["--project", str(project.root), "note", "add"])
    assert out.exit_code == 1 and "needs a title and an abstract" in out.output
    assert KnowledgeStore(project).list_nodes() == []


def _writers_note(server, body="My thought."):
    return call(
        server,
        "save_note",
        title="Mine",
        abstract="My gist.",
        body=body,
        author="writer",
        writer_utterance="my thought",
        agent="peer",
    )["data"]["id"]


def test_an_agent_cannot_replace_or_retitle_a_writers_note(project, fake_ollama):
    server = make_server(project)
    made = _writers_note(server)
    ks = KnowledgeStore(project)

    replaced = call(
        server,
        "revise_note",
        note_id=made,
        title="Agent title",
        body="Entirely written by the agent.",
        agent="peer",
    )["data"]
    assert replaced["ok"] is False and "title and abstract" in replaced["error"]

    rewritten = call(
        server,
        "revise_note",
        note_id=made,
        body="Entirely written by the agent.",
        agent="peer",
    )["data"]
    assert rewritten["ok"] is False and "not rewrite or replace" in rewritten["error"]
    node = ks.node(made)
    assert node.body == "My thought." and node.title == "Mine"


def test_an_agent_may_append_to_a_writers_note_and_is_named_for_it(
    project, fake_ollama
):
    server = make_server(project)
    made = _writers_note(server)
    ks = KnowledgeStore(project)
    ok = call(
        server,
        "revise_note",
        note_id=made,
        body="My thought.\n\nA relevant source is smith2020.",
        agent="peer",
    )
    assert ok["data"]["ok"]
    call(
        server,
        "revise_note",
        note_id=made,
        body=ks.node(made).body + "\n\nAnd a counter-example.",
        agent="critic",
    )
    node = ks.node(made)
    assert node.body.startswith("My thought.\n\n---\nAdded by peer (")
    assert "A relevant source is smith2020." in node.body
    assert "Added by critic (" in node.body and "And a counter-example." in node.body
    # The writer's words are intact, and it is still theirs, with who else touched it.
    assert (node.author, node.provenance.voice) == ("writer", "writer")
    assert node.contributors == ["peer", "critic"]
    assert "added to by peer, critic" in read_note(project, made)

    from rai.memory_render import render_memory

    render_memory(project)
    text = next(project.reports_dir.glob("memory/K1 - *.md")).read_text()
    assert "*Added to by peer, critic.*" in text
    # Sending the body back unchanged is a no-op, not an addition.
    again = call(server, "revise_note", note_id=made, body=node.body, agent="peer")
    assert again["data"]["ok"]


def test_the_writer_can_still_rewrite_their_own_note(project, fake_ollama):
    server = make_server(project)
    made = _writers_note(server)
    done = call(
        server,
        "revise_note",
        note_id=made,
        title="Retitled",
        body="Rewritten by me.",
        writer_utterance="rewrite it so",
        agent="peer",
    )["data"]
    assert done["ok"]
    node = KnowledgeStore(project).node(made)
    assert node.title == "Retitled" and node.body == "Rewritten by me."


def _agents_note(server):
    return call(
        server,
        "save_note",
        title="Agentic",
        abstract="Old gist.",
        body="Agent text.",
        agent="peer",
    )["data"]["id"]


def test_a_thin_yes_endorses_an_agents_note_without_making_it_theirs(
    project, fake_ollama
):
    server = make_server(project)
    made = _agents_note(server)
    done = call(
        server,
        "revise_note",
        note_id=made,
        abstract="Tighter gist.",
        writer_utterance="yes, update it",
        agent="peer",
    )["data"]
    assert done["ok"]
    node = KnowledgeStore(project).node(made)
    assert node.author == "peer" and node.confirmed_by_writer
    assert node.writer_utterance == "yes, update it"
    assert node.provenance.origin == "agent_memory"
    assert node.provenance.voice == "research_agent"
    assert node.provenance.warning == "Agent synthesis, reviewed by the writer"
    text = read_note(project, made)
    assert "agent synthesis, reviewed by the writer, not their words" in text
    assert 'they said: "yes, update it"' in text
    # A later agent change is not covered by that endorsement.
    call(server, "revise_note", note_id=made, body="Agent text, changed.", agent="peer")
    assert not KnowledgeStore(project).node(made).confirmed_by_writer


def test_ownership_moves_only_on_an_explicit_request_with_their_words(
    project, fake_ollama
):
    server = make_server(project)
    made = _agents_note(server)
    refused = call(
        server, "revise_note", note_id=made, make_writer_note=True, agent="peer"
    )["data"]
    assert refused["ok"] is False and "writer_utterance" in refused["error"]
    assert KnowledgeStore(project).node(made).author == "peer"
    done = call(
        server,
        "revise_note",
        note_id=made,
        make_writer_note=True,
        writer_utterance="that's my idea, keep it as mine",
        agent="peer",
    )
    assert done["data"]["ok"]
    node = KnowledgeStore(project).node(made)
    assert (node.author, node.provenance.voice) == ("writer", "writer")
    assert node.writer_utterance == "that's my idea, keep it as mine"


def test_the_writers_notes_have_their_own_block_in_the_briefing(project, fake_ollama):
    import re
    import xml.etree.ElementTree as ET

    server = make_server(project)
    mine = _writers_note(server)
    call(
        server,
        "revise_note",
        note_id=mine,
        body="My thought.\n\nA source: smith2020.",
        agent="peer",
    )
    call(
        server,
        "save_note",
        title="Agent synthesis",
        abstract="An agent's gist.",
        agent="peer",
    )
    brief = build_brief(project)
    root = ET.fromstring(brief)
    children = {c.tag: c for c in root}
    assert {"writer_notes", "working_memory"} <= set(children)
    block = children["writer_notes"]
    assert block.attrib["origin"] == "writer_record"
    assert block.attrib["voice"] == "writer"
    assert block.attrib["epistemic_status"] == "authoritative"
    assert block.attrib["count"] == "1"
    note = block.find("note")
    assert note.attrib["id"] == mine and note.attrib["author"] == "writer"
    assert note.attrib["added_to"] == "peer"
    # The agent's note is agent memory and the writer's is not in it.
    memory = children["working_memory"]
    assert memory.attrib["origin"] == "agent_memory"
    assert "Agent synthesis" in "".join(memory.itertext())
    assert "Mine" not in "".join(memory.itertext())
    assert re.search(r"1 durable note,", "".join(memory.itertext()))


def test_with_no_notes_of_theirs_there_is_no_writer_notes_block(project, fake_ollama):
    server = make_server(project)
    call(server, "save_note", title="Agentic", abstract="a.", agent="peer")
    assert "<writer_notes" not in build_brief(project)


def test_the_writers_notes_outlast_agent_notes_when_the_briefing_is_squeezed(
    project, fake_ollama, monkeypatch
):
    import rai.brief as brief_module
    from rai.config import estimate_tokens

    ks = KnowledgeStore(project)
    gist = "A fairly long gist that takes up space in the briefing. " * 6
    for i in range(40):
        ks.create_node(title=f"Agent note {i}", abstract=gist)
    for i in range(5):
        ks.create_node(
            title=f"My idea {i}",
            abstract=gist,
            author="writer",
            writer_utterance="mine",
            confirmed_by_writer=True,
        )
    full = build_brief(project)
    assert full.count("My idea ") == 5 and full.count("Agent note ") == 8
    # Squeeze: the agent's notes give way first.
    monkeypatch.setattr(brief_module, "BUDGET_TOKENS", int(estimate_tokens(full) * 0.8))
    text = build_brief(project)
    assert estimate_tokens(text) <= brief_module.BUDGET_TOKENS
    assert text.count("My idea ") == 5
    assert text.count("Agent note ") < 8
    # Squeezed harder, the writer's are cut last and only to their titles' worth.
    monkeypatch.setattr(brief_module, "BUDGET_TOKENS", int(estimate_tokens(full) * 0.6))
    harder = build_brief(project)
    assert harder.count("Agent note ") == 0
    assert harder.count("My idea ") >= 4


def test_recovered_understandings_name_who_attributed_them(project, fake_ollama):
    ks = KnowledgeStore(project)
    ks.record_episode(
        "Recovered",
        [{"text": "Rationing of autonomy", "author": "writer"}],
        "Left.",
        author="pipeline",
        recorded_by="wrap_recover",
    )
    brief = build_brief(project)
    inner = brief.split("<writer_understandings", 1)[1].split(">", 1)[0]
    assert 'reported_by="wrap_recover"' in inner and 'voice="writer"' in inner
    ks.record_episode(
        "Live", [{"text": "Another", "author": "writer"}], "Left again.", agent="peer"
    )
    inner = build_brief(project).split("<writer_understandings", 1)[1].split(">", 1)[0]
    assert 'reported_by="peer"' in inner


def test_note_edit_help_says_you_are_asked(project):
    out = runner.invoke(app, ["note", "edit", "--help"])
    assert "you are asked whether it becomes yours" in " ".join(out.output.split())
    assert "the note becomes yours" not in out.output
