"""Authorship fields on ledger records, and provenance derived from them."""

from __future__ import annotations

import json

import anyio
from typer.testing import CliRunner

from rai.audit import audit
from rai.cli import app
from rai.memory import CommitmentsStore, KnowledgeStore
from rai.provenance import Author, Origin, provenance_for
from rai.server import make_server

runner = CliRunner()


def call(server, name, **arguments):
    result = anyio.run(lambda: server.call_tool(name, arguments))
    return json.loads(result.content[0].text)


def write_events(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps({"ts": "2026-11-01T00:00:00+00:00", **e}) + "\n"
            for e in events
        ),
        encoding="utf-8",
    )


def test_provenance_is_the_writers_only_when_the_writer_wrote_and_confirmed():
    assert provenance_for("writer", confirmed_by_writer=True).origin == "writer_record"
    assert provenance_for("writer", confirmed_by_writer=False).origin == "agent_memory"
    for author in ("peer", "critic", "agent", "tend", "harness"):
        # An agent cannot become the writer by claiming the writer confirmed it.
        assert provenance_for(author, confirmed_by_writer=True).origin == "agent_memory"
    pipeline = provenance_for(
        Author.PIPELINE, confirmed_by_writer=True, stage="chapter_note"
    )
    assert pipeline.origin == "pipeline_summary"
    assert pipeline.model_stage == "chapter_note"


def test_nothing_an_agent_authors_is_labelled_a_writer_record(project, fake_ollama):
    (project.drafts_dir / "a.md").write_text("# A\n\nText.\n")
    cs = CommitmentsStore(project)
    cs._append(
        {
            "entity": "anchor",
            "event": "upsert_claim",
            "id": "a-c01",
            "draft_path": "drafts/a.md",
            "chapter": "a",
            "para": 1,
            "claim": "c",
            "status": "unchecked",
            "evidence": [],
            "author": "pipeline",
            "confirmed_by_writer": False,
        }
    )
    server = make_server(project)
    call(server, "raise_objections", file="drafts/a.md",
         objections=[{"paras": "1", "summary": "weak"}], agent="critic")
    call(server, "update_claim", claim_id="a-c01", status="supported",
         evidence=[{"citation": "[@x]", "note": "n"}], agent="peer")
    call(server, "save_note", title="T", abstract="A.", agent="peer")
    call(server, "save_candidate", title="W", url_or_doi="10.1/x", serves="Q1",
         claim="c", evidence="e", standing="s", fit="f", read_depth="abstract",
         access="open", verdict="skip: no", agent="peer")
    call(server, "wrap_session", discussed="d", understandings=["u"], left_off="l",
         agent="critic")

    report = audit(project)
    assert report.writer_records == [] and report.ok

    ledger = [json.loads(x) for x in project.commitments_path.read_text().splitlines()]
    authored = {(e["event"], e["author"], e.get("recorded_by", "")) for e in ledger}
    assert ("raise_objection", "critic", "critic") in authored
    assert ("update_claim", "peer", "peer") in authored
    assert ("propose", "peer", "peer") in authored
    nodes = {n.kind.value: n for n in KnowledgeStore(project).nodes_state().values()}
    assert nodes["concept_note"].author == "peer"
    assert nodes["episode"].author == "critic"
    assert all(n.provenance.origin == "agent_memory" for n in nodes.values())

    # What the writer says, recorded through the tools, is theirs.
    call(server, "record_decision", text="Keep Weber", writer_utterance="Keep Weber in",
         agent="peer")
    call(server, "resolve_objection", objection_id="O1", status="dismissed",
         writer_utterance="fine, drop it", agent="critic")
    call(server, "decide_candidate", candidate_id="C1", decision="shortlisted",
         writer_utterance="C1 looks good", agent="peer")
    report = audit(project)
    assert {(r.kind, r.id, r.author, r.recorded_by) for r in report.writer_records} == {
        ("decision", "D1", "writer", "peer"),
        ("objection disposition", "O1", "writer", "critic"),
        ("candidate decision", "C1", "writer", "peer"),
    }
    assert report.ok and report.decisions_without_utterance == []

    cand = CommitmentsStore(project).candidates()[0]
    assert cand["assessment_provenance"]["origin"] == "agent_memory"
    assert cand["decision_provenance"]["origin"] == "writer_record"
    assert cand["decision_utterance"] == "C1 looks good"


def test_candidate_assessment_stays_the_agents_before_and_after_a_decision(project):
    cs = CommitmentsStore(project)
    cs.propose_candidate({"url_or_doi": "10.1/y", "title": "W"}, agent="peer")
    cand = cs.candidates()[0]
    assert cand["decision_provenance"] is None
    cs.decide_candidate("C1", "dismissed", writer_utterance="no thanks", agent="peer")
    cand = cs.candidates()[0]
    assert cand["assessment_provenance"]["origin"] == "agent_memory"
    assert cand["decision_provenance"]["voice"] == "writer"
    cs.decide_candidate("C1", "proposed")
    assert cs.candidates()[0]["decision_provenance"] is None


def test_record_decision_without_the_writers_words_warns_but_records(project):
    server = make_server(project)
    res = call(server, "record_decision", text="Drop chapter 4")
    assert res["data"]["ok"] and res["data"]["id"] == "D1"
    assert any("writer_utterance" in w for w in res["warnings"])
    report = audit(project)
    # A decision in the writer's name with none of their words fails the audit.
    assert [r.id for r in report.missing_utterance] == ["D1"] and not report.ok

    ok = call(server, "record_decision", text="Keep chapter 5",
              writer_utterance="Keep chapter 5, definitely", agent="peer")
    assert not ok.get("warnings")
    d2 = {d["id"]: d for d in CommitmentsStore(project).list_decisions()}["D2"]
    assert d2["writer_utterance"] == "Keep chapter 5, definitely"
    assert d2["recorded_by"] == "peer" and d2["author"] == "writer"


def test_old_events_without_authorship_fields_replay_with_sensible_defaults(project):
    write_events(
        project.commitments_path,
        [
            {"entity": "decision", "event": "decide", "id": "D1", "text": "Old call"},
            {"entity": "reading", "event": "set", "source_key": "k", "cite_key": "k",
             "status": "read"},
            {"entity": "candidate", "event": "propose", "id": "C1", "ref": "10.1/z"},
            {"entity": "candidate", "event": "decide", "id": "C1",
             "decision": "shortlisted"},
            {"entity": "anchor", "event": "raise_objection", "id": "O1",
             "file": "drafts/a.md", "summary": "s"},
            {"entity": "anchor", "event": "resolve_objection", "id": "O1",
             "status": "dismissed"},
            {"entity": "anchor", "event": "raise_objection", "id": "O2",
             "file": "drafts/a.md", "summary": "s2"},
            {"entity": "anchor", "event": "upsert_claim", "id": "a-c01",
             "chapter": "a", "claim": "c", "status": "unchecked"},
            {"entity": "anchor", "event": "upsert_claim", "id": "a-c02",
             "chapter": "a", "claim": "c2", "status": "supported",
             "evidence": [{"note": "n"}]},
            {"entity": "anchor", "event": "update_claim", "id": "a-c01",
             "status": "contradicted", "evidence": []},
        ],
    )
    cs = CommitmentsStore(project)
    d = cs.decisions_state()["D1"]
    assert (d.author, d.confirmed_by_writer, d.legacy) == ("writer", True, True)
    assert d.provenance.origin == Origin.WRITER_RECORD
    r = cs.reading_records()[0]
    assert (r.author, r.provenance.origin) == ("writer", Origin.WRITER_RECORD)
    cand = cs.candidates()[0]
    assert cand["assessment_provenance"]["origin"] == "agent_memory"
    assert cand["decision_provenance"]["origin"] == "writer_record"
    anchors = cs._anchors_state()
    # The objection is the critic's; the writer's dismissal of it is theirs.
    assert anchors["O1"].author == "critic"
    assert anchors["O1"].provenance.origin == Origin.AGENT_MEMORY
    assert anchors["O1"].disposition_provenance.origin == Origin.WRITER_RECORD
    assert anchors["O2"].disposition_provenance is None  # never resolved
    assert (anchors["O2"].author, anchors["O2"].provenance.origin) == (
        "critic",
        Origin.AGENT_MEMORY,
    )
    assert anchors["a-c02"].provenance.origin == Origin.AGENT_MEMORY  # carried check
    assert anchors["a-c01"].author == "peer"
    assert anchors["a-c01"].provenance.origin == Origin.AGENT_MEMORY
    assert all(a.legacy for a in anchors.values())


def test_old_knowledge_events_are_agent_notes(project):
    write_events(
        project.knowledge_path,
        [{"event": "create", "id": "K1", "kind": "concept_note", "title": "T",
          "abstract": "A.", "body": "", "source_keys": [], "citations": [],
          "links": {}}],
    )
    node = KnowledgeStore(project).node("K1")
    assert (node.author, node.confirmed_by_writer) == ("agent", False)
    assert node.legacy
    assert node.provenance.origin == Origin.AGENT_MEMORY


def test_a_superseded_note_keeps_its_authors_voice(project, fake_ollama):
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="1.", author="writer",
                   writer_utterance="my idea", confirmed_by_writer=True)
    ks.create_node(title="Two", abstract="2.")
    # Merging a writer's note is the writer's act, not an agent's.
    merged = ks.consolidate_nodes(
        ["K1", "K2"],
        title="M",
        abstract="m.",
        author="writer",
        writer_utterance="merge them",
        confirmed_by_writer=True,
    )
    assert merged["ok"]
    k1 = ks.node("K1")
    assert k1.provenance.origin == Origin.WRITER_RECORD
    assert k1.provenance.epistemic_status == "superseded"


def test_decisions_view_and_audit_command_show_who_said_what(project):
    cs = CommitmentsStore(project)
    cs.record_decision("Keep Weber", writer_utterance="Keep Weber in", agent="peer")
    with project.commitments_path.open("a") as fh:
        fh.write(json.dumps({"entity": "decision", "event": "decide", "id": "D2",
                             "text": "Old call"}) + "\n")
    from rai.notes import read_notes

    view = read_notes(project, "decisions")
    assert 'writer said: "Keep Weber in"' in view and "recorded by: peer" in view
    assert "recorded before authorship was tracked" in view

    out = runner.invoke(app, ["--project", str(project.root), "audit"])
    assert out.exit_code == 0
    assert "decision D1: author=writer, recorded by peer" in out.output
    assert "decision D2: author=writer, legacy" in out.output
    assert "Recorded without a quote of the writer's words" in out.output
    assert "decision D2 (legacy): Old call" in out.output


# What `rai audit` can actually catch ----------------------------------------------
def _audit_cli(project):
    return runner.invoke(app, ["--project", str(project.root), "audit"])


def test_a_clean_project_passes_the_audit(project, fake_ollama):
    KnowledgeStore(project).create_node(title="Agent", abstract="a.")
    CommitmentsStore(project).record_decision(
        "Keep Weber", writer_utterance="Keep Weber in", agent="peer"
    )
    out = _audit_cli(project)
    assert out.exit_code == 0 and "PROBLEM" not in out.output


def test_a_writer_note_with_none_of_their_words_fails_the_audit(project, fake_ollama):
    ks = KnowledgeStore(project)
    ks.create_node(
        title="Mine?", abstract="Said to be mine.", author="writer",
        confirmed_by_writer=True,  # but no writer_utterance
    )
    ks.create_node(
        title="Mine", abstract="Really mine.", author="writer",
        confirmed_by_writer=True, writer_utterance="really mine",
    )
    report = audit(project)
    assert [(r.kind, r.id) for r in report.missing_utterance] == [("note", "K1")]
    assert not report.ok
    out = _audit_cli(project)
    assert out.exit_code == 1
    assert "in the writer's name with none of their words" in out.output
    assert "note K1: Mine?" in out.output


def test_an_older_decision_without_a_quote_is_listed_but_not_a_failure(project):
    write_events(
        project.commitments_path,
        [{"entity": "decision", "event": "decide", "id": "D1", "text": "Old call"}],
    )
    report = audit(project)
    assert report.ok and [r.id for r in report.unquoted] == ["D1"]
    assert report.unquoted[0].legacy


def test_a_writers_note_changed_by_someone_else_fails_but_an_addition_does_not(
    project, fake_ollama
):
    ks = KnowledgeStore(project)
    ks.create_node(
        title="Mine", abstract="My gist.", body="My thought.",
        author="writer", writer_utterance="my thought", confirmed_by_writer=True,
    )
    ks.create_node(
        title="Also mine", abstract="Other gist.", body="Other thought.",
        author="writer", writer_utterance="other", confirmed_by_writer=True,
    )
    # An open addition by an agent is allowed and is only listed.
    ks.revise_node("K1", body="My thought.\n\nSource: smith2020.",
                   author="peer", recorded_by="peer")
    report = audit(project)
    assert report.ok
    assert [(r.id, r.detail) for r in report.added_to] == [("K1", "added to by peer")]

    # What older versions allowed: an agent replacing the writer's whole body.
    with project.knowledge_path.open("a") as fh:
        fh.write(json.dumps({
            "event": "revise", "id": "K2", "kind": "concept_note",
            "title": "Also mine", "abstract": "Other gist.",
            "body": "Written entirely by the agent.", "source_keys": [],
            "citations": [], "links": {}, "author": "peer", "recorded_by": "peer",
            "confirmed_by_writer": False,
        }) + "\n")
    report = audit(project)
    assert not report.ok
    assert [(r.id, r.detail) for r in report.altered_writer_notes] == [
        ("K2", "body no longer as the writer left it")
    ]
    out = _audit_cli(project)
    assert out.exit_code == 1
    assert "the writer's own note, changed by someone else" in out.output

    # A changed title or abstract is caught too.
    with project.knowledge_path.open("a") as fh:
        fh.write(json.dumps({
            "event": "revise", "id": "K1", "kind": "concept_note",
            "title": "Mine", "abstract": "Reworded by the agent.",
            "body": "My thought.", "source_keys": [], "citations": [], "links": {},
            "author": "peer", "recorded_by": "peer", "confirmed_by_writer": False,
        }) + "\n")
    changed = {r.id: r.detail for r in audit(project).altered_writer_notes}
    assert changed["K1"] == "title or abstract no longer as the writer left it"


def test_candidate_decisions_are_listed_and_a_missing_quote_is_noted(
    project, fake_ollama
):
    cs = CommitmentsStore(project)
    cs.propose_candidate({"url_or_doi": "10.1/a", "title": "A"}, agent="peer")
    cs.propose_candidate({"url_or_doi": "10.1/b", "title": "B"}, agent="peer")
    cs.decide_candidate("C1", "shortlisted", writer_utterance="C1 looks good",
                        agent="peer")
    cs.decide_candidate("C2", "dismissed", agent="peer")
    report = audit(project)
    kinds = {(r.kind, r.id, bool(r.writer_utterance)) for r in report.writer_records}
    assert ("candidate decision", "C1", True) in kinds
    assert ("candidate decision", "C2", False) in kinds
    assert [r.id for r in report.unquoted] == ["C2"] and report.ok


def test_ideas_a_model_attributed_to_the_writer_are_listed_for_checking(
    project, fake_ollama
):
    ks = KnowledgeStore(project)
    ks.record_episode("d", [{"text": "A thought", "author": "writer"}], "l",
                      agent="peer")
    ks.record_episode("d2", [{"text": "Recovered thought", "author": "writer"}], "l2",
                      author="pipeline", recorded_by="wrap_recover")
    report = audit(project)
    assert [(r.id, r.author) for r in report.model_attributed] == [("K2", "pipeline")]
    detail = report.model_attributed[0].detail
    assert "attributed to the writer by wrap_recover" in detail
    assert report.ok


def test_an_objection_stays_the_critics_whatever_the_writer_does_with_it(
    project, fake_ollama
):
    (project.drafts_dir / "a.md").write_text("# A\n\nText.\n")
    server = make_server(project)
    call(server, "raise_objections", file="drafts/a.md",
         objections=[{"paras": "1", "summary": "weak"}], agent="critic")

    def objection():
        return CommitmentsStore(project)._anchors_state()["O1"]

    assert objection().disposition_provenance is None
    steps = [
        ("will_address", "I'll fix O1 later"),
        ("answered", "I've dealt with O1"),
        ("open", "reopen O1, I was wrong"),
        ("dismissed", "O1 is fine, don't raise it again"),
    ]
    for status, said in steps:
        call(server, "resolve_objection", objection_id="O1", status=status,
             writer_utterance=said, agent="peer")
        o = objection()
        # Whatever the status, the objection is still the critic's point...
        assert (o.author, o.recorded_by) == ("critic", "critic")
        assert o.provenance.origin == "agent_memory"
        # ...and the writer's words about it are kept, with who recorded them.
        assert o.status == status
        assert o.disposition_utterance == said and o.disposition_recorded_by == "peer"
        assert o.disposition_provenance.origin == "writer_record"
        assert o.disposition_provenance.voice == "writer"

    listed = CommitmentsStore(project).list_objections()[0]
    assert listed["disposition_utterance"] == "O1 is fine, don't raise it again"
    from rai.notes import read_notes

    shown = read_notes(project, "objections")
    assert 'writer said: "O1 is fine, don\'t raise it again"' in shown
    assert "(recorded by peer)" in shown

    report = audit(project)
    kinds = {(r.kind, r.id, r.writer_utterance) for r in report.writer_records}
    assert ("objection disposition", "O1", "O1 is fine, don't raise it again") in kinds
    assert not any(r.kind == "objection" for r in report.writer_records)
    # A disposition recorded without their words is listed, not a failure.
    call(server, "resolve_objection", objection_id="O1", status="open", agent="peer")
    unquoted = audit(project)
    ids = [r.id for r in unquoted.unquoted if r.kind == "objection disposition"]
    assert ids == ["O1"]
    assert unquoted.ok
