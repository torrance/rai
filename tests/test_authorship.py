"""Authorship fields on ledger records, and provenance derived from them."""

from __future__ import annotations

import json

import anyio
from typer.testing import CliRunner

from rai.audit import audit
from rai.cli import app
from rai.memory import CommitmentsStore
from rai.provenance import Author, provenance_for
from rai.server import make_server

runner = CliRunner()


def call(server, name, **arguments):
    result = anyio.run(lambda: server.call_tool(name, arguments))
    return json.loads(result.content[0].text)


def write_events(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps({"ts": "2026-11-01T00:00:00+00:00", **e}) + "\n" for e in events
        ),
        encoding="utf-8",
    )


def test_provenance_is_the_writers_only_when_the_writer_wrote_and_confirmed():
    assert provenance_for("writer", confirmed_by_writer=True).origin == "writer_record"
    assert provenance_for("writer", confirmed_by_writer=False).origin == "agent_memory"
    for author in ("peer", "critic", "agent", "harness"):
        # An agent cannot become the writer by claiming the writer confirmed it.
        assert provenance_for(author, confirmed_by_writer=True).origin == "agent_memory"
    pipeline = provenance_for(
        Author.PIPELINE, confirmed_by_writer=True, stage="corpus_map"
    )
    assert pipeline.origin == "pipeline_summary"
    assert pipeline.model_stage == "corpus_map"


def test_candidate_assessment_and_decision_keep_separate_provenance(project):
    cs = CommitmentsStore(project)
    cs.add_candidate(
        {"url_or_doi": "10.1/y", "title": "W"},
        status="maybe",
        writer_utterance="put it on the maybe pile",
        agent="peer",
    )
    cand = cs.candidates()[0]
    assert cand["assessment_provenance"]["origin"] == "agent_memory"
    assert cand["decision_provenance"]["voice"] == "writer"
    assert cand["decision_utterance"] == "put it on the maybe pile"
    cs.decide_candidate("C1", "dismissed", writer_utterance="no thanks", agent="peer")
    cand = cs.candidates()[0]
    assert cand["assessment_provenance"]["origin"] == "agent_memory"
    assert cand["decision_provenance"]["voice"] == "writer"
    assert cand["decision_utterance"] == "no thanks"


def test_record_decision_without_the_writers_words_warns_but_records(project):
    server = make_server(project)
    res = call(server, "record_decision", text="Drop chapter 4")
    assert res["data"]["ok"] and res["data"]["id"] == "D1"
    assert any("writer_utterance" in w for w in res["warnings"])
    report = audit(project)
    # A decision in the writer's name with none of their words fails the audit.
    assert [r.id for r in report.missing_utterance] == ["D1"] and not report.ok

    ok = call(
        server,
        "record_decision",
        text="Keep chapter 5",
        writer_utterance="Keep chapter 5, definitely",
        agent="peer",
    )
    assert not ok.get("warnings")
    d2 = {d["id"]: d for d in CommitmentsStore(project).list_decisions()}["D2"]
    assert d2["writer_utterance"] == "Keep chapter 5, definitely"
    assert d2["recorded_by"] == "peer" and d2["author"] == "writer"


def test_decisions_view_and_audit_command_show_who_said_what(project):
    cs = CommitmentsStore(project)
    cs.record_decision("Keep Weber", writer_utterance="Keep Weber in", agent="peer")
    from rai.notes import read_notes

    view = read_notes(project, "decisions")
    assert 'writer said: "Keep Weber in"' in view and "recorded by: peer" in view

    out = runner.invoke(app, ["--project", str(project.root), "audit"])
    assert out.exit_code == 0
    assert "decision D1: author=writer, recorded by peer" in out.output
    assert 'writer said: "Keep Weber in"' in out.output


# What `rai audit` can actually catch ----------------------------------------------
def _audit_cli(project):
    return runner.invoke(app, ["--project", str(project.root), "audit"])


def test_candidate_decisions_are_listed_and_a_missing_quote_is_noted(
    project, fake_ollama
):
    cs = CommitmentsStore(project)
    cs.add_candidate(
        {"url_or_doi": "10.1/a", "title": "A"},
        status="shortlisted",
        writer_utterance="C1 looks good",
        agent="peer",
    )
    cs.add_candidate(
        {"url_or_doi": "10.1/b", "title": "B"},
        status="dismissed",
        agent="peer",
    )
    report = audit(project)
    kinds = {(r.kind, r.id, bool(r.writer_utterance)) for r in report.writer_records}
    assert ("candidate decision", "C1", True) in kinds
    assert ("candidate decision", "C2", False) in kinds
    assert [r.id for r in report.unquoted] == ["C2"] and report.ok


def test_an_objection_stays_the_critics_whatever_the_writer_does_with_it(
    project, fake_ollama
):
    (project.drafts_dir / "a.md").write_text("# A\n\nText.\n")
    server = make_server(project)
    call(
        server,
        "raise_objections",
        file="drafts/a.md",
        objections=[{"paras": "1", "summary": "weak"}],
        agent="critic",
    )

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
        call(
            server,
            "resolve_objection",
            objection_id="O1",
            status=status,
            writer_utterance=said,
            agent="peer",
        )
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


def test_audit_uses_stored_author_for_dispositions_and_candidates(project, monkeypatch):
    cs = CommitmentsStore(project)
    cs.raise_objections(
        "drafts/ch1.md", [{"paras": "1", "summary": "S"}], agent="critic"
    )
    cs.resolve_objection("O1", "dismissed", writer_utterance="leave it", agent="peer")
    cs.add_candidate(
        {"url_or_doi": "10.1000/a", "title": "Paper A"},
        status="shortlisted",
        writer_utterance="add it",
        agent="peer",
    )
    report = audit(project)
    assert report.ok
    by_kind = {r.kind: r for r in report.writer_records}
    assert by_kind["objection disposition"].author == "writer"
    assert by_kind["candidate decision"].author == "writer"

    # A non-writer-authored event (no writer_record origin) is excluded from
    # writer_records rather than being falsely stamped author="writer".
    from rai.memory import _append_jsonl

    _append_jsonl(
        cs.path,
        {
            "entity": "anchor",
            "event": "resolve_objection",
            "id": "O1",
            "status": "answered",
            "author": "peer",
            "confirmed_by_writer": False,
        },
    )
    _append_jsonl(
        cs.path,
        {
            "entity": "candidate",
            "event": "decide",
            "id": "C1",
            "decision": "maybe",
            "author": "peer",
            "confirmed_by_writer": False,
        },
    )
    after = audit(project)
    assert not any(r.kind == "objection disposition" for r in after.writer_records)
    assert not any(r.kind == "candidate decision" for r in after.writer_records)

    # If state ever carries writer_record origin with a non-writer author,
    # audit() copies the stored author and flags it in report.mislabelled.
    orig_anchors = CommitmentsStore._anchors_state
    orig_candidates = CommitmentsStore.candidates

    def bad_anchors(self):
        state = orig_anchors(self)
        state["O1"].disposition_provenance = writer_record_provenance()
        state["O1"].disposition_author = "peer"
        return state

    def bad_candidates(self):
        items = orig_candidates(self)
        items[0]["decision_provenance"] = writer_record_provenance().model_dump(
            mode="json"
        )
        items[0]["decision_author"] = "peer"
        return items

    from rai.provenance import writer_record_provenance

    monkeypatch.setattr(CommitmentsStore, "_anchors_state", bad_anchors)
    monkeypatch.setattr(CommitmentsStore, "candidates", bad_candidates)
    mislabelled = audit(project)
    assert not mislabelled.ok
    assert {(r.kind, r.author) for r in mislabelled.mislabelled} == {
        ("objection disposition", "peer"),
        ("candidate decision", "peer"),
    }
