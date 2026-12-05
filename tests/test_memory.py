"""Two-Plane Working Memory: CommitmentsStore (Plane 1) & KnowledgeStore (Plane 2)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rai import memory as memory_module
from rai.brief import BUDGET_TOKENS, build_brief
from rai.cli import app
from rai.config import estimate_tokens
from rai.memory import (
    CommitmentsStore,
    KnowledgeStore,
    NodeKind,
    NodeLifecycle,
    ledger_problems,
    normalise_bib,
)
from rai.notes import read_notes
from rai.provenance import EpistemicStatus, Origin
from rai.store import Store

runner = CliRunner()


def draft(project, name="ch1.md", text="# One\n\nClaim.\n"):
    (project.drafts_dir / name).write_text(text)
    return f"drafts/{name}"


# Plane 1: Objections (DraftAnchors) ------------------------------------------
def test_objections_get_stable_ids_and_a_normalised_path(project):
    cs = CommitmentsStore(project)
    rel = draft(project)
    raised = cs.raise_objections(
        "ch1.md",
        [{"paras": "1", "summary": "Too sweeping"}, {"summary": "No evidence"}],
    )
    assert [o["id"] for o in raised] == ["O1", "O2"]
    assert raised[0]["file"] == rel
    more = cs.raise_objections(rel, [{"paras": "2", "summary": "Third"}])
    assert more[0]["id"] == "O3"
    assert cs.raise_objections(rel, [{"summary": "  "}]) == []


def test_objection_decisions_and_reopening(project):
    cs = CommitmentsStore(project)
    draft(project)
    cs.raise_objections("ch1.md", [{"paras": "1", "summary": "x"}] * 3)
    assert cs.resolve_objection("o1", "dismissed", "fine")["ok"]
    assert cs.resolve_objection("O2", "will_address")["ok"]
    by_status = {o["id"]: o["status"] for o in cs.list_objections()}
    assert by_status == {"O1": "dismissed", "O2": "will_address", "O3": "open"}
    unresolved = {o["id"] for o in cs.list_objections(status="unresolved")}
    assert unresolved == {"O2", "O3"}
    assert cs.resolve_objection("O1", "open")["ok"]
    assert cs.list_objections(status="dismissed") == []
    assert "No objection" in cs.resolve_objection("O99", "answered")["error"]
    assert "status must be" in cs.resolve_objection("O1", "maybe")["error"]


def test_an_answered_objection_notices_when_the_draft_changes(project):
    cs = CommitmentsStore(project)
    rel = draft(project)
    cs.raise_objections(rel, [{"paras": "1", "summary": "x"}])
    cs.resolve_objection("O1", "answered", "rewrote para 1")
    assert cs.list_objections()[0]["draft_changed_since"] is False
    (project.root / rel).write_text("# One\n\nA rewritten claim.\n")
    assert cs.list_objections()[0]["draft_changed_since"] is True
    cs.resolve_objection("O1", "answered", "checked again")
    assert cs.list_objections()[0]["draft_changed_since"] is False


def test_objections_filter_by_file(project):
    cs = CommitmentsStore(project)
    cs.raise_objections(draft(project, "a.md"), [{"summary": "a"}])
    cs.raise_objections(draft(project, "b.md"), [{"summary": "b"}])
    assert [o["id"] for o in cs.list_objections("b.md")] == ["O2"]
    assert len(cs.list_objections()) == 2


# Plane 1: Decisions, reading, claims, candidates -----------------------------
def test_decisions_can_be_recorded_and_revoked(project):
    cs = CommitmentsStore(project)
    assert cs.record_decision("Keep the Weber comparison", "ch3")["id"] == "D1"
    assert cs.record_decision("Drop the survey")["id"] == "D2"
    assert cs.revoke_decision("d1")["ok"]
    listed = cs.list_decisions()
    assert [d["id"] for d in listed] == ["D2"]
    assert listed[0]["provenance"]["origin"] == Origin.WRITER_RECORD.value
    assert "No active decision" in cs.revoke_decision("D1")["error"]
    assert "needs some text" in cs.record_decision(" ")["error"]
    assert cs.record_decision("Another")["id"] == "D3"


def test_reassessment_updates_changed_fields_and_provenance(project):
    cs = CommitmentsStore(project)
    entry = {
        "title": "T",
        "url_or_doi": "10.1/t",
        "serves": "old",
        "claim": "c",
        "evidence": "e",
        "standing": "s",
        "fit": "f",
        "read_depth": "abstract",
        "access": "closed",
        "verdict": "skip",
    }
    first = cs.add_candidate(entry, status="shortlisted", agent="peer")
    result = cs.add_candidate(
        {**entry, "serves": "new", "verdict": "read ch. 2"},
        status="shortlisted",
        agent="critic",
        reassess=True,
    )
    assert result["ok"] and result["reassessed"] and not result["updated"]
    candidate = cs.find_candidate("10.1/t")
    assert candidate["serves"] == "new"
    assert candidate["verdict"] == "read ch. 2"
    assert candidate["assessed_by"] == "critic"
    assert candidate["assessment_provenance"]["origin"] == Origin.AGENT_MEMORY.value
    reassess = [e for e in cs._events() if e.get("event") == "reassess"]
    assert len(reassess) == 1
    assert reassess[0]["id"] == first["id"]
    assert reassess[0]["serves"] == "new"
    assert "title" not in reassess[0]
    assert reassess[0]["recorded_by"] == "critic"


def test_reassessment_and_status_change_return_both_flags(project):
    cs = CommitmentsStore(project)
    entry = {
        "title": "T",
        "url_or_doi": "10.1/t",
        "serves": "old",
        "claim": "c",
        "evidence": "e",
        "standing": "s",
        "fit": "f",
        "read_depth": "abstract",
        "access": "closed",
        "verdict": "skip",
    }
    cs.add_candidate(entry, status="shortlisted")
    result = cs.add_candidate(
        {**entry, "verdict": "read ch. 2"}, status="maybe", reassess=True
    )
    assert result["ok"] and result["updated"] and result["reassessed"]
    assert cs.find_candidate("10.1/t")["status"] == "maybe"
    assert cs.find_candidate("10.1/t")["verdict"] == "read ch. 2"


def test_a_resave_without_reassess_ignores_changed_assessment(project):
    cs = CommitmentsStore(project)
    entry = {
        "title": "T",
        "url_or_doi": "10.1/t",
        "serves": "old",
        "claim": "c",
        "evidence": "e",
        "standing": "s",
        "fit": "f",
        "read_depth": "abstract",
        "access": "closed",
        "verdict": "skip",
    }
    cs.add_candidate(entry, status="shortlisted")
    result = cs.add_candidate({**entry, "verdict": "read ch. 2"}, status="shortlisted")
    assert result["duplicate"] and not result["ok"]
    assert cs.find_candidate("10.1/t")["verdict"] == "skip"
    assert not [e for e in cs._events() if e.get("event") == "reassess"]

    changed = cs.add_candidate(
        {**entry, "verdict": "read ch. 2"},
        status="shortlisted",
        reassess=True,
    )
    assert changed["ok"] and changed["reassessed"]
    assert cs.find_candidate("10.1/t")["verdict"] == "read ch. 2"


def test_empty_or_missing_assessment_fields_leave_the_record_alone(project):
    cs = CommitmentsStore(project)
    entry = {
        "title": "T",
        "url_or_doi": "10.1/t",
        "serves": "old",
        "claim": "c",
        "evidence": "e",
        "standing": "s",
        "fit": "f",
        "read_depth": "abstract",
        "access": "closed",
        "verdict": "skip",
    }
    cs.add_candidate(entry, status="shortlisted")
    result = cs.add_candidate(
        {
            "title": "A different title",
            "url_or_doi": "10.1/t",
            "serves": "",
            "claim": "",
            "evidence": "",
            "standing": "",
            "fit": "",
            "read_depth": "",
            "access": "",
            "verdict": "",
        },
        status="shortlisted",
    )
    assert result["duplicate"] and not result["ok"]
    title_only = cs.add_candidate(
        {"title": "Another title", "url_or_doi": "10.1/t"}, status="shortlisted"
    )
    assert title_only["duplicate"] and not title_only["ok"]
    missing = cs.add_candidate({"url_or_doi": "10.1/t"}, status="shortlisted")
    assert missing["duplicate"] and not missing["ok"]
    candidate = cs.find_candidate("10.1/t")
    assert candidate["title"] == "T"
    assert candidate["serves"] == "old"
    assert candidate["verdict"] == "skip"
    assert not [e for e in cs._events() if e.get("event") == "reassess"]


def test_reading_status_latest_wins_and_is_validated(project):
    cs = CommitmentsStore(project)
    cs.set_reading_status("arendt1958", "skimmed")
    cs.set_reading_status("arendt1958", "studied", "twice")
    rec = cs.reading_statuses()["arendt1958"]
    assert rec["status"] == "studied"
    assert rec["provenance"]["origin"] == Origin.WRITER_RECORD.value
    assert "status must be" in cs.set_reading_status("x", "mostly")["error"]


def test_a_bare_candidate_id_is_refused_without_a_source_key(project):
    cs = CommitmentsStore(project)
    before = len(cs._events())
    refused = cs.set_reading_status("C21", "read")
    assert "listed work" in refused["error"]
    assert "reading_target" in refused["error"]
    assert len(cs._events()) == before
    assert "C21" not in cs.reading_statuses()

    recorded = cs.set_reading_status("C21", "read", source_key="candidate:C21")
    assert recorded["ok"]
    record = cs.reading_statuses()["C21"]
    assert record["source_key"] == "candidate:C21"
    assert record["cite_key"] == "C21"


def test_reading_scope_defaults_to_the_whole_work_and_is_kept(project):
    cs = CommitmentsStore(project)
    cs.set_reading_status("arendt1958", "read")
    assert cs.reading_statuses()["arendt1958"]["scope"] == ""
    cs.set_reading_status("arendt1958", "read", scope="ch. 2")
    assert cs.reading_statuses()["arendt1958"]["scope"] == "ch. 2"
    cs.set_reading_status("arendt1958", "read", scope="Recommended")
    assert cs.reading_statuses()["arendt1958"]["scope"] == "recommended"


def test_reading_status_keeps_the_event_timestamp(project):
    cs = CommitmentsStore(project)
    cs.set_reading_status("arendt1958", "read")
    record = cs.reading_statuses()["arendt1958"]
    assert record["ts"]
    assert record["date"] == record["ts"][:10]


def test_reading_status_tracks_immutable_source_key_across_cite_key_rename(project):
    store = Store(project)
    store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('zotero:ABC1', 'Work', 'old')"
    )
    store.conn.commit()
    store.close()

    cs = CommitmentsStore(project)
    res = cs.set_reading_status("old", "read", "chapter 2")
    assert res["source_key"] == "zotero:ABC1"

    store = Store(project)
    store.conn.execute("UPDATE sources SET cite_key='new' WHERE key='zotero:ABC1'")
    store.conn.commit()
    store.close()

    statuses = cs.reading_statuses()
    assert "old" not in statuses
    assert statuses["new"]["source_key"] == "zotero:ABC1"
    assert statuses["new"]["status"] == "read"
    assert statuses["new"]["note"] == "chapter 2"


def test_candidates_are_added_with_a_status_and_the_writers_words(project):
    cs = CommitmentsStore(project)
    short = cs.add_candidate(
        {"title": "S", "url_or_doi": "10.1/s"},
        status="shortlisted",
        writer_utterance="add S to my shortlist",
        agent="peer",
    )
    maybe = cs.add_candidate(
        {"title": "M", "url_or_doi": "10.1/m"},
        status="maybe",
        writer_utterance="put M on the maybe pile",
        agent="peer",
    )
    assert (short["id"], short["status"]) == ("C1", "shortlisted")
    assert (maybe["id"], maybe["status"]) == ("C2", "maybe")
    saved = {c["id"]: c for c in cs.candidates()}
    assert saved["C1"]["status"] == "shortlisted"
    assert saved["C1"]["decision_utterance"] == "add S to my shortlist"
    assert saved["C1"]["decision_provenance"]["origin"] == "writer_record"
    assert saved["C2"]["status"] == "maybe"
    assert saved["C2"]["decision_utterance"] == "put M on the maybe pile"


def test_normalise_bib_handles_string_authors_bools_and_missing_types():
    bib = normalise_bib({"authors": "One Author", "cited_by_count": True})
    assert bib["authors"] == ["One Author"]
    assert bib["cited_by_count"] is None
    assert bib["work_type"] == ""
    bib = normalise_bib(
        {
            "authors": ["A", None, " "],
            "cited_by_count": 3,
            "work_type": "article",
            "year": None,
            "venue": " J. Work ",
        }
    )
    assert bib["authors"] == ["A"]
    assert bib["cited_by_count"] == 3
    assert bib["work_type"] == "article"
    assert bib["year"] == "" and bib["venue"] == "J. Work"
    assert normalise_bib({"authors": 5})["authors"] == []


def test_candidate_statuses_are_validated_and_duplicates_update(project):
    cs = CommitmentsStore(project)
    entry = {"title": "T", "url_or_doi": "https://doi.org/10.1/ABC", "verdict": "v"}
    assert "status must be" in cs.add_candidate(entry, status="")["error"]
    assert "status must be" in cs.add_candidate(entry, status="proposed")["error"]
    first = cs.add_candidate(entry, status="maybe", note="keep this note")
    before = sum(1 for e in cs._events() if e.get("event") == "decide")
    again = cs.add_candidate({**entry, "url_or_doi": "doi:10.1/abc"}, status="maybe")
    assert again["duplicate"] and not again["ok"] and again["id"] == first["id"]
    after = sum(1 for e in cs._events() if e.get("event") == "decide")
    assert after == before
    moved = cs.add_candidate(entry, status="shortlisted")
    assert moved["ok"] and moved["updated"] and not moved["reassessed"]
    assert moved["id"] == first["id"]
    assert cs.find_candidate("10.1/abc")["status"] == "shortlisted"
    assert cs.find_candidate("10.1/abc")["note"] == "keep this note"
    dismissed = cs.add_candidate(entry, status="dismissed", note="about Germany")
    assert dismissed["ok"] and dismissed["updated"]
    assert cs.find_candidate("10.1/abc")["note"] == "about Germany"
    # A later, explicit change of mind is recorded rather than refused, and
    # keeps the note when the writer does not repeat it.
    revived = cs.add_candidate(entry, status="maybe")
    assert revived["ok"] and revived["updated"]
    assert cs.find_candidate("10.1/abc")["status"] == "maybe"
    assert cs.find_candidate("10.1/abc")["note"] == "about Germany"
    cs.decide_candidate("C1", "shortlisted")
    assert cs.find_candidate("10.1/abc")["note"] == "about Germany"
    cs.decide_candidate("C1", "dismissed", note="now for good")
    assert cs.find_candidate("10.1/abc")["note"] == "now for good"
    assert "No candidate" in cs.decide_candidate("C9", "dismissed")["error"]
    assert "decision must be" in cs.decide_candidate("C1", "proposed")["error"]


def test_a_proposal_without_a_decision_has_no_valid_status(project):
    cs = CommitmentsStore(project)
    cs._append(
        {
            "entity": "candidate",
            "event": "propose",
            "id": "C1",
            "ref": "10.1/old",
            "title": "Old proposal",
        }
    )
    assert cs.candidates() == []
    problems = ledger_problems(project)
    assert len(problems) == 1
    assert "candidate C1 has no valid status" in problems[0]
    assert "tell the agent what to do with it" in problems[0]
    assert "shortlist C1" in problems[0]
    blocked = cs.add_candidate({"url_or_doi": "10.1/old"}, status="maybe")
    assert not blocked["ok"] and blocked["id"] == "C1"
    assert "tell the agent what to do with it" in blocked["error"]
    assert "before adding candidates" in blocked["error"]
    assert cs.candidates() == []
    fixed = cs.decide_candidate("C1", "maybe")
    assert fixed["ok"]
    assert cs.candidates()[0]["status"] == "maybe"
    assert ledger_problems(project) == []


def test_decide_candidate_finds_a_non_canonical_stored_id(project):
    cs = CommitmentsStore(project)
    cs._append(
        {
            "entity": "candidate",
            "event": "propose",
            "id": " c1 ",
            "ref": "10.1/lower",
            "title": "Lower",
        }
    )
    assert cs.candidates() == []
    result = cs.decide_candidate("c1", "maybe")
    assert result["ok"] and result["id"] == " c1 "
    assert cs.candidates()[0]["status"] == "maybe"
    assert cs.find_candidate("C1")["id"] == " c1 "
    assert ledger_problems(project) == []


def test_library_match_judgements_require_writer_words_and_a_candidate(project):
    cs = CommitmentsStore(project)
    cs.add_candidate({"title": "T", "url_or_doi": "10.1/t"}, status="maybe")
    assert (
        "judgement must be"
        in cs.judge_library_match("C1", "zotero:X", "sure", writer_utterance="yes")[
            "error"
        ]
    )
    assert (
        "writer's words"
        in cs.judge_library_match("C1", "zotero:X", "same", writer_utterance="")[
            "error"
        ]
    )
    assert (
        "No candidate"
        in cs.judge_library_match("C9", "zotero:X", "same", writer_utterance="yes")[
            "error"
        ]
    )
    result = cs.judge_library_match("C1", "zotero:X", "same", writer_utterance="yes")
    assert result["ok"] and result["candidate"] == "C1"
    judgement = cs.library_judgements()[("C1", "zotero:X")]
    assert judgement["judgement"] == "same"
    assert judgement["writer_utterance"] == "yes"
    assert judgement["date"]


def test_library_match_judgements_keep_the_latest_and_accept_invalid_candidates(
    project,
):
    cs = CommitmentsStore(project)
    cs._append(
        {
            "entity": "candidate",
            "event": "propose",
            "id": "C1",
            "ref": "10.1/unfinished",
            "title": "Unfinished",
        }
    )
    assert cs.candidates() == []
    first = cs.judge_library_match("C1", "zotero:X", "different", writer_utterance="no")
    second = cs.judge_library_match("C1", "zotero:X", "same", writer_utterance="yes")
    assert first["ok"] and second["ok"]
    judgement = cs.library_judgements()[("C1", "zotero:X")]
    assert judgement["judgement"] == "same"
    assert judgement["writer_utterance"] == "yes"


def test_candidate_status_problems_survive_malformed_bib(project):
    cs = CommitmentsStore(project)
    cs._append(
        {
            "entity": "candidate",
            "event": "propose",
            "id": "C1",
            "ref": "10.1/bad",
            "authors": 5,
        }
    )
    problems = ledger_problems(project)
    assert any("candidate C1 has no valid status" in p for p in problems)


def test_add_candidate_writes_both_events_in_one_append(project, monkeypatch):
    cs = CommitmentsStore(project)
    calls = []
    real = memory_module._append_jsonl_many

    def spy(path, records):
        calls.append(records)
        return real(path, records)

    monkeypatch.setattr(memory_module, "_append_jsonl_many", spy)
    cs.add_candidate({"title": "T", "url_or_doi": "10.1/atomic"}, status="maybe")
    assert len(calls) == 1
    assert [record["event"] for record in calls[0]] == ["propose", "decide"]
    entries = [
        json.loads(line) for line in project.commitments_path.read_text().splitlines()
    ]
    assert len(entries) == 2
    assert entries[0]["ts"] == entries[1]["ts"]


def test_append_jsonl_many_uses_one_write(project, monkeypatch):
    writes = []

    class FakeFile:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def write(self, text):
            writes.append(text)

    monkeypatch.setattr(Path, "open", lambda self, mode="r", encoding=None: FakeFile())
    entries = memory_module._append_jsonl_many(
        project.commitments_path,
        [
            {"entity": "candidate", "event": "propose"},
            {"entity": "candidate", "event": "decide"},
        ],
    )
    assert len(writes) == 1
    assert len(writes[0].splitlines()) == 2
    assert entries[0]["ts"] == entries[1]["ts"]


def test_a_damaged_commitments_line_does_not_lose_the_rest(project):
    cs = CommitmentsStore(project)
    cs.record_decision("First")
    project.commitments_path.write_text(
        project.commitments_path.read_text() + "{not json\n"
    )
    cs.record_decision("Second")
    assert [d["text"] for d in cs.list_decisions()] == ["First", "Second"]


# Views & Git -----------------------------------------------------------------
def test_read_notes_views(project):
    cs = CommitmentsStore(project)
    rel = draft(project)
    cs.raise_objections(rel, [{"paras": "1", "summary": "Too sweeping"}])
    cs.record_decision("Keep the Weber comparison")
    cs.set_reading_status("arendt1958", "read")
    cs.add_candidate(
        {"title": "T", "url_or_doi": "10.1/x", "verdict": "v"}, status="maybe"
    )
    assert "O1 [open] drafts/ch1.md paras 1" in read_notes(project, "objections")
    assert "D1" in read_notes(project, "decisions")
    assert "arendt1958: read" in read_notes(project, "reading")
    candidate_view = read_notes(project, "candidates")
    assert "C1 [maybe] [not in library] T" in candidate_view
    assert "prior assessments, not memory" in candidate_view
    assert "assessment basis:" in candidate_view
    assert "recommended:" in candidate_view
    assert "Not built yet" in read_notes(project, "corpus-map")
    assert "No sources indexed" in read_notes(project, "sources")
    assert "needs file=" in read_notes(project, "chapter_note")
    assert "Unknown notes" in read_notes(project, "journal")
    assert "No claims yet" in read_notes(project, "claims")


def test_read_notes_candidates_filters_and_orders_statuses(project):
    cs = CommitmentsStore(project)
    cs.add_candidate({"title": "D", "url_or_doi": "10.1/d"}, status="dismissed")
    cs.add_candidate({"title": "M", "url_or_doi": "10.1/m"}, status="maybe")
    cs.add_candidate({"title": "S", "url_or_doi": "10.1/s"}, status="shortlisted")
    text = read_notes(project, "candidates")
    assert text.index("C3 [shortlisted] [not in library] S") < text.index(
        "C2 [maybe] [not in library] M"
    )
    assert text.index("C2 [maybe] [not in library] M") < text.index(
        "C1 [dismissed] [not in library] D"
    )
    only_maybe = read_notes(project, "candidates", status="maybe")
    assert "C2 [maybe] [not in library] M" in only_maybe
    assert "C1 [dismissed]" not in only_maybe and "C3 [shortlisted]" not in only_maybe
    assert "Unknown candidate status" in read_notes(
        project, "candidates", status="proposed"
    )


def test_read_notes_candidates_reports_an_empty_status_filter(project):
    text = read_notes(project, "candidates", status="maybe")
    assert "No candidates with status 'maybe'" in text


def test_rai_show_prints_decisions(project):
    CommitmentsStore(project).record_decision("Keep the Weber comparison")
    result = runner.invoke(app, ["--project", str(project.root), "show", "decisions"])
    assert result.exit_code == 0 and "D1" in result.output
    status = runner.invoke(app, ["--project", str(project.root), "status"]).output
    assert "decisions: 1" in status


@pytest.mark.skipif(not shutil.which("git"), reason="git missing")
def test_git_tracks_the_ledger_and_nothing_else_in_rai(tmp_path):
    root = tmp_path / "p"
    assert runner.invoke(app, ["new", "p", "--path", str(root)]).exit_code == 0
    (root / ".rai" / "ledger").mkdir(parents=True, exist_ok=True)
    (root / ".rai" / "ledger" / "commitments.jsonl").write_text("{}\n")
    (root / ".rai" / "ledger" / "knowledge.jsonl").write_text("{}\n")
    (root / ".rai" / "library.db").write_text("x")
    (root / ".rai" / "brief.md").write_text("x")

    def ignored(path):
        return (
            subprocess.run(
                ["git", "-C", str(root), "check-ignore", "-q", path]
            ).returncode
            == 0
        )

    assert ignored(".rai/library.db") and ignored(".rai/brief.md")
    assert not ignored(".rai/ledger/commitments.jsonl")
    assert not ignored(".rai/ledger/knowledge.jsonl")


# Plane 2: KnowledgeStore episodes & consolidation ----------------------------
def episode(project, **overrides):
    values = {
        "discussed": "Went through O12 and O13 on the platform-labour essay.",
        "understandings": ["The 1958 survey can't carry the claim about platforms."],
        "left_off": "Rewriting para 14; next, check the Rosenblat citation.",
        "agent": "sparring",
        "reports": ["reports/feedback/02-argument.md"],
    }
    return KnowledgeStore(project).record_episode(**{**values, **overrides})


def test_episode_nodes_are_listed_newest_first(project):
    assert episode(project)["id"] == "K1"
    assert episode(project, left_off="Chasing the second seed.")["id"] == "K2"
    items = KnowledgeStore(project).episodes()
    assert [i["id"] for i in items] == ["K2", "K1"]
    assert items[1]["understandings"] == [
        "The 1958 survey can't carry the claim about platforms."
    ]
    assert items[1]["agent"] == "sparring"
    assert items[1]["reports"] == ["reports/feedback/02-argument.md"]


def test_a_corrected_episode_supersedes_the_earlier_one(project):
    ks = KnowledgeStore(project)
    episode(project)
    fixed = episode(project, left_off="Actually stopped at para 22.", replaces="k1")
    assert fixed["ok"]
    items = ks.episodes()
    assert [i["id"] for i in items] == ["K2"]
    assert "para 22" in items[0]["left_off"]
    k1 = ks.node("K1")
    assert k1 is not None
    assert k1.lifecycle == NodeLifecycle.SUPERSEDED
    assert k1.superseded_by == "K2"
    assert k1.provenance.epistemic_status == EpistemicStatus.SUPERSEDED
    assert "No episode" in episode(project, replaces="K9")["error"]


def test_an_empty_episode_is_refused(project):
    ks = KnowledgeStore(project)
    result = ks.record_episode(" ", ["x"], "  ")
    assert "needs what was discussed or where you left off" in result["error"]
    assert ks.episodes() == []


def test_consolidate_nodes_marks_sources_superseded(project):
    ks = KnowledgeStore(project)
    r1 = ks.create_node(
        title="Markets A",
        abstract="First facet of markets debate.",
        kind=NodeKind.CONCEPT_NOTE,
    )
    r2 = ks.create_node(
        title="Markets B",
        abstract="Second facet of markets debate.",
        kind=NodeKind.TENSION,
    )
    merged = ks.consolidate_nodes(
        [r1["id"], r2["id"]],
        title="Markets tension unified",
        abstract="Synthesised tension between coordination and power.",
        kind=NodeKind.TENSION,
    )
    assert merged["ok"] and merged["id"] == "K3"
    n1 = ks.node("K1")
    n2 = ks.node("K2")
    n3 = ks.node("K3")
    assert n1.lifecycle == NodeLifecycle.SUPERSEDED and n1.superseded_by == "K3"
    assert n2.lifecycle == NodeLifecycle.SUPERSEDED and n2.superseded_by == "K3"
    assert n3.lifecycle == NodeLifecycle.ACTIVE and n3.supersedes == ["K1", "K2"]


def test_sessions_view_and_limit(project):
    for n in range(7):
        episode(project, left_off=f"Stopped at point {n}.")
    text = read_notes(project, "sessions")
    assert text.count("Left off:") == 5 and "K7" in text and "K2 " not in text
    assert "(2 earlier;" in text
    assert read_notes(project, "sessions", limit=7).count("Left off:") == 7
    assert "New understandings:" in text and "Reports: reports/feedback" in text
    first = read_notes(project, "sessions").splitlines()[0]
    assert first.startswith("K7 (") and first.endswith(", sparring)")


def test_sessions_view_says_so_when_there_are_none(project):
    assert "No conversations have been summarised" in read_notes(project, "sessions")


# Briefing --------------------------------------------------------------------
def test_the_briefing_says_where_we_left_off(project):
    assert "<last_episode" not in build_brief(project)
    episode(project)
    episode(
        project,
        left_off="Chasing the second seed.",
        agent="assistant",
        understandings=["Rosenblat is the key seed.", "Two seeds overlap."],
    )
    text = build_brief(project)
    assert "<last_episode " in text
    assert 'origin="agent_memory"' in text
    assert "with the assistant (K2): Chasing the second seed." in text
    assert "- Rosenblat is the key seed." in text
    assert "1 earlier summaries" in text
    assert text.index("<last_episode ") < text.index("<where_to_look>")
    assert "Rewriting para 14" not in text


def test_the_briefing_includes_all_active_decisions(project):
    cs = CommitmentsStore(project)
    cs.record_decision("Keep the Weber comparison", "ch. 3")
    cs.record_decision("Drop the survey")
    temporary = cs.record_decision("Temporary choice")
    cs.revoke_decision(temporary["id"])
    text = build_brief(project)
    assert "<writer_decisions " in text
    assert (
        '<decision id="D1" refs="ch. 3">\nKeep the Weber comparison\n</decision>'
        in text
    )
    assert '<decision id="D2">\nDrop the survey\n</decision>' in text
    assert "Temporary choice" not in text
    assert text.index("<writer_decisions ") < text.index("<where_to_look>")


def test_many_long_decisions_stay_within_the_briefing_budget(project):
    cs = CommitmentsStore(project)
    for n in range(30):
        cs.record_decision(f"Decision {n} " + "word " * 300)
    text = build_brief(project)
    assert estimate_tokens(text) < BUDGET_TOKENS
    assert 'id="D30"' in text  # the newest are kept
    listed = text.count("<decision ")
    assert listed <= 25
    assert f'<more count="{30 - listed}">' in text


def test_two_hundred_decisions_fit_the_budget_and_say_how_many_are_left_out(project):
    cs = CommitmentsStore(project)
    for n in range(200):
        cs.record_decision(f"Decision number {n}: keep the argument about riders.")
    text = build_brief(project)
    assert estimate_tokens(text) <= BUDGET_TOKENS
    listed = text.count("<decision ")
    assert 5 <= listed <= 25
    assert f'<more count="{200 - listed}">' in text
    assert "Older decisions: read_notes(" in text
    # The newest are the ones listed, in id order.
    ids = [int(m) for m in re.findall(r'<decision id="D(\d+)"', text)]
    assert ids == sorted(ids) and ids[-1] == 200


def test_a_short_list_of_decisions_is_shown_whole(project):
    cs = CommitmentsStore(project)
    for n in range(25):
        cs.record_decision(f"Decision {n}.")
    text = build_brief(project)
    assert text.count("<decision ") == 25 and "<more" not in text


def test_an_old_decision_about_a_changed_draft_is_listed(project, monkeypatch):
    from rai.brief import ContextCompiler

    cs = CommitmentsStore(project)
    cs.record_decision("Open chapter 2 with the courier's story", refs="ch2")
    for n in range(60):
        cs.record_decision(f"Unrelated decision {n}.")
    episode(project, left_off="Done.")
    quiet = build_brief(project)
    assert 'id="D1"' not in quiet  # old and unrelated to anything that changed
    monkeypatch.setattr(
        ContextCompiler, "_changed_drafts", lambda self, since: {"drafts/ch2.md"}
    )
    text = build_brief(project)
    assert 'id="D1"' in text and text.count("<decision ") <= 25


def test_an_overrun_that_cannot_be_shrunk_away_is_reported(project):
    project.project_md.write_text(
        "# T\n\n## Thesis\nT.\n\n## Open questions\n"
        + "".join(f"- [q-{i}] {'A long question. ' * 30}\n" for i in range(60))
    )
    text = build_brief(project)
    assert estimate_tokens(text) > BUDGET_TOKENS  # the questions are never dropped
    assert "<warning>" in text and "over its budget" in text
    assert "the largest block is open_questions" in text


def test_a_very_long_episode_is_clipped_in_the_briefing(project):
    episode(project, left_off="word " * 2000, understandings=["long " * 500] * 9)
    text = build_brief(project)
    assert estimate_tokens(text) < BUDGET_TOKENS
    assert "…" in text and text.count("- long") == 5


def test_a_very_long_thesis_is_clipped_in_the_briefing(project):
    draft(project)
    project.project_md.write_text("# T\n\n## Thesis\n" + "word " * 2000 + "\n")
    text = build_brief(project)
    assert estimate_tokens(text) < BUDGET_TOKENS
    assert "…" in text
    assert "drafts/ch1.md" in text


def test_rai_show_sessions(project):
    episode(project)
    out = runner.invoke(
        app, ["--project", str(project.root), "show", "sessions"]
    ).output
    assert "K1" in out and "Left off: Rewriting para 14" in out


# Ledger hygiene ----------------------------------------------------------------
BASE_CLAIM = "Most riders depend on one platform for most of their income"


def _extracted(text, cited="@writer2024, p. 3"):
    return (
        [{"claim": text, "type": "empirical", "para": 1}],
        {1: {"text": "Para text here for the opening.", "citations": [cited]}},
    )


def _claim_lines(project):
    return [
        json.loads(line)
        for line in project.commitments_path.read_text().splitlines()
        if '"upsert_claim"' in line
    ]


def test_remapping_an_unchanged_chapter_appends_no_claim_events(project):
    cs = CommitmentsStore(project)
    extracted, paras = _extracted(BASE_CLAIM)
    cs.sync_draft_claims("intro", "drafts/intro.md", "h1", extracted, paras)
    assert len(_claim_lines(project)) == 1
    cs.update_claim("intro-c01", "supported", [{"citation": "[@writer2024]"}])
    before = project.commitments_path.read_text()
    # Same claims, even with a new chapter hash (the draft was edited elsewhere).
    ids = cs.sync_draft_claims("intro", "drafts/intro.md", "h2", extracted, paras)
    assert ids == ["intro-c01"]
    assert project.commitments_path.read_text() == before
    assert cs.claims_for()[0]["status"] == "supported"


def test_a_light_rewording_keeps_the_check_but_flags_it(project):
    cs = CommitmentsStore(project)
    extracted, paras = _extracted(BASE_CLAIM)
    cs.sync_draft_claims("intro", "drafts/intro.md", "h1", extracted, paras)
    cs.update_claim("intro-c01", "supported", [{"citation": "[@writer2024]"}])
    light, paras = _extracted(
        "Most riders depend upon one platform for most of their earnings"
    )
    cs.sync_draft_claims("intro", "drafts/intro.md", "h2", light, paras)
    row = cs.claims_for()[0]
    assert row["status"] == "supported" and row["evidence"]
    assert row["text_changed_since_check"] is True
    assert "supported (re-check)" in cs.render_claims()
    # The flag survives a further identical re-map without a new event...
    size = len(project.commitments_path.read_text())
    cs.sync_draft_claims("intro", "drafts/intro.md", "h3", light, paras)
    assert len(project.commitments_path.read_text()) == size
    # ...and a fresh check clears it.
    cs.update_claim("intro-c01", "supported", [{"citation": "[@writer2024]"}])
    assert cs.claims_for()[0]["text_changed_since_check"] is False


def test_a_heavy_rewording_or_a_new_citation_resets_the_check(project):
    cs = CommitmentsStore(project)
    extracted, paras = _extracted(BASE_CLAIM)
    cs.sync_draft_claims("intro", "drafts/intro.md", "h1", extracted, paras)
    cs.update_claim("intro-c01", "supported", [{"citation": "[@writer2024]"}])
    heavy, paras = _extracted(
        "Most riders rely on one platform for the bulk of their earnings"
    )
    cs.sync_draft_claims("intro", "drafts/intro.md", "h2", heavy, paras)
    row = cs.claims_for()[0]
    assert row["status"] == "unchecked" and row["evidence"] == []
    assert row["text_changed_since_check"] is False

    cs.update_claim("intro-c01", "supported", [{"citation": "[@writer2024]"}])
    recited, paras = _extracted(
        "Most riders rely on one platform for the bulk of their earnings",
        cited="@other2020, p. 9",
    )
    cs.sync_draft_claims("intro", "drafts/intro.md", "h3", recited, paras)
    assert cs.claims_for()[0]["status"] == "unchecked"


def test_concurrent_writers_never_hand_out_the_same_id(project):
    import threading

    n = 8
    barrier = threading.Barrier(n)
    ids: list[str] = []

    def work(i):
        cs = CommitmentsStore(project)
        barrier.wait()
        for k in range(10):
            ids.append(cs.record_decision(f"Decision {i}.{k}")["id"])

    threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(ids) == sorted(f"D{i}" for i in range(1, n * 10 + 1))

    knowledge_ids: list[str] = []

    def make_note(i):
        ks = KnowledgeStore(project)
        barrier.wait()
        for k in range(10):
            knowledge_ids.append(ks.create_node(title=f"N{i}.{k}", abstract="a.")["id"])

    threads = [threading.Thread(target=make_note, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(knowledge_ids)) == n * 10


def test_the_ledger_lock_can_be_taken_again_by_the_same_thread(project):
    from rai.memory import ledger_lock

    with ledger_lock(project.commitments_path), ledger_lock(project.commitments_path):
        CommitmentsStore(project).record_decision("Inside the lock")
    assert (project.state_dir / "locks" / "commitments.jsonl.lock").exists()


def test_lock_files_stay_out_of_the_git_tracked_ledger(project):
    import subprocess

    server_cs = CommitmentsStore(project)
    server_cs.record_decision("A decision")
    KnowledgeStore(project).create_node(title="N", abstract="a.")
    server_cs.record_decision("Another")
    assert sorted(p.name for p in project.ledger_dir.iterdir()) == [
        "commitments.jsonl",
        "knowledge.jsonl",
    ]
    locks = sorted(p.name for p in (project.state_dir / "locks").iterdir())
    assert locks == ["commitments.jsonl.lock", "knowledge.jsonl.lock"]

    # The project's own ignore rules cover them, with no *.lock rule needed.
    subprocess.run(["git", "init", "-q"], cwd=project.root, check=True)
    for name, ignored in (
        (".rai/locks/commitments.jsonl.lock", True),
        (".rai/ledger/commitments.jsonl", False),
    ):
        result = subprocess.run(["git", "check-ignore", "-q", name], cwd=project.root)
        assert (result.returncode == 0) is ignored, name
    assert "*.lock" not in (project.root / ".gitignore").read_text()


# Session summaries do not crowd notes out of search ---------------------------------
def _notes_and_many_sessions(project, sessions=60):
    from rai.memory import KnowledgeStore

    ks = KnowledgeStore(project)
    for i in range(3):
        ks.create_node(
            title=f"Deactivation note {i}",
            abstract="Deactivation of riders without appeal is a disciplinary tool.",
        )
    for i in range(sessions):
        ks.record_episode(
            "Deactivation of riders without appeal: deactivation, deactivation, "
            f"deactivation again in session {i}.",
            [],
            "Left off on deactivation of riders without appeal.",
            agent="peer",
        )
    return ks


def test_search_returns_notes_not_the_sessions_about_them(project, fake_ollama):
    from rai.memory import search_knowledge

    _notes_and_many_sessions(project)
    hits = search_knowledge(project, "deactivation of riders without appeal")
    assert {h["kind"] for h in hits} == {"concept_note"}
    assert len(hits) == 3


def test_sessions_are_searchable_when_asked_for(project, fake_ollama):
    from rai.memory import search_knowledge

    _notes_and_many_sessions(project)
    everything = search_knowledge(
        project, "deactivation of riders without appeal", exclude_kinds=(), limit=20
    )
    assert any(h["kind"] == "episode" for h in everything)
    only = search_knowledge(
        project, "deactivation of riders without appeal", kind="episode", limit=20
    )
    assert only and {h["kind"] for h in only} == {"episode"}


def test_the_kind_filter_is_applied_before_the_pool_is_chosen(project, fake_ollama):
    from rai.memory import CANDIDATES, search_knowledge

    _notes_and_many_sessions(project, sessions=CANDIDATES + 20)
    # More sessions than the candidate pool all outrank the notes on keywords, yet
    # asking for the notes still finds them.
    hits = search_knowledge(
        project,
        "deactivation deactivation deactivation of riders without appeal",
        kinds=["concept_note"],
    )
    assert len(hits) == 3 and {h["kind"] for h in hits} == {"concept_note"}


def test_search_notes_tool_leaves_out_sessions_unless_asked(project, fake_ollama):
    import json

    import anyio

    from rai.server import make_server

    _notes_and_many_sessions(project, sessions=10)
    server = make_server(project)

    def search(**kw):
        raw = anyio.run(lambda: server.call_tool("search_notes", kw))
        return json.loads(raw.content[0].text)["data"]

    query = "deactivation of riders without appeal"
    assert {h["kind"] for h in search(query=query)} == {"concept_note"}
    assert "episode" in {h["kind"] for h in search(query=query, include_sessions=True)}
    assert {h["kind"] for h in search(query=query, kind="episode")} == {"episode"}
    assert {h["kind"] for h in search(query=query, kind="thread")} == set()


# Unreadable ledger lines are reported, not skipped in silence -----------------------
def _damage_the_knowledge_ledger(project):
    ks = KnowledgeStore(project)
    ks.create_node(title="Survives", abstract="a.")
    with project.knowledge_path.open("a", encoding="utf-8") as fh:
        fh.write("<<<<<<< HEAD\n")
        fh.write('{"event": "create", "id": "K2", "title": "Trunc\n')
        fh.write("=======\n")
        fh.write("[1, 2]\n")
    return ks


def test_a_damaged_ledger_still_replays_what_can_be_read(project, fake_ollama):
    ks = _damage_the_knowledge_ledger(project)
    assert [n.title for n in ks.nodes_state().values()] == ["Survives"]
    ks.create_node(title="Written after", abstract="b.")  # and it keeps working
    assert [n.id for n in ks.nodes_state().values()] == ["K1", "K2"]


def test_unreadable_lines_are_named_and_merge_conflicts_called_out(
    project, fake_ollama
):
    from rai.memory import ledger_problems

    _damage_the_knowledge_ledger(project)
    problems = ledger_problems(project)
    assert len(problems) == 4
    assert problems[0] == (
        'knowledge.jsonl line 2 is a git merge conflict marker ("<<<<<<< HEAD")'
    )
    assert problems[1].startswith("knowledge.jsonl line 3 is not valid JSON: ")
    assert "Trunc" in problems[1]
    assert problems[2].startswith("knowledge.jsonl line 4 is a git merge conflict")
    assert problems[3] == 'knowledge.jsonl line 5 is not a JSON object: "[1, 2]"'


def test_a_clean_or_missing_ledger_reports_nothing(project, fake_ollama):
    from rai.memory import ledger_problems

    assert ledger_problems(project) == []
    KnowledgeStore(project).create_node(title="Fine", abstract="a.")
    assert ledger_problems(project) == []


def test_the_report_follows_the_file_when_it_is_repaired(project, fake_ollama):
    from rai.memory import ledger_problems

    _damage_the_knowledge_ledger(project)
    assert ledger_problems(project)
    good = [
        line
        for line in project.knowledge_path.read_text().splitlines()
        if line.startswith('{"ts"')
    ]
    project.knowledge_path.write_text("\n".join(good) + "\n")
    assert ledger_problems(project) == []


def test_status_audit_doctor_and_the_briefing_all_show_the_problem(
    project, fake_ollama, fake_http
):
    _damage_the_knowledge_ledger(project)
    base = ["--project", str(project.root)]

    status = runner.invoke(app, [*base, "status"])
    assert status.exit_code == 0
    assert "LEDGER: knowledge.jsonl line 2 is a git merge conflict" in status.output
    assert "Some ledger problems need attention" in status.output

    audit_out = runner.invoke(app, [*base, "audit"])
    assert audit_out.exit_code == 1
    assert "ledger problems (unreadable lines or invalid records)" in audit_out.output
    assert "knowledge.jsonl line 3 is not valid JSON" in audit_out.output

    doctor = runner.invoke(app, [*base, "doctor"])
    assert "FIX  knowledge.jsonl has no problems" in doctor.output
    assert "ok   commitments.jsonl has no problems" in doctor.output

    brief = build_brief(project)
    assert "the memory ledger has 4 problem(s)" in brief
    assert "rai status" in brief


def test_a_healthy_project_has_no_ledger_warning_anywhere(project, fake_ollama):
    KnowledgeStore(project).create_node(title="Fine", abstract="a.")
    base = ["--project", str(project.root)]
    assert "LEDGER" not in runner.invoke(app, [*base, "status"]).output
    assert "unreadable" not in runner.invoke(app, [*base, "audit"]).output
    assert "unreadable" not in build_brief(project)


# sqlite-vec refuses a k above 4096: nothing may ask for more -----------------------
def _twenty_notes_and_twenty_sessions(project):
    ks = KnowledgeStore(project)
    for i in range(20):
        ks.create_node(
            title=f"Deactivation note {i}",
            abstract="Deactivation of riders without appeal is a disciplinary tool.",
        )
    for i in range(20):
        ks.record_episode(
            f"Deactivation of riders without appeal, session {i}.",
            [],
            "Left off.",
            agent="peer",
        )


def test_note_search_clamps_the_vector_k(project, fake_ollama, monkeypatch):
    import rai.memory as memory
    from rai.memory import search_knowledge

    _twenty_notes_and_twenty_sessions(project)
    monkeypatch.setattr(memory, "VEC_K_MAX", 10)
    query = "deactivation of riders without appeal"
    plain = search_knowledge(project, query, limit=20)
    assert plain and {h["kind"] for h in plain} == {"concept_note"}
    kinds = search_knowledge(project, query, kinds=["concept_note"], limit=20)
    assert kinds and {h["kind"] for h in kinds} == {"concept_note"}
    # With no kind filter the index itself is asked, and k is clamped (10, not 200).
    everything = search_knowledge(project, query, exclude_kinds=(), limit=20)
    assert everything


def test_no_vector_query_asks_for_more_than_the_index_allows(
    project, fake_ollama, monkeypatch
):
    import numpy as np

    import rai.memory as memory
    from rai.search import _vector_hits as passage_vector_hits
    from rai.store import VEC_K_MAX, Store

    assert VEC_K_MAX == 4096
    _twenty_notes_and_twenty_sessions(project)
    store = Store(project)
    assert store.has_vec, "this test needs sqlite-vec"
    qvec = np.ones(project.models.embedding_dims, dtype=np.float32)
    qvec /= np.linalg.norm(qvec)
    # A pool of 2000 would mean k = 8000 without the clamp, which sqlite-vec rejects.
    memory.sync_knowledge_index(project, store)
    memory._vector_hits(store, qvec, pool=2000)
    passage_vector_hits(store, qvec, "text", None, 2000, False)
    store.close()


def test_a_failing_vector_stage_still_leaves_keyword_search(
    project, fake_ollama, monkeypatch
):
    import sqlite3

    import rai.memory as memory
    from rai.memory import search_knowledge

    _twenty_notes_and_twenty_sessions(project)

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("k value in knn query too large")

    monkeypatch.setattr(memory, "_vector_hits", broken)
    hits = search_knowledge(project, "deactivation riders appeal")
    assert hits and {h["kind"] for h in hits} == {"concept_note"}


# Decisions are matched to changed drafts as whole words ---------------------------
def _decisions_around(project, texts, changed, monkeypatch):
    from rai.brief import ContextCompiler

    cs = CommitmentsStore(project)
    for text in texts:
        cs.record_decision(text)
    for n in range(40):
        cs.record_decision(f"Filler decision number {n} about nothing in particular.")
    episode(project, left_off="Done.")
    monkeypatch.setattr(ContextCompiler, "_changed_drafts", lambda self, since: changed)
    compiler = ContextCompiler(project)
    picked, _ = compiler._pick_decisions(compiler.commitments.list_decisions(), 5)
    return {d["text"] for d in picked}


def test_a_decision_naming_a_changed_draft_is_relevant_but_lookalikes_are_not(
    project, monkeypatch
):
    picked = _decisions_around(
        project,
        [
            "In ch1 we drop Weber",
            "ch10 opens with the strike",
            "See drafts/ch1.md for the opening",
            "Chapter ch11 is shortened",
        ],
        {"drafts/ch1.md"},
        monkeypatch,
    )
    assert "In ch1 we drop Weber" in picked
    assert "See drafts/ch1.md for the opening" in picked
    assert "ch10 opens with the strike" not in picked
    assert "Chapter ch11 is shortened" not in picked


def test_a_word_that_merely_begins_with_a_draft_name_is_not_a_mention(
    project, monkeypatch
):
    picked = _decisions_around(
        project,
        ["We introduce the survey early", "The intro stays short", "Introduction last"],
        {"drafts/intro.md"},
        monkeypatch,
    )
    assert "The intro stays short" in picked
    assert "We introduce the survey early" not in picked
    assert "Introduction last" not in picked


def test_a_draft_with_a_very_short_name_matches_only_its_path(project, monkeypatch):
    picked = _decisions_around(
        project,
        ["Add a paragraph on pay", "Keep 1 as the example", "Edit drafts/a.md heavily"],
        {"drafts/a.md", "drafts/1.md"},
        monkeypatch,
    )
    assert "Add a paragraph on pay" not in picked
    assert "Keep 1 as the example" not in picked
    assert "Edit drafts/a.md heavily" in picked  # the full path still counts


def test_with_no_usable_names_nothing_is_relevant(project, monkeypatch):
    picked = _decisions_around(
        project, ["Anything at all about a"], {"a.md"}, monkeypatch
    )
    # No name of 3 or more characters is left, so the full path "a.md" is the only
    # one, and the decision does not contain it: only the recent ones are listed.
    assert "Anything at all about a" not in picked
    assert _decisions_around(project, [], set(), monkeypatch) <= {
        f"Filler decision number {n} about nothing in particular." for n in range(40)
    }
