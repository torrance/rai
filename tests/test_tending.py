"""Sleep-time memory tending, staged plans, approval/edit/skip, and CLI workflows."""

from __future__ import annotations

import json

import anyio
from typer.testing import CliRunner

from rai.cli import app
from rai.ingest import ingest_local
from rai.memory import CommitmentsStore, KnowledgeStore, NodeKind, NodeLifecycle
from rai.notes import read_notes
from rai.status import compute
from rai.store import Store
from rai.tending import (
    TendEngine,
    apply_tend_plan,
    dismiss_tend_plan,
    format_tend_plan,
    pending_tend_plan,
)

from .conftest import SAMPLE

runner = CliRunner()


def test_wrap_session_records_episode_and_stages_tend_plan(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    k1 = ks.create_node(
        title="Platform flexibility",
        abstract="Platforms promise flexibility while imposing ratings.",
        kind=NodeKind.CONCEPT_NOTE,
    )
    k2 = ks.create_node(
        title="Courier deactivation risk",
        abstract="Deactivation discipline limits real schedule autonomy.",
        kind=NodeKind.CONCEPT_NOTE,
    )
    assert k1["id"] == "K1" and k2["id"] == "K2"

    def fake_tend_chat(project, system, user, schema, retries=1, *, stage=""):
        assert "tend_plan" or "operations" in str(schema)
        return {
            "operations": [
                {
                    "action": "consolidate_nodes",
                    "rationale": "K1 and K2 make two sides of the same autonomy point.",
                    "source_node_ids": ["K1", "K2"],
                    "kind": "tension",
                    "title": "Illusory flexibility vs. algorithmic deactivation",
                    "abstract": (
                        "Flexibility promises coexist with strict rating discipline."
                    ),
                    "body": "Consolidated synthesis from session wrap.",
                },
                {
                    "action": "ask_writer",
                    "rationale": "The episode suggests the chapter focus was settled.",
                    "question": (
                        "Should I record that chapter 2 centres on "
                        "deactivation discipline?"
                    ),
                },
            ]
        }

    monkeypatch.setattr("rai.tending.chat_json", fake_tend_chat)
    res = TendEngine(project).wrap_session(
        discussed="Reviewed platform autonomy notes K1 and K2.",
        understandings=["Flexibility and deactivation discipline are inseparable."],
        left_off="Ready to draft ch. 2 opening.",
        agent="assistant",
    )
    assert res["ok"] and res["id"] == "K3"
    assert res["pending_tend"] == 2

    plan = pending_tend_plan(project)
    assert plan is not None and len(plan.operations) == 2
    assert plan.operations[1].action == "ask_writer"
    assert "chapter 2 centres" in plan.operations[1].question
    assert compute(project).pending_tend_ops == 2
    brief = project.brief_path.read_text()
    # The planner's question is for the writer; it is not a memory proposal.
    assert "Pending tend proposals: 1" in brief
    assert "<questions_for_writer" in brief and "chapter 2 centres" in brief
    assert "T1 [consolidate_nodes]" in read_notes(project, "pending_tend")

    # Approve T1 with edits, skip T2
    applied = apply_tend_plan(
        project,
        decisions={
            "T1": {"action": "edit", "edits": {"title": "Edited consolidated title"}},
            "T2": {"action": "skip"},
        },
    )
    assert applied["ok"] and applied["applied"] == 1 and applied["skipped"] == 1
    assert applied["remaining"] == 0
    assert pending_tend_plan(project) is None

    ks_after = KnowledgeStore(project)
    assert ks_after.node("K1").lifecycle == NodeLifecycle.SUPERSEDED
    assert ks_after.node("K2").lifecycle == NodeLifecycle.SUPERSEDED
    k4 = ks_after.node("K4")
    assert k4 is not None and k4.title == "Edited consolidated title"
    assert k4.supersedes == ["K1", "K2"]
    assert CommitmentsStore(project).list_decisions() == []


def test_wrap_session_degrades_gracefully_when_model_offline(
    project, fake_ollama, monkeypatch
):
    from rai.llm import LLMError

    ks = KnowledgeStore(project)
    ks.create_node(title="Seed", abstract="Existing note.")

    def offline(*args, **kwargs):
        raise LLMError("Ollama not reachable")

    monkeypatch.setattr("rai.tending.chat_json", offline)
    res = TendEngine(project).wrap_session(
        discussed="Brief chat.",
        understandings=["One new insight."],
        left_off="Stop at para 3.",
    )
    assert res["ok"]
    assert any("Sleep-time tending skipped" in w for w in res.get("warnings", []))
    assert pending_tend_plan(project) is None
    assert "Stop at para 3." in project.brief_path.read_text()


def test_tend_after_refresh_stages_revise_and_cli_commands(
    project, fake_ollama, monkeypatch
):
    from rai import cards

    (project.sources_local_dir / "riders.md").write_text(SAMPLE)
    (project.sources_local_dir / "riders.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: writer2024\n"
    )
    ingest_local(project, say=lambda _: None)
    cards.write_json(
        cards.card_json_path(project, "writer2024"),
        {"cite_key": "writer2024", "card": {"thesis": "New thesis."}},
    )
    cards.write_json(
        cards.project_note_json_path(project, "writer2024"),
        {"cite_key": "writer2024", "overall": "Directly relevant."},
    )

    ks = KnowledgeStore(project)
    ks.create_node(
        title="Riders note",
        abstract="Old abstract.",
        sources=["writer2024"],
    )

    def fake_refresh_chat(project, system, user, schema, retries=1, *, stage=""):
        return {
            "operations": [
                {
                    "action": "revise_node",
                    "rationale": "Source card refined thesis.",
                    "target_id": "K1",
                    "abstract": "Updated abstract reflecting writer2024.",
                }
            ]
        }

    monkeypatch.setattr("rai.tending.chat_json", fake_refresh_chat)
    plan = TendEngine(project).tend_after_refresh(
        updated_keys=["writer2024"], say=lambda _: None
    )
    assert plan is not None and len(plan.operations) == 1

    # Inspect via CLI `rai tend`
    inspect_out = runner.invoke(app, ["--project", str(project.root), "tend"])
    assert inspect_out.exit_code == 0
    assert "T1 [revise_node]" in inspect_out.output

    # Approve via CLI `rai tend --approve-all`
    # It shows the plan and asks first; declining applies nothing.
    declined = runner.invoke(
        app, ["--project", str(project.root), "tend", "--approve-all"], input="n\n"
    )
    assert declined.exit_code == 0
    assert "T1 [revise_node]" in declined.output
    assert "Apply all 1 operation(s)?" in declined.output
    assert "Nothing applied." in declined.output
    assert KnowledgeStore(project).node("K1").abstract == "Old abstract."

    approve_out = runner.invoke(
        app,
        ["--project", str(project.root), "tend", "--approve-all", "--yes"],
    )
    assert approve_out.exit_code == 0
    assert "Applied 1" in approve_out.output
    assert KnowledgeStore(project).node("K1").abstract == (
        "Updated abstract reflecting writer2024."
    )


def test_dismiss_tend_plan_clears_staging(project, fake_ollama, monkeypatch):
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="First.")

    def fake_chat(*args, **kwargs):
        return {
            "operations": [
                {
                    "action": "create_node",
                    "rationale": "Candidate synthesis.",
                    "title": "New concept",
                    "abstract": "Short gist.",
                }
            ]
        }

    monkeypatch.setattr("rai.tending.chat_json", fake_chat)
    TendEngine(project).wrap_session(
        discussed="Discussed concept.",
        understandings=["Worth noting."],
        left_off="Next check.",
    )
    assert pending_tend_plan(project) is not None
    out = runner.invoke(app, ["--project", str(project.root), "tend", "--dismiss"])
    assert out.exit_code == 0 and "Dismissed 1" in out.output
    assert pending_tend_plan(project) is None
    assert format_tend_plan(None) == "No pending tending proposals."
    assert dismiss_tend_plan(project)["dismissed"] == 0
    store = Store(project)
    store.close()


def _stage(project, *ops):
    from rai.tending import TendOperation, TendPlan, save_pending_tend_plan

    plan = TendPlan(
        plan_id="TP-test",
        trigger="manual",
        operations=[TendOperation(op_id=f"T{i}", **op) for i, op in enumerate(ops, 1)],
    )
    save_pending_tend_plan(project, plan)
    return plan


def test_planner_cannot_mint_a_writer_decision(project, fake_ollama, monkeypatch):
    """A background model's guess at what the writer decided is never recorded."""
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="First.")

    def planner(*args, **kwargs):
        return {
            "operations": [
                {
                    "action": "propose_decision",
                    "rationale": "The writer settled it.",
                    "decision_text": "Chapter 2 drops Marx entirely",
                },
                {
                    "action": "ask_writer",
                    "rationale": "Possible unlogged commitment.",
                    "question": "Did you decide to drop Marx from chapter 2?",
                },
            ]
        }

    monkeypatch.setattr("rai.tending.chat_json", planner)
    plan = TendEngine(project).wrap_session(
        discussed="d", understandings=["u"], left_off="l"
    )
    assert plan["pending_tend"] == 1  # propose_decision is no longer a valid action
    staged = pending_tend_plan(project)
    assert [op.action for op in staged.operations] == ["ask_writer"]

    res = apply_tend_plan(project, decisions={"T1": {"action": "approve"}})
    assert res["ok"] and res["applied"] == 0 and res["answered"] == 1
    assert CommitmentsStore(project).list_decisions() == []


def test_approve_all_leaves_writer_questions_pending(project, fake_ollama):
    KnowledgeStore(project).create_node(title="One", abstract="First.")
    _stage(
        project,
        {
            "action": "create_node",
            "rationale": "r",
            "kind": NodeKind.CONCEPT_NOTE,
            "title": "New concept",
            "abstract": "Abstract.",
        },
        {"action": "ask_writer", "rationale": "r", "question": "Record this?"},
    )
    res = apply_tend_plan(project, approve_all=True)
    assert res["applied"] == 1 and res["answered"] == 0 and res["remaining"] == 1
    left = pending_tend_plan(project)
    assert [op.action for op in left.operations if op.status == "pending"] == [
        "ask_writer"
    ]
    assert "question for the writer: Record this?" in format_tend_plan(left)
    assert CommitmentsStore(project).list_decisions() == []


# Cumulative plans ----------------------------------------------------------
def _planner(monkeypatch, *replies):
    """Fake the planner model: each call returns the next reply."""
    queue = list(replies)

    def chat(*args, **kwargs):
        assert queue, "planner called more often than scripted"
        return {"operations": queue.pop(0)}

    monkeypatch.setattr("rai.tending.chat_json", chat)


def _create(title, **extra):
    return {
        "action": "create_node",
        "rationale": "r",
        "title": title,
        "abstract": f"About {title}.",
        **extra,
    }


def _wrap(project, tag="x"):
    return TendEngine(project).wrap_session(
        discussed=f"Session {tag}.", understandings=[f"Insight {tag}."], left_off="l"
    )


def test_second_wrap_adds_to_the_plan_instead_of_replacing_it(
    project, fake_ollama, monkeypatch
):
    KnowledgeStore(project).create_node(title="Seed", abstract="Existing.")
    _planner(monkeypatch, [_create("Alpha")], [_create("Beta")])
    first = _wrap(project, "1")
    second = _wrap(project, "2")
    assert first["pending_tend"] == 1 and second["pending_tend"] == 2

    plan = pending_tend_plan(project)
    assert [(op.op_id, op.title) for op in plan.operations] == [
        ("T1", "Alpha"),
        ("T2", "Beta"),
    ]
    assert {op.trigger for op in plan.operations} == {"wrap"}
    assert all(op.created for op in plan.operations)
    assert not project.pending_tend_path.with_name("pending_tend.json.tmp").exists()


def test_op_ids_are_never_reused_after_ops_are_resolved(
    project, fake_ollama, monkeypatch
):
    KnowledgeStore(project).create_node(title="Seed", abstract="Existing.")
    _planner(monkeypatch, [_create("Alpha")], [_create("Beta")])
    _wrap(project, "1")
    assert apply_tend_plan(project, decisions={"T1": {"action": "approve"}})["ok"]
    assert pending_tend_plan(project) is None

    _wrap(project, "2")
    assert [op.op_id for op in pending_tend_plan(project).operations] == ["T2"]

    dismiss_tend_plan(project)
    _planner(monkeypatch, [_create("Gamma")])
    _wrap(project, "3")
    assert [op.op_id for op in pending_tend_plan(project).operations] == ["T3"]


def test_a_newer_proposal_about_the_same_notes_replaces_the_older(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="First.")
    ks.create_node(title="Two", abstract="Second.")

    def merge(title):
        return {
            "action": "consolidate_nodes",
            "rationale": "r",
            "source_node_ids": ["K1", "K2"],
            "title": title,
            "abstract": "Merged.",
        }

    _planner(monkeypatch, [merge("Older"), _create("Unrelated")], [merge("Newer")])
    _wrap(project, "1")
    _wrap(project, "2")
    plan = pending_tend_plan(project)
    assert [(op.op_id, op.title) for op in plan.operations] == [
        ("T2", "Unrelated"),
        ("T3", "Newer"),
    ]
    assert plan.next_op == 4


def test_unreviewed_wrap_proposals_survive_a_refresh(project, fake_ollama, monkeypatch):
    from rai import cards

    (project.sources_local_dir / "riders.md").write_text(SAMPLE)
    (project.sources_local_dir / "riders.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: writer2024\n"
    )
    ingest_local(project, say=lambda _: None)
    cards.write_json(
        cards.card_json_path(project, "writer2024"),
        {"cite_key": "writer2024", "card": {"thesis": "New thesis."}},
    )
    KnowledgeStore(project).create_node(
        title="Riders note", abstract="Old.", sources=["writer2024"]
    )
    _planner(
        monkeypatch,
        [_create("From the wrap")],
        [
            {
                "action": "revise_node",
                "rationale": "r",
                "target_id": "K1",
                "abstract": "Newer.",
            }
        ],
    )
    _wrap(project)
    TendEngine(project).tend_after_refresh(
        updated_keys=["writer2024"], say=lambda _: None
    )
    plan = pending_tend_plan(project)
    assert [(op.op_id, op.trigger) for op in plan.operations] == [
        ("T1", "wrap"),
        ("T2", "refresh"),
    ]
    text = format_tend_plan(plan)
    assert "T1 [create_node] (wrap," in text and "T2 [revise_node]" in text


def test_a_proposal_is_not_applied_after_its_note_changed(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="First.", body="Original body.")
    _planner(
        monkeypatch,
        [
            {
                "action": "revise_node",
                "rationale": "r",
                "target_id": "K1",
                "abstract": "Planner's rewrite.",
            },
            _create("Independent"),
        ],
    )
    _wrap(project)
    plan = pending_tend_plan(project)
    assert plan.operations[0].basis.keys() == {"K1"}

    # The writer revises K1 before reviewing the proposal.
    ks.revise_node("K1", body="Rewritten by the writer after the plan was staged.")

    res = apply_tend_plan(project, approve_all=True)
    assert not res["ok"]
    assert any("T1: K1 changed since this was proposed" in e for e in res["errors"])
    assert "run /tend analyze again" in res["errors"][0]
    assert res["applied"] == 1  # the independent create_node still goes through
    node = KnowledgeStore(project).node("K1")
    assert node.abstract == "First." and "Rewritten by the writer" in node.body

    left = pending_tend_plan(project)
    assert [(op.op_id, op.status) for op in left.operations] == [("T1", "stale")]
    assert "Stale proposals (1)" in format_tend_plan(left)
    # A stale proposal can still be cleared.
    cleared = apply_tend_plan(project, decisions={"T1": {"action": "skip"}})
    assert cleared["skipped"] == 1 and pending_tend_plan(project) is None


def test_a_consolidation_goes_stale_when_a_source_note_was_superseded(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="First.")
    ks.create_node(title="Two", abstract="Second.")
    _planner(
        monkeypatch,
        [
            {
                "action": "consolidate_nodes",
                "rationale": "r",
                "source_node_ids": ["K1", "K2"],
                "title": "Merged",
                "abstract": "Both.",
            },
            {
                "action": "revise_node",
                "rationale": "r",
                "target_id": "K1",
                "abstract": "Tweaked.",
            },
        ],
    )
    _wrap(project)
    res = apply_tend_plan(project, approve_all=True)
    # T1 supersedes K1, so the later revision of K1 is no longer safe.
    assert res["applied"] == 1
    assert any("T2: K1 is no longer active" in e for e in res["errors"])
    assert KnowledgeStore(project).node("K1").abstract == "First."


def test_refresh_tending_needs_a_changed_card_that_a_note_cites(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="First.", sources=["other2020"])
    ks.create_node(title="Two", abstract="Second.")

    def must_not_be_called(*args, **kwargs):
        raise AssertionError("no model call expected")

    monkeypatch.setattr("rai.tending.chat_json", must_not_be_called)
    engine = TendEngine(project)
    assert engine.tend_after_refresh(updated_keys=None, say=lambda _: None) is None
    assert engine.tend_after_refresh(updated_keys=[], say=lambda _: None) is None
    # Nothing cards-wise exists to fall back on, however many cards are on disk.
    from rai import cards

    cards.write_json(
        cards.card_json_path(project, "aaa2000"), {"cite_key": "aaa2000", "card": {}}
    )
    assert engine.tend_after_refresh(updated_keys=None, say=lambda _: None) is None
    # A refreshed source that no note cites has nothing to update either.
    assert (
        engine.tend_after_refresh(updated_keys=["aaa2000"], say=lambda _: None) is None
    )


# Lossless consolidation and revision -------------------------------------------
def _ingest_riders(project):
    (project.sources_local_dir / "riders.md").write_text(SAMPLE)
    (project.sources_local_dir / "riders.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: writer2024\n"
    )
    ingest_local(project, say=lambda _: None)


QUOTE_1 = "flexibility is largely illusory"
QUOTE_2 = "Workers are rated by customers and dispatched by software."


def test_consolidation_carries_over_sources_citations_and_original_text(
    project, fake_ollama, monkeypatch
):
    _ingest_riders(project)
    ks = KnowledgeStore(project)
    ks.create_node(
        title="Flexibility is illusory",
        abstract="Riders only seem flexible.",
        body="Body one: the schedule is dictated by ratings.",
        sources=["writer2024"],
        citations=[{"cite_key": "writer2024", "location": "para 3", "quote": QUOTE_1}],
    )
    ks.create_node(
        title="Algorithmic rating",
        abstract="Customers rate and software dispatches.",
        body="Body two: ratings gate access to shifts.",
        citations=[{"cite_key": "writer2024", "location": "para 1", "quote": QUOTE_2}],
    )
    assert all(c.verified for n in ("K1", "K2") for c in ks.node(n).citations)

    _planner(
        monkeypatch,
        [
            {
                "action": "consolidate_nodes",
                "rationale": "Same point from two angles.",
                "source_node_ids": ["K1", "K2"],
                "title": "Rated, dispatched, not free",
                "abstract": "Rating and dispatch undercut flexibility.",
                "body": "Short synthesis.",
                "kind": "tension",
            }
        ],
    )
    _wrap(project)
    res = apply_tend_plan(project, decisions={"T1": {"action": "approve"}})
    assert res["ok"] and res["applied"] == 1

    merged = KnowledgeStore(project).node("K4")
    assert merged.supersedes == ["K1", "K2"]
    assert merged.sources == ["writer2024"]
    quotes = {c.quote for c in merged.citations if c.verified}
    assert QUOTE_1 in quotes and QUOTE_2 in quotes
    assert len(merged.citations) == 2
    assert merged.body.startswith("Short synthesis.")
    assert "Consolidated from:" in merged.body
    for text in (
        "K1 — Flexibility is illusory",
        "Riders only seem flexible.",
        "Body one: the schedule is dictated by ratings.",
        "K2 — Algorithmic rating",
        "Body two: ratings gate access to shifts.",
    ):
        assert text in merged.body, text


def test_consolidation_does_not_duplicate_citations_the_caller_repeats(
    project, fake_ollama
):
    _ingest_riders(project)
    ks = KnowledgeStore(project)
    cit = {"cite_key": "writer2024", "location": "para 3", "quote": QUOTE_1}
    ks.create_node(title="A", abstract="a.", citations=[cit])
    ks.create_node(title="B", abstract="b.", citations=[cit])
    res = ks.consolidate_nodes(
        ["K1", "K2"],
        title="AB",
        abstract="ab.",
        sources=["writer2024"],
        citations=[cit],
    )
    assert res["ok"]
    node = ks.node(res["id"])
    assert len(node.citations) == 1 and node.sources == ["writer2024"]
    assert node.body.startswith("---\nConsolidated from:")  # no model body supplied


def test_tend_revision_adds_to_a_note_instead_of_replacing_it(
    project, fake_ollama, monkeypatch
):
    _ingest_riders(project)
    ks = KnowledgeStore(project)
    ks.create_node(
        title="Flexibility",
        abstract="Old abstract.",
        body="The writer's careful original argument.",
        sources=["writer2024"],
        citations=[{"cite_key": "writer2024", "location": "para 3", "quote": QUOTE_1}],
        links={"questions": ["Q1"]},
    )
    _planner(
        monkeypatch,
        [
            {
                "action": "revise_node",
                "rationale": "New card adds a point.",
                "target_id": "K1",
                "abstract": "New abstract.",
                "body": "The new card adds a point about deactivation.",
                "sources": ["other2020"],
                "links": {"questions": ["Q2"]},
            }
        ],
    )
    _wrap(project)
    res = apply_tend_plan(project, decisions={"T1": {"action": "approve"}})
    assert res["ok"], res

    node = KnowledgeStore(project).node("K1")
    assert node.abstract == "New abstract."
    assert node.body.startswith("The writer's careful original argument.")
    assert "(proposed by tend, approved by writer): The new card adds" in node.body
    assert "writer2024" in node.sources and "other2020" in node.sources
    assert [c.quote for c in node.citations] == [QUOTE_1]
    assert node.links["questions"] == ["Q1", "Q2"]


def test_a_writer_edit_to_the_body_replaces_it_explicitly(
    project, fake_ollama, monkeypatch
):
    KnowledgeStore(project).create_node(
        title="One", abstract="First.", body="Original body."
    )
    _planner(
        monkeypatch,
        [
            {
                "action": "revise_node",
                "rationale": "r",
                "target_id": "K1",
                "body": "Planner addition.",
            }
        ],
    )
    _wrap(project)
    apply_tend_plan(
        project,
        decisions={"T1": {"action": "edit", "edits": {"body": "Writer's own text."}}},
    )
    assert KnowledgeStore(project).node("K1").body == "Writer's own text."


def test_planner_is_shown_bodies_citations_thesis_and_question_ids(
    project, fake_ollama, monkeypatch
):
    _ingest_riders(project)
    project.project_md.write_text(
        "# T\n\n## Thesis\nPlatform flexibility is a myth.\n\n"
        "## Open questions\n- Is it flexible?\n- Who is deactivated?\n"
    )
    ks = KnowledgeStore(project)
    ks.create_node(
        title="Long note",
        abstract="Has a long body.",
        body="x" * 5000,
        citations=[{"cite_key": "writer2024", "location": "para 3", "quote": QUOTE_1}],
    )
    for i in range(12):
        ks.create_node(title=f"Filler {i}", abstract=f"Filler note {i}.")
    seen: list[dict] = []

    def capture(project, system, user, schema, retries=1, *, stage=""):
        seen.append(json.loads(user))
        return {"operations": []}

    monkeypatch.setattr("rai.tending.chat_json", capture)
    TendEngine(project).plan_manual()
    TendEngine(project).wrap_session(
        discussed="Long note and filler.", understandings=["u"], left_off="l"
    )
    assert len(seen) == 2
    for payload in seen:
        ctx = payload["project_context"]
        assert ctx["thesis"] == "Platform flexibility is a myth."
        assert ctx["open_questions"] == [
            {"id": "Q1", "text": "Is it flexible?"},
            {"id": "Q2", "text": "Who is deactivated?"},
        ]
    manual, wrap = seen
    nodes = manual["active_nodes"]
    assert len(nodes) == 10
    # The cap keeps the newest notes; inspect the long note's payload directly.
    long_note = next(
        n for n in _all_payload_nodes(project) if n["title"] == "Long note"
    )
    assert long_note["body"].endswith("[…clipped]") and len(long_note["body"]) < 3100
    assert long_note["citations"] == [
        {"cite_key": "writer2024", "loc": "para 3", "quote": QUOTE_1}
    ]
    assert len(wrap["overlapping_active_nodes"]) <= 10
    assert all("body" in n for n in wrap["overlapping_active_nodes"])


def _all_payload_nodes(project):
    from rai.memory import NodeKind
    from rai.tending import _node_payload

    return [
        _node_payload(n)
        for n in KnowledgeStore(project).list_nodes()
        if n.kind != NodeKind.EPISODE
    ]


# What the writer is shown before approving ------------------------------------
def _staged_ops(project, monkeypatch, *ops):
    _planner(monkeypatch, list(ops))
    _wrap(project)
    return pending_tend_plan(project)


def test_a_revision_is_previewed_as_a_diff_of_what_approval_would_do(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    ks.create_node(title="Flexibility", abstract="Old gist.", body="Original body.")
    plan = _staged_ops(
        project,
        monkeypatch,
        {
            "action": "revise_node",
            "rationale": "New card.",
            "target_id": "K1",
            "abstract": "New gist.",
            "body": "A new point about deactivation.",
            "sources": ["other2020"],
        },
    )
    text = format_tend_plan(plan, verbose=True, project=project)
    assert "--- K1 (now)" in text and "+++ K1 (proposed)" in text
    assert "-abstract: Old gist." in text and "+abstract: New gist." in text
    assert " Original body." in text  # unchanged context
    assert "(proposed by tend, approved by writer): A new point about" in text
    assert "+Update " in text
    assert "also adds to: sources" in text
    # Without verbose, none of that.
    short = format_tend_plan(plan)
    assert "+++" not in short and "A new point" not in short

    # The preview is what approval does.
    apply_tend_plan(project, decisions={"T1": {"action": "approve"}})
    node = KnowledgeStore(project).node("K1")
    assert node.abstract == "New gist."
    assert node.body.startswith("Original body.\n\nUpdate ")
    assert "A new point about deactivation." in node.body


def test_a_consolidation_preview_names_what_it_replaces_and_what_it_keeps(
    project, fake_ollama, monkeypatch
):
    _ingest_riders(project)
    ks = KnowledgeStore(project)
    cit = {"cite_key": "writer2024", "location": "para 3", "quote": QUOTE_1}
    ks.create_node(
        title="Alpha", abstract="a.", sources=["writer2024"], citations=[cit]
    )
    ks.create_node(title="Beta", abstract="b.")
    plan = _staged_ops(
        project,
        monkeypatch,
        {
            "action": "consolidate_nodes",
            "rationale": "Same point.",
            "source_node_ids": ["K1", "K2"],
            "title": "AlphaBeta",
            "abstract": "Both.",
            "body": "Short synthesis.",
        },
        {
            "action": "create_node",
            "rationale": "New.",
            "title": "Fresh",
            "abstract": "Fresh gist.",
            "body": "A full body the writer should see.",
            "sources": ["writer2024"],
            "links": {"questions": ["Q1"]},
        },
    )
    text = format_tend_plan(plan, verbose=True, project=project)
    assert "K1: Alpha" in text and "K2: Beta" in text
    assert "carries over 1 citation(s) and 1 source(s)" in text
    assert "Short synthesis." in text
    assert "A full body the writer should see." in text
    assert "sources: writer2024" in text and "links: questions: Q1" in text


def test_tend_command_and_tool_show_the_detail(project, fake_ollama, monkeypatch):
    ks = KnowledgeStore(project)
    ks.create_node(title="Flexibility", abstract="Old gist.", body="Original body.")
    _staged_ops(
        project,
        monkeypatch,
        {
            "action": "revise_node",
            "rationale": "r",
            "target_id": "K1",
            "body": "An addition to see.",
        },
    )
    out = runner.invoke(app, ["--project", str(project.root), "tend"])
    assert "+++ K1 (proposed)" in out.output and "An addition to see." in out.output

    from rai.server import make_server

    raw = anyio.run(
        lambda: make_server(project).call_tool("tend_memory", {"action": "inspect"})
    )
    data = json.loads(raw.content[0].text)["data"]
    assert "+++" not in data["summary"] and "+++ K1 (proposed)" in data["detail"]


# The writer's own notes are not the planner's to merge ----------------------------
def _writer_and_agent_notes(project):
    ks = KnowledgeStore(project)
    ks.create_node(
        title="Mine",
        abstract="My gist.",
        body="My own thought.",
        author="writer",
        writer_utterance="mine",
        confirmed_by_writer=True,
    )
    ks.create_node(title="Theirs", abstract="An agent's gist.")
    ks.create_node(title="Another", abstract="Another agent gist.")
    return ks


def test_a_writers_note_cannot_be_consolidated_by_an_agent(project, fake_ollama):
    ks = _writer_and_agent_notes(project)
    res = ks.consolidate_nodes(
        ["K1", "K2"], title="Merged", abstract="Both.", author="tend"
    )
    assert res["ok"] is False and "writer's own note" in res["error"]
    assert ks.node("K1").lifecycle == NodeLifecycle.ACTIVE
    assert ks.node("K4") is None
    # Merging two agent notes is unaffected; the writer may merge their own.
    assert ks.consolidate_nodes(["K2", "K3"], title="M", abstract="m.")["ok"]
    assert ks.consolidate_nodes(
        ["K1"],
        title="Mine, merged",
        abstract="m.",
        author="writer",
        writer_utterance="fold it",
        confirmed_by_writer=True,
    )["ok"]


def test_the_planner_is_told_who_wrote_each_note_and_cannot_touch_the_writers(
    project, fake_ollama, monkeypatch
):
    _writer_and_agent_notes(project)
    seen: list[dict] = []

    def planner(project, system, user, schema, retries=1, *, stage=""):
        seen.append(json.loads(user))
        return {
            "operations": [
                {
                    "action": "consolidate_nodes",
                    "rationale": "r",
                    "source_node_ids": ["K1", "K2"],
                    "title": "Merged",
                    "abstract": "m.",
                },
                {
                    "action": "revise_node",
                    "rationale": "r",
                    "target_id": "K1",
                    "title": "Retitled by the planner",
                },
                {
                    "action": "revise_node",
                    "rationale": "r",
                    "target_id": "K1",
                    "abstract": "Reworded by the planner.",
                },
                {
                    "action": "revise_node",
                    "rationale": "r",
                    "target_id": "K1",
                    "body": "Something to add.",
                },
                {
                    "action": "consolidate_nodes",
                    "rationale": "r",
                    "source_node_ids": ["K2", "K3"],
                    "title": "Agents merged",
                    "abstract": "m.",
                },
            ]
        }

    monkeypatch.setattr("rai.tending.chat_json", planner)
    TendEngine(project).plan_manual()
    authors = {n["id"]: n["author"] for n in seen[0]["active_nodes"]}
    assert authors == {"K1": "writer", "K2": "agent", "K3": "agent"}
    ops = [
        (o.action, o.target_id, o.source_node_ids)
        for o in pending_tend_plan(project).operations
    ]
    # The merge and retitle of the writer's note are dropped; an addition and the
    # merge of two agent notes stay.
    assert ops == [
        ("revise_node", "K1", []),
        ("consolidate_nodes", None, ["K2", "K3"]),
    ]
    res = apply_tend_plan(project, approve_all=True)
    assert res["ok"], res
    mine = KnowledgeStore(project).node("K1")
    assert mine.author == "writer" and mine.title == "Mine"
    assert mine.body.startswith("My own thought.\n\n---\nAdded by tend (")


def test_an_agent_may_archive_a_writers_note_only_on_their_say_so(project, fake_ollama):
    from rai.server import make_server

    _writer_and_agent_notes(project)
    server = make_server(project)

    def call(**kw):
        raw = anyio.run(lambda: server.call_tool("set_note_status", kw))
        return json.loads(raw.content[0].text)["data"]

    refused = call(note_id="K1", status="archived")
    assert refused["ok"] is False and "writer's own note" in refused["error"]
    assert KnowledgeStore(project).node("K1").lifecycle == NodeLifecycle.ACTIVE
    assert call(note_id="K2", status="archived")["ok"]  # an agent's own note
    done = call(note_id="K1", status="archived", writer_utterance="drop that one")
    assert done["ok"]
    node = KnowledgeStore(project).node("K1")
    assert node.lifecycle == NodeLifecycle.ARCHIVED
    assert 'the writer said: "drop that one"' in node.archive_note


# -y means "yes", not "approve everything" -----------------------------------------
def _stage_one_proposal(project):
    from rai.tending import TendOperation, TendPlan, save_pending_tend_plan

    save_pending_tend_plan(
        project,
        TendPlan(
            plan_id="TP1",
            trigger="manual",
            next_op=2,
            operations=[
                TendOperation(
                    op_id="T1",
                    action="create_node",
                    rationale="r",
                    title="A synthesis",
                    abstract="Gist.",
                )
            ],
        ),
    )


def test_y_alone_approves_nothing(project, fake_ollama):
    _stage_one_proposal(project)
    out = runner.invoke(app, ["--project", str(project.root), "tend", "-y"])
    assert out.exit_code == 0
    assert "--yes has no effect without --approve-all" in out.output
    assert "T1 [create_node]" in out.output  # it just lists the proposals
    assert KnowledgeStore(project).list_nodes() == []
    assert pending_tend_plan(project) is not None


def test_approve_all_with_y_applies_without_asking(project, fake_ollama):
    _stage_one_proposal(project)
    out = runner.invoke(
        app, ["--project", str(project.root), "tend", "--approve-all", "-y"]
    )
    assert out.exit_code == 0, out.output
    assert "Apply all" not in out.output and "Applied 1" in out.output
    assert [n.title for n in KnowledgeStore(project).list_nodes()] == ["A synthesis"]


def test_approve_all_alone_still_asks(project, fake_ollama):
    _stage_one_proposal(project)
    out = runner.invoke(
        app, ["--project", str(project.root), "tend", "--approve-all"], input="n\n"
    )
    assert "Apply all 1 operation(s)?" in out.output
    assert KnowledgeStore(project).list_nodes() == []


def test_the_planner_is_shown_the_notes_that_overlap_not_other_sessions(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    for i in range(3):
        ks.create_node(
            title=f"Deactivation note {i}",
            abstract="Deactivation of riders without appeal is a disciplinary tool.",
        )
    ks.create_node(title="Unrelated", abstract="Regulation of platform pay in Spain.")
    last = ""
    for i in range(30):
        res = ks.record_episode(
            f"Deactivation of riders without appeal, session {i}.",
            [{"text": "Deactivation is discipline", "author": "writer"}],
            "Left off on deactivation.",
            agent="peer",
        )
        last = res["id"]
    seen: list[dict] = []

    def planner(project, system, user, schema, retries=1, *, stage=""):
        seen.append(json.loads(user))
        return {"operations": []}

    monkeypatch.setattr("rai.tending.chat_json", planner)
    TendEngine(project).plan_after_wrap(last)
    ids = [n["id"] for n in seen[0]["overlapping_active_nodes"]]
    assert set(ids) >= {"K1", "K2", "K3"}
    kinds = {n["kind"] for n in seen[0]["overlapping_active_nodes"]}
    assert kinds == {"concept_note"}  # no session summaries


def test_with_no_relevant_note_the_planner_is_shown_none(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    ks.create_node(title="Regulation", abstract="Regulation of platform pay in Spain.")
    res = ks.record_episode(
        "Zebras and quantum gravity were discussed at length.",
        [{"text": "Zebras are striped", "author": "agent"}],
        "Left off on zebras.",
        agent="peer",
    )
    seen: list[dict] = []

    def planner(project, system, user, schema, retries=1, *, stage=""):
        seen.append(json.loads(user))
        return {"operations": []}

    monkeypatch.setattr("rai.tending.chat_json", planner)
    TendEngine(project).plan_after_wrap(res["id"])
    # Not an arbitrary note: nothing, and the planner can still propose a new note.
    assert seen[0]["overlapping_active_nodes"] == []
