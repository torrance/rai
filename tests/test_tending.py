"""Sleep-time memory tending, staged plans, approval/edit/skip, and CLI workflows."""

from __future__ import annotations

import json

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

    def fake_tend_chat(
        project, system, user, schema, think=True, retries=1, *, stage=""
    ):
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
    assert "Pending tend proposals: 2" in project.brief_path.read_text()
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

    def fake_refresh_chat(
        project, system, user, schema, think=True, retries=1, *, stage=""
    ):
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


def test_legacy_propose_decision_plan_loads_as_a_question(project):
    legacy = {
        "plan_id": "TP-2026-11-30",
        "trigger": "wrap",
        "created": "2026-11-30T00:00:00+00:00",
        "episode_id": None,
        "provenance": {
            "origin": "agent_memory",
            "epistemic_status": "synthesis",
            "voice": "research_agent",
        },
        "operations": [
            {
                "op_id": "T1",
                "action": "propose_decision",
                "rationale": "r",
                "decision_text": "Centre chapter 2 on deactivation",
                "decision_refs": "ch. 2",
                "status": "pending",
            },
            {"op_id": "T2", "action": "mystery", "rationale": "r"},
            {
                "op_id": "T3",
                "action": "create_node",
                "rationale": "r",
                "title": "t",
                "abstract": "a",
            },
        ],
    }
    project.pending_tend_path.parent.mkdir(parents=True, exist_ok=True)
    project.pending_tend_path.write_text(json.dumps(legacy), encoding="utf-8")
    plan = pending_tend_plan(project)
    assert plan is not None
    assert [(op.op_id, op.action) for op in plan.operations] == [
        ("T1", "ask_writer"),
        ("T3", "create_node"),
    ]
    assert plan.operations[0].question == (
        "Should I record: Centre chapter 2 on deactivation?"
    )
    assert CommitmentsStore(project).list_decisions() == []
