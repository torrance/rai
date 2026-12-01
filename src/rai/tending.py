"""Sleep-time memory tending and session-wrap orchestration.

Records episodic nodes when sessions end, analyzes overlapping active knowledge
and newly refreshed sources during quiet/wrap windows, stages candidate memory
operations as a ``TendPlan`` in ``.rai/state/pending_tend.json``, and applies
them only after explicit writer approval (``approve`` / ``skip`` / ``edit``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .cards import read_card_data, read_project_note_data
from .config import ConfigError, Project
from .llm import LLMError, chat_json, load_prompt
from .memory import (
    CommitmentsStore,
    KnowledgeStore,
    NodeKind,
    NodeLifecycle,
    search_knowledge,
    sync_knowledge_index,
    verify_citations_against_library,
)
from .provenance import Provenance, agent_memory_provenance, utc_now

TEND_ACTIONS = (
    "create_node",
    "revise_node",
    "consolidate_nodes",
    "ask_writer",
)

TEND_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(TEND_ACTIONS),
                    },
                    "rationale": {"type": "string"},
                    "target_id": {"type": "string"},
                    "source_node_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "kind": {
                        "type": "string",
                        "enum": [
                            "concept_note",
                            "tension",
                            "source_bridge",
                            "thread",
                        ],
                    },
                    "title": {"type": "string"},
                    "abstract": {"type": "string"},
                    "body": {"type": "string"},
                    "sources": {"type": "array", "items": {"type": "string"}},
                    "links": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "question": {"type": "string"},
                },
                "required": ["action", "rationale"],
            },
        }
    },
    "required": ["operations"],
}


class TendOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op_id: str
    action: Literal["create_node", "revise_node", "consolidate_nodes", "ask_writer"]
    rationale: str
    target_id: str | None = None
    source_node_ids: list[str] = Field(default_factory=list)
    kind: NodeKind = NodeKind.CONCEPT_NOTE
    title: str = ""
    abstract: str = ""
    body: str = ""
    sources: list[str] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    links: dict[str, list[str]] = Field(default_factory=dict)
    question: str = ""
    status: Literal["pending", "approved", "skipped"] = "pending"


class TendPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_id: str
    trigger: Literal["wrap", "refresh", "manual"]
    created: str = Field(default_factory=utc_now)
    episode_id: str | None = None
    operations: list[TendOperation] = Field(default_factory=list)
    provenance: Provenance = Field(default_factory=agent_memory_provenance)


def _migrate_legacy_plan(raw: Any) -> Any:
    """Bring a plan file written by an older version up to the current shape.

    ``TendOperation`` forbids unknown fields and values, and a plan that fails
    validation is treated as absent, so a stale file would silently hide every
    proposal in it. The planner never sees the writer's words, so it must not
    mint decisions: a legacy ``propose_decision`` becomes an ``ask_writer``
    question. Operations with any other unknown action are dropped.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("operations"), list):
        return raw
    ops: list[Any] = []
    for op in raw["operations"]:
        if not isinstance(op, dict):
            continue
        op = dict(op)
        decision_text = str(op.pop("decision_text", "") or "").strip()
        op.pop("decision_refs", None)
        if op.get("action") == "propose_decision":
            if not decision_text:
                continue
            op["action"] = "ask_writer"
            op["question"] = f"Should I record: {decision_text}?"
        if op.get("action") not in TEND_ACTIONS:
            continue
        ops.append(op)
    return {**raw, "operations": ops}


def pending_tend_plan(project: Project) -> TendPlan | None:
    path = project.pending_tend_path
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return TendPlan.model_validate(_migrate_legacy_plan(raw))
    except Exception:  # noqa: BLE001
        return None


def save_pending_tend_plan(project: Project, plan: TendPlan | None) -> None:
    path = project.pending_tend_path
    if plan is None or not any(op.status == "pending" for op in plan.operations):
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")


def dismiss_tend_plan(project: Project) -> dict[str, Any]:
    plan = pending_tend_plan(project)
    if plan is None:
        return {"ok": True, "dismissed": 0}
    count = sum(1 for op in plan.operations if op.status == "pending")
    project.pending_tend_path.unlink(missing_ok=True)
    return {"ok": True, "dismissed": count}


def _normalise_operation(
    project: Project,
    index: int,
    raw: dict[str, Any],
    *,
    active_ids: set[str],
) -> TendOperation | None:
    action = str(raw.get("action", "")).strip()
    rationale = str(raw.get("rationale", "")).strip()
    if action not in TEND_ACTIONS or not rationale:
        return None

    kind_str = str(raw.get("kind") or NodeKind.CONCEPT_NOTE.value).strip().lower()
    if kind_str == NodeKind.EPISODE.value:
        kind_str = NodeKind.CONCEPT_NOTE.value
    try:
        kind = NodeKind(kind_str)
    except ValueError:
        kind = NodeKind.CONCEPT_NOTE

    target_id = str(raw.get("target_id") or "").strip().upper() or None
    if action == "revise_node" and (not target_id or target_id not in active_ids):
        return None

    source_node_ids = [
        str(s).strip().upper()
        for s in (raw.get("source_node_ids") or [])
        if str(s).strip().upper() in active_ids
    ]
    if action == "consolidate_nodes" and len(source_node_ids) < 2:
        return None

    raw_citations = raw.get("citations") or []
    verified_cits: list[dict[str, Any]] = []
    if raw_citations and project.db_path.exists():
        cits, _ = verify_citations_against_library(project, raw_citations)
        verified_cits = [c.model_dump(mode="json") for c in cits]
    elif isinstance(raw_citations, list):
        verified_cits = [c for c in raw_citations if isinstance(c, dict)]

    title = str(raw.get("title") or "").strip()
    abstract = str(raw.get("abstract") or "").strip()
    body = str(raw.get("body") or "").strip()
    question = str(raw.get("question") or "").strip()

    if action in {"create_node", "consolidate_nodes"} and not (title and abstract):
        return None
    if action == "ask_writer" and not question:
        return None

    raw_links = raw.get("links") or {}
    links: dict[str, list[str]] = {}
    if isinstance(raw_links, dict):
        for k, v in raw_links.items():
            if isinstance(v, list):
                cleaned = [str(x).strip() for x in v if str(x).strip()]
                if cleaned:
                    links[str(k)] = cleaned

    return TendOperation(
        op_id=f"T{index}",
        action=action,  # type: ignore[arg-type]
        rationale=rationale,
        target_id=target_id,
        source_node_ids=source_node_ids,
        kind=kind,
        title=title,
        abstract=abstract,
        body=body,
        sources=[str(s).strip() for s in (raw.get("sources") or []) if str(s).strip()],
        citations=verified_cits,
        links=links,
        question=question,
    )


def _build_plan(
    project: Project,
    *,
    trigger: Literal["wrap", "refresh", "manual"],
    user_payload: str,
    episode_id: str | None = None,
) -> TendPlan | None:
    ks = KnowledgeStore(project)
    active_nodes = ks.list_nodes(lifecycle=NodeLifecycle.ACTIVE.value)
    active_ids = {n.id for n in active_nodes}

    reply = chat_json(
        project,
        load_prompt("tend_plan"),
        user_payload,
        TEND_PLAN_SCHEMA,
        think=True,
        stage="summarising",
    )
    raw_ops = reply.get("operations") if isinstance(reply, dict) else []
    if not isinstance(raw_ops, list):
        return None
    ops: list[TendOperation] = []
    for raw in raw_ops:
        if not isinstance(raw, dict):
            continue
        op = _normalise_operation(
            project, len(ops) + 1, raw, active_ids=active_ids
        )
        if op is not None:
            ops.append(op)
    if not ops:
        return None
    plan = TendPlan(
        plan_id=f"TP-{utc_now()[:10]}",
        trigger=trigger,
        episode_id=episode_id,
        operations=ops,
    )
    save_pending_tend_plan(project, plan)
    return plan


class TendEngine:
    """Sleep-time memory consolidator and session-wrap orchestrator."""

    def __init__(self, project: Project) -> None:
        self.project = project

    def plan_after_wrap(self, episode_id: str) -> TendPlan | None:
        ks = KnowledgeStore(self.project)
        episode = ks.node(episode_id)
        if episode is None:
            return None
        non_episodes = [
            n
            for n in ks.list_nodes(lifecycle=NodeLifecycle.ACTIVE.value)
            if n.kind != NodeKind.EPISODE
        ]
        ep_data = episode.episode or {}
        if not ep_data.get("understandings") and not non_episodes:
            return None

        query_text = " ".join(
            [
                str(ep_data.get("discussed", "")),
                " ".join(ep_data.get("understandings") or []),
                str(ep_data.get("left_off", "")),
            ]
        ).strip()
        overlaps = (
            search_knowledge(self.project, query_text, limit=8)
            if query_text and non_episodes
            else []
        )
        commitments = CommitmentsStore(self.project)
        payload = {
            "trigger": "wrap",
            "episode": {
                "id": episode.id,
                "title": episode.title,
                **ep_data,
                "linked_nodes": episode.links.get("nodes", []),
            },
            "overlapping_active_nodes": [
                {
                    "id": n.id,
                    "kind": n.kind.value,
                    "title": n.title,
                    "abstract": n.abstract,
                    "sources": n.sources,
                    "links": n.links,
                }
                for n in non_episodes
                if not overlaps or n.id in {h["id"] for h in overlaps}
            ][:10],
            "active_decisions": commitments.list_decisions(),
        }
        return _build_plan(
            self.project,
            trigger="wrap",
            user_payload=json.dumps(payload, indent=2, ensure_ascii=False),
            episode_id=episode_id,
        )

    def tend_after_refresh(
        self,
        *,
        updated_keys: list[str] | None = None,
        say: Callable[[str], None] = print,
    ) -> TendPlan | None:
        ks = KnowledgeStore(self.project)
        non_episodes = [
            n
            for n in ks.list_nodes(lifecycle=NodeLifecycle.ACTIVE.value)
            if n.kind != NodeKind.EPISODE
        ]
        if not non_episodes:
            return None

        candidate_keys = list(updated_keys or [])
        if not candidate_keys and self.project.cards_dir.exists():
            for path in sorted(self.project.cards_dir.glob("*.json")):
                if not path.name.endswith(".prev.json"):
                    candidate_keys.append(path.stem)
        if not candidate_keys:
            return None

        source_summaries = []
        for cite_key in candidate_keys[:8]:
            card = read_card_data(self.project, cite_key)
            pnote = read_project_note_data(self.project, cite_key)
            if not card and not pnote:
                continue
            source_summaries.append(
                {
                    "cite_key": cite_key,
                    "thesis": (card.get("card") or {}).get("thesis", ""),
                    "overall_relevance": pnote.get("overall", ""),
                }
            )
        if not source_summaries and len(non_episodes) < 2:
            return None

        payload = {
            "trigger": "refresh",
            "refreshed_sources": source_summaries,
            "active_nodes": [
                {
                    "id": n.id,
                    "kind": n.kind.value,
                    "title": n.title,
                    "abstract": n.abstract,
                    "sources": n.sources,
                    "links": n.links,
                }
                for n in non_episodes[:20]
            ],
        }
        try:
            plan = _build_plan(
                self.project,
                trigger="refresh",
                user_payload=json.dumps(payload, indent=2, ensure_ascii=False),
            )
        except (LLMError, ConfigError, OSError, RuntimeError) as exc:
            say(f"Sleep-time tending skipped ({exc}).")
            return None
        if plan is not None:
            say(
                f"Staged {len(plan.operations)} tending proposal(s); "
                "review with `rai tend`."
            )
        return plan

    def plan_manual(self, episode_id: str = "") -> TendPlan | None:
        ks = KnowledgeStore(self.project)
        non_episodes = [
            n
            for n in ks.list_nodes(lifecycle=NodeLifecycle.ACTIVE.value)
            if n.kind != NodeKind.EPISODE
        ]
        target_ep = episode_id.strip()
        if not target_ep:
            episodes = ks.episodes()
            if episodes:
                target_ep = str(episodes[0]["id"])
        if target_ep:
            plan = self.plan_after_wrap(target_ep)
            if plan is not None:
                return plan
        if len(non_episodes) < 2 and not target_ep:
            return None
        commitments = CommitmentsStore(self.project)
        payload = {
            "trigger": "manual",
            "active_nodes": [
                {
                    "id": n.id,
                    "kind": n.kind.value,
                    "title": n.title,
                    "abstract": n.abstract,
                    "sources": n.sources,
                    "links": n.links,
                }
                for n in non_episodes[:20]
            ],
            "active_decisions": commitments.list_decisions(),
        }
        return _build_plan(
            self.project,
            trigger="manual",
            user_payload=json.dumps(payload, indent=2, ensure_ascii=False),
            episode_id=target_ep or None,
        )

    def wrap_session(
        self,
        *,
        discussed: str,
        understandings: list[str],
        left_off: str,
        agent: str = "",
        reports: list[str] | None = None,
        replaces: str = "",
        note_ids: list[str] | None = None,
        run_tending: bool = True,
    ) -> dict[str, Any]:
        ks = KnowledgeStore(self.project)
        result = ks.record_episode(
            discussed=discussed,
            understandings=understandings,
            left_off=left_off,
            agent=agent,
            reports=reports,
            replaces=replaces,
            note_ids=note_ids,
        )
        if not result.get("ok"):
            return result
        episode_id = str(result["id"])
        try:
            idx_res = sync_knowledge_index(self.project)
            idx_warn = str(idx_res.get("warning") or "")
        except Exception as exc:  # noqa: BLE001
            idx_warn = f"Knowledge search index update skipped ({exc})."
        if idx_warn:
            result.setdefault("warnings", []).append(idx_warn)

        if run_tending:
            try:
                plan = self.plan_after_wrap(episode_id)
                if plan is not None:
                    result["pending_tend"] = len(plan.operations)
            except (LLMError, ConfigError, OSError, RuntimeError) as exc:
                result.setdefault("warnings", []).append(
                    f"Sleep-time tending skipped ({exc})."
                )

        from .brief import build_brief

        build_brief(self.project)
        return result


def apply_tend_plan(
    project: Project,
    decisions: dict[str, dict[str, Any]] | None = None,
    *,
    approve_all: bool = False,
) -> dict[str, Any]:
    """Apply approved/edited operations from ``pending_tend.json`` cleanly.

    ``approve_all`` applies every pending memory operation but leaves
    ``ask_writer`` questions pending: they are for the writer to answer in
    conversation, and sweeping them up would erase them unanswered. Approving
    one by id marks it answered; it never writes anything to the ledger. Only
    the writer, via ``record_decision``, creates a decision.
    """
    plan = pending_tend_plan(project)
    if plan is None:
        return {"ok": True, "applied": 0, "skipped": 0, "answered": 0, "errors": []}

    ks = KnowledgeStore(project)
    applied = skipped = answered = 0
    errors: list[str] = []
    created_ids: list[str] = []

    for op in plan.operations:
        if op.status != "pending":
            continue
        decision = (decisions or {}).get(op.op_id)
        if decision is None:
            if approve_all and op.action != "ask_writer":
                choice = "approve"
                edits: dict[str, Any] = {}
            else:
                continue
        else:
            choice = str(decision.get("action", "skip")).strip().lower()
            edits = dict(decision.get("edits") or {})

        if choice == "skip":
            op.status = "skipped"
            skipped += 1
            continue
        if choice not in {"approve", "edit"}:
            errors.append(f"{op.op_id}: unknown decision {choice!r}")
            continue

        if op.action == "ask_writer":
            op.status = "approved"
            answered += 1
            continue

        title = str(edits.get("title", op.title))
        abstract = str(edits.get("abstract", op.abstract))
        body = str(edits.get("body", op.body))
        kind = edits.get("kind", op.kind.value)
        sources = edits.get("sources", op.sources)
        citations = edits.get("citations", op.citations)
        links = edits.get("links", op.links)

        if op.action == "create_node":
            res = ks.create_node(
                title=title,
                abstract=abstract,
                body=body,
                kind=kind,
                sources=sources,
                citations=citations,
                links=links or None,
            )
        elif op.action == "revise_node" and op.target_id:
            res = ks.revise_node(
                op.target_id,
                kind=kind if "kind" in edits else None,
                title=title or None,
                abstract=abstract or None,
                body=body if "body" in edits or op.body else None,
                sources=sources if sources else None,
                citations=citations if citations else None,
                links=links if links else None,
            )
        elif op.action == "consolidate_nodes":
            res = ks.consolidate_nodes(
                op.source_node_ids,
                title=title,
                abstract=abstract,
                body=body,
                kind=kind,
                sources=sources,
                citations=citations,
                links=links or None,
            )
        else:
            res = {"ok": False, "error": f"Unsupported action {op.action!r}"}

        if res.get("ok"):
            op.status = "approved"
            applied += 1
            if op.action in {"create_node", "revise_node", "consolidate_nodes"}:
                created_ids.append(str(res.get("id", "")))
        else:
            errors.append(f"{op.op_id}: {res.get('error', 'failed')}")

    save_pending_tend_plan(project, plan)
    if applied:
        try:
            sync_knowledge_index(project)
        except Exception:  # noqa: BLE001
            pass
        from .brief import build_brief

        build_brief(project)
    return {
        "ok": not errors,
        "applied": applied,
        "skipped": skipped,
        "answered": answered,
        "created_or_updated": created_ids,
        "errors": errors,
        "remaining": sum(1 for op in plan.operations if op.status == "pending"),
    }


def format_tend_plan(plan: TendPlan | None) -> str:
    if plan is None:
        return "No pending tending proposals."
    pending = [op for op in plan.operations if op.status == "pending"]
    if not pending:
        return "No pending tending proposals."
    lines = [
        f"Pending tend plan {plan.plan_id} "
        f"(trigger: {plan.trigger}, {len(pending)} proposal(s)):",
    ]
    for op in pending:
        head = f"  {op.op_id} [{op.action}]"
        if op.target_id:
            head += f" target={op.target_id}"
        if op.source_node_ids:
            head += f" supersedes={','.join(op.source_node_ids)}"
        lines.append(head)
        lines.append(f"      rationale: {op.rationale}")
        if op.title:
            lines.append(f"      title ({op.kind.value}): {op.title}")
        if op.abstract:
            lines.append(f"      abstract: {op.abstract}")
        if op.question:
            lines.append(f"      question for the writer: {op.question}")
    return "\n".join(lines)
