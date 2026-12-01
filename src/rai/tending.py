"""Sleep-time memory tending and session-wrap orchestration.

Records episodic nodes when sessions end, analyzes overlapping active knowledge
and newly refreshed sources during quiet/wrap windows, stages candidate memory
operations as a ``TendPlan`` in ``.rai/pending_tend.json``, and applies
them only after explicit writer approval (``approve`` / ``skip`` / ``edit``).
"""

from __future__ import annotations

import difflib
import json
import os
import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .cards import read_card_data, read_project_note_data
from .config import ConfigError, Project
from .llm import LLMError, chat_json, load_prompt
from .memory import (
    CommitmentsStore,
    KnowledgeNode,
    KnowledgeStore,
    NodeKind,
    NodeLifecycle,
    ledger_lock,
    node_content_hash,
    search_knowledge,
    sync_knowledge_index,
    verify_citations_against_library,
)
from .provenance import Author, Provenance, agent_memory_provenance, utc_now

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
    status: Literal["pending", "approved", "skipped", "stale"] = "pending"
    # When and why the op was proposed, and the content hash of every node it
    # reads or changes at that moment, so an approval can tell that a note was
    # revised or superseded in the meantime.
    created: str = ""
    trigger: str = ""
    basis: dict[str, str] = Field(default_factory=dict)


# Statuses an op can still be acted on (approved/skipped ops are finished).
OPEN_STATUSES = ("pending", "stale")


def _op_number(op_id: str) -> int:
    match = re.fullmatch(r"T(\d+)", op_id.strip().upper())
    return int(match.group(1)) if match else 0


class TendPlan(BaseModel):
    """The staged proposals. One plan accumulates across runs.

    Op ids come from ``next_op`` and are never reused, so an id the writer has
    seen always refers to the same proposal.
    """

    model_config = ConfigDict(extra="forbid")

    plan_id: str
    trigger: Literal["wrap", "refresh", "manual"]
    created: str = Field(default_factory=utc_now)
    episode_id: str | None = None
    next_op: int = 1
    operations: list[TendOperation] = Field(default_factory=list)
    provenance: Provenance = Field(default_factory=agent_memory_provenance)

    @model_validator(mode="after")
    def _next_op_follows_existing_ops(self) -> TendPlan:
        # A plan file from before ids were allocated here has no next_op.
        highest = max((_op_number(op.op_id) for op in self.operations), default=0)
        if self.next_op <= highest:
            self.next_op = highest + 1
        return self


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


def load_tend_plan(project: Project) -> TendPlan | None:
    """The plan file as stored, which may hold no open operations."""
    path = project.pending_tend_path
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return TendPlan.model_validate(_migrate_legacy_plan(raw))
    except Exception:  # noqa: BLE001
        return None


def pending_tend_plan(project: Project) -> TendPlan | None:
    """The plan if anything in it still needs the writer's attention."""
    plan = load_tend_plan(project)
    if plan is None or not any(op.status in OPEN_STATUSES for op in plan.operations):
        return None
    return plan


def save_pending_tend_plan(project: Project, plan: TendPlan | None) -> None:
    """Write the plan atomically, keeping only operations still open.

    The file is kept even when nothing is open, so that ``next_op`` survives and
    op ids are never reused.
    """
    path = project.pending_tend_path
    if plan is None:
        path.unlink(missing_ok=True)
        return
    open_ops = [op for op in plan.operations if op.status in OPEN_STATUSES]
    kept = plan.model_copy(update={"operations": open_ops})
    path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_lock(path):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(kept.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)


def dismiss_tend_plan(project: Project) -> dict[str, Any]:
    plan = load_tend_plan(project)
    if plan is None:
        return {"ok": True, "dismissed": 0}
    count = sum(1 for op in plan.operations if op.status in OPEN_STATUSES)
    plan.operations = []
    save_pending_tend_plan(project, plan)
    return {"ok": True, "dismissed": count}


def _union(*lists: list[str]) -> list[str]:
    out: list[str] = []
    for items in lists:
        for item in items:
            if item not in out:
                out.append(item)
    return out


def _merge_links(
    current: dict[str, list[str]], extra: dict[str, list[str]]
) -> dict[str, list[str]]:
    merged = {key: list(values) for key, values in current.items()}
    for key, values in extra.items():
        merged[key] = _union(merged.get(key, []), values)
    return merged


def _norm_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _op_key(op: TendOperation) -> tuple[str, frozenset[str], str]:
    """What a proposal is about: a newer one with the same key replaces it."""
    ids = {op.target_id} if op.target_id else set()
    ids.update(op.source_node_ids)
    extra = ""
    if op.action == "create_node":
        extra = _norm_text(op.title)
    elif op.action == "ask_writer":
        extra = _norm_text(op.question)
    return (op.action, frozenset(i for i in ids if i), extra)


def _stale_reason(ks: KnowledgeStore, op: TendOperation) -> str | None:
    """Why an op can no longer be applied as proposed, or None if it can."""
    for node_id, expected in op.basis.items():
        node = ks.node(node_id)
        if node is None:
            return f"{node_id} no longer exists"
        if node.lifecycle != NodeLifecycle.ACTIVE:
            return f"{node_id} is no longer active"
        if node_content_hash(node) != expected:
            return f"{node_id} changed since this was proposed"
    return None


def _normalise_operation(
    project: Project,
    raw: dict[str, Any],
    *,
    active_ids: set[str],
    writer_notes: dict[str, KnowledgeNode] | None = None,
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
    mine = writer_notes or {}
    # The writer's own notes are never merged away, however the planner argues.
    if action == "consolidate_nodes" and any(i in mine for i in source_node_ids):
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
    if action == "revise_node" and target_id in mine:
        # Only an addition to the body, sources or links is allowed on their
        # note: no retitling or rewording its gist.
        theirs = mine[target_id]
        if (title and title != theirs.title) or (
            abstract and abstract != theirs.abstract
        ):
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
        op_id="",  # allocated when the op is merged into the plan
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


# How much of each note the planner is shown, and how many notes. It cannot
# merge or revise what it cannot read, but the prompt has to stay small.
PLANNER_NODE_LIMIT = 10
PLANNER_BODY_CHARS = 3000


def _node_payload(node: KnowledgeNode) -> dict[str, Any]:
    body = node.body.strip()
    if len(body) > PLANNER_BODY_CHARS:
        body = body[:PLANNER_BODY_CHARS].rstrip() + " […clipped]"
    return {
        "id": node.id,
        "kind": node.kind.value,
        "author": node.author,
        "title": node.title,
        "abstract": node.abstract,
        "body": body,
        "sources": node.sources,
        "citations": [
            {"cite_key": c.cite_key, "loc": c.loc, "quote": c.quote}
            for c in node.citations
        ],
        "links": node.links,
    }


def _project_context(project: Project) -> dict[str, Any]:
    """The writer's thesis and open questions, with the ids notes link to."""
    from .brief import _first_paragraph, _section
    from .cards import open_questions

    text = (
        project.project_md.read_text(encoding="utf-8")
        if project.project_md.exists()
        else ""
    )
    thesis = _section(text, "Thesis") or _first_paragraph(text)
    if thesis.startswith("One paragraph: what you intend to argue"):
        thesis = ""  # template placeholder, not the writer's thesis
    return {
        "thesis": thesis,
        "open_questions": [
            {"id": qid, "text": text} for qid, text in open_questions(project)
        ],
    }


def _build_plan(
    project: Project,
    *,
    trigger: Literal["wrap", "refresh", "manual"],
    user_payload: str,
    episode_id: str | None = None,
) -> tuple[TendPlan, int] | None:
    """Ask the planner for proposals and merge them into the pending plan.

    Returns the whole accumulated plan and how many proposals this run added,
    or None when it added nothing. Earlier unreviewed proposals are kept.
    """
    ks = KnowledgeStore(project)
    active_nodes = ks.list_nodes(lifecycle=NodeLifecycle.ACTIVE.value)
    active_ids = {n.id for n in active_nodes}
    # What the planner is about to be shown, for spotting later changes.
    hashes = {n.id: node_content_hash(n) for n in active_nodes}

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
            project,
            raw,
            active_ids=active_ids,
            writer_notes={n.id: n for n in active_nodes if n.author == "writer"},
        )
        if op is not None:
            ops.append(op)
    if not ops:
        return None

    # Load the existing plan only now: the model call above is slow, and
    # anything staged or resolved while it ran must not be overwritten.
    with ledger_lock(project.pending_tend_path):
        return _merge_into_plan(project, ops, trigger, episode_id, hashes)


def _merge_into_plan(
    project: Project,
    ops: list[TendOperation],
    trigger: str,
    episode_id: str | None,
    hashes: dict[str, str],
) -> tuple[TendPlan, int]:
    plan = load_tend_plan(project) or TendPlan(
        plan_id=f"TP-{utc_now()[:10]}", trigger=trigger  # type: ignore[arg-type]
    )
    stamp = utc_now()
    for op in ops:
        op.op_id = f"T{plan.next_op}"
        plan.next_op += 1
        op.created = stamp
        op.trigger = trigger
        node_ids = [op.target_id, *op.source_node_ids]
        op.basis = {nid: hashes[nid] for nid in node_ids if nid and nid in hashes}
        # A newer proposal about the same thing replaces the older one: it was
        # made with more context.
        key = _op_key(op)
        plan.operations = [
            old
            for old in plan.operations
            if not (old.status in OPEN_STATUSES and _op_key(old) == key)
        ]
        plan.operations.append(op)
    plan.trigger = trigger  # type: ignore[assignment]
    if episode_id:
        plan.episode_id = episode_id
    save_pending_tend_plan(project, plan)
    return plan, len(ops)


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
        # Most relevant first, so the cap drops the least relevant notes.
        by_id = {n.id: n for n in non_episodes}
        ranked = [by_id[h["id"]] for h in overlaps if h["id"] in by_id]
        commitments = CommitmentsStore(self.project)
        payload = {
            "trigger": "wrap",
            "project_context": _project_context(self.project),
            "episode": {
                "id": episode.id,
                "title": episode.title,
                **ep_data,
                "linked_nodes": episode.links.get("nodes", []),
            },
            "overlapping_active_nodes": [
                _node_payload(n) for n in (ranked or non_episodes)[:PLANNER_NODE_LIMIT]
            ],
            "active_decisions": commitments.list_decisions(),
        }
        built = _build_plan(
            self.project,
            trigger="wrap",
            user_payload=json.dumps(payload, indent=2, ensure_ascii=False),
            episode_id=episode_id,
        )
        return built[0] if built else None

    def tend_after_refresh(
        self,
        *,
        updated_keys: list[str] | None = None,
        say: Callable[[str], None] = print,
    ) -> TendPlan | None:
        # Only sources whose cards actually changed can make a note out of
        # date. With nothing refreshed there is nothing to relate to the notes,
        # and a model call over arbitrary cards would only add noise.
        refreshed = [k for k in (updated_keys or []) if k]
        if not refreshed:
            return None
        ks = KnowledgeStore(self.project)
        refreshed_set = {k.casefold() for k in refreshed}
        # Only the notes that cite a refreshed source.
        related = [
            n
            for n in ks.list_nodes(lifecycle=NodeLifecycle.ACTIVE.value)
            if n.kind != NodeKind.EPISODE
            and refreshed_set & {s.casefold() for s in n.sources}
        ]
        if not related:
            return None
        cited = {s.casefold() for n in related for s in n.sources}
        candidate_keys = [k for k in refreshed if k.casefold() in cited]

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
        if not source_summaries:
            return None

        payload = {
            "trigger": "refresh",
            "project_context": _project_context(self.project),
            "refreshed_sources": source_summaries,
            "active_nodes": [_node_payload(n) for n in related[:PLANNER_NODE_LIMIT]],
        }
        try:
            built = _build_plan(
                self.project,
                trigger="refresh",
                user_payload=json.dumps(payload, indent=2, ensure_ascii=False),
            )
        except (LLMError, ConfigError, OSError, RuntimeError) as exc:
            say(f"Sleep-time tending skipped ({exc}).")
            return None
        if built is None:
            return None
        plan, added = built
        say(f"Staged {added} tending proposal(s); review with `rai tend`.")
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
            "project_context": _project_context(self.project),
            "active_nodes": [
                _node_payload(n) for n in non_episodes[:PLANNER_NODE_LIMIT]
            ],
            "active_decisions": commitments.list_decisions(),
        }
        built = _build_plan(
            self.project,
            trigger="manual",
            user_payload=json.dumps(payload, indent=2, ensure_ascii=False),
            episode_id=target_ep or None,
        )
        return built[0] if built else None

    def wrap_session(
        self,
        *,
        discussed: str,
        understandings: list[str | dict[str, str]],
        left_off: str,
        agent: str = "",
        reports: list[str] | None = None,
        replaces: str = "",
        note_ids: list[str] | None = None,
        run_tending: bool = True,
        title: str = "",
        session: str = "",
        session_inferred: bool = False,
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
            title=title,
            session=session,
            session_inferred=session_inferred,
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
                    result["pending_tend"] = sum(
                        1 for op in plan.operations if op.status == "pending"
                    )
            except (LLMError, ConfigError, OSError, RuntimeError) as exc:
                result.setdefault("warnings", []).append(
                    f"Sleep-time tending skipped ({exc})."
                )

        from .brief import build_brief

        build_brief(self.project)
        return result


def _revise_changes(
    current: KnowledgeNode, op: TendOperation, edits: dict[str, Any]
) -> dict[str, Any]:
    """What approving a revise_node op would change on its target note.

    A revision adds to a note; it never silently replaces what the note holds.
    Only a field the writer set explicitly in ``edits`` replaces the stored
    value. Values are the arguments to ``KnowledgeStore.revise_node`` (None
    means leave the field as it is). The preview shown for approval and the
    application both come from here, so they cannot disagree.
    """
    title = str(edits.get("title", op.title)) or None
    abstract = str(edits.get("abstract", op.abstract)) or None
    sources = edits.get("sources", op.sources)
    citations = edits.get("citations", op.citations)
    links = edits.get("links", op.links)

    if "body" in edits:
        body: str | None = str(edits["body"])
    elif op.body:
        body = (
            f"{current.body}\n\nUpdate {utc_now()[:10]} "
            f"(proposed by tend, approved by writer): {op.body}"
        ).strip()
    else:
        body = None
    if "sources" in edits:
        new_sources = sources or None
    else:
        new_sources = _union(current.source_keys, sources) if sources else None
    if "citations" in edits:
        new_citations = citations or None
    else:
        new_citations = (
            [c.model_dump(mode="json") for c in current.citations] + list(citations)
            if citations
            else None
        )
    if "links" in edits:
        new_links = links or None
    else:
        new_links = _merge_links(current.links, links) if links else None
    return {
        "title": title,
        "abstract": abstract,
        "body": body,
        "sources": new_sources,
        "citations": new_citations,
        "links": new_links,
    }


def stage_questions(
    project: Project, questions: list[str], *, episode_id: str | None = None
) -> int:
    """Queue questions for the writer as pending `ask_writer` proposals.

    Nothing is recorded: the Peer puts each one to the writer, who answers in
    their own words. Returns how many were added (repeats replace earlier ones).
    """
    ops = [
        TendOperation(
            op_id="",
            action="ask_writer",
            rationale="A possible unrecorded commitment, found when a session that "
            "ended without /wrap was recovered.",
            question=q,
        )
        for q in questions
        if q.strip()
    ]
    if not ops:
        return 0
    with ledger_lock(project.pending_tend_path):
        _, added = _merge_into_plan(project, ops, "manual", episode_id, {})
    return added


def apply_tend_plan(
    project: Project,
    decisions: dict[str, dict[str, Any]] | None = None,
    *,
    approve_all: bool = False,
) -> dict[str, Any]:
    # The plan is read, changed and written back; hold its lock throughout so a
    # concurrent run cannot overwrite what was resolved here (or vice versa).
    with ledger_lock(project.pending_tend_path):
        return _apply_tend_plan(project, decisions, approve_all=approve_all)


def _apply_tend_plan(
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
    plan = load_tend_plan(project)
    if plan is None:
        return {
            "ok": True,
            "applied": 0,
            "skipped": 0,
            "answered": 0,
            "errors": [],
            "remaining": 0,
        }

    ks = KnowledgeStore(project)
    applied = skipped = answered = 0
    errors: list[str] = []
    created_ids: list[str] = []

    for op in plan.operations:
        if op.status not in OPEN_STATUSES:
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

        # Proposals are made against the notes as they were. If a note has
        # been revised, superseded or archived since, applying the op could
        # overwrite or duplicate newer work.
        why = _stale_reason(ks, op)
        if why:
            op.status = "stale"
            errors.append(f"{op.op_id}: {why}; run /tend analyze again.")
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
                author=Author.TEND.value,
                recorded_by=Author.TEND.value,
            )
        elif op.action == "revise_node" and op.target_id:
            current = ks.node(op.target_id)
            if current is None:
                errors.append(f"{op.op_id}: {op.target_id} no longer exists")
                continue
            change = _revise_changes(current, op, edits)
            res = ks.revise_node(
                op.target_id,
                kind=kind if "kind" in edits else None,
                author=Author.TEND.value,
                recorded_by=Author.TEND.value,
                **change,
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
                author=Author.TEND.value,
                recorded_by=Author.TEND.value,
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
        "remaining": sum(1 for op in plan.operations if op.status in OPEN_STATUSES),
    }


def _citation_line(c: Any) -> str:
    if isinstance(c, dict):
        key = c.get("cite_key") or c.get("source_key") or "?"
        loc = c.get("loc") or c.get("location") or ""
        quote = c.get("quote") or ""
    else:
        key, loc, quote = c.cite_key or c.source_key, c.loc, c.quote
    text = f"[@{key}{', ' + loc if loc else ''}]"
    return f'{text} "{quote}"' if quote else text


def _indent(text: str, pad: str = "        ") -> list[str]:
    return [pad + line if line else "" for line in text.splitlines()]


def _revise_diff(current: KnowledgeNode, op: TendOperation) -> list[str]:
    """A unified diff of title, abstract and body, as approval would apply it."""
    change = _revise_changes(current, op, {})

    def render(title: str, abstract: str, body: str) -> list[str]:
        return [f"title: {title}", f"abstract: {abstract}", "", *body.splitlines()]

    before = render(current.title, current.abstract, current.body)
    after = render(
        change["title"] or current.title,
        change["abstract"] or current.abstract,
        current.body if change["body"] is None else change["body"],
    )
    diff = list(
        difflib.unified_diff(
            before,
            after,
            fromfile=f"{current.id} (now)",
            tofile=f"{current.id} (proposed)",
            lineterm="",
        )
    )
    lines = _indent("\n".join(diff)) if diff else ["        (no change to the text)"]
    fields = (("sources", "sources"), ("evidence", "citations"), ("links", "links"))
    added = [label for label, key in fields if change[key]]
    if added:
        lines.append("        also adds to: " + ", ".join(added))
    return lines


def _format_op_detail(op: TendOperation, ks: KnowledgeStore | None) -> list[str]:
    lines: list[str] = []
    if op.action == "revise_node" and ks is not None and op.target_id:
        current = ks.node(op.target_id)
        if current is not None:
            lines.append("      change:")
            lines.extend(_revise_diff(current, op))
        return lines
    if op.body:
        lines.append("      body:")
        lines.extend(_indent(op.body))
    if op.sources:
        lines.append("      sources: " + ", ".join(op.sources))
    if op.citations:
        lines.append("      evidence:")
        lines.extend(f"        {_citation_line(c)}" for c in op.citations)
    if op.links:
        lines.append(
            "      links: "
            + "; ".join(f"{k}: {', '.join(v)}" for k, v in op.links.items())
        )
    if op.action == "consolidate_nodes" and ks is not None:
        merged: set[tuple[str, str, str]] = set()
        sources: list[str] = list(op.sources)
        lines.append("      replaces (these become superseded, text kept below):")
        for nid in op.source_node_ids:
            node = ks.node(nid)
            if node is None:
                continue
            lines.append(f"        {node.id}: {node.title}")
            for c in node.citations:
                merged.add((c.source_key or c.cite_key, c.loc, c.quote))
            sources += [s for s in node.sources if s not in sources]
        for c in op.citations:
            merged.add(
                (
                    str(c.get("source_key") or c.get("cite_key") or ""),
                    str(c.get("loc") or c.get("location") or ""),
                    str(c.get("quote") or ""),
                )
            )
        lines.append(
            f"      carries over {len(merged)} citation(s) and {len(sources)} "
            "source(s); the old notes' text is appended to the new body."
        )
    return lines


def _format_op(
    op: TendOperation, *, verbose: bool = False, ks: KnowledgeStore | None = None
) -> list[str]:
    head = f"  {op.op_id} [{op.action}]"
    if op.target_id:
        head += f" target={op.target_id}"
    if op.source_node_ids:
        head += f" supersedes={','.join(op.source_node_ids)}"
    origin = ", ".join(x for x in (op.trigger, op.created[:10]) if x)
    if origin:
        head += f" ({origin})"
    lines = [head, f"      rationale: {op.rationale}"]
    if op.title:
        lines.append(f"      title ({op.kind.value}): {op.title}")
    if op.abstract:
        lines.append(f"      abstract: {op.abstract}")
    if op.question:
        lines.append(f"      question for the writer: {op.question}")
    if verbose:
        lines.extend(_format_op_detail(op, ks))
    return lines


def format_tend_plan(
    plan: TendPlan | None, *, verbose: bool = False, project: Project | None = None
) -> str:
    """The plan as text. With ``verbose``, everything approval would change:
    full bodies, sources and evidence, and a diff for each revision."""
    ks = KnowledgeStore(project) if verbose and project is not None else None
    if plan is None:
        return "No pending tending proposals."
    pending = [op for op in plan.operations if op.status == "pending"]
    stale = [op for op in plan.operations if op.status == "stale"]
    if not pending and not stale:
        return "No pending tending proposals."
    lines: list[str] = []
    if pending:
        lines.append(
            f"Pending tend plan {plan.plan_id} ({len(pending)} proposal(s)):"
        )
        for op in pending:
            lines.extend(_format_op(op, verbose=verbose, ks=ks))
    if stale:
        lines.append(
            f"Stale proposals ({len(stale)}): a note they depend on has changed "
            "since they were made. Skip them, or run /tend analyze again:"
        )
        for op in stale:
            lines.extend(_format_op(op, verbose=False))
    return "\n".join(lines)
