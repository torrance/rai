"""What's stale, flagged or missing. Used by `rai status` and the briefing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .cards import (
    ignored_question_tags,
    open_questions,
    stale_card_details,
    stale_project_note_details,
)
from .config import Project
from .corpus_map import corpus_map_stale_reasons
from .manuscript import (
    manuscript_map_stale_reasons,
    stale_chapter_details,
)
from .memory import (
    CommitmentsStore,
    KnowledgeStore,
    NodeLifecycle,
    citation_needs_verification,
    knowledge_index_problem,
)
from .store import Store, is_metadata_only
from .tending import pending_tend_plan


def _question_warnings(project: Project, nodes: dict) -> list[str]:
    """Open questions that links cannot rely on, and links to ones that are gone."""
    questions = open_questions(project)
    if not questions:
        return []
    out: list[str] = []
    for tag in ignored_question_tags(project):
        out.append(
            f"The open question tag [{tag}] looks like a position (Q-number) and is "
            "ignored: choose a name instead, such as [q-autonomy]."
        )
    ids = [qid for qid, _ in questions]
    if any(re.fullmatch(r"Q\d+", qid) for qid in ids):
        out.append(
            "Tag your open questions (for example `- [q-short-name] ...`) so "
            "links survive reordering."
        )
    duplicates = sorted({qid for qid in ids if ids.count(qid) > 1})
    if duplicates:
        out.append("Open question ids used more than once: " + ", ".join(duplicates))
    known = {qid.lower() for qid in ids}
    for node in nodes.values():
        if node.lifecycle != NodeLifecycle.ACTIVE:
            continue
        for label in node.links.get("questions", []):
            qid = label.split(":", 1)[0].strip().lower()
            if qid and qid not in known:
                out.append(
                    f"{node.id} links to open question {label.split(':', 1)[0]}, "
                    "which is not in project.md (any more)."
                )
    return out


@dataclass
class Status:
    sources: int = 0
    metadata_only: int = 0
    flagged: list[tuple[str, str, str]] = field(default_factory=list)
    stale_cards: list[str] = field(default_factory=list)
    stale_project_notes: list[str] = field(default_factory=list)
    stale_chapters: list[str] = field(default_factory=list)
    stale_reasons: dict[str, list[str]] = field(default_factory=dict)
    corpus_map_stale: bool = False
    manuscript_map_stale: bool = False
    claims: dict = field(default_factory=dict)
    open_objections: int = 0
    decisions: int = 0
    active_notes: int = 0
    deleted_notes: int = 0
    pending_tend_ops: int = 0
    notes_citing_missing_sources: list[str] = field(default_factory=list)
    notes_with_unverified_evidence: list[str] = field(default_factory=list)
    note_index_problem: str = ""
    unknown_citations: list[str] = field(default_factory=list)
    question_warnings: list[str] = field(default_factory=list)
    ledger_problems: list[str] = field(default_factory=list)
    annotation_count: int = 0
    annotated_sources: int = 0
    annotated_unrecorded: int = 0  # annotated, but the writer set no reading status
    foreign_memory_files: list[str] = field(default_factory=list)

    @property
    def stale_notes(self) -> list[str]:
        out = [f"card:{k}" for k in self.stale_cards]
        out += [f"project note:{k}" for k in self.stale_project_notes]
        out += [f"chapter note:{c}" for c in self.stale_chapters]
        if self.corpus_map_stale:
            out.append("corpus map")
        if self.manuscript_map_stale:
            out.append("manuscript map")
        return out

    @property
    def stale_notes_detail(self) -> list[str]:
        """Stale labels with the reason each is stale, for the brief/status."""
        out = []
        for label in self.stale_notes:
            reasons = self.stale_reasons.get(label, [])
            out.append(label + (f" ({'; '.join(reasons)})" if reasons else ""))
        return out


def embedding_problem(project: Project) -> str:
    """A mismatch between the configured embedding setup and the index, if any."""
    store = Store(project)
    try:
        return store.embedding_mismatch(
            project.models.embedding,
            project.models.embedding_dims,
            project.models.document_template,
        )
    finally:
        store.close()


def compute(project: Project) -> Status:
    store = Store(project)
    try:
        s = Status()
        rows = store.sources()
        s.sources = len(rows)
        s.metadata_only = sum(1 for r in rows if is_metadata_only(r))
        s.flagged = [
            (r["cite_key"], r["status"], r["status_detail"])
            for r in rows
            if r["status"] != "ok" and not is_metadata_only(r)
        ]
        card_details = stale_card_details(project, store)
        s.stale_cards = [r["cite_key"] for r, _ in card_details]
        s.stale_reasons.update(
            {f"card:{r['cite_key']}": reasons for r, reasons in card_details}
        )
        project_details = stale_project_note_details(project, store)
        s.stale_project_notes = [r["cite_key"] for r, _ in project_details]
        s.stale_reasons.update(
            {f"project note:{r['cite_key']}": reasons for r, reasons in project_details}
        )
        chapter_details = stale_chapter_details(project, store)
        s.stale_chapters = [project.rel(p) for p, _ in chapter_details]
        s.stale_reasons.update(
            {
                f"chapter note:{project.rel(p)}": reasons
                for p, reasons in chapter_details
            }
        )

        corpus_reasons = corpus_map_stale_reasons(project, store)
        s.corpus_map_stale = bool(corpus_reasons)
        if corpus_reasons:
            s.stale_reasons["corpus map"] = corpus_reasons
        map_reasons = manuscript_map_stale_reasons(project, store)
        if s.stale_chapters:
            map_reasons = list(dict.fromkeys([*map_reasons, "a chapter note is stale"]))
        s.manuscript_map_stale = bool(map_reasons)
        if map_reasons:
            s.stale_reasons["manuscript map"] = map_reasons

        commitments = CommitmentsStore(project)
        s.claims = commitments.claims_summary()
        known = {r["cite_key"] for r in rows} | {r["key"] for r in rows}
        citations = project.state_dir / "citations.json"
        if citations.exists():
            cited = json.loads(citations.read_text(encoding="utf-8"))
            s.unknown_citations = sorted(k for k in cited if k not in known)
        s.open_objections = len(commitments.list_objections(status="unresolved"))
        s.decisions = len(commitments.list_decisions())

        nodes = KnowledgeStore(project).nodes_state(store)
        s.active_notes = sum(
            1 for n in nodes.values() if n.lifecycle == NodeLifecycle.ACTIVE
        )
        s.deleted_notes = sum(
            1 for n in nodes.values() if n.lifecycle != NodeLifecycle.ACTIVE
        )

        annotated: dict[str, int] = {}
        for row in store.annotations():
            annotated[row["cite_key"]] = annotated.get(row["cite_key"], 0) + 1
        s.annotation_count = sum(annotated.values())
        s.annotated_sources = len(annotated)
        # Annotations are evidence of reading, never a reading status: the writer
        # alone declares that. Count the ones they have not yet declared.
        from .candidates import effective_reading

        effective = effective_reading(project)
        s.annotated_unrecorded = sum(
            1 for key in annotated if key not in effective.by_source
        )

        plan = pending_tend_plan(project)
        if plan is not None:
            s.pending_tend_ops = sum(
                1 for op in plan.operations if op.status == "pending"
            )

        def external(key: str) -> bool:
            key = key.strip()
            return key.startswith(("http://", "https://")) or (
                key[:1].upper() == "C" and key[1:].isdigit()
            )

        s.notes_citing_missing_sources = sorted(
            {
                node.id
                for node in nodes.values()
                if node.lifecycle == NodeLifecycle.ACTIVE
                for key in node.sources
                if key not in known and not external(key)
            }
        )
        s.notes_with_unverified_evidence = sorted(
            {
                node.id
                for node in nodes.values()
                if node.lifecycle == NodeLifecycle.ACTIVE
                and any(citation_needs_verification(c) for c in node.citations)
            }
        )
        s.note_index_problem = knowledge_index_problem(project, store)
        s.question_warnings = _question_warnings(project, nodes)
        from .memory import ledger_problems

        s.ledger_problems = ledger_problems(project)
        from .memory_render import foreign_files

        s.foreign_memory_files = [project.rel(p) for p in foreign_files(project)]
        return s
    finally:
        store.close()
