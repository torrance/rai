"""What's stale, flagged or missing. Used by `rai status` and the briefing."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import ledger
from .cards import stale_card_details, stale_project_note_details
from .claims import summary
from .config import Project
from .corpus_map import corpus_map_stale_reasons
from .manuscript import (
    manuscript_map_stale_reasons,
    stale_chapter_details,
)
from .store import Store


@dataclass
class Status:
    sources: int = 0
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
    notes_citing_missing_sources: list[str] = field(default_factory=list)
    notes_with_unverified_evidence: list[str] = field(default_factory=list)
    note_index_problem: str = ""
    unknown_citations: list[str] = field(default_factory=list)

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
    s = Status()
    rows = store.sources()
    s.sources = len(rows)
    s.flagged = [
        (r["cite_key"], r["status"], r["status_detail"])
        for r in rows
        if r["status"] != "ok"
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
        {f"chapter note:{project.rel(p)}": reasons for p, reasons in chapter_details}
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
    s.claims = summary(store)
    known = {r["cite_key"] for r in rows}
    citations = project.state_dir / "citations.json"
    if citations.exists():
        cited = json.loads(citations.read_text(encoding="utf-8"))
        s.unknown_citations = sorted(k for k in cited if k not in known)
    s.open_objections = len(ledger.list_objections(project, status="unresolved"))
    s.decisions = len(ledger.list_decisions(project))
    notes = ledger.notes_state(project)
    s.active_notes = sum(1 for n in notes.values() if n["status"] == "active")
    s.deleted_notes = sum(1 for n in notes.values() if n["status"] == "deleted")

    def external(key: str) -> bool:
        key = key.strip()
        return key.startswith(("http://", "https://")) or (
            key[:1].upper() == "C" and key[1:].isdigit()
        )

    s.notes_citing_missing_sources = sorted(
        {
            note["id"]
            for note in notes.values()
            if note["status"] == "active"
            for key in note["sources"]
            if key not in known and not external(key)
        }
    )
    s.notes_with_unverified_evidence = sorted(
        {
            note["id"]
            for note in notes.values()
            if note["status"] == "active"
            and any(
                ledger.evidence_needs_verification(entry) for entry in note["evidence"]
            )
        }
    )
    from .note_search import index_problem

    s.note_index_problem = index_problem(project, store)
    store.close()
    return s
