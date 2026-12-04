"""What `rai refresh` would rebuild, and roughly what it would cost.

Computed from the index and the notes already on disk, with no model calls and
no ingest, so the writer can see the price of an edit before paying it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .cards import (
    COMBINE_BATCH_UNITS,
    card_prompt_kinds,
    card_role,
    open_questions,
    stale_card_details,
    stale_project_note_details,
    unit_cache_valid,
)
from .chunk import make_units
from .config import Project, same_model
from .corpus_map import corpus_map_stale_reasons
from .manuscript import manuscript_map_stale_reasons, stale_chapter_details
from .store import Store


@dataclass
class CardCost:
    cite_key: str
    reasons: list[str]
    units: int
    cached_units: int


@dataclass
class RefreshPlan:
    cards: list[CardCost] = field(default_factory=list)
    project_notes: list[tuple[str, list[str]]] = field(default_factory=list)
    chapters: list[tuple[str, list[str]]] = field(default_factory=list)
    corpus_map: list[str] = field(default_factory=list)
    manuscript_map: list[str] = field(default_factory=list)
    reading_calls: int = 0
    summarising_calls: int = 0

    @property
    def nothing_to_do(self) -> bool:
        return not (
            self.cards
            or self.project_notes
            or self.chapters
            or self.corpus_map
            or self.manuscript_map
        )


def _cached_units(project: Project, store: Store, source) -> tuple[int, int]:
    """(units in the source, units whose reading is cached and still valid)."""
    units = make_units(
        store.blocks(source["id"]),
        project.limits.unit_min_tokens,
        project.limits.unit_max_tokens,
        project.limits.single_unit_tokens,
    )
    cached = 0
    for n, unit in enumerate(units):
        row = store.conn.execute(
            "SELECT * FROM units WHERE source_id=? AND unit_no=?", (source["id"], n)
        ).fetchone()
        if (
            row
            and unit_cache_valid(
                row["prompt_version"], card_prompt_kinds(source)[0], card_role(source)
            )
            and same_model(row["model"], project.models.reading)
            and row["first_block"] == unit["first_block"]
            and row["last_block"] == unit["last_block"]
        ):
            cached += 1
    return len(units), cached


def compute_refresh_plan(project: Project) -> RefreshPlan:
    plan = RefreshPlan()
    if not project.db_path.exists():
        return plan
    store = Store(project)
    try:
        has_questions = bool(open_questions(project))
        stale_cards = stale_card_details(project, store)
        card_keys = set()
        for source, reasons in stale_cards:
            units, cached = _cached_units(project, store, source)
            card_keys.add(source["cite_key"])
            plan.cards.append(CardCost(source["cite_key"], reasons, units, cached))
            plan.reading_calls += units - cached
            # One combine call per batch of units, plus the relevance note.
            plan.summarising_calls += max(1, -(-units // COMBINE_BATCH_UNITS))
            plan.summarising_calls += 1 if has_questions else 0
        # A stale card's project note is rebuilt with it; count the others.
        for source, reasons in stale_project_note_details(project, store):
            if source["cite_key"] in card_keys:
                continue
            plan.project_notes.append((source["cite_key"], reasons))
            plan.summarising_calls += 1 if has_questions else 0
        for path, reasons in stale_chapter_details(project, store):
            plan.chapters.append((project.rel(path), reasons))
            plan.summarising_calls += 1
        rebuilt_inputs = bool(plan.cards or plan.project_notes)
        plan.corpus_map = corpus_map_stale_reasons(project, store) or (
            ["its cards or project notes will be rebuilt"] if rebuilt_inputs else []
        )
        plan.manuscript_map = manuscript_map_stale_reasons(project, store) or (
            ["a chapter note will be rebuilt"] if plan.chapters else []
        )
        # At least one call each; a large library takes several for the corpus map.
        plan.summarising_calls += 1 if plan.corpus_map else 0
        plan.summarising_calls += 1 if plan.manuscript_map else 0
    finally:
        store.close()
    return plan


def format_refresh_plan(plan: RefreshPlan) -> str:
    if plan.nothing_to_do:
        return "Nothing is stale: `rai refresh` would make no model calls."
    lines = [
        "`rai refresh` would rebuild the following (no models were called, and "
        "ingest was not run, so new or changed files are not counted):"
    ]
    if plan.cards:
        lines.append(f"  Cards: {len(plan.cards)}")
        for c in plan.cards:
            lines.append(
                f"    {c.cite_key}: {c.units} unit(s), {c.cached_units} already "
                f"read ({'; '.join(c.reasons)})"
            )
    if plan.project_notes:
        lines.append(
            f"  Project notes (relevance to the open questions): "
            f"{len(plan.project_notes)}"
        )
        for key, reasons in plan.project_notes:
            lines.append(f"    {key} ({'; '.join(reasons)})")
    if plan.chapters:
        lines.append(f"  Chapter notes: {len(plan.chapters)}")
        for path, reasons in plan.chapters:
            lines.append(f"    {path} ({'; '.join(reasons)})")
    for label, reasons in (
        ("Corpus map", plan.corpus_map),
        ("Manuscript map", plan.manuscript_map),
    ):
        if reasons:
            lines.append(f"  {label}: yes ({'; '.join(reasons)})")
    lines.append(
        f"Estimated model calls: about {plan.reading_calls} on the reading model "
        f"and {plan.summarising_calls} on the summarising model (a large library "
        "takes more for the corpus map)."
    )
    return "\n".join(lines)
