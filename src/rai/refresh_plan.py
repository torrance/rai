"""What `rai refresh` would rebuild, and roughly what it would cost.

Computed from the index and the notes already on disk, with no model calls and
no ingest, so the writer can see the price of an edit before paying it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .cards import (
    CARD_MODEL_CHANGED_REASON,
    COMBINE_BATCH_UNITS,
    PROJECT_NOTE_MODEL_CHANGED_REASON,
    card_prompt_kinds,
    card_role,
    open_questions,
    partition_model_only,
    stale_card_details,
    stale_project_note_details,
    unit_cache_valid,
)
from .chunk import make_units
from .config import Project, same_model
from .corpus_map import (
    CORPUS_MAP_MODEL_CHANGED_REASON,
    corpus_map_stale_reasons,
    map_hashes,
)
from .history_digest import DEFAULT_MAX_DIGESTS
from .manuscript import (
    CHAPTER_NOTE_MODEL_CHANGED_REASON,
    MANUSCRIPT_MAP_MODEL_CHANGED_REASON,
    draft_files,
    manuscript_map_stale_reasons,
    stale_chapter_details,
)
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
    # Model-only stale items a changed-only pass would defer, and the
    # history-digest counts the CLI fills in (see cli.refresh --dry-run).
    deferred_cards: int = 0
    deferred_project_notes: int = 0
    deferred_chapters: int = 0
    deferred_corpus_map: bool = False
    deferred_manuscript_map: bool = False
    digest_waiting: int = 0
    digest_deferred: int = 0
    digest_cap: int = DEFAULT_MAX_DIGESTS

    @property
    def nothing_to_do(self) -> bool:
        return not (
            self.cards
            or self.project_notes
            or self.chapters
            or self.corpus_map
            or self.manuscript_map
            or self.deferred_cards
            or self.deferred_project_notes
            or self.deferred_chapters
            or self.deferred_corpus_map
            or self.deferred_manuscript_map
            or self.digest_waiting
            or self.digest_deferred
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


def compute_refresh_plan(
    project: Project, *, changed_only: bool = False
) -> RefreshPlan:
    plan = RefreshPlan()
    if not project.db_path.exists():
        return plan
    store = Store(project)
    try:
        has_questions = bool(open_questions(project))
        stale_cards = stale_card_details(project, store)
        if changed_only:
            stale_cards, deferred_cards = partition_model_only(
                stale_cards, CARD_MODEL_CHANGED_REASON
            )
            plan.deferred_cards = len(deferred_cards)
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
        note_details = stale_project_note_details(project, store)
        if changed_only:
            note_details, deferred_notes = partition_model_only(
                note_details, PROJECT_NOTE_MODEL_CHANGED_REASON
            )
            plan.deferred_project_notes = sum(
                1 for source, _ in deferred_notes if source["cite_key"] not in card_keys
            )
        for source, reasons in note_details:
            if source["cite_key"] in card_keys:
                continue
            plan.project_notes.append((source["cite_key"], reasons))
            plan.summarising_calls += 1 if has_questions else 0
        chapter_details = stale_chapter_details(project, store)
        if changed_only:
            chapter_details, deferred_chapters = partition_model_only(
                chapter_details, CHAPTER_NOTE_MODEL_CHANGED_REASON
            )
            plan.deferred_chapters = len(deferred_chapters)
        for path, reasons in chapter_details:
            plan.chapters.append((project.rel(path), reasons))
            plan.summarising_calls += 1
        rebuilt_inputs = bool(plan.cards or plan.project_notes)
        corpus_reasons = corpus_map_stale_reasons(project, store)
        # An absent corpus map rebuilds even if a surviving build record
        # makes its reasons exactly [model changed] (mirrors manuscript).
        corpus_inputs_present = bool(map_hashes(project, store))
        corpus_absent = (
            corpus_inputs_present and not (project.corpus_dir / "map.json").exists()
        )
        if corpus_absent:
            plan.corpus_map = ["no corpus map yet"]
        elif (
            changed_only
            and corpus_reasons == [CORPUS_MAP_MODEL_CHANGED_REASON]
            and not rebuilt_inputs
        ):
            plan.deferred_corpus_map = True
        else:
            plan.corpus_map = corpus_reasons or (
                ["its cards or project notes will be rebuilt"]
                if rebuilt_inputs and corpus_inputs_present
                else []
            )
        manuscript_reasons = manuscript_map_stale_reasons(project, store)
        drafts = draft_files(project)
        absent_manuscript_map = (
            bool(drafts) and not (project.manuscript_dir / "map.json").exists()
        )
        if absent_manuscript_map:
            plan.manuscript_map = ["no manuscript map yet"]
        elif not drafts:
            if (
                changed_only
                and (project.manuscript_dir / "map.json").exists()
                and manuscript_reasons == [MANUSCRIPT_MAP_MODEL_CHANGED_REASON]
            ):
                # Existing orphaned map, model-only stale: the builder
                # defers it; mirror that here.
                plan.deferred_manuscript_map = True
            else:
                # No drafts and no existing map: build_manuscript only
                # cleans up a stale record/files — no model call.
                plan.manuscript_map = []
        elif (
            changed_only
            and (project.manuscript_dir / "map.json").exists()
            and manuscript_reasons == [MANUSCRIPT_MAP_MODEL_CHANGED_REASON]
            and not plan.chapters
        ):
            plan.deferred_manuscript_map = True
        else:
            plan.manuscript_map = manuscript_reasons or (
                ["a chapter note will be rebuilt"] if plan.chapters else []
            )
        # At least one call each; a large library takes several for the corpus map.
        plan.summarising_calls += 1 if plan.corpus_map else 0
        plan.summarising_calls += 1 if plan.manuscript_map else 0
    finally:
        store.close()
    return plan


def format_refresh_plan(plan: RefreshPlan, changed_only: bool = False) -> str:
    if plan.nothing_to_do:
        return "Nothing is stale: `rai refresh` would make no model calls."
    deferred_parts = []
    if plan.deferred_cards:
        deferred_parts.append(f"{plan.deferred_cards} cards")
    if plan.deferred_project_notes:
        deferred_parts.append(f"{plan.deferred_project_notes} project notes")
    if plan.deferred_chapters:
        deferred_parts.append(f"{plan.deferred_chapters} chapter notes")
    if plan.deferred_corpus_map:
        deferred_parts.append("the corpus map")
    if plan.deferred_manuscript_map:
        deferred_parts.append("the manuscript map")
    has_targets = bool(
        plan.cards
        or plan.project_notes
        or plan.chapters
        or plan.corpus_map
        or plan.manuscript_map
    )
    digest_line = None
    if plan.digest_waiting:
        remedy = (
            "; run `rai refresh --all-stale` to rewrite them"
            if plan.digest_deferred
            else ""
        )
        digest_line = (
            f"  Digests waiting: {plan.digest_waiting}"
            + (
                f" ({plan.digest_deferred} stale only because the model "
                f"changed{remedy})"
                if plan.digest_deferred
                else ""
            )
            + f" (at most {plan.digest_cap} written per run; digest calls are "
            "not in the model-call estimate)."
        )
    if not has_targets:
        # No cards/notes/chapters/maps to rebuild now: say so plainly
        # instead of a rebuild header over an empty list.
        lines = []
        digest_changed = max(0, plan.digest_waiting - plan.digest_deferred)
        if deferred_parts:
            parts = list(deferred_parts)
            if plan.digest_deferred and not digest_changed:
                # No changed waiting line will show them, so name them here.
                parts.append(
                    f"{plan.digest_deferred} digests (at most {plan.digest_cap} "
                    "written per run; digest calls are not in the model-call "
                    "estimate)"
                )
            lines.append(
                "Nothing to rebuild now; deferred (stale only because the "
                "model changed): "
                + ", ".join(parts)
                + ". Run `rai refresh --all-stale` to rebuild them."
            )
            if digest_line and digest_changed:
                lines.append(digest_line)
        elif plan.digest_deferred and not digest_changed:
            lines.append(
                "Nothing to rebuild now; deferred (stale only because the "
                f"model changed): {plan.digest_deferred} digests (at most "
                f"{plan.digest_cap} written per run; digest calls are not in "
                "the model-call estimate). "
                "Run `rai refresh --all-stale` to rewrite them."
            )
        elif plan.digest_waiting:
            lines.append(
                "Nothing to rebuild now except history digests "
                "(no cards, notes or maps would be rebuilt):"
            )
            if digest_line:
                lines.append(digest_line)
        return "\n".join(lines)
    if changed_only:
        header = (
            "`rai refresh` would rebuild the following changed content now "
            "(no models were called, and ingest was not run, so new or "
            "changed files are not counted):"
        )
    else:
        header = (
            "`rai refresh` would rebuild the following (no models were called, and "
            "ingest was not run, so new or changed files are not counted):"
        )
    lines = [header]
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
    if deferred_parts:
        lines.append(
            "  Deferred (stale only because the model changed; "
            "`rai refresh --all-stale` rebuilds them): " + ", ".join(deferred_parts)
        )
    if digest_line:
        lines.append(digest_line)
    lines.append(
        f"Estimated model calls: about {plan.reading_calls} on the reading model "
        f"and {plan.summarising_calls} on the summarising model (a large library "
        "takes more for the corpus map)."
    )
    return "\n".join(lines)
