"""ContextCompiler: builds .rai/brief.md (live) and freezes .rai/brief-frozen.md.

Every session briefing is compiled without an LLM call from canonical JSON,
CommitmentsStore, the conversation history and project.md, with explicit XML
tags and provenance attributes separating writer authority, pipeline orientation,
and agent words.
"""

from __future__ import annotations

import re
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from .candidates import (
    SECTION_NAMES,
    candidate_section,
    effective_reading,
    with_library_status,
)
from .cards import _section_body, open_questions, parse_project_sections, read_json
from .config import Project, estimate_tokens
from .history import atomic_write_text, digest_covers, latest_session_end
from .history_index import history_sessions, last_turns_hint, links_for
from .manuscript import draft_files, indexed_on, load_or_index_draft
from .memory import CommitmentsStore
from .provenance import (
    BRIEF_COVERAGE_PREFIX,
    BRIEF_LIBRARY_WARNING,
    BRIEF_THEMES_PREFIX,
    Origin,
    agent_memory_provenance,
    digest_provenance,
    pipeline_summary_provenance,
    render_xml_block,
    writer_prose_provenance,
    writer_record_provenance,
)
from .status import Status, compute
from .store import Store

BUDGET_TOKENS = 3000
# A draft's file name or stem shorter than this is not used to find decisions about it.
MIN_DRAFT_NAME = 3
# The briefing lists at most this many decisions (fewer when it must shrink).
MAX_DECISIONS = 25


def _today() -> str:
    """The local date, stable for a day (unlike UTC store.now())."""
    return datetime.now().astimezone().date().isoformat()


def _id_number(node_id: str) -> int:
    return int(node_id[1:]) if node_id[1:].isdigit() else 0


PLACEHOLDER_THESIS = "One paragraph: what you intend to argue"


def _esc(text: str) -> str:
    """Escape element content. Quotes need no escaping there and cost tokens."""
    return escape(text, quote=False)


def _stale_summary(status: Status) -> str:
    """Stale labels and reasons, keeping each item whole and counting the rest."""
    if not status.stale_summaries:
        return "All card, note and map summaries are current."
    details = status.stale_summary_detail
    shown: list[str] = []
    used = 0
    for item in details:
        addition = (", " if shown else "") + item
        if shown and used + len(addition) > 600:
            break
        if not shown and len(item) > 600:
            item = item[:597] + "..."
            addition = item
        shown.append(item)
        used += len(addition)
    remaining = len(details) - len(shown)
    text = ", ".join(shown)
    if remaining:
        text += f" (+{remaining} more; see `rai status`)"
    return (
        "STALE CARD, NOTE OR MAP SUMMARIES (treat with care; run `rai refresh` "
        "for changed content or `rai refresh --all-stale` for model-only "
        "staleness): " + text
    )


def _first_paragraph(text: str) -> str:
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if para and not para.startswith("#"):
            return re.sub(r"\s+", " ", para)
    return ""


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _linked_turns(project: Project) -> list[tuple[str, int]]:
    """Every linked turn, for the ±3 window around a writer record."""
    if not project.db_path.exists():
        return []
    store = Store(project)
    try:
        return [
            (str(row["session"]), int(row["turn"]))
            for row in store.conn.execute("SELECT session, turn FROM history_links")
        ]
    except Exception:  # noqa: BLE001 - the link table is derived
        return []
    finally:
        store.close()


class ContextCompiler:
    """Deterministic compiler for `.rai/brief.md` (live) within `BUDGET_TOKENS`."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.commitments = CommitmentsStore(project)
        self.history_sessions, _ = history_sessions(project)
        self.linked_turns = _linked_turns(project)
        self.said_in = links_for(project)

    def _how_to_read_block(self) -> str:
        body = (
            "Compiled by rai at the start of the session. It is orientation, not "
            "evidence, and\n"
            "the writer in this conversation outranks all of it.\n"
            "- writer_record / writer_prose: the writer's own words or records, "
            "each from a\n"
            "  date. They are authoritative about what the writer said or chose "
            "then; the\n"
            "  writer may have changed their mind since.\n"
            "- history_digest: a model's summary of a past session. Read the turns "
            "with\n"
            "  read_history before relying on it.\n"
            "- pipeline_summary: a model's summary or reading of the library, "
            "including\n"
            "  the corpus map. It is never the writer's own map, words or "
            "knowledge. Check\n"
            "  sources with read_location.\n"
            "- draft_map (origin=harness): a deterministic index of the drafts "
            "(headings,\n"
            "  line/para ranges); previews are opening text from the writer's draft "
            "text. Check\n"
            "  the draft with the read tool.\n"
            "- agent_memory: an AI agent's words, such as objections. Leads, not "
            "evidence.\n"
            "Earlier conversations: list_sessions, search_history, read_history "
            "(see Memory in\n"
            "the house rules)."
        )
        return render_xml_block("how_to_read", body, origin=Origin.HARNESS.value)

    def _thesis_block(self, project_md: str) -> str:
        thesis = _section_body(project_md, "Thesis") or _first_paragraph(project_md)
        if not thesis or thesis.startswith(PLACEHOLDER_THESIS):
            return render_xml_block(
                "writer_thesis",
                "project.md has no thesis yet (it still has the template text).",
            )
        return render_xml_block(
            "writer_thesis",
            _esc(_clip(thesis, 1200)),
            provenance=writer_prose_provenance(),
        )

    def _open_questions_block(self) -> str | None:
        questions = open_questions(self.project)
        if not questions:
            return None
        items = [
            render_xml_block("question", _esc(_clip(text, 2500)), id=qid)
            for qid, text in questions
        ]
        return render_xml_block(
            "open_questions", "\n".join(items), provenance=writer_prose_provenance()
        )

    def _project_notes_block(self, project_md: str, limit: int = 2400) -> str | None:
        excluded = {"thesis", "open questions", "outline"}
        parts = [
            f"## {heading}\n{body}"
            for heading, body in parse_project_sections(project_md)
            if heading.casefold() not in excluded
        ]
        if not parts:
            return None
        text = "\n\n".join(parts)
        if len(text) > limit:
            text = text[: limit - 1].rstrip() + "…"
        return render_xml_block(
            "project_notes",
            _esc(text),
            provenance=writer_prose_provenance(),
        )

    def _draft_lines(self) -> list[str]:
        lines: list[str] = []
        for path in draft_files(self.project):
            data = load_or_index_draft(self.project, path)
            sec_lines = []
            for sec in data.get("sections") or []:
                sp, ep = sec.get("start_para"), sec.get("end_para")
                para_part = (
                    ""
                    if sp is None
                    else (f", para {sp}" if sp == ep else f", paras {sp}-{ep}")
                )
                indent = "  " * max(0, min(sec.get("level", 1) - 1, 8))
                sec_lines.append(
                    f"{indent}- {sec['title']} "
                    f"(lines {sec['start_line']}-{sec['end_line']}"
                    f"{para_part}, {sec['words']}w)"
                )
            body = "\n".join(sec_lines) if sec_lines else "(empty)"
            lines.append(
                render_xml_block(
                    "draft",
                    _esc(body),
                    file=self.project.rel(path),
                    words=str(data.get("words", 0)),
                    paras=str(data.get("paragraphs", 0)),
                )
            )
        return lines

    def _draft_map_block(
        self,
        lines: list[str],
        *,
        truncated: bool = False,
    ) -> str:
        if not lines:
            content = (
                '(more in read_notes("draft_index"))'
                if truncated
                else "No draft files yet."
            )
        else:
            lead = (
                "Deterministic draft index (headings, line/para ranges, word "
                'counts; opening text in read_notes("draft_index")). '
                "Use the read tool with offset/limit for targeted section reads."
            )
            body = [lead, *lines]
            if truncated:
                body.append('<!-- more in read_notes("draft_index") -->')
            content = "\n".join(body)
        return render_xml_block("draft_map", content, origin=Origin.HARNESS.value)

    def _library_block(self, status: Status, corpus_json: dict) -> str:
        themes = [
            t.get("name", "")
            for t in (corpus_json.get("themes") or [])
            if isinstance(t, dict) and t.get("name")
        ]
        assessment = str(corpus_json.get("overview") or "").strip()
        mapped = bool(assessment or themes)
        inventory = str(corpus_json.get("inventory") or "").strip() or (
            f"{status.sources} source{'s' if status.sources != 1 else ''} indexed."
        )
        lines = [
            render_xml_block(
                "inventory",
                _esc(inventory),
                origin=Origin.HARNESS.value if mapped else None,
            )
        ]
        if status.metadata_only:
            n = status.metadata_only
            lines.append(
                render_xml_block(
                    "held_without_text",
                    _esc(
                        f"{n} work{'s' if n != 1 else ''} held without text (no "
                        "attachment in Zotero): bibliographic record, the writer's "
                        "Zotero notes and reading status only."
                    ),
                    origin=Origin.HARNESS.value,
                )
            )
        if assessment:
            lines.append(
                render_xml_block(
                    "coverage_assessment", _esc(BRIEF_COVERAGE_PREFIX + assessment)
                )
            )
        if themes:
            lines.append(
                render_xml_block(
                    "themes", _esc(BRIEF_THEMES_PREFIX + "; ".join(themes))
                )
            )
        if not mapped:
            return render_xml_block(
                "library_inventory", "\n".join(lines), origin=Origin.HARNESS.value
            )
        return render_xml_block(
            "library_inventory",
            "\n".join(lines),
            provenance=pipeline_summary_provenance(
                stage="corpus_map", warning=BRIEF_LIBRARY_WARNING
            ),
        )

    def _reading_log_block(self, status: Status) -> str:
        effective = effective_reading(self.project)
        read_count = sum(
            1
            for item in effective.by_source.values()
            if item["status"] in {"read", "studied"}
        )
        skimmed = sum(
            1 for item in effective.by_source.values() if item["status"] == "skimmed"
        )
        outside = sum(
            1
            for item in effective.unheld.values()
            if item["status"] in {"read", "studied"}
        )
        if read_count or skimmed:
            line = (
                f"Writer only: {read_count} of {status.sources} read or "
                f"studied, {skimmed} skimmed; unrecorded sources count as not read."
            )
        else:
            line = "Writer only: none recorded; every source counts as not read."
        if outside:
            noun = "work" if outside == 1 else "works"
            line += f" (+ {outside} listed {noun} read outside the library)"
        if status.annotation_count:
            line += (
                f" Zotero annotations (writer's own): {status.annotation_count} in "
                f"{status.annotated_sources} sources; {status.annotated_unrecorded} "
                "annotated sources have no declared reading status."
            )
        return render_xml_block(
            "writer_reading_log",
            _esc(line),
            provenance=writer_record_provenance(),
        )

    def _state_block(self, status: Status) -> str:
        lines = [
            f"- Unresolved objections: {status.open_objections}; "
            f"decisions recorded: {status.decisions}",
        ]
        candidates = with_library_status(self.project, self.commitments.candidates())
        sections: dict[str, list[dict[str, Any]]] = {name: [] for name in SECTION_NAMES}
        for candidate in candidates:
            sections[candidate_section(candidate)].append(candidate)
        shortlisted = sections["shortlisted"]
        maybe = sections["maybe"]
        read = sections["read"]
        dismissed = sections["dismissed"]
        held = sum(1 for c in shortlisted if c["in_library"])
        possible = sum(1 for c in candidates if c["possible_matches"])
        if candidates:
            line = (
                f"- Reading list: {len(shortlisted)} shortlisted "
                f"({held} in your library), {len(maybe)} on the maybe pile, "
                f"{len(read)} read, {len(dismissed)} not shown again"
            )
            if possible:
                noun = "work" if possible == 1 else "works"
                line += (
                    f"; {possible} listed {noun} may already be in your library: "
                    'ask the writer (read_notes("candidates", '
                    'status="possible_match"))'
                )
            lines.append(line)
        if status.unknown_citations:
            lines.append(
                "- Draft citations with no matching source: "
                + ", ".join(status.unknown_citations)
            )
        lines.append(f"- {_stale_summary(status)}")
        if status.ledger_problems:
            lines.append(
                f"- WARNING: the memory ledger has {len(status.ledger_problems)} "
                "problem(s); some records may be missing or need attention. Tell "
                "the writer to run `rai status`."
            )
        return render_xml_block(
            "state", _esc("\n".join(lines)), origin=Origin.HARNESS.value
        )

    def _changed_drafts(self, since: str) -> set[str]:
        """Draft files (relative paths) indexed on or after ``since``."""
        if not since:
            return set()
        return {
            self.project.rel(path)
            for path in draft_files(self.project)
            if indexed_on(self.project, path) >= since
        }

    def _recent_sessions_block(
        self, n: int = 3, left_off_limit: int = 300
    ) -> str | None:
        if not self.history_sessions:
            return None
        lines = [
            "The most recent sessions, newest first. Titles and 'left off' are a "
            "model's summaries, for orientation: open the turns with read_history "
            "before relying on one."
        ]
        for item in self.history_sessions[:n]:
            turns = item["turn_count"]
            last_turn = item["last_turn"]
            digest = item["digest"]
            covered = digest_covers(digest, last_turn)
            attrs = dict(
                id=item["session"],
                date=item["last_date"],
                agents=", ".join(item["agents"]),
                turns=str(turns),
            )
            if covered:
                text = str(digest.get("title") or f"Session {item['session']}")
                left = str(digest.get("left_off") or "").strip()
                if left:
                    text += ". Left off: " + _clip(left, left_off_limit)
            else:
                attrs["digest"] = "pending"
                text = "Not summarised yet. Its last turns: " + last_turns_hint(
                    item["session"], last_turn
                )
            lines.append(render_xml_block("session", _esc(text), **attrs))
        return render_xml_block(
            "recent_sessions",
            "\n".join(lines),
            origin="history_digest",
            epistemic_status="orientation_only",
            voice="pipeline_model",
        )

    def _possibly_unrecorded_block(self) -> str | None:
        if not self.history_sessions:
            return None
        recent = self.history_sessions[0]
        if not digest_covers(recent["digest"], recent["last_turn"]):
            return None
        positions = [
            position
            for position in recent["digest"].get("writer_positions") or []
            if isinstance(position, dict)
            and position.get("firmness") == "decided"
            and str(position.get("quote") or "").strip()
        ]
        links = self.linked_turns
        made = [
            int(match.group(0))
            for item in recent["digest"].get("records_made") or []
            if isinstance(item, dict)
            and str(item.get("id", "")).startswith("D")
            and (match := re.search(r"\d+", str(item.get("turn") or "")))
        ]
        shown: list[tuple[int, dict[str, Any]]] = []
        for position in positions:
            match = re.search(r"\d+", str(position.get("turn") or ""))
            if match is None:
                continue
            turn = int(match.group(0))
            if any(
                session == recent["session"] and abs(linked_turn - turn) <= 3
                for session, linked_turn in links
            ):
                continue
            # A decision recorded straight after the statement counts as recorded.
            if any(0 <= recorded - turn <= 5 for recorded in made):
                continue
            shown.append((turn, position))
            if len(shown) >= 3:
                break
        if not shown:
            return None
        lines = [
            f"In the last session ({recent['session']}, {recent['last_date']}) "
            "the writer said the following plainly, but",
            "nothing was recorded as a decision. The selection was made by a model "
            "and may be",
            "wrong. At a natural pause, ask the writer about each once, quoting them. "
            "Record a",
            "decision only if they confirm it, in their words. If they say no or don't "
            "answer,",
            "drop it.",
        ]
        for turn, position in shown:
            lines.append(
                f'- {recent["session"]} T{turn}: "{str(position["quote"]).strip()}"'
            )
        return render_xml_block(
            "possibly_unrecorded",
            _esc("\n".join(lines)),
            provenance=digest_provenance(),
        )

    def _objections_block(self, limit: int = 5) -> str | None:
        items = self.commitments.list_objections(status="unresolved")
        if not items:
            return None
        items.sort(key=lambda o: not o["draft_changed_since"])
        lines = [
            render_xml_block(
                "objection",
                _esc(_clip(o["summary"], 200)),
                id=o["id"],
                file=o["file"],
                paras=o["paras"],
                status=o["status"],
                draft_changed="yes" if o["draft_changed_since"] else "",
            )
            for o in items[:limit]
        ]
        if len(items) > limit:
            lines.append(f'({len(items) - limit} more: read_notes("objections").)')
        return render_xml_block(
            "unresolved_objections",
            "\n".join(lines),
            provenance=agent_memory_provenance(
                warning="Critic objections awaiting the writer's disposition."
            ),
        )

    def _pick_decisions(
        self, decisions: list[dict], max_items: int
    ) -> tuple[list[dict], int]:
        """The decisions to list, and how many are left out.

        First those that mention a draft changed since the last session (by path,
        file name or chapter name, as a whole word: "ch1" is not "ch10" and "intro"
        is not "introduce"), then the most recent, each group in id order. A long
        project gathers hundreds, and the briefing is read every turn.
        """
        if len(decisions) <= max_items:
            return decisions, 0
        changed = self._changed_drafts(latest_session_end(self.project)[:10])
        # Full paths always; file names and stems only if they are long enough to
        # mean something (a draft called "a.md" or "1.md" must not match everything).
        names = set(changed)
        for path in changed:
            names |= {
                name
                for name in (Path(path).name, Path(path).stem)
                if len(name) >= MIN_DRAFT_NAME
            }
        pattern = (
            re.compile(
                r"(?<![\w./-])(?:"
                + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
                + r")(?![\w-])",
                re.IGNORECASE,
            )
            if names
            else None
        )

        def mentions_a_changed_draft(decision: dict) -> bool:
            if pattern is None:
                return False
            text = f"{decision.get('refs') or ''} {decision['text']}"
            return bool(pattern.search(text))

        newest_first = sorted(decisions, key=lambda d: -_id_number(d["id"]))
        relevant = [d for d in newest_first if mentions_a_changed_draft(d)]
        relevant = relevant[:max_items]
        rest = [d for d in newest_first if d not in relevant]
        recent = rest[: max_items - len(relevant)]
        by_id = lambda group: sorted(group, key=lambda d: _id_number(d["id"]))  # noqa: E731
        picked = by_id(relevant) + by_id(recent)
        return picked, len(decisions) - len(picked)

    def _decisions_block(
        self, decisions: list[dict], limit: int, max_items: int = MAX_DECISIONS
    ) -> str:
        decisions, left_out = self._pick_decisions(decisions, max_items)
        lines: list[str] = []
        for decision in decisions:
            text = _clip(" ".join(decision["text"].split()), limit)
            refs = _clip(" ".join((decision.get("refs") or "").split()), 120)
            said_in = self.said_in.get(decision["id"], "")
            lines.append(
                render_xml_block(
                    "decision",
                    _esc(text),
                    id=decision["id"],
                    refs=refs or None,
                    date=decision.get("date") or None,
                    said_in=said_in or None,
                )
            )
        if left_out:
            lines.append(
                render_xml_block(
                    "more",
                    _esc('Older decisions: read_notes("decisions")'),
                    count=str(left_out),
                )
            )
        return render_xml_block(
            "writer_decisions",
            "\n".join(lines),
            provenance=writer_record_provenance(),
        )

    def _where_to_look_block(self) -> str:
        lines = [
            "- read_notes: corpus_map (model-generated), draft_index "
            "(deterministic section index; optional file=), objections, "
            "decisions, reading, sources, candidates, annotations",
            "- read_card: a source's card (orientation_only); confirm text "
            "with read_location / deep_read and quotes with verify_quote",
            "- Writer decisions reach you only through conversation: record "
            "them with tools as they are made",
        ]
        return render_xml_block("where_to_look", _esc("\n".join(lines)))

    def compile(self) -> str:
        project_md = _read(self.project.project_md)
        corpus_json = read_json(self.project.corpus_dir / "map.json")
        status = compute(self.project)
        draft_lines = self._draft_lines()
        decisions = self.commitments.list_decisions()

        sections: list[str] = [
            self._how_to_read_block(),
            self._thesis_block(project_md),
        ]
        if (questions := self._open_questions_block()) is not None:
            sections.append(questions)
        notes_index: int | None = None
        if (notes := self._project_notes_block(project_md)) is not None:
            notes_index = len(sections)
            sections.append(notes)
        draft_index = len(sections)
        sections.append(self._draft_map_block(draft_lines))
        sections.append(self._library_block(status, corpus_json))
        sections.append(self._reading_log_block(status))
        sections.append(self._state_block(status))
        objections_index: int | None = None
        if (objections := self._objections_block(5)) is not None:
            objections_index = len(sections)
            sections.append(objections)

        decision_index: int | None = None
        if decisions:
            decision_index = len(sections)
            sections.append(self._decisions_block(decisions, 240))

        sessions_index: int | None = None
        if (recent := self._recent_sessions_block()) is not None:
            sessions_index = len(sections)
            sections.append(recent)
        if (possible := self._possibly_unrecorded_block()) is not None:
            sections.append(possible)

        sections.append(self._where_to_look_block())
        today = _today()

        def render() -> str:
            return (
                render_xml_block(
                    "session_briefing",
                    "\n\n".join(sections),
                    project=self.project.name,
                    title=self.project.title or self.project.name,
                    today=today,
                )
                + "\n"
            )

        def over() -> bool:
            return estimate_tokens(text) > BUDGET_TOKENS

        # Shrink in this order, stopping as soon as the briefing fits. The open
        # questions are never dropped.
        text = render()
        while over() and draft_lines:
            draft_lines = draft_lines[:-1]
            sections[draft_index] = self._draft_map_block(draft_lines, truncated=True)
            text = render()

        if decision_index is not None:
            for limit in (120, 60):
                if not over():
                    break
                sections[decision_index] = self._decisions_block(decisions, limit)
                text = render()
            for max_items in (10, 5):
                if not over():
                    break
                sections[decision_index] = self._decisions_block(
                    decisions, 60, max_items
                )
                text = render()

        if sessions_index is not None:
            if over():
                sections[sessions_index] = self._recent_sessions_block(n=1)
                text = render()
            if over():
                sections[sessions_index] = self._recent_sessions_block(
                    n=1, left_off_limit=120
                )
                text = render()

        if objections_index is not None and over():
            shrunk = self._objections_block(2)
            if shrunk is not None:
                sections[objections_index] = shrunk
                text = render()

        if notes_index is not None:
            for limit in (1200, 600):
                if not over():
                    break
                shrunk_notes = self._project_notes_block(project_md, limit=limit)
                if shrunk_notes is not None:
                    sections[notes_index] = shrunk_notes
                text = render()

        if over():
            # Never overrun in silence: say so, and name what is taking the room.
            sizes = {
                (re.match(r"<(\w+)", block) or [None, "text"])[1]: estimate_tokens(
                    block
                )
                for block in sections
            }
            largest = max(sizes, key=lambda name: sizes[name])
            sections.append(
                "<warning>"
                + _esc(
                    f"This briefing is over its budget ({estimate_tokens(text)} "
                    f"tokens against {BUDGET_TOKENS}); the largest block is "
                    f"{largest}. Tell the writer."
                )
                + "</warning>"
            )
            text = render()

        return text


def since_last_session(project: Project) -> list[str]:
    """What changed since the last turn in the history."""
    since = latest_session_end(project)[:10]
    if not since:
        return ["No earlier session in the history."]
    ingested = rebuilt = 0
    if project.db_path.exists():
        store = Store(project)
        try:
            ingested = store.conn.execute(
                "SELECT count(*) FROM sources WHERE ingested_at >= ?", (since,)
            ).fetchone()[0]
            rebuilt = store.conn.execute(
                "SELECT count(*) FROM notes WHERE kind='card' AND generated_at >= ?",
                (since,),
            ).fetchone()[0]
        finally:
            store.close()
    drafts = sum(
        1 for path in draft_files(project) if indexed_on(project, path) >= since
    )
    return [
        f"Since {since}: {ingested} source(s) ingested, {rebuilt} card(s) rebuilt, "
        f"{drafts} draft(s) changed.",
    ]


def build_brief(project: Project, freeze: bool = False) -> str:
    text = ContextCompiler(project).compile()
    atomic_write_text(project.brief_path, text)
    # Seed the snapshot once on a fresh project so OpenCode always has a file to
    # load, without ever rewriting it under an active session; freeze=True (from
    # `rai open` / `rai brief --freeze`) snapshots this exact text.
    if freeze or not project.brief_frozen_path.exists():
        atomic_write_text(project.brief_frozen_path, text)
    return text


def freeze_brief(project: Project) -> Path:
    """Atomically copy the live `.rai/brief.md` to `.rai/brief-frozen.md`."""
    text = project.brief_path.read_text(encoding="utf-8")
    atomic_write_text(project.brief_frozen_path, text)
    return project.brief_frozen_path
