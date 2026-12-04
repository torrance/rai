"""ContextCompiler: builds .rai/brief.md deterministically from canonical state.

Every session briefing is compiled without an LLM call from canonical JSON,
CommitmentsStore (Plane 1), KnowledgeStore (Plane 2), pending tend proposals,
and project.md, with explicit XML tags and Provenance attributes separating
writer authority, pipeline orientation summaries, and agent memory.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, date, datetime
from html import escape
from pathlib import Path
from typing import Any

from .candidates import candidate_section, with_library_status
from .cards import open_questions, read_json
from .config import Project, estimate_tokens
from .manuscript import chapter_json_path, draft_files
from .memory import CommitmentsStore, KnowledgeStore, NodeKind, NodeLifecycle
from .provenance import (
    Origin,
    agent_memory_provenance,
    pipeline_summary_provenance,
    render_xml_block,
    writer_prose_provenance,
    writer_record_provenance,
)
from .status import Status, compute
from .tending import pending_tend_plan

BUDGET_TOKENS = 3000
# A draft's file name or stem shorter than this is not used to find decisions about it.
MIN_DRAFT_NAME = 3
# The briefing lists at most this many decisions (fewer when it must shrink).
MAX_DECISIONS = 25
# The briefing shows at most this many open threads and tensions among its notes.
MAX_OPEN_ISSUES = 3
OPEN_ISSUES = (NodeKind.TENSION, NodeKind.THREAD)


def _id_number(node_id: str) -> int:
    return int(node_id[1:]) if node_id[1:].isdigit() else 0


PLACEHOLDER_THESIS = "One paragraph: what you intend to argue"


def _esc(text: str) -> str:
    """Escape element content. Quotes need no escaping there and cost tokens."""
    return escape(text, quote=False)


def _stale_summary(status: Status) -> str:
    """Stale labels and reasons, keeping each item whole and counting the rest."""
    if not status.stale_notes:
        return "All notes are current."
    details = status.stale_notes_detail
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
    return "STALE NOTES (treat with care; run `rai refresh`): " + text


def _section(text: str, heading: str) -> str:
    match = re.search(
        rf"^#+\s*{re.escape(heading)}\s*$(.*?)(?=^#+\s|\Z)",
        text,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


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


class ContextCompiler:
    """Deterministic compiler for `.rai/brief.md` within `BUDGET_TOKENS`."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.commitments = CommitmentsStore(project)
        self.knowledge = KnowledgeStore(project)

    def _how_to_read_block(self) -> str:
        body = "\n".join(
            [
                "Compiled by rai from the project's records: orientation, not "
                "evidence. Lossy model summaries (pipeline_summary, "
                "orientation_only) are never primary evidence or a record of what "
                "the writer has read.",
                "writer_prose / writer_record is the writer's own word; "
                "agent_memory is an agent's synthesis (K* notes, episodes, "
                "objections).",
                "Confirm anything about a source with read_location / deep_read, "
                "and quotes with verify_quote.",
            ]
        )
        return render_xml_block("how_to_read", body, origin=Origin.HARNESS.value)

    def _thesis_block(self, project_md: str) -> str:
        thesis = _section(project_md, "Thesis") or _first_paragraph(project_md)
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
            render_xml_block("question", _esc(_clip(text, 300)), id=qid)
            for qid, text in questions
        ]
        return render_xml_block(
            "open_questions", "\n".join(items), provenance=writer_prose_provenance()
        )

    def _draft_lines(self) -> list[str]:
        lines: list[str] = []
        for path in draft_files(self.project):
            data = read_json(chapter_json_path(self.project, path))
            arg = data.get("argument") or []
            if arg and isinstance(arg[0], dict):
                step = arg[0].get("step", "")
                paras = arg[0].get("paras", "")
                first = f"{step} (paras {paras})".strip()
            else:
                first = "(not mapped yet)"
            lines.append(
                render_xml_block(
                    "draft",
                    _esc(first),
                    file=self.project.rel(path),
                    words=str(data.get("words", "?")),
                )
            )
        return lines

    def _draft_map_block(self, lines: list[str], *, truncated: bool = False) -> str:
        prov = pipeline_summary_provenance(stage="manuscript", warning=None)
        if not lines:
            content = (
                "(more in the manuscript map)" if truncated else "No draft files yet."
            )
        else:
            body = list(lines)
            if truncated:
                body.append("<!-- more in the manuscript map -->")
            content = "\n".join(body)
        return render_xml_block("draft_map", content, provenance=prov)

    def _library_block(self, status: Status, corpus_json: dict) -> str:
        prov = pipeline_summary_provenance(stage="corpus_map", warning=None)
        themes = [
            t.get("name", "")
            for t in (corpus_json.get("themes") or [])
            if isinstance(t, dict) and t.get("name")
        ]
        inventory = str(corpus_json.get("inventory") or "").strip() or (
            f"{status.sources} source{'s' if status.sources != 1 else ''} indexed."
        )
        lines = [render_xml_block("inventory", _esc(inventory))]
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
        assessment = str(corpus_json.get("overview") or "").strip()
        if assessment:
            lines.append(render_xml_block("coverage_assessment", _esc(assessment)))
        if themes:
            lines.append(render_xml_block("themes", _esc("; ".join(themes))))
        return render_xml_block("library_inventory", "\n".join(lines), provenance=prov)

    def _reading_log_block(self, status: Status) -> str:
        reading = self.commitments.reading_statuses()
        candidates = with_library_status(self.project, self.commitments.candidates())
        library_records = {
            key: value
            for key, value in reading.items()
            if not str(value.get("source_key") or "").startswith("candidate:")
        }
        for candidate in candidates:
            if candidate["in_library"] and candidate.get("reading"):
                library_records[candidate["in_library"]] = candidate["reading"]
        read_count = sum(
            1
            for item in library_records.values()
            if item["status"] in {"read", "studied"}
        )
        skimmed = sum(
            1 for item in library_records.values() if item["status"] == "skimmed"
        )
        outside = sum(
            1
            for candidate in candidates
            if not candidate["in_library"]
            and candidate.get("reading")
            and candidate["reading"]["status"] in {"read", "studied"}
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
        claims = status.claims
        by_status = ", ".join(
            f"{n} {k}" for k, n in sorted(claims.get("by_status", {}).items())
        )
        claims_line = f"Claims: {claims.get('total', 0)} total"
        if by_status:
            claims_line += f"; {by_status}"
        lines = [
            f"- Unresolved objections: {status.open_objections}; "
            f"decisions recorded: {status.decisions}",
            f"- {claims_line}",
            f"- Uncited empirical claims: {len(claims.get('uncited_empirical', []))}",
        ]
        candidates = with_library_status(self.project, self.commitments.candidates())
        sections: dict[str, list[dict[str, Any]]] = {
            "shortlisted": [],
            "maybe": [],
            "read": [],
            "dismissed": [],
        }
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
        """Draft files (relative paths) mapped on or after ``since``."""
        if not since:
            return set()
        return {
            self.project.rel(path)
            for path in draft_files(self.project)
            if str(read_json(chapter_json_path(self.project, path)).get("mapped", ""))
            >= since
        }

    def _changed_cite_keys(self, since: str) -> set[str]:
        """Cite keys used in drafts that were mapped on or after ``since``."""
        changed_files = self._changed_drafts(since)
        if not changed_files:
            return set()
        index = read_json(self.project.state_dir / "citations.json")
        return {
            key
            for key, uses in index.items()
            if isinstance(uses, dict) and changed_files & set(uses)
        }

    def _scored_notes(self) -> list:
        """Durable notes with their scores, best first.

        A score, not fixed tiers: with tiers, eight open threads kept every other
        kind of note out of the briefing for good. Deterministic for a given ledger
        and date (recency counts whole days), so a rebuild that changes nothing
        gives an identical briefing and keeps prompt caching intact.
        """
        nodes = [
            n
            for n in self.knowledge.nodes_state().values()
            if n.lifecycle == NodeLifecycle.ACTIVE and n.kind != NodeKind.EPISODE
        ]
        episodes = self.knowledge.episodes()
        touched = self._changed_cite_keys(episodes[0]["date"] if episodes else "")
        question_ids = {qid.lower() for qid, _ in open_questions(self.project)}
        today = datetime.now(UTC).date()

        def linked(node) -> bool:
            return any(
                label.split(":", 1)[0].strip().lower() in question_ids
                for label in node.links.get("questions", [])
            )

        def recency(node) -> float:
            try:
                then = date.fromisoformat((node.revised or node.created)[:10])
            except ValueError:
                return 0.0
            return 2 * 0.5 ** (max((today - then).days, 0) / 30)

        def score(node) -> float:
            return (
                3.0 * (1 if touched & set(node.sources) else 0)  # a changed draft
                + 2.0 * (1 if linked(node) else 0)  # an open question
                + 1.5 * (1 if node.kind in (NodeKind.TENSION, NodeKind.THREAD) else 0)
                + 1.0 * (1 if node.author == "writer" else 0)  # the writer's own
                + recency(node)
            )

        # Ties: the newer note first.
        return sorted(nodes, key=lambda n: (-score(n), -_id_number(n.id)))

    def _pick_notes(self, ranked: list, limit: int) -> list:
        """Choose the notes to show from a best-first list.

        At most three tensions or threads while other notes are waiting (they are open
        issues, and there can be many); any slots left over go to further open issues,
        so the cap never leaves the briefing's room empty. Always the newest note if
        it was made since the last session summary, so something saved this session
        appears on the next turn.
        """
        if limit <= 0 or not ranked:
            return []
        episodes = self.knowledge.episodes()
        since = episodes[0]["created_at"] if episodes else ""
        newest = max(ranked, key=lambda n: (n.created_at, _id_number(n.id)))
        chosen = [newest] if (not since or newest.created_at >= since) else []
        issues = sum(1 for n in chosen if n.kind in OPEN_ISSUES)
        for node in ranked:
            if len(chosen) >= limit:
                break
            if node in chosen:
                continue
            if node.kind in OPEN_ISSUES:
                if issues >= MAX_OPEN_ISSUES:
                    continue
                issues += 1
            chosen.append(node)
        # The cap keeps open issues from crowding other notes out; it is not a reason
        # to leave slots empty. Fill what is left with the issues it skipped.
        for node in ranked:
            if len(chosen) >= limit:
                break
            if node not in chosen:
                chosen.append(node)
        order = {n.id: i for i, n in enumerate(ranked)}
        return sorted(chosen[:limit], key=lambda n: order[n.id])

    def _note_lines(self, notes: list, abstracts: bool) -> list[str]:
        lines = []
        for node in notes:
            text = node.title
            if abstracts and node.abstract:
                text += f" — {_clip(node.abstract, 200)}"
            extra = (
                {"added_to": ", ".join(node.contributors)} if node.contributors else {}
            )
            lines.append(
                render_xml_block(
                    "note",
                    _esc(text),
                    id=node.id,
                    kind=node.kind.value,
                    author=node.author,
                    **extra,
                )
            )
        return lines

    def _writer_notes_block(self, limit: int = 8, abstracts: bool = True) -> str | None:
        """The writer's own notes, in their own block: they are not agent memory."""
        mine = [n for n in self._scored_notes() if n.provenance.voice == "writer"]
        if not mine:
            return None
        lines = self._note_lines(self._pick_notes(mine, limit), abstracts)
        if len(mine) > limit:
            lines.append(f"({len(mine) - limit} more of yours.)")
        return render_xml_block(
            "writer_notes",
            "\n".join(lines),
            provenance=writer_record_provenance(),
            count=str(len(mine)),
        )

    def _working_memory_block(self, limit: int = 8, abstracts: bool = True) -> str:
        nodes = self.knowledge.nodes_state().values()
        durable = sum(
            1
            for n in nodes
            if n.lifecycle == NodeLifecycle.ACTIVE
            and n.kind != NodeKind.EPISODE
            and n.provenance.voice != "writer"
        )
        sessions = sum(
            1
            for n in nodes
            if n.lifecycle == NodeLifecycle.ACTIVE and n.kind == NodeKind.EPISODE
        )
        inactive = sum(1 for n in nodes if n.lifecycle != NodeLifecycle.ACTIVE)
        if not (durable or sessions or inactive):
            return render_xml_block(
                "working_memory",
                "- No working notes yet.",
                provenance=agent_memory_provenance(),
            )
        counts = f"- {durable} durable note{'s' if durable != 1 else ''}"
        counts += f", {sessions} session summar{'ies' if sessions != 1 else 'y'}"
        if inactive:
            counts += f", {inactive} archived/superseded"
        lines = [counts]
        shown = self._pick_notes(
            [n for n in self._scored_notes() if n.provenance.voice != "writer"], limit
        )
        lines.extend(self._note_lines(shown, abstracts))
        if durable > len(shown):
            lines.append(f"({durable - len(shown)} more.)")
        lines.append('read_notes("notes") to survey; search_notes to find one.')
        return render_xml_block(
            "working_memory", "\n".join(lines), provenance=agent_memory_provenance()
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

    def _questions_for_writer_block(self) -> str | None:
        plan = pending_tend_plan(self.project)
        asks = [
            op
            for op in (plan.operations if plan else [])
            if op.action == "ask_writer" and op.status == "pending"
        ]
        if not asks:
            return None
        lines = [
            render_xml_block("question", _esc(_clip(op.question, 300)), op=op.op_id)
            for op in asks
        ]
        return render_xml_block(
            "questions_for_writer",
            "\n".join(lines),
            provenance=agent_memory_provenance(
                warning=(
                    "Put these to the writer. Record a decision only from their "
                    "own answer, with record_decision."
                )
            ),
            count=str(len(asks)),
        )

    def _pending_tend_block(self) -> str | None:
        plan = pending_tend_plan(self.project)
        if not plan:
            return None
        pending_cnt = sum(
            1
            for op in plan.operations
            if op.status == "pending" and op.action != "ask_writer"
        )
        if not pending_cnt:
            return None
        return render_xml_block(
            "pending_tend_plan",
            _esc(
                f"Pending tend proposals: {pending_cnt} "
                "(review via `rai tend` or `tend_memory`)."
            ),
            provenance=agent_memory_provenance(),
            count=str(pending_cnt),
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
        episodes = self.knowledge.episodes()
        changed = self._changed_drafts(episodes[0]["date"] if episodes else "")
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
            lines.append(
                render_xml_block(
                    "decision",
                    _esc(text),
                    id=decision["id"],
                    refs=refs or None,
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

    def _last_episode_block(self, left_off_limit: int = 800) -> str | None:
        items = self.knowledge.episodes()
        if not items:
            return None
        last = items[0]
        who = f" with the {last['agent']}" if last["agent"] else ""
        lines = [
            f"{last['date']}{who} ({last['id']}): "
            + _clip(last["left_off"] or last["discussed"], left_off_limit)
        ]
        mine = [u["text"] for u in last["understandings_by"] if u["author"] == "writer"]
        rest = [u["text"] for u in last["understandings_by"] if u["author"] != "writer"]
        if rest:
            lines.append(
                "New understandings then:\n"
                + "\n".join(f"- {_clip(u, 200)}" for u in rest[:5])
            )
        if len(items) > 1:
            lines.append(f'{len(items) - 1} earlier summaries: read_notes("sessions").')
        content = _esc("\n".join(lines))
        if mine:
            # The writer's own ideas, as the agent attributed them at /wrap.
            content += "\n" + render_xml_block(
                "writer_understandings",
                _esc("\n".join(f"- {_clip(u, 200)}" for u in mine[:5])),
                voice="writer",
                origin="agent_memory",
                # Whoever attributed the ideas: the agent at /wrap, or a model
                # recovering the session (wrap_recover).
                reported_by=last.get("recorded_by") or last.get("author") or "agent",
            )
        return render_xml_block(
            "last_episode",
            content,
            provenance=agent_memory_provenance(),
            id=last["id"],
        )

    def _where_to_look_block(self) -> str:
        lines = [
            "- read_notes: corpus_map, manuscript_map, chapter_note (file=), "
            "claims, objections, decisions, reading, sources, candidates, "
            "pairings, notes, pending_tend",
            "- read_note (id) and search_notes: working notes are prior "
            "synthesis (agent_memory), not source evidence",
            '- read_notes("pairings"): sources already cited together in '
            "notes, claims or reports",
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
        draft_index = len(sections)
        sections.append(self._draft_map_block(draft_lines))
        sections.append(self._library_block(status, corpus_json))
        sections.append(self._reading_log_block(status))
        sections.append(self._state_block(status))
        writer_notes_index: int | None = None
        if (mine := self._writer_notes_block()) is not None:
            writer_notes_index = len(sections)
            sections.append(mine)
        notes_index = len(sections)
        sections.append(self._working_memory_block())
        objections_index: int | None = None
        if (objections := self._objections_block(5)) is not None:
            objections_index = len(sections)
            sections.append(objections)
        if (asks := self._questions_for_writer_block()) is not None:
            sections.append(asks)
        if (tend := self._pending_tend_block()) is not None:
            sections.append(tend)

        decision_index: int | None = None
        if decisions:
            decision_index = len(sections)
            sections.append(self._decisions_block(decisions, 240))

        episode_index: int | None = None
        if (last_ep := self._last_episode_block(800)) is not None:
            episode_index = len(sections)
            sections.append(last_ep)

        sections.append(self._where_to_look_block())

        def render() -> str:
            return (
                render_xml_block(
                    "session_briefing",
                    "\n\n".join(sections),
                    project=self.project.name,
                    title=self.project.title or self.project.name,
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

        for limit, abstracts in ((4, True), (4, False), (0, False)):
            if not over():
                break
            sections[notes_index] = self._working_memory_block(limit, abstracts)
            text = render()

        # The writer's own notes are the last notes to be cut back.
        if writer_notes_index is not None:
            for limit, abstracts in ((4, True), (4, False)):
                if not over():
                    break
                shrunk = self._writer_notes_block(limit, abstracts)
                if shrunk is not None:
                    sections[writer_notes_index] = shrunk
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

        if episode_index is not None:
            for limit in (300, 120):
                if not over():
                    break
                ep = self._last_episode_block(limit)
                if ep is not None:
                    sections[episode_index] = ep
                    text = render()

        if objections_index is not None and over():
            shrunk = self._objections_block(2)
            if shrunk is not None:
                sections[objections_index] = shrunk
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
    """Two lines on what changed since the last wrapped session."""
    since = ""
    episodes = KnowledgeStore(project).episodes()
    if episodes:
        since = str(episodes[0]["date"])
    plan = pending_tend_plan(project)
    pending = [op for op in (plan.operations if plan else []) if op.status == "pending"]
    asks = sum(1 for op in pending if op.action == "ask_writer")
    waiting = f"{len(pending) - asks} tending proposal(s) and {asks} question(s) wait."
    if not since:
        return ["No earlier session has been wrapped.", waiting]
    ingested = rebuilt = 0
    if project.db_path.exists():
        from .store import Store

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
        1
        for path in draft_files(project)
        if str(read_json(chapter_json_path(project, path)).get("mapped", "")) >= since
    )
    return [
        f"Since {since}: {ingested} source(s) ingested, {rebuilt} card(s) rebuilt, "
        f"{drafts} draft(s) changed.",
        waiting,
    ]


def build_brief(project: Project) -> str:
    text = ContextCompiler(project).compile()
    project.brief_path.parent.mkdir(parents=True, exist_ok=True)
    project.brief_path.write_text(text, encoding="utf-8")
    # Every change to memory or decisions rebuilds the briefing, so this is where
    # the browsable view in reports/memory/ is kept current too. A problem
    # rendering it must never stop the briefing.
    try:
        from .memory_render import render_memory

        render_memory(project)
    except Exception:  # noqa: BLE001
        logging.getLogger("rai.brief").exception("could not render reports/memory")
    return text
