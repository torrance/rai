"""ContextCompiler: builds .rai/brief.md deterministically from canonical state.

Every session briefing is compiled without an LLM call from canonical JSON,
CommitmentsStore (Plane 1), KnowledgeStore (Plane 2), pending tend proposals,
and project.md, with explicit XML tags and Provenance attributes separating
writer authority, pipeline orientation summaries, and agent memory.
"""

from __future__ import annotations

import re
from html import escape
from pathlib import Path

from .cards import read_json
from .config import Project, estimate_tokens
from .manuscript import chapter_json_path, draft_files
from .memory import CommitmentsStore, KnowledgeStore, NodeLifecycle
from .provenance import (
    EpistemicStatus,
    Origin,
    Provenance,
    VoiceOwner,
    agent_memory_provenance,
    pipeline_summary_provenance,
    render_xml_block,
    writer_prose_provenance,
    writer_record_provenance,
)
from .status import Status, compute
from .tending import pending_tend_plan

BUDGET_TOKENS = 3000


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
        prov = Provenance(
            origin=Origin.PROJECT_SPEC,
            epistemic_status=EpistemicStatus.AUTHORITATIVE,
            voice=VoiceOwner.WRITER,
        )
        body = "\n".join(
            [
                "Generated deterministically by rai from canonical records; "
                "orientation, not primary evidence.",
                "- origin='writer_prose' / 'writer_record': authoritative writer "
                "text, decisions, and writer reading log.",
                "- origin='pipeline_summary' (epistemic_status='orientation_only'): "
                "lossy model summaries of drafts or sources; never primary evidence "
                "or a record of what the writer has read.",
                "- origin='agent_memory' (epistemic_status='synthesis'): assistant "
                "episodes and working-memory nodes (K*); verify claims with "
                "read_location / deep_read and quotes with verify_quote.",
            ]
        )
        return render_xml_block("how_to_read", body, provenance=prov)

    def _thesis_block(self, project_md: str) -> str:
        thesis = _section(project_md, "Thesis") or _first_paragraph(project_md)
        return render_xml_block(
            "writer_thesis",
            escape(_clip(thesis or "project.md has no thesis yet.", 1200)),
            provenance=writer_prose_provenance(),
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
                    escape(first),
                    file=self.project.rel(path),
                    words=str(data.get("words", "?")),
                )
            )
        return lines

    def _draft_map_block(self, lines: list[str], *, truncated: bool = False) -> str:
        prov = pipeline_summary_provenance(stage="manuscript")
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
        prov = pipeline_summary_provenance(stage="corpus_map")
        themes = [
            t.get("name", "")
            for t in (corpus_json.get("themes") or [])
            if isinstance(t, dict) and t.get("name")
        ]
        inventory = str(corpus_json.get("inventory") or "").strip() or (
            f"{status.sources} source{'s' if status.sources != 1 else ''} indexed."
        )
        lines = [render_xml_block("inventory", escape(inventory))]
        assessment = str(corpus_json.get("overview") or "").strip()
        if assessment:
            lines.append(render_xml_block("coverage_assessment", escape(assessment)))
        if themes:
            lines.append(render_xml_block("themes", escape("; ".join(themes))))
        return render_xml_block("library_inventory", "\n".join(lines), provenance=prov)

    def _reading_log_block(self, status: Status) -> str:
        reading = self.commitments.reading_statuses()
        read_count = sum(
            1 for item in reading.values() if item["status"] in {"read", "studied"}
        )
        skimmed = sum(1 for item in reading.values() if item["status"] == "skimmed")
        if read_count or skimmed:
            line = (
                f"Writer only: {read_count} of {status.sources} read or "
                f"studied, {skimmed} skimmed; unrecorded sources count as not read."
            )
        else:
            line = "Writer only: none recorded; every source counts as not read."
        return render_xml_block(
            "writer_reading_log",
            escape(line),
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
        if status.unknown_citations:
            lines.append(
                "- Draft citations with no matching source: "
                + ", ".join(status.unknown_citations)
            )
        lines.append(f"- {_stale_summary(status)}")
        return render_xml_block("state", escape("\n".join(lines)))

    def _working_memory_block(self) -> str:
        nodes = self.knowledge.nodes_state()
        active = sum(
            1 for n in nodes.values() if n.lifecycle == NodeLifecycle.ACTIVE
        )
        inactive = sum(
            1 for n in nodes.values() if n.lifecycle != NodeLifecycle.ACTIVE
        )
        if active or inactive:
            line = f"- {active} active"
            if inactive:
                line += f", {inactive} archived/superseded"
            line += '. read_notes("notes") to survey; search_notes to find one.'
        else:
            line = "- No working notes yet."
        return render_xml_block(
            "working_memory",
            escape(line),
            provenance=agent_memory_provenance(),
        )

    def _pending_tend_block(self) -> str | None:
        plan = pending_tend_plan(self.project)
        if not plan:
            return None
        pending_cnt = sum(1 for op in plan.operations if op.status == "pending")
        if not pending_cnt:
            return None
        return render_xml_block(
            "pending_tend_plan",
            escape(
                f"Pending tend proposals: {pending_cnt} "
                "(review via `rai tend` or `tend_memory`)."
            ),
            provenance=agent_memory_provenance(),
            count=str(pending_cnt),
        )

    def _decisions_block(self, decisions: list[dict], limit: int) -> str:
        lines: list[str] = []
        for decision in decisions:
            text = _clip(" ".join(decision["text"].split()), limit)
            refs = _clip(" ".join((decision.get("refs") or "").split()), 120)
            lines.append(
                render_xml_block(
                    "decision",
                    escape(text),
                    id=decision["id"],
                    refs=refs or None,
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
        if last["understandings"]:
            lines.append(
                "New understandings then:\n"
                + "\n".join(f"- {_clip(u, 200)}" for u in last["understandings"][:5])
            )
        if len(items) > 1:
            lines.append(f'{len(items) - 1} earlier summaries: read_notes("sessions").')
        return render_xml_block(
            "last_episode",
            escape("\n".join(lines)),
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
        return render_xml_block("where_to_look", escape("\n".join(lines)))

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
        draft_index = len(sections)
        sections.append(self._draft_map_block(draft_lines))
        sections.append(self._library_block(status, corpus_json))
        sections.append(self._reading_log_block(status))
        sections.append(self._state_block(status))
        sections.append(self._working_memory_block())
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

        text = render()
        while estimate_tokens(text) > BUDGET_TOKENS and draft_lines:
            draft_lines = draft_lines[:-1]
            sections[draft_index] = self._draft_map_block(draft_lines, truncated=True)
            text = render()

        if decision_index is not None:
            for limit in (120, 60):
                if estimate_tokens(text) <= BUDGET_TOKENS:
                    break
                sections[decision_index] = self._decisions_block(decisions, limit)
                text = render()

        if episode_index is not None:
            for limit in (300, 120):
                if estimate_tokens(text) <= BUDGET_TOKENS:
                    break
                ep = self._last_episode_block(limit)
                if ep is not None:
                    sections[episode_index] = ep
                    text = render()

        return text


def build_brief(project: Project) -> str:
    text = ContextCompiler(project).compile()
    project.brief_path.parent.mkdir(parents=True, exist_ok=True)
    project.brief_path.write_text(text, encoding="utf-8")
    return text
