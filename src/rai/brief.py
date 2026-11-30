"""The shared session briefing, .rai/brief.md, loaded by every agent.

Assembled deterministically from canonical state (no model call), so it is
cheap to regenerate after any change. (Commit 5 upgrades this into the full
XML ContextCompiler.)
"""

from __future__ import annotations

import re
from pathlib import Path

from .cards import read_json
from .config import Project, estimate_tokens
from .manuscript import chapter_json_path, draft_files
from .memory import CommitmentsStore, KnowledgeStore, NodeLifecycle
from .status import Status, compute
from .tending import pending_tend_plan

BUDGET_TOKENS = 3000


def _stale_summary(status: Status) -> str:
    """Stale labels and reasons, keeping each item whole and counting the rest."""
    if not status.stale_notes:
        return "- All notes are current."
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
    return "- STALE NOTES (treat with care; run `rai refresh`): " + text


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


def _left_off(project: Project) -> str:
    items = KnowledgeStore(project).episodes()
    if not items:
        return ""
    last = items[0]
    who = f" with the {last['agent']}" if last["agent"] else ""
    lines = [
        f"## Where we left off\n{last['date']}{who} ({last['id']}): "
        + _clip(last["left_off"] or last["discussed"], 800)
    ]
    if last["understandings"]:
        lines.append(
            "New understandings then:\n"
            + "\n".join(f"- {_clip(u, 200)}" for u in last["understandings"][:5])
        )
    if len(items) > 1:
        lines.append(f'{len(items) - 1} earlier summaries: read_notes("sessions").')
    return "\n".join(lines)


def _decision_section(decisions: list[dict], limit: int) -> str:
    lines = ["## Decisions"]
    for decision in decisions:
        text = _clip(" ".join(decision["text"].split()), limit)
        refs = _clip(" ".join((decision.get("refs") or "").split()), 120)
        lines.append(
            f"- {decision['id']}: {text}" + (f" [{refs}]" if refs else "")
        )
    return "\n".join(lines)


def build_brief(project: Project) -> str:
    project_md = _read(project.project_md)
    thesis = _section(project_md, "Thesis") or _first_paragraph(project_md)
    corpus_json = read_json(project.corpus_dir / "map.json")
    themes = [
        t.get("name", "")
        for t in (corpus_json.get("themes") or [])
        if isinstance(t, dict) and t.get("name")
    ]
    status = compute(project)
    commitments = CommitmentsStore(project)

    draft_lines = []
    for path in draft_files(project):
        data = read_json(chapter_json_path(project, path))
        arg = data.get("argument") or []
        if arg and isinstance(arg[0], dict):
            step = arg[0].get("step", "")
            paras = arg[0].get("paras", "")
            first = f"{step} (paras {paras})".strip()
        else:
            first = "(not mapped yet)"
        draft_lines.append(
            f"- {project.rel(path)} [{data.get('words', '?')} words]: {first}"
        )

    claims = status.claims
    stale = _stale_summary(status)
    reading = commitments.reading_statuses()
    read_count = sum(
        1 for item in reading.values() if item["status"] in {"read", "studied"}
    )
    skimmed = sum(1 for item in reading.values() if item["status"] == "skimmed")
    if read_count or skimmed:
        reading_line = (
            f"- Reading (writer only): {read_count} of {status.sources} read or "
            f"studied, {skimmed} skimmed; unrecorded sources count as not read."
        )
    else:
        reading_line = (
            "- Reading (writer only): none recorded; every source counts as not read."
        )
    inventory = str(corpus_json.get("inventory") or "").strip()
    assessment = str(corpus_json.get("overview") or "").strip()
    library = "## Library\n" + (
        inventory
        or f"{status.sources} source{'s' if status.sources != 1 else ''} indexed."
    )
    if assessment:
        library += "\n" + assessment
    if themes:
        library += f"\nThemes: {'; '.join(themes)}."
    library += "\n" + reading_line
    thesis_section = "## Thesis\n" + _clip(
        thesis or "project.md has no thesis yet.", 1200
    )
    draft_section = "## Draft\n" + ("\n".join(draft_lines) or "No draft files yet.")
    parts = [
        f"# Briefing: {project.title or project.name}",
        "## How to read this briefing\n"
        "Generated by rai from the project's records; orientation, not evidence.\n"
        "- Thesis: the writer's words. Draft lines: model-generated summaries of the "
        "writer's draft.\n"
        "- Library: inventory of ingested sources. The coverage assessment is a "
        "model's estimate of what the library holds, not a record of what the writer "
        "has read.\n"
        "- Reading is the writer's status only. Decisions are the writer's; "
        "objections are Sparring's; sessions, reports and notes are agents'.\n"
        "- Confirm facts with read_location and quotations with verify_quote.",
        thesis_section,
    ]
    draft_index = len(parts)
    parts.append(draft_section)
    parts += [
        library,
        "## State\n"
        + f"- Unresolved objections: {status.open_objections}; "
        + f"decisions recorded: {status.decisions}\n"
        + f"- Claims: {claims.get('total', 0)} total; "
        + ", ".join(f"{n} {k}" for k, n in sorted(claims.get("by_status", {}).items()))
        + f"\n- Uncited empirical claims: {len(claims.get('uncited_empirical', []))}\n"
        + (
            "- Draft citations with no matching source: "
            + ", ".join(status.unknown_citations)
            + "\n"
            if status.unknown_citations
            else ""
        )
        + stale,
    ]
    nodes = KnowledgeStore(project).nodes_state()
    active_notes = sum(
        1 for n in nodes.values() if n.lifecycle == NodeLifecycle.ACTIVE
    )
    inactive_notes = sum(
        1 for n in nodes.values() if n.lifecycle != NodeLifecycle.ACTIVE
    )
    if active_notes or inactive_notes:
        line = f"- {active_notes} active"
        if inactive_notes:
            line += f", {inactive_notes} archived/superseded"
        line += '. read_notes("notes") to survey; search_notes to find one.'
    else:
        line = "- No working notes yet."
    plan = pending_tend_plan(project)
    if plan:
        pending_cnt = sum(1 for op in plan.operations if op.status == "pending")
        if pending_cnt:
            line += f"\n- Pending tend proposals: {pending_cnt} (review via rai tend)."
    parts.append("## Working notes\n" + line)
    decisions = commitments.list_decisions()
    decision_index: int | None = None
    if decisions:
        decision_index = len(parts)
        parts.append(_decision_section(decisions, 240))
    where_index = len(parts)
    parts.append(
        "## Where to look\n"
        "- read_notes: corpus_map, manuscript_map, chapter_note (file=), claims, "
        "objections, decisions, reading, sources, candidates, pairings, notes, "
        "pending_tend\n"
        "- read_note (id) and search_notes: working notes are prior thinking, "
        "not source evidence\n"
        '- read_notes("pairings"): sources already cited together in notes, '
        "claims or reports\n"
        "- read_card: a source's card\n"
        "- The writer's decisions reach you only through conversation: record "
        "them with the tools as they are made"
    )
    latest = _left_off(project)
    if latest:
        parts.insert(where_index, latest)
    text = "\n\n".join(parts) + "\n"
    while estimate_tokens(text) > BUDGET_TOKENS and draft_lines:
        draft_lines = draft_lines[:-1]
        parts[draft_index] = "## Draft\n" + "\n".join(
            draft_lines + ["- (more in the map)"]
        )
        text = "\n\n".join(parts) + "\n"
    if decision_index is not None:
        for limit in (120, 60):
            if estimate_tokens(text) <= BUDGET_TOKENS:
                break
            parts[decision_index] = _decision_section(decisions, limit)
            text = "\n\n".join(parts) + "\n"
    project.brief_path.parent.mkdir(parents=True, exist_ok=True)
    project.brief_path.write_text(text, encoding="utf-8")
    return text
