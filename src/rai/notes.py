"""Read-only views of the project's internal records.

Used by the ``read_notes`` tool (so agents never touch ``.rai/`` directly) and
by ``rai show`` (so you can look whenever you're curious).
"""

from __future__ import annotations

import json
from pathlib import Path

from . import pairings as pairings_view
from .config import Project
from .memory import CommitmentsStore, draft_rel
from .store import Store, authors_list, is_metadata_only

WHAT = {
    "brief": "the short summary of the whole project",
    "corpus_map": "themes, debates, coverage of the open questions, gaps",
    "manuscript_map": "the argument across the draft, glossary, unkept promises",
    "chapter_note": "one draft file's argument, claims, terms, threads (file=)",
    "claims": "every claim in the drafts and whether the library supports it",
    "objections": "objections raised and what was decided (file=, status=)",
    "decisions": "decisions the writer has stated",
    "reading": "the writer's reading status only",
    "sources": "the library inventory: authors, titles, sizes, reading and citations",
    "candidates": (
        "your shortlist, maybe pile, works read and dismissed, with library "
        "markers and possible library matches"
    ),
    "annotations": "the writer's own Zotero highlights, comments and notes (source=)",
    "pairings": "library sources already cited together in claims or reports",
}
NOT_BUILT = "Not built yet. Run `rai refresh`."


def _file(path: Path, missing: str = NOT_BUILT) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else missing


def _objections(items: list[dict]) -> str:
    if not items:
        return "No objections recorded."
    lines = []
    for o in items:
        where = f"{o['file']} paras {o['paras']}" if o["paras"] else o["file"]
        line = (
            f"{o['id']} [{o['status']}] {where} (raised {o['raised']}): {o['summary']}"
        )
        if o["note"]:
            line += f"\n    note: {o['note']}"
        if o.get("disposition_utterance"):
            by = f" (recorded by {o['disposition_recorded_by']})"
            line += f'\n    writer said: "{o["disposition_utterance"]}"' + (
                by if o.get("disposition_recorded_by") else ""
            )
        if o["draft_changed_since"] and o["status"] != "open":
            line += "\n    (the draft has changed since this was decided)"
        elif o["draft_changed_since"]:
            line += "\n    (the draft has changed since this was raised)"
        lines.append(line)
    return "\n".join(lines)


def _citation_counts(project: Project) -> dict[str, int]:
    index = project.state_dir / "citations.json"
    if not index.exists():
        return {}
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    counts: dict[str, int] = {}
    for key, uses in data.items():
        if isinstance(uses, dict):
            counts[key] = sum(n for n in uses.values() if isinstance(n, int))
    return counts


def _sources(project: Project, limit: int = 0) -> str:
    store = Store(project)
    try:
        all_rows = store.sources()
        if not all_rows:
            return "No sources indexed yet. Run `rai ingest`."
        total = len(all_rows)
        rows = all_rows[: max(1, limit)] if limit else all_rows
        from .candidates import effective_reading

        effective = effective_reading(project)
        cited = _citation_counts(project)
        lines = [
            "| Cite key | Author (year) | Title | Kind | Role | Blocks / pages | "
            "Writer's reading | Cited |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for source in rows:
            if is_metadata_only(source):
                size = "no text"
            else:
                counts = store.conn.execute(
                    "SELECT count(*) n, count(DISTINCT page_index) p FROM blocks "
                    "WHERE source_id=?",
                    (source["id"],),
                ).fetchone()
                pages = counts["p"] or 0
                size = f"{counts['n']} / {pages or '-'}"
            authors = ", ".join(authors_list(source)) or "unknown author"
            year = source["year"] or "n.d."
            source_key = str(source["cite_key"] or source["key"] or "")
            record = effective.by_source.get(source_key)
            status = record["status"] if record else "not read"
            if record:
                scope = str(record.get("scope") or "")
                if scope == "recommended":
                    status += " (recommended part)"
                elif scope:
                    status += f" ({scope})"
            values = [
                source["cite_key"] or f"src{source['id']}",
                f"{authors} ({year})",
                source["title"] or "-",
                source["kind"] or "-",
                str(source["role"] or "secondary"),
                size,
                status,
                str(cited.get(source["cite_key"], 0) or "-"),
            ]
            lines.append(
                "| " + " | ".join(value.replace("|", "/") for value in values) + " |"
            )
        text = (
            "Reading status is the writer's record only; the agents have no "
            "reading status.\n\n"
            f"{total} source{'s' if total != 1 else ''} indexed.\n\n" + "\n".join(lines)
        )
        held = sum(1 for source in all_rows if is_metadata_only(source))
        if held:
            text += (
                f"\n\n{held} held without text (no attachment in Zotero): "
                "bibliographic record and reading status only."
            )
        if total > len(rows):
            text += f"\n\n({total - len(rows)} more; pass limit=.)"
        return text
    finally:
        store.close()


def annotation_dicts(store: Store, source_id: int | None = None) -> list[dict]:
    return [
        {
            "cite_key": r["cite_key"],
            "kind": r["kind"],
            "loc": r["loc"] or "",
            "text": r["text"] or "",
            "comment": r["comment"] or "",
            "tags": json.loads(r["tags"] or "[]"),
        }
        for r in store.annotations(source_id)
    ]


def _annotations(project: Project, source: str, limit: int) -> str:
    if not project.db_path.exists():
        return "No sources indexed yet. Run `rai ingest` or `rai refresh`."
    store = Store(project)
    try:
        src = store.source(source) if source else None
        if source and src is None:
            return f"No source {source!r} in the library."
        items = annotation_dicts(store, src["id"] if src else None)
    finally:
        store.close()
    if not items:
        return (
            "No Zotero annotations or notes of the writer's have been read"
            + (f" for {source}" if source else "")
            + " (enable `[zotero] annotations` and run `rai refresh`)."
        )
    lines = ["The writer's own Zotero annotations (their reading trail):"]
    for a in items[: limit or 30]:
        head = f"{a['cite_key']} {a['loc'] or '-'} [{a['kind']}]"
        if a["text"]:
            lines.append(f'{head} highlighted: "{a["text"]}"')
        else:
            lines.append(head)
        if a["comment"]:
            lines.append(f"    their comment: {a['comment']}")
    if len(items) > (limit or 30):
        lines.append(f"({len(items) - (limit or 30)} more; pass limit=)")
    return "\n".join(lines)


def _pairings(project: Project, limit: int) -> str:
    if not project.db_path.exists():
        return "No sources indexed yet. Run `rai ingest` or `rai refresh`."
    items = pairings_view.build_pairings(project)
    if not items:
        return (
            "No source pairings are evidenced yet. A pairing comes from a cited "
            "claim or a report paragraph that puts two library sources together."
        )
    shown = items[: pairings_view.resolve_limit(limit)]
    out = []
    for pair in shown:
        plural = "s" if pair.count != 1 else ""
        lines = [f"{pair.a} × {pair.b}  ({pair.count} mention{plural})"]
        lines += [f"  - {context}" for context in pair.contexts]
        out.append("\n".join(lines))
    if len(items) > len(shown):
        out.append(f'({len(items) - len(shown)} more; read_notes("pairings", limit=N))')
    return "\n\n".join(out)


def _candidate_detail(candidate: dict, meta: dict) -> str:
    from .candidates import (
        READING_LIST_FIELDS,
        _reading_lines,
        authors_label,
        candidate_ref_label,
        candidate_section,
        year_label,
    )

    authors = authors_label(candidate["library_authors"] or meta["authors"])
    year = year_label(candidate["library_year"] or meta["year"])
    title = (
        candidate["library_title"] or meta["title"] or candidate["title"] or "Untitled"
    )
    marker = (
        f"in library as {candidate['in_library']}"
        if candidate["in_library"]
        else "not in library"
    )
    lines = [
        f"{candidate['id']} [{candidate_section(candidate)}] ({marker})",
        f"Title: {title}",
        f"Authors: {authors} ({year})",
        f"Reference: {candidate_ref_label(candidate)}",
    ]
    if meta["venue"]:
        lines.append(f"Venue: {meta['venue']}")
    lines.extend(
        [
            f"Assessment basis: {candidate['read_depth'] or '-'}",
            f"Verdict: {candidate['verdict'] or '-'}",
        ]
    )
    for label, key in READING_LIST_FIELDS:
        lines.append(f"{label}: {candidate.get(key) or '-'}")
    if candidate.get("reading"):
        lines.append(
            "Writer's reading: "
            + "; ".join(
                _reading_lines(
                    candidate["reading"],
                    candidate_section(candidate),
                    markdown=False,
                )
            )
        )
    if candidate["note"]:
        lines.append(f"Writer's note: {candidate['note']}")
    if candidate["possible_matches"]:
        lines.append("Possible library matches:")
        for possible in candidate["possible_matches"][:5]:
            lines.append(
                f"  - {possible['cite_key']} ({authors_label(possible['authors'])}, "
                f'{year_label(possible["year"])}, "{possible["title"]}")'
            )
    return "\n".join(lines)


def read_notes(
    project: Project,
    what: str,
    file: str = "",
    status: str = "",
    limit: int = 0,
    source: str = "",
    candidate: str = "",
) -> str:
    key = what.strip().lower().replace("-", "_").replace(" ", "_")
    commitments = CommitmentsStore(project)
    if key == "brief":
        return _file(project.brief_path)
    if key == "corpus_map":
        return _file(project.corpus_dir / "map.md")
    if key == "manuscript_map":
        return _file(project.manuscript_dir / "map.md")
    if key == "chapter_note":
        from .manuscript import note_path

        if not file:
            return "chapter_note needs file= (a draft path such as drafts/intro.md)."
        rel = draft_rel(project, file)
        try:
            return _file(note_path(project, project.root / rel))
        except ValueError:
            return f"{file!r} isn't a file under {project.drafts_dir_name}/."
    if key == "claims":
        return _file(
            project.claims_path,
            "No claims yet. They are extracted when drafts are mapped "
            "(`rai manuscript`).",
        )
    if key == "objections":
        return _objections(commitments.list_objections(file, status))
    if key == "decisions":
        from .history_index import link_for

        items = commitments.list_decisions()
        if not items:
            return "No decisions recorded."
        lines = []
        for d in items:
            line = f"{d['id']} ({d['date']}): {d['text']}"
            if d["refs"]:
                line += f" [{d['refs']}]"
            if said := link_for(project, d["id"]):
                line += f" (said in {said})"
            if d.get("writer_utterance"):
                line += f'\n    writer said: "{d["writer_utterance"]}"'
            if d.get("recorded_by"):
                line += f"\n    recorded by: {d['recorded_by']}"
            lines.append(line)
        return "\n".join(lines)
    if key == "reading":
        from .candidates import effective_reading, with_library_status

        def status_label(record: dict) -> str:
            status = str(record.get("status") or "")
            scope = str(record.get("scope") or "")
            if status == "not read" or not scope:
                return status
            if scope == "recommended":
                return f"{status}, the recommended part"
            return f"{status}, {scope}"

        candidates = with_library_status(project, commitments.candidates())
        effective = effective_reading(project, candidates)
        by_id = {
            str(candidate["id"]).strip().upper(): candidate for candidate in candidates
        }
        lines: dict[str, str] = {}
        for key, record in effective.by_source.items():
            label = key
            if record.get("from") == "candidate":
                candidate_id = str(record.get("candidate") or "")
                label += f" (recorded as {candidate_id} before it was in your library)"
            text = f"{label}: {status_label(record)} ({record['date']})"
            if record.get("note"):
                text += f" - {record['note']}"
            lines[key] = text
        for candidate_id, record in effective.unheld.items():
            candidate = by_id.get(candidate_id, {})
            title = (
                str(candidate.get("library_title") or candidate.get("title") or "")
                or "Untitled"
            )
            key = f"candidate:{candidate_id}"
            text = (
                f"{candidate_id} (not in your library: {title}): "
                f"{status_label(record)} ({record['date']})"
            )
            if record.get("note"):
                text += f" - {record['note']}"
            lines[key] = text
        if not lines:
            return (
                "No writer reading status recorded: every source counts as not read. "
                "Reading status belongs to the writer only; the agents have no "
                "reading status."
            )
        return (
            "Writer's reading status (the agents have no reading status):\n"
            + "\n".join(lines[key] for key in sorted(lines))
        )
    if key == "sources":
        return _sources(project, limit)
    if key == "candidates":
        from .candidates import (
            SECTION_NAMES,
            _reading_lines,
            authors_label,
            candidate_metadata,
            candidate_metadata_index,
            candidate_ref_label,
            candidate_section,
            section_order,
            with_library_status,
            year_label,
        )

        allowed = (*SECTION_NAMES, "possible_match")
        if status and status not in allowed:
            return (
                f"Unknown candidate status {status!r}. Choose one of: "
                f"{', '.join(allowed)}."
            )

        items = with_library_status(project, commitments.candidates())
        metadata_index = candidate_metadata_index(project)
        if candidate:
            wanted = candidate.strip().upper()
            selected = next(
                (c for c in items if str(c["id"]).strip().upper() == wanted), None
            )
            if selected is None:
                return (
                    f"No candidate {candidate!r}. Use read_notes('candidates') "
                    "to list them."
                )
            meta = candidate_metadata(project, selected, index=metadata_index)
            return _candidate_detail(selected, meta)
        if status == "possible_match":
            items = [c for c in items if c["possible_matches"]]
        elif status in SECTION_NAMES:
            items = [c for c in items if candidate_section(c) == status]
        if not items:
            if status:
                return f"No candidates with status {status!r}."
            return "No candidates added yet."
        if status in SECTION_NAMES:
            items = section_order(items, status)
        else:
            items = [
                candidate
                for section in SECTION_NAMES
                for candidate in section_order(items, section)
            ]
        total = len(items)
        if limit:
            items = items[: max(1, limit)]
        lines = [
            "Candidate assessment fields are prior assessments, not memory; the "
            "status and note are the writer's recorded decision. Re-read the work "
            "with deep_read (by C id) or read_candidate (by DOI/URL) before "
            "discussing its content or using it as evidence.",
            "",
        ]
        for c in items:
            meta = candidate_metadata(project, c, index=metadata_index)
            authors = authors_label(c["library_authors"] or meta["authors"])
            year = year_label(c["library_year"] or meta["year"])
            title = c["library_title"] or meta["title"] or c["title"] or "Untitled"
            marker = (
                f"[in library: {c['in_library']}]"
                if c["in_library"]
                else "[not in library]"
            )
            line = (
                f"{c['id']} [{candidate_section(c)}] {marker} {title} — "
                f"{authors} ({year}) "
                f"<{candidate_ref_label(c)}>"
            )
            if c["in_library"] and c["library_metadata_only"]:
                line += " (no text)"
            if c["match_basis"] == "confirmed_by_writer":
                line += " · you confirmed it's the same work"
            if meta["venue"]:
                line += f". {meta['venue']}"
            line += (
                f"; assessment basis: {c['read_depth'] or '-'}; "
                f"recommended: {str(c['verdict'] or '-')[:160]}"
            )
            if c.get("reading"):
                line += "; " + "; ".join(
                    _reading_lines(c["reading"], candidate_section(c), markdown=False)
                )
            if c["note"]:
                line += f" (note: {c['note']})"
            lines.append(line)
            for possible in c["possible_matches"][:3]:
                possible_authors = authors_label(possible["authors"])
                possible_year = year_label(possible["year"])
                lines.append(
                    f"  possibly in library as {possible['cite_key']} "
                    f"({possible_authors}, {possible_year}, "
                    f'"{possible["title"]}")'
                )
        if total > len(items):
            lines.append("")
            lines.append(
                f"({total - len(items)} more; filter by status or ask for a C id "
                "with candidate=.)"
            )
        return "\n".join(lines)
    if key == "annotations":
        return _annotations(project, source, limit)
    if key == "pairings":
        return _pairings(project, limit)
    options = ", ".join(WHAT)
    return f"Unknown notes {what!r}. Choose one of: {options}."
