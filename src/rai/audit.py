"""Provenance audit: who actually authored every record labelled as the writer's.

A ``writer_record`` label tells the agents to treat a record as the writer's
own word. This lists every such record with its author, who recorded it and the
writer's own words, and flags any whose author is not the writer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Project
from .memory import CommitmentsStore, KnowledgeStore
from .provenance import Author, Origin


@dataclass
class AuditRow:
    kind: str
    id: str
    author: str
    recorded_by: str
    writer_utterance: str
    legacy: bool
    summary: str = ""


@dataclass
class AuditReport:
    writer_records: list[AuditRow] = field(default_factory=list)
    # writer_record labels on records the writer did not author: always a bug
    mislabelled: list[AuditRow] = field(default_factory=list)
    # decisions with no recording of the writer's own words
    decisions_without_utterance: list[AuditRow] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.mislabelled


def _row(kind: str, rec: Any, summary: str = "") -> AuditRow:
    return AuditRow(
        kind=kind,
        id=str(rec.id),
        author=rec.author,
        recorded_by=rec.recorded_by,
        writer_utterance=rec.writer_utterance,
        legacy=rec.legacy,
        summary=" ".join(summary.split())[:80],
    )


def audit(project: Project) -> AuditReport:
    report = AuditReport()
    cs = CommitmentsStore(project)

    records: list[tuple[str, Any, str]] = []
    records += [
        ("decision", d, d.text)
        for d in cs.decisions_state().values()
        if not d.revoked
    ]
    records += [
        ("reading", r, f"{r.cite_key}: {r.status}") for r in cs.reading_records()
    ]
    records += [
        ("objection" if a.kind == "objection" else "claim", a, a.summary_or_claim)
        for a in cs._anchors_state().values()
    ]
    records += [
        ("note", n, n.title) for n in KnowledgeStore(project).nodes_state().values()
    ]

    for kind, rec, summary in records:
        if rec.provenance.origin != Origin.WRITER_RECORD:
            continue
        row = _row(kind, rec, summary)
        report.writer_records.append(row)
        if rec.author != Author.WRITER:
            report.mislabelled.append(row)
        if kind == "decision" and not rec.writer_utterance.strip():
            report.decisions_without_utterance.append(row)
    return report


def format_audit(report: AuditReport) -> str:
    lines = [f"{len(report.writer_records)} record(s) labelled as the writer's own:"]
    for r in report.writer_records:
        who = f"author={r.author}"
        if r.recorded_by:
            who += f", recorded by {r.recorded_by}"
        if r.legacy:
            who += ", legacy (authorship assumed)"
        lines.append(f"  {r.kind} {r.id}: {who}")
        if r.writer_utterance:
            lines.append(f'      writer said: "{r.writer_utterance[:100]}"')
    if report.decisions_without_utterance:
        lines.append("")
        lines.append("Decisions with no recording of the writer's own words:")
        for r in report.decisions_without_utterance:
            tag = " (legacy)" if r.legacy else ""
            lines.append(f"  {r.id}{tag}: {r.summary}")
    if report.mislabelled:
        lines.append("")
        lines.append("PROBLEM: labelled as the writer's but not written by them:")
        for r in report.mislabelled:
            lines.append(f"  {r.kind} {r.id}: author={r.author}")
    return "\n".join(lines)
