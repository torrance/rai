"""Provenance audit: is everything labelled as the writer's really theirs?

Provenance labels are derived from who authored a record, so "labelled as the
writer's but not written by them" cannot happen by construction. The failures
that can still happen are about evidence and integrity, and those are what this
checks:

- a record in the writer's name with none of their words behind it;
- the writer's decisions on candidates and dispositions of objections, which are
  listed with the rest;
- where each recorded decision or status was said in the conversation history.

A record in the writer's name with none of their words makes `rai audit` exit
non-zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Project
from .memory import CommitmentsStore
from .provenance import Author, Origin


@dataclass
class AuditRow:
    kind: str
    id: str
    author: str
    recorded_by: str
    writer_utterance: str
    summary: str = ""
    detail: str = ""
    said_in: str = ""


@dataclass
class AuditReport:
    writer_records: list[AuditRow] = field(default_factory=list)
    # labelled as the writer's but authored by someone else (cannot happen by
    # construction; kept as a guard against a future change)
    mislabelled: list[AuditRow] = field(default_factory=list)
    # writer-authored records with none of the writer's words (FAILS)
    missing_utterance: list[AuditRow] = field(default_factory=list)
    # candidate decisions and objection dispositions recorded without a quote:
    # listed, not failures
    unquoted: list[AuditRow] = field(default_factory=list)
    # lines of a ledger that could not be read: records may be missing (FAILS)
    ledger_problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.mislabelled or self.missing_utterance or self.ledger_problems)


def _row(kind: str, rec: Any, summary: str = "", detail: str = "") -> AuditRow:
    return AuditRow(
        kind=kind,
        id=str(getattr(rec, "id", None) or getattr(rec, "source_key", "")),
        author=rec.author,
        recorded_by=rec.recorded_by,
        writer_utterance=rec.writer_utterance,
        summary=" ".join(summary.split())[:80],
        detail=detail,
    )


def audit(project: Project) -> AuditReport:
    from .memory import ledger_problems

    report = AuditReport()
    report.ledger_problems = ledger_problems(project)
    cs = CommitmentsStore(project)

    records: list[tuple[str, Any, str]] = []
    records += [
        ("decision", d, d.text) for d in cs.decisions_state().values() if not d.revoked
    ]
    records += [
        ("reading", r, f"{r.cite_key}: {r.status}") for r in cs.reading_records()
    ]
    records += [
        ("objection", a, a.summary_or_claim)
        for a in cs._anchors_state().values()
        if a.kind == "objection"
    ]

    # An objection is the Critic's; what the writer made of it is theirs.
    for a in cs._anchors_state().values():
        if a.kind != "objection" or a.disposition_provenance is None:
            continue
        if a.disposition_provenance.origin != Origin.WRITER_RECORD:
            continue
        row = AuditRow(
            kind="objection disposition",
            id=a.id,
            author=a.disposition_author,
            recorded_by=a.disposition_recorded_by,
            writer_utterance=a.disposition_utterance,
            summary=" ".join(f"{a.status}: {a.summary_or_claim}".split())[:80],
        )
        report.writer_records.append(row)
        if row.author != Author.WRITER:
            report.mislabelled.append(row)
        if not a.disposition_utterance.strip():
            report.unquoted.append(row)

    for kind, rec, summary in records:
        if rec.provenance.origin != Origin.WRITER_RECORD:
            continue
        row = _row(kind, rec, summary)
        report.writer_records.append(row)
        if rec.author != Author.WRITER:
            report.mislabelled.append(row)
        if kind == "decision" and not rec.writer_utterance.strip():
            report.missing_utterance.append(row)

    # The writer's decisions on candidates are theirs too, and are not in the
    # lists above: show them, and say which carry no quote.
    for c in cs.candidates():
        prov = c.get("decision_provenance")
        if not prov or prov.get("origin") != Origin.WRITER_RECORD.value:
            continue
        quote = str(c.get("decision_utterance") or "")
        row = AuditRow(
            kind="candidate decision",
            id=str(c["id"]),
            author=str(c.get("decision_author") or ""),
            recorded_by=str(c.get("decision_recorded_by") or ""),
            writer_utterance=quote,
            summary=f"{c['status']}: {str(c.get('title', ''))[:60]}",
        )
        report.writer_records.append(row)
        if row.author != Author.WRITER:
            report.mislabelled.append(row)
        if not quote.strip():
            report.unquoted.append(row)

    from .history_index import links_for

    links = links_for(project)
    for row in report.writer_records:
        record_id = f"reading:{row.id}" if row.kind == "reading" else row.id
        row.said_in = links.get(record_id, "")

    return report


def format_audit(report: AuditReport) -> str:
    lines = [f"{len(report.writer_records)} record(s) labelled as the writer's own:"]
    for r in report.writer_records:
        who = f"author={r.author}"
        if r.recorded_by:
            who += f", recorded by {r.recorded_by}"
        lines.append(f"  {r.kind} {r.id}: {who}")
        if r.writer_utterance:
            lines.append(f'      writer said: "{r.writer_utterance[:100]}"')
        if r.said_in:
            lines.append(f"      said in {r.said_in}")

    def section(title: str, rows: list[AuditRow]) -> None:
        if not rows:
            return
        lines.extend(["", title])
        for r in rows:
            extra = f" - {r.detail}" if r.detail else ""
            lines.append(f"  {r.kind} {r.id}: {r.summary}{extra}")

    if report.ledger_problems:
        lines.extend(
            [
                "",
                "PROBLEM: ledger problems (unreadable lines or invalid records):",
            ]
        )
        lines += [f"  {problem}" for problem in report.ledger_problems]
    section(
        "PROBLEM: in the writer's name with none of their words behind it:",
        report.missing_utterance,
    )
    section(
        "PROBLEM: labelled as the writer's but not written by them:",
        report.mislabelled,
    )
    section(
        "Recorded without a quote of the writer's words (candidate decisions, "
        "objection dispositions):",
        report.unquoted,
    )
    return "\n".join(lines)
