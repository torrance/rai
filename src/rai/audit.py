"""Provenance audit: is everything labelled as the writer's really theirs?

Provenance labels are derived from who authored a record, so "labelled as the
writer's but not written by them" cannot happen by construction. The failures
that can still happen are about evidence and integrity, and those are what this
checks:

- a record in the writer's name with none of their words behind it;
- a note of the writer's whose text was changed by someone else;
- ideas attributed to the writer by something other than an agent in the
  conversation (a model recovering a session);
- the writer's decisions on candidates, which are listed with the rest.

Problems in the first two classes make `rai audit` exit non-zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Project
from .memory import CommitmentsStore, KnowledgeNode, KnowledgeStore
from .provenance import Author, Origin

AGENT_AUTHORS = {Author.PEER.value, Author.CRITIC.value, Author.AGENT.value}


@dataclass
class AuditRow:
    kind: str
    id: str
    author: str
    recorded_by: str
    writer_utterance: str
    legacy: bool
    summary: str = ""
    detail: str = ""


@dataclass
class AuditReport:
    writer_records: list[AuditRow] = field(default_factory=list)
    # labelled as the writer's but authored by someone else (cannot happen by
    # construction; kept as a guard against a future change)
    mislabelled: list[AuditRow] = field(default_factory=list)
    # writer-authored notes and decisions with none of the writer's words (FAILS)
    missing_utterance: list[AuditRow] = field(default_factory=list)
    # writer-authored notes whose text was changed by someone else (FAILS)
    altered_writer_notes: list[AuditRow] = field(default_factory=list)
    # decisions from before authorship was tracked, and candidate decisions made
    # without a quote: listed, not failures
    unquoted: list[AuditRow] = field(default_factory=list)
    # writer notes an agent has added to, openly (fine; listed)
    added_to: list[AuditRow] = field(default_factory=list)
    # ideas attributed to the writer by a model recovering a session
    model_attributed: list[AuditRow] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (
            self.mislabelled or self.missing_utterance or self.altered_writer_notes
        )

    # Kept for callers of the earlier report.
    @property
    def decisions_without_utterance(self) -> list[AuditRow]:
        return [r for r in self.unquoted if r.kind == "decision"]


def _row(kind: str, rec: Any, summary: str = "", detail: str = "") -> AuditRow:
    return AuditRow(
        kind=kind,
        id=str(rec.id),
        author=rec.author,
        recorded_by=rec.recorded_by,
        writer_utterance=rec.writer_utterance,
        legacy=rec.legacy,
        summary=" ".join(summary.split())[:80],
        detail=detail,
    )


def _writers_last_text(events: list[dict[str, Any]], node_id: str) -> dict[str, str]:
    """Title, abstract and body as of the writer's last own version of a note."""
    last: dict[str, str] = {}
    for e in events:
        if str(e.get("id", "")).upper() != node_id:
            continue
        if e.get("event") not in {"create", "revise"}:
            continue
        if e.get("author") == Author.WRITER and e.get("confirmed_by_writer"):
            last = {
                "title": str(e.get("title", "")).strip(),
                "abstract": str(e.get("abstract", "")).strip(),
                "body": str(e.get("body", "")).strip(),
            }
    return last


def _check_writer_note(
    report: AuditReport, node: KnowledgeNode, events: list[dict[str, Any]]
) -> None:
    mine = _writers_last_text(events, node.id)
    if not mine:
        return
    if node.title != mine["title"] or node.abstract != mine["abstract"]:
        what = "title or abstract"
    elif not node.body.startswith(mine["body"]):
        what = "body"
    elif node.body != mine["body"]:
        report.added_to.append(
            _row(
                "note",
                node,
                node.title,
                f"added to by {', '.join(node.contributors) or node.recorded_by}",
            )
        )
        return
    else:
        return
    report.altered_writer_notes.append(
        _row("note", node, node.title, f"{what} no longer as the writer left it")
    )


def audit(project: Project) -> AuditReport:
    report = AuditReport()
    cs = CommitmentsStore(project)
    ks = KnowledgeStore(project)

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
    nodes = list(ks.nodes_state().values())
    records += [("note", n, n.title) for n in nodes]

    # An objection is the Critic's; what the writer made of it is theirs.
    for a in cs._anchors_state().values():
        if a.kind != "objection" or a.disposition_provenance is None:
            continue
        row = AuditRow(
            kind="objection disposition",
            id=a.id,
            author="writer",
            recorded_by=a.disposition_recorded_by,
            writer_utterance=a.disposition_utterance,
            legacy=a.legacy,
            summary=" ".join(f"{a.status}: {a.summary_or_claim}".split())[:80],
        )
        report.writer_records.append(row)
        if not a.disposition_utterance.strip():
            report.unquoted.append(row)

    for kind, rec, summary in records:
        if rec.provenance.origin != Origin.WRITER_RECORD:
            continue
        row = _row(kind, rec, summary)
        report.writer_records.append(row)
        if rec.author != Author.WRITER:
            report.mislabelled.append(row)
        if kind in {"decision", "note"} and not rec.writer_utterance.strip():
            # A decision from before authorship was tracked cannot have one.
            (report.unquoted if rec.legacy else report.missing_utterance).append(row)

    # The writer's decisions on candidates are theirs too, and are not in the
    # lists above: show them, and say which carry no quote.
    for c in cs.candidates():
        if not c.get("decision_provenance"):
            continue
        quote = str(c.get("decision_utterance") or "")
        row = AuditRow(
            kind="candidate decision",
            id=str(c["id"]),
            author="writer",
            recorded_by=str(c.get("decision_recorded_by") or ""),
            writer_utterance=quote,
            legacy=False,
            summary=f"{c['status']}: {str(c.get('title', ''))[:60]}",
        )
        report.writer_records.append(row)
        if not quote.strip():
            report.unquoted.append(row)

    events = ks._events()
    for node in nodes:
        if node.author == Author.WRITER and node.lifecycle.value == "active":
            _check_writer_note(report, node, events)

    for node in nodes:
        episode = node.episode or {}
        wrote = [
            t
            for t, who in zip(
                episode.get("understandings") or [],
                episode.get("understanding_authors") or [],
                strict=False,
            )
            if who == "writer"
        ]
        if wrote and node.author not in AGENT_AUTHORS:
            report.model_attributed.append(
                _row(
                    "episode",
                    node,
                    node.title,
                    f"{len(wrote)} understanding(s) attributed to the writer by "
                    f"{node.recorded_by or node.author}",
                )
            )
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

    def section(title: str, rows: list[AuditRow]) -> None:
        if not rows:
            return
        lines.extend(["", title])
        for r in rows:
            tag = " (legacy)" if r.legacy else ""
            extra = f" - {r.detail}" if r.detail else ""
            lines.append(f"  {r.kind} {r.id}{tag}: {r.summary}{extra}")

    section(
        "PROBLEM: in the writer's name with none of their words behind it:",
        report.missing_utterance,
    )
    section(
        "PROBLEM: the writer's own note, changed by someone else:",
        report.altered_writer_notes,
    )
    section(
        "PROBLEM: labelled as the writer's but not written by them:",
        report.mislabelled,
    )
    section(
        "Recorded without a quote of the writer's words (older decisions, or "
        "candidate decisions):",
        report.unquoted,
    )
    section("The writer's notes that agents have added to (openly):", report.added_to)
    section(
        "Ideas attributed to the writer by a model recovering a session; check them:",
        report.model_attributed,
    )
    return "\n".join(lines)
