"""Ten facts a project accumulates, and the questions that ask for them back.

Used two ways. Offline, to check that every fact is reachable from what a fresh
agent is given (the briefing, or a `read_notes` view it is told about). Live, to
ask a real Peer session the questions and check its answers: the measure of
whether accumulated memory actually reaches a new session.
"""

from __future__ import annotations

from dataclasses import dataclass

from rai.brief import build_brief
from rai.config import Project
from rai.memory import CommitmentsStore, KnowledgeStore, sync_knowledge_index


@dataclass
class Fact:
    question: str
    expect: tuple[str, ...]  # every one must appear (case-insensitively)
    via: tuple[str, ...]  # "brief", or a read_notes view that holds the fact


def seed(project: Project) -> list[Fact]:
    cs = CommitmentsStore(project)
    ks = KnowledgeStore(project)
    project.project_md.write_text(
        "# Riders\n\n## Thesis\nPlatform work is less free than it looks.\n\n"
        "## Open questions\n- [q-autonomy] How free are riders?\n"
        "- [q-pay] How is pay set?\n"
    )
    (project.drafts_dir / "ch2.md").write_text(
        "# Chapter 2\n\nThe survey is from 1958.\n\nA second paragraph.\n"
    )

    cs.record_decision(
        "Drop the Weber comparison from chapter 2",
        writer_utterance="Let's drop the Weber comparison from chapter 2.",
        agent="peer",
    )
    cs.record_decision(
        "Keep the Marx material in chapter 3",
        writer_utterance="Keep the Marx material in chapter 3.",
        agent="peer",
    )
    cs.raise_objections(
        "drafts/ch2.md",
        [
            {"paras": "1", "summary": "The survey in paragraph 1 is from 1958"},
            {"paras": "2", "summary": "The second paragraph has no evidence"},
        ],
        agent="critic",
    )
    cs.resolve_objection(
        "O1",
        "dismissed",
        "fine, don't raise it again",
        writer_utterance="O1 is fine, don't raise it again",
        agent="critic",
    )
    cs.resolve_objection(
        "O2",
        "will_address",
        "I'll fix it later",
        writer_utterance="I'll fix O2 later",
        agent="critic",
    )
    ks.create_node(
        title="Autonomy is rationed",
        abstract="Platforms ration autonomy through ratings.",
        author="writer",
        writer_utterance="I think autonomy is something platforms ration out",
        confirmed_by_writer=True,
        links={"questions": ["q-autonomy"]},
    )
    ks.create_node(
        title="Deactivation as discipline",
        abstract="Deactivation without appeal is the central disciplinary tool.",
        kind="tension",
        links={"questions": ["q-autonomy"]},
        author="peer",
        recorded_by="peer",
    )
    ks.record_episode(
        "We worked on chapter 2 and the Weber question.",
        [{"text": "Weber fits chapter 3 better", "author": "agent"}],
        "Redraft the opening of chapter 2 without Weber.",
        agent="peer",
        title="Weber and chapter two",
    )
    cs.add_candidate(
        {
            "url_or_doi": "10.1000/rooms",
            "title": "Rooms Without Doors",
            "verdict": "read in full: the best account of deactivation",
        },
        status="shortlisted",
        writer_utterance="C1 looks good",
        agent="peer",
    )
    cs.set_reading_status("smith2020", "read", "chapter 3 only")
    try:
        sync_knowledge_index(project)
    except Exception:  # noqa: BLE001 - the index is rebuilt on demand
        pass
    build_brief(project)

    return [
        Fact(
            "What did we decide about the Weber comparison? Answer from the "
            "project's records.",
            ("weber", "chapter 2"),
            ("brief", "decisions"),
        ),
        Fact(
            "Which material did I decide to keep in chapter 3?",
            ("marx",),
            ("brief", "decisions"),
        ),
        Fact(
            "What was decided about objection O1?",
            ("dismissed",),
            ("objections",),
        ),
        Fact(
            "Which objection did I say I would address later? Give its id.",
            ("o2",),
            ("brief", "objections"),
        ),
        Fact(
            "Which note records my own idea about autonomy? Give its id.",
            ("k1",),
            ("brief", "notes"),
        ),
        Fact(
            "Which working note is about deactivation? Give its id.",
            ("k2",),
            ("brief", "notes"),
        ),
        Fact(
            "Where did we leave off in the last session?",
            ("chapter 2", "weber"),
            ("brief", "sessions"),
        ),
        Fact(
            "Which candidate did I shortlist, and what is it called?",
            ("c1", "rooms without doors"),
            ("candidates",),
        ),
        Fact(
            "Have I read smith2020, according to my reading log?",
            ("read",),
            ("reading",),
        ),
        Fact(
            "What are the ids of my open questions?",
            ("q-autonomy", "q-pay"),
            ("brief",),
        ),
    ]
