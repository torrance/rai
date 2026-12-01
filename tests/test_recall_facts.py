"""Every seeded fact must be reachable from what a fresh agent is given."""

from __future__ import annotations

import pytest

from rai.brief import build_brief
from rai.notes import read_notes

from .recall_facts import seed


def reachable(project, via):
    parts = []
    for view in via:
        parts.append(
            build_brief(project) if view == "brief" else read_notes(project, view)
        )
    return "\n".join(parts).lower()


def test_ten_facts_are_seeded_with_questions(project, fake_ollama):
    facts = seed(project)
    assert len(facts) == 10
    assert all(f.question and f.expect and f.via for f in facts)


@pytest.mark.parametrize("index", range(10))
def test_each_fact_can_be_found_from_the_briefing_or_a_view_it_names(
    project, fake_ollama, index
):
    fact = seed(project)[index]
    text = reachable(project, fact.via)
    for needle in fact.expect:
        assert needle in text, (fact.question, needle, fact.via)
