"""Does what the project has accumulated reach a fresh session?

Ten facts are written into the ledger of a scratch project, then a brand-new Peer
session is asked about each. Run it after any change that touches memory or the
briefing (`pytest tests/live/test_live_recall.py --live --agents --slow`) and read
the failures: each names a fact an agent could not get back.
"""

from __future__ import annotations

import pytest

from tests.recall_facts import seed

from .test_live_opencode import (  # noqa: F401 - fixtures used by name
    agent_run,
    session_project,
)

pytestmark = [pytest.mark.live, pytest.mark.agents, pytest.mark.slow]


@pytest.fixture(scope="module")
def facts(session_project):  # noqa: F811
    return seed(session_project)


@pytest.mark.parametrize("index", range(10))
def test_a_fresh_peer_session_recalls_the_fact(facts, agent_run, index):  # noqa: F811
    fact = facts[index]
    answer = agent_run("peer", fact.question).lower()
    missing = [needle for needle in fact.expect if needle not in answer]
    assert not missing, f"{fact.question!r} -> missing {missing}: {answer[-1500:]}"
