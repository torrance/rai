"""Deterministic pairings already evidenced by the project."""

from __future__ import annotations

from rai import ledger
from rai.notes import read_notes
from rai.pairings import build_pairings, pairings
from rai.store import Store


def _sources(project, keys=("alpha", "beta", "gamma")):
    store = Store(project)
    for key in keys:
        store.conn.execute(
            "INSERT INTO sources(key, title, cite_key) VALUES(?,?,?)",
            (f"local:{key}", key.title(), key),
        )
    store.conn.commit()
    store.close()


def _claim(
    project,
    claim_id="c1",
    chapter="reading-notes",
    para=2,
    claim="A claim",
    cited="@alpha, p. 1; @gamma, p. 2",
    active=1,
):
    store = Store(project)
    store.conn.execute(
        "INSERT INTO claims(id, chapter, para, claim, type, cited, active) "
        "VALUES(?,?,?,?, 'argument', ?, ?)",
        (claim_id, chapter, para, claim, cited, active),
    )
    store.conn.commit()
    store.close()


def _report(project, text, name="connections.md"):
    path = project.reports_dir / "research" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_pairings_count_notes_claims_and_reports(project):
    _sources(project)
    ledger.create_note(
        project,
        "First pairing",
        "A gist.",
        body="SECRET NOTE BODY",
        sources=["alpha", "beta", "missing"],
    )
    ledger.create_note(
        project,
        "Second pairing",
        "A gist.",
        sources=["alpha", "beta", "gamma"],
    )
    removed = ledger.create_note(
        project, "Deleted pairing", "A gist.", sources=["alpha", "beta"]
    )
    ledger.delete_note(project, removed["id"])
    # Two claims in one paragraph must count once, and an inactive claim none.
    _claim(project, claim_id="c1", claim="First claim")
    _claim(project, claim_id="c2", claim="Second claim")
    _claim(project, claim_id="c3", cited="@beta, p. 1; @gamma, p. 2", active=0)
    _report(
        project,
        "Two texts meet: [@alpha, p. 1] and [@beta, p. 2].\n\n"
        "## Sources read\n\n"
        "- [@alpha, p. 1]\n"
        "- [@beta, p. 2]\n"
        "- [@gamma, p. 3]\n",
    )

    items = pairings(project)
    found = {(pair.a, pair.b): pair for pair in items}
    assert set(found) == {
        ("alpha", "beta"),
        ("alpha", "gamma"),
        ("beta", "gamma"),
    }
    assert found[("alpha", "beta")].count == 3
    assert found[("alpha", "gamma")].count == 2
    assert found[("beta", "gamma")].count == 1
    assert any(
        context.startswith("reading-notes para 2")
        for context in found[("alpha", "gamma")].contexts
    )
    assert len(found[("alpha", "beta")].contexts) <= 3
    assert len(set(found[("alpha", "beta")].contexts)) == len(
        found[("alpha", "beta")].contexts
    )
    assert "SECRET NOTE BODY" not in read_notes(project, "pairings")


def test_bibliography_lists_do_not_create_pairings(project):
    _sources(project)
    _report(
        project,
        "## Sources read\n\n"
        "- [@alpha, p. 1]\n"
        "- [@beta, p. 2]\n\n"
        "## Analysis\n\n"
        "A real connection: [@alpha, p. 1] and [@beta, p. 2].\n\n"
        "Sources read for this report: [@alpha], [@beta], [@gamma].\n",
    )
    items = pairings(project)
    assert [(pair.a, pair.b, pair.count) for pair in items] == [("alpha", "beta", 1)]
    assert "Sources read" not in items[0].contexts[0]


def test_bare_citations_and_evidence_only_keys_are_recognised(project):
    _sources(project)
    _report(project, "See @alpha. Also @beta.\n")
    ledger.create_note(
        project,
        "Evidence only",
        "A gist.",
        sources=["alpha"],
        evidence=[{"cite_key": "beta", "location": "p. 4"}],
    )
    items = pairings(project)
    assert {(pair.a, pair.b) for pair in items} == {("alpha", "beta")}


def test_generated_reading_list_is_ignored(project):
    _sources(project)
    _report(
        project,
        "Two texts meet: [@alpha] and [@beta].\n",
        name="reading-list.md",
    )
    assert pairings(project) == []


def test_limit_semantics_and_truncation(project):
    _sources(project, keys=("alpha", "beta", "gamma", "delta"))
    ledger.create_note(
        project,
        "Everything",
        "A gist.",
        sources=["alpha", "beta", "gamma", "delta"],
    )
    assert len(pairings(project, limit=1)) == 1
    assert len(pairings(project, limit=0)) == 6
    assert len(pairings(project, limit=-1)) == 6
    assert len(pairings(project, limit=1000)) == 6
    text = read_notes(project, "pairings", limit=1)
    assert "more; read_notes" in text


def test_a_read_only_view_does_not_create_the_index(project):
    assert not project.db_path.exists()
    assert pairings(project) == []
    assert not project.db_path.exists()
    assert "No sources indexed yet" in read_notes(project, "pairings")


def test_sources_without_pairings_report_the_empty_state(project):
    _sources(project, keys=("alpha",))
    assert build_pairings(project) == []
    assert "No source pairings are evidenced yet" in read_notes(project, "pairings")
