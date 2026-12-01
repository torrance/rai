"""Replaying a ledger is remembered until something changes."""

from __future__ import annotations

from rai.brief import build_brief
from rai.ingest import ingest_local
from rai.memory import CommitmentsStore, KnowledgeStore
from rai.store import Store

from .conftest import SAMPLE


def counting(monkeypatch, cls, name):
    calls = []
    real = getattr(cls, name)

    def wrapper(self, *args, **kwargs):
        calls.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(cls, name, wrapper)
    return calls


def test_the_ledger_is_replayed_once_until_it_changes(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="a.")
    calls = counting(monkeypatch, KnowledgeStore, "_compute_nodes_state")
    for _ in range(5):
        assert list(ks.nodes_state()) == ["K1"]
        assert ks.node("K1").title == "One"
    assert len(calls) == 1

    ks.create_node(title="Two", abstract="b.")  # an append changes the file
    assert list(ks.nodes_state()) == ["K1", "K2"]
    assert len(calls) == 2
    ks.revise_node("K1", title="One, revised")
    assert ks.node("K1").title == "One, revised"
    assert len(calls) == 3


def test_a_cached_replay_equals_a_fresh_one(project, fake_ollama):
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="a.", body="Body.", kind="tension")
    ks.create_node(title="Two", abstract="b.")
    ks.revise_node("K2", body="Revised body.")
    ks.consolidate_nodes(["K1", "K2"], title="Merged", abstract="m.")
    cached = ks.nodes_state()
    again = ks.nodes_state()
    fresh = ks._compute_nodes_state()
    assert {k: v.model_dump() for k, v in cached.items()} == {
        k: v.model_dump() for k, v in fresh.items()
    }
    assert list(cached) == list(again) == ["K1", "K2", "K3"]


def test_a_change_to_the_library_is_seen_without_a_change_to_the_ledger(
    project, fake_ollama
):
    (project.sources_local_dir / "riders.md").write_text(SAMPLE)
    (project.sources_local_dir / "riders.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: writer2024\n"
    )
    ingest_local(project, say=lambda _: None)
    ks = KnowledgeStore(project)
    ks.create_node(title="Cites", abstract="a.", sources=["writer2024"])
    assert ks.node("K1").sources == ["writer2024"]
    # A cite-key rename in the library is resolved when notes are read.
    store = Store(project)
    store.conn.execute("UPDATE sources SET cite_key='writer2024new'")
    store.conn.commit()
    store.close()
    assert ks.node("K1").sources == ["writer2024new"]


def test_callers_cannot_poison_what_is_remembered(project, fake_ollama):
    ks = KnowledgeStore(project)
    ks.create_node(title="One", abstract="a.")
    ks.create_node(title="Two", abstract="b.")
    ks.nodes_state().pop("K1")  # a caller tidying its own copy
    assert list(ks.nodes_state()) == ["K1", "K2"]

    cs = CommitmentsStore(project)
    cs.record_decision("A decision", writer_utterance="a decision")
    events = cs._events()
    events.append({"entity": "decision", "event": "decide", "id": "D99"})
    assert [e.get("id") for e in cs._events()] == ["D1"]
    assert list(cs.decisions_state()) == ["D1"]


def test_anchors_are_remembered_too(project, monkeypatch):
    (project.drafts_dir / "a.md").write_text("# A\n\nText.\n")
    cs = CommitmentsStore(project)
    cs.raise_objections("drafts/a.md", [{"paras": "1", "summary": "weak"}])
    calls = counting(monkeypatch, CommitmentsStore, "_compute_anchors_state")
    for _ in range(4):
        assert list(cs._anchors_state()) == ["O1"]
    assert len(calls) == 1
    cs.resolve_objection("O1", "dismissed", "fine")
    assert cs._anchors_state()["O1"].status == "dismissed"
    assert len(calls) == 2


def test_building_the_briefing_replays_each_ledger_once(
    project, fake_ollama, monkeypatch
):
    ks = KnowledgeStore(project)
    for i in range(30):
        ks.create_node(title=f"Note {i}", abstract="gist.")
    ks.record_episode("d", [], "l")
    cs = CommitmentsStore(project)
    (project.drafts_dir / "a.md").write_text("# A\n\nText.\n")
    cs.raise_objections("drafts/a.md", [{"paras": "1", "summary": "weak"}])
    Store(project).close()  # the library database exists by the time of a briefing
    nodes = counting(monkeypatch, KnowledgeStore, "_compute_nodes_state")
    anchors = counting(monkeypatch, CommitmentsStore, "_compute_anchors_state")
    build_brief(project)
    # Compiling the briefing asks for notes and objections in many places; the
    # memory-folder render and the briefing itself replay each ledger at most once.
    assert len(nodes) <= 1 and len(anchors) <= 1


def test_opening_the_database_does_not_dirty_it(project):
    import os

    Store(project).close()
    db = project.db_path
    before = [
        (p.stat().st_mtime_ns, p.stat().st_size)
        for p in (db, db.with_name(db.name + "-wal"))
        if p.exists()
    ]
    for _ in range(3):
        Store(project).close()
    after = [
        (p.stat().st_mtime_ns, p.stat().st_size)
        for p in (db, db.with_name(db.name + "-wal"))
        if p.exists()
    ]
    assert before == after, os.listdir(db.parent)
