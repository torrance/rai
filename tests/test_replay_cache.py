"""Replaying a ledger is remembered until something changes."""

from __future__ import annotations

from rai.memory import CommitmentsStore
from rai.store import Store


def counting(monkeypatch, cls, name):
    calls = []
    real = getattr(cls, name)

    def wrapper(self, *args, **kwargs):
        calls.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(cls, name, wrapper)
    return calls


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
