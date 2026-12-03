"""Temporary test for the one-off candidate-status upgrade script."""

from __future__ import annotations

import importlib.util
import json
import sys

from rai.config import HARNESS_ROOT
from rai.memory import CommitmentsStore, ledger_problems


def load_script():
    spec = importlib.util.spec_from_file_location(
        "upgrade_candidate_statuses",
        HARNESS_ROOT / "scripts" / "upgrade-candidate-statuses.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_ledger(project):
    events = [
        {"entity": "candidate", "event": "propose", "id": "C1", "ref": "10.1/1"},
        {"entity": "candidate", "event": "propose", "id": "C2", "ref": "10.1/2"},
        {"entity": "candidate", "event": "decide", "id": "C2", "decision": "proposed"},
        {"entity": "candidate", "event": "propose", "id": "C3", "ref": "10.1/3"},
        {
            "entity": "candidate",
            "event": "decide",
            "id": "C3",
            "decision": "shortlisted",
        },
        {"entity": "candidate", "event": "propose", "id": "C4", "ref": "10.1/4"},
        {"entity": "candidate", "event": "decide", "id": "C4"},
    ]
    project.commitments_path.write_text(
        "".join(
            json.dumps({"ts": "2026-11-01T00:00:00+00:00", **event}) + "\n"
            for event in events
        ),
        encoding="utf-8",
    )


def test_upgrade_dry_run_and_real_run(project, capsys):
    write_ledger(project)
    before = project.commitments_path.read_text(encoding="utf-8")
    assert [c["id"] for c in CommitmentsStore(project).candidates()] == ["C3"]
    problems = ledger_problems(project)
    assert any("candidate C1" in p for p in problems)
    assert any("candidate C2" in p for p in problems)
    assert any("candidate C4" in p for p in problems)

    script = load_script()
    sys.argv = [
        "upgrade-candidate-statuses.py",
        "--project",
        str(project.root),
        "--dry-run",
    ]
    script.main()
    assert "C1: proposed -> maybe" in capsys.readouterr().out
    assert project.commitments_path.read_text(encoding="utf-8") == before

    sys.argv = ["upgrade-candidate-statuses.py", "--project", str(project.root)]
    script.main()
    after = project.commitments_path.read_text(encoding="utf-8")
    assert after.startswith(before)
    statuses = {c["id"]: c["status"] for c in CommitmentsStore(project).candidates()}
    assert statuses == {
        "C1": "maybe",
        "C2": "maybe",
        "C3": "shortlisted",
        "C4": "maybe",
    }
    added = after[len(before) :].splitlines()
    assert len(added) == 3
    assert all(json.loads(line)["recorded_by"] == "upgrade" for line in added)


def test_upgrade_can_target_one_candidate_and_is_idempotent(project):
    write_ledger(project)
    script = load_script()
    sys.argv = [
        "upgrade-candidate-statuses.py",
        "--project",
        str(project.root),
        "--to",
        "dismissed",
        "--only",
        "C1",
    ]
    script.main()
    statuses = {c["id"]: c["status"] for c in CommitmentsStore(project).candidates()}
    assert statuses == {"C1": "dismissed", "C3": "shortlisted"}
    after_first = project.commitments_path.read_text(encoding="utf-8")

    sys.argv = [
        "upgrade-candidate-statuses.py",
        "--project",
        str(project.root),
        "--only",
        "C1",
    ]
    script.main()
    assert project.commitments_path.read_text(encoding="utf-8") == after_first

    sys.argv = ["upgrade-candidate-statuses.py", "--project", str(project.root)]
    script.main()
    statuses = {c["id"]: c["status"] for c in CommitmentsStore(project).candidates()}
    assert statuses == {
        "C1": "dismissed",
        "C2": "maybe",
        "C3": "shortlisted",
        "C4": "maybe",
    }
    after_second = project.commitments_path.read_text(encoding="utf-8")
    sys.argv = ["upgrade-candidate-statuses.py", "--project", str(project.root)]
    script.main()
    assert project.commitments_path.read_text(encoding="utf-8") == after_second
