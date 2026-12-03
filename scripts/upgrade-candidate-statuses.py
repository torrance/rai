"""One-off: give candidates recorded as 'proposed' a status under the new scheme.

Run once in the working project, then delete this file:
    uv run python scripts/upgrade-candidate-statuses.py --project PATH
        [--to maybe|dismissed] [--only C3,C7] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rai.candidates import render_reading_list
from rai.config import load_project
from rai.memory import (
    CANDIDATE_DECISIONS,
    Author,
    _append_jsonl,
    _stamp,
    ledger_lock,
)


def old_statuses(path: Path) -> dict[str, str]:
    status: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("entity") != "candidate":
            continue
        if e.get("event") == "propose":
            status[e["id"]] = "proposed"
        elif e.get("event") == "decide" and e["id"] in status:
            status[e["id"]] = str(e.get("decision") or "")
    return status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path.cwd())
    ap.add_argument("--to", choices=("maybe", "dismissed"), default="maybe")
    ap.add_argument("--only", default="", help="comma-separated C ids (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    project = load_project(args.project)
    path = project.commitments_path
    only = {c.strip().upper() for c in args.only.split(",") if c.strip()}
    with ledger_lock(path):
        statuses = old_statuses(path)
        todo = [
            cid
            for cid, status in statuses.items()
            if status not in CANDIDATE_DECISIONS and (not only or cid in only)
        ]
        for cid in todo:
            print(f"{cid}: {statuses[cid] or 'proposed'} -> {args.to}")
        if args.dry_run or not todo:
            return
        for cid in todo:
            # _append_jsonl adds the "ts" field, exactly as the store's own writes do.
            _append_jsonl(
                path,
                {
                    "entity": "candidate",
                    "event": "decide",
                    "id": cid,
                    "decision": args.to,
                    "note": "one-off upgrade: unreviewed proposal",
                    **_stamp(
                        Author.WRITER.value,
                        recorded_by="upgrade",
                        writer_utterance=(
                            "Upgrade: keep my unreviewed proposals as " + args.to
                        ),
                        confirmed_by_writer=True,
                    ),
                },
            )
    render_reading_list(project)
    print(f"Upgraded {len(todo)} candidate(s); reading list re-rendered.")


if __name__ == "__main__":
    main()
