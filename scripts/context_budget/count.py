"""Count context-cost metrics from an OpenCode session export.

Usage: python count.py <export.json> [--first-question]

Prints one JSON object: recorded model/variant, model calls (assistant
messages), total cost, tool calls/result chars per tool (result chars are
the lengths of the text parts OpenCode delivered for each tool call), and
the deep_read subset. With --first-question, counting stops before the
second writer message (for validating against a multi-question session
export).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_export(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    start = raw.find("{")
    if start < 0:
        raise ValueError("no JSON object in export")
    return json.loads(raw[start:])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument(
        "--first-question",
        action="store_true",
        help="stop before the second writer message",
    )
    args = parser.parse_args(argv)

    data = load_export(args.export)
    messages = data.get("messages") or []
    per_tool: dict[str, dict[str, int]] = {}
    variants: set[str] = set()
    assistant_model: dict | None = None
    model_calls = 0
    cost = 0.0
    writer_messages = 0
    for message in messages:
        if message.get("type") == "user":
            writer_messages += 1
            if args.first_question and writer_messages > 1:
                break
            continue
        if message.get("type") != "assistant":
            continue
        model_calls += 1
        cost += float(message.get("cost") or 0)
        model = message.get("model") or {}
        if assistant_model is None and model:
            assistant_model = model
        if model.get("variant"):
            variants.add(str(model["variant"]))
        for item in message.get("content") or []:
            if item.get("type") != "tool":
                continue
            name = str(item.get("name") or "?")
            state = item.get("state") or {}
            chars = sum(
                len(part.get("text") or "")
                for part in state.get("content") or []
                if part.get("type") == "text"
            )
            entry = per_tool.setdefault(name, {"calls": 0, "chars": 0})
            entry["calls"] += 1
            entry["chars"] += chars

    deep_read = per_tool.get("rai_deep_read", {"calls": 0, "chars": 0})
    result = {
        # Standalone exports may omit info.model; assistant messages carry it.
        "model": data.get("info", {}).get("model") or assistant_model,
        "assistant_variants": sorted(variants),
        "model_calls": model_calls,
        "cost": round(cost, 6),
        "tool_calls": sum(v["calls"] for v in per_tool.values()),
        "tool_chars": sum(v["chars"] for v in per_tool.values()),
        "deep_read_calls": deep_read["calls"],
        "deep_read_chars": deep_read["chars"],
        "per_tool": dict(sorted(per_tool.items())),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
