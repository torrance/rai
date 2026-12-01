"""Recover a session that ended without `/wrap` from its transcript.

The summary is drafted by the summarising model and recorded as a pipeline
episode, never as the writer's. Anything that looks like a commitment is put to
the writer as a question (a pending `ask_writer` proposal) with their own words
quoted verbatim; this module never records a decision.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Project
from .llm import chat_json, load_prompt
from .memory import KnowledgeStore
from .tending import stage_questions

WRITER_ROLES = {"user", "writer", "human"}
MAX_TRANSCRIPT_CHARS = 60000

RECOVER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "discussed": {"type": "string"},
        "understandings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "author": {"type": "string", "enum": ["writer", "agent"]},
                    # Required for a writer's idea: their own words, verbatim.
                    "quote": {"type": "string"},
                },
                "required": ["text", "author"],
            },
        },
        "left_off": {"type": "string"},
        "possible_commitments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"quote": {"type": "string"}, "turn": {"type": "string"}},
                "required": ["quote", "turn"],
            },
        },
    },
    "required": ["discussed", "understandings", "left_off", "possible_commitments"],
}


@dataclass
class Turn:
    n: int
    who: str  # "writer" | "agent"
    text: str


def exported_session_id(path: Path) -> str:
    """The session id inside an `opencode session export` dump, else ""."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    info = data.get("info") if isinstance(data, dict) else None
    return str(info.get("id") or "") if isinstance(info, dict) else ""


def load_transcript(path: Path) -> list[Turn]:
    """Read a transcript: a JSON list (or {"messages": [...]}), JSON lines of
    {"role": ..., "text" | "content": ...}, or an `opencode session export` dump
    (an object with `info` and `messages`). `user`/`writer` turns are the writer's;
    everything else is the agent's."""
    raw = path.read_text(encoding="utf-8").strip()
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(data, dict) and "info" in data and "messages" in data:
        # An `opencode session export` dump.
        from .opencode_sessions import export_turns

        return export_turns(data)
    if isinstance(data, dict):
        data = data.get("messages", [])
    turns: list[Turn] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        content = item.get("text", item.get("content", ""))
        if isinstance(content, list):  # content blocks
            content = " ".join(
                str(b.get("text", "")) for b in content if isinstance(b, dict)
            )
        text = str(content or "").strip()
        if not text:
            continue
        role = str(item.get("role", "")).strip().lower()
        turns.append(
            Turn(len(turns) + 1, "writer" if role in WRITER_ROLES else "agent", text)
        )
    return turns


def _flat(text: str) -> str:
    return " ".join(text.casefold().split())


def _render(turns: list[Turn]) -> str:
    lines = [f"[T{t.n} {t.who}] {t.text}" for t in turns]
    text = "\n\n".join(lines)
    if len(text) > MAX_TRANSCRIPT_CHARS:  # keep the most recent part
        text = "(earlier turns omitted)\n\n" + text[-MAX_TRANSCRIPT_CHARS:]
    return text


def recover_session(
    project: Project, turns: list[Turn], *, session: str = ""
) -> dict[str, Any]:
    if not any(t.who == "writer" for t in turns):
        return {"ok": False, "error": "The transcript has no turns from the writer."}
    draft = chat_json(
        project,
        load_prompt("wrap_recover"),
        _render(turns),
        RECOVER_SCHEMA,
        think=True,
        stage="summarising",
    )
    writer_text = _flat("\n".join(t.text for t in turns if t.who == "writer"))
    quotes: list[str] = []
    dropped = 0
    for item in draft.get("possible_commitments", []) or []:
        quote = str(item.get("quote", "")).strip()
        # Only words the writer actually wrote may be put back to them as theirs.
        if quote and _flat(quote) in writer_text:
            if quote not in quotes:
                quotes.append(quote)
        else:
            dropped += 1
    # An idea is the writer's only if the model can point to their own words for
    # it. Otherwise the attribution is a guess, and is recorded as unknown.
    understandings: list[dict[str, str]] = []
    downgraded = 0
    for u in draft.get("understandings", []) or []:
        author = str(u.get("author", "")).strip().lower()
        if author == "writer":
            quote = str(u.get("quote", "")).strip()
            if not quote or _flat(quote) not in writer_text:
                author, downgraded = "unknown", downgraded + 1
        understandings.append({"text": str(u.get("text", "")), "author": author})
    result = KnowledgeStore(project).record_episode(
        str(draft.get("discussed", "")),
        understandings,
        str(draft.get("left_off", "")),
        title=re.sub(r"\s+", " ", str(draft.get("title", ""))).strip(),
        session=session,
        author="pipeline",
        recorded_by="wrap_recover",
    )
    if not result.get("ok"):
        return result
    questions = [
        f'In a session that ended without /wrap you said: "{q}". '
        "Should I record that as a decision, or as something you have read?"
        for q in quotes
    ]
    staged = stage_questions(project, questions, episode_id=str(result["id"]))
    result.update(
        questions=staged,
        dropped_commitments=dropped,
        downgraded_understandings=downgraded,
    )
    return result
