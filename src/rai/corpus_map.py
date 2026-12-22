"""The corpus map: the shape of the project's library, built from card JSON."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from .cards import (
    card_json_path,
    format_questions,
    has_card,
    json_hash,
    open_questions,
    project_note_json_path,
    questions_digest_text,
    relevance_spec,
    relevance_spec_text,
    text_hash,
)
from .config import Project, model_identity, parse_ref, same_model
from .io_utils import read_json, write_json
from .llm import artefact_prompt_version, chat_json, load_prompt, map_model_calls
from .progress import (
    plural,
)
from .progress import (
    section as progress_section,
)
from .progress import (
    status as progress_status,
)
from .progress import (
    step as progress_step,
)
from .provenance import (
    CORPUS_MAP_PROVENANCE,
    EpistemicStatus,
    Origin,
    Provenance,
    VoiceOwner,
    pipeline_summary_provenance,
    render_xml_block,
)
from .search import search
from .store import Store, read_input_hashes

CORPUS_MAP_MODEL_CHANGED_REASON = "map model changed"

MEMBERS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"cite_key": {"type": "string"}, "stance": {"type": "string"}},
        "required": ["cite_key", "stance"],
    },
}
THEME_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "description": {"type": "string"},
        "members": MEMBERS,
    },
    "required": ["name", "description", "members"],
}
MAP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "themes": {"type": "array", "items": THEME_SCHEMA},
        "debates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "positions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "position": {"type": "string"},
                                "sources": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "where": {"type": "string"},
                            },
                            "required": ["position", "sources", "where"],
                        },
                    },
                },
                "required": ["question", "positions"],
            },
        },
        "coverage": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "rating": {"type": "string", "enum": ["strong", "thin", "none"]},
                    "sources": {"type": "array", "items": {"type": "string"}},
                    "note": {"type": "string"},
                },
                "required": ["question", "rating", "sources", "note"],
            },
        },
        "lineage": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "responds_to": {"type": "string"},
                    "how": {"type": "string"},
                },
                "required": ["source", "responds_to", "how"],
            },
        },
        "gaps": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    },
    "required": ["overview", "themes", "debates", "coverage", "gaps"],
}
SYNTHESIS_SCHEMA: dict[str, Any] = {
    **MAP_SCHEMA,
    "required": ["overview", "debates", "coverage", "gaps"],
}


def _cards(project: Project, store: Store) -> list[dict[str, Any]]:
    out = []
    for source in store.sources():
        if not has_card(source):
            continue  # the writer's own notes are not part of the literature
        c_path = card_json_path(project, source["cite_key"])
        card_data = read_json(c_path)
        if not card_data:
            continue
        n_path = project_note_json_path(project, source["cite_key"])
        note_data = read_json(n_path)
        out.append(
            {
                "cite_key": source["cite_key"],
                "source_key": source["key"],
                "source_id": source["id"],
                "card_data": card_data,
                "note_data": note_data,
            }
        )
    return out


def _hashes(
    cards: list[dict[str, Any]],
    questions: list[tuple[str, str]],
    project_text: str,
    embedding: str,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in cards:
        out[f"{c['cite_key']}:card"] = json_hash(c["card_data"])
        out[f"{c['cite_key']}:note"] = json_hash(c["note_data"])
    out["_questions"] = text_hash(questions_digest_text(questions))
    out["_project"] = text_hash(project_text)
    out["_embedding"] = text_hash(embedding)
    return out


def _embedding_key(project: Project) -> str:
    return (
        f"{parse_ref(project.models.embedding)}|{project.models.embedding_dims}|"
        f"{project.models.document_template}"
    )


def map_hashes(project: Project, store: Store) -> dict[str, str]:
    """Everything the corpus map's prompt is built from, for staleness checks."""
    cards = _cards(project, store)
    if not cards:
        return {}
    return _hashes(
        cards,
        open_questions(project),
        relevance_spec_text(project),
        _embedding_key(project),
    )


def corpus_map_stale_reasons(project: Project, store: Store) -> list[str]:
    """Why the corpus map no longer matches its cards, questions or project."""
    path = project.corpus_dir / "map.json"
    note = store.note(project.rel(path))
    current = map_hashes(project, store)
    if not current:
        return []
    if not path.exists():
        return ["no corpus map yet"]
    if note is None:
        return ["no corpus map build record"]
    recorded = read_input_hashes(note)
    reasons: list[str] = []
    if recorded != current:
        if recorded.get("_questions") != current.get("_questions"):
            reasons.append("open questions changed")
        if (
            recorded.get("_project") != current.get("_project")
            and "open questions changed" not in reasons
        ):
            reasons.append("project.md changed")
        card_keys = {key for key in current if key.endswith(":card")}
        if any(recorded.get(key) != current[key] for key in card_keys):
            reasons.append("cards changed")
        note_keys = {key for key in current if key.endswith(":note")}
        if any(recorded.get(key) != current[key] for key in note_keys):
            reasons.append("project notes changed")
        if recorded.get("_embedding") != current.get("_embedding"):
            reasons.append("embedding model changed")
        for key in recorded:
            if key in current or key == "_embedding":
                continue
            if key.endswith(":card"):
                reasons.append("cards changed")
            elif key.endswith(":note"):
                reasons.append("project notes changed")
            elif key == "_questions":
                reasons.append("open questions changed")
            elif key == "_project":
                reasons.append("project.md changed")
        if not reasons:
            reasons.append("inputs changed")
    if not same_model(note["model"], project.models.summarising):
        reasons.append(CORPUS_MAP_MODEL_CHANGED_REASON)
    if not store.note_prompt_current(project.rel(path), "corpus_map"):
        reasons.append("prompt version changed")
    return list(dict.fromkeys(reasons))


KIND_LABELS = {
    "book": ("book", "books"),
    "bookSection": ("book chapter", "book chapters"),
    "journalArticle": ("journal article", "journal articles"),
    "webpage": ("webpage", "webpages"),
    "thesis": ("thesis", "theses"),
    "report": ("report", "reports"),
}


def _inventory(store: Store) -> str:
    """A factual inventory line, independent of any model assessment."""
    rows = [row for row in store.sources() if has_card(row)]
    if not rows:
        return "No sources indexed."
    kinds: dict[str, int] = {}
    years: list[int] = []
    for row in rows:
        kind = (row["kind"] or "").strip() or "source"
        kinds[kind] = kinds.get(kind, 0) + 1
        match = re.search(r"\d{4}", str(row["year"] or ""))
        if match:
            years.append(int(match.group()))
    parts = []
    for kind, count in sorted(kinds.items(), key=lambda item: (-item[1], item[0])):
        singular, plural = KIND_LABELS.get(
            kind, (kind, kind if kind.endswith("s") else kind + "s")
        )
        parts.append(f"{count} {singular if count == 1 else plural}")
    span = f", published {min(years)}–{max(years)}" if years else ""
    count = len(rows)
    return f"{count} source{'s' if count != 1 else ''}: {', '.join(parts)}{span}."


def _thesis_vectors(store: Store, cards: list[dict]) -> np.ndarray:
    vectors = []
    for c in cards:
        row = store.conn.execute(
            "SELECT embedding FROM chunks WHERE source_id=? AND kind='card' "
            "ORDER BY id LIMIT 1",
            (c["source_id"],),
        ).fetchone()
        if row is None or not row["embedding"]:
            vectors.append(np.zeros(store.dims, dtype=np.float32))
        else:
            vectors.append(np.frombuffer(row["embedding"], dtype=np.float32))
    return np.stack(vectors)


def _groups(project: Project, store: Store, cards: list[dict]) -> list[dict]:
    """One group if the library is small, else clusters of similar sources."""
    groups: list[dict] = []
    rest = list(cards)
    if len(rest) <= project.limits.corpus_single_pass_cards:
        if rest:
            groups.append({"cards": rest})
        return groups
    from sklearn.cluster import AgglomerativeClustering

    n_clusters = max(2, math.ceil(len(rest) / 12))
    labels = AgglomerativeClustering(
        n_clusters=n_clusters, metric="cosine", linkage="average"
    ).fit_predict(_thesis_vectors(store, rest))
    for label in sorted(set(labels)):
        groups.append(
            {
                "cards": [
                    c for c, lab in zip(rest, labels, strict=True) if lab == label
                ],
            }
        )
    return groups


def _coverage_hits(store: Store, questions: list[tuple[str, str]]) -> str:
    lines = []
    # Hits in the writer's own notes say nothing about what the literature covers.
    own = {
        r["cite_key"]
        for r in store.conn.execute(
            "SELECT cite_key FROM sources WHERE role='writer_notes'"
        )
    }
    for qid, q in questions:
        keys: list[str] = []
        for kind in ("card", "text"):
            for hit in search(store, q, kind=kind, limit=6):
                if hit["cite_key"] not in keys and hit["cite_key"] not in own:
                    keys.append(hit["cite_key"])
        lines.append(f"{qid}: {q}\n  search hits: {', '.join(keys) or 'none'}")
    return "\n".join(lines)


def _format_card_payload(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "cite_key": c["cite_key"],
        "source_key": c["source_key"],
        "card": c["card_data"].get("card", c["card_data"]),
        "relevance": {
            "overall": c["note_data"].get("overall", ""),
            "questions": c["note_data"].get("relevance", []),
        },
    }


def _claims_and_interlocutors(c: dict[str, Any]) -> dict[str, Any]:
    inner = c["card_data"].get("card", c["card_data"])
    return {
        "cite_key": c["cite_key"],
        "thesis": inner.get("thesis", ""),
        "claims": inner.get("claims", []),
        "interlocutors": inner.get("interlocutors", []),
    }


def build_map(
    project: Project, say: Callable[[str], None] = print, rebuild: bool = False
) -> str:
    store = Store(project)
    try:
        store.check_embedding_model(
            project.models.embedding,
            project.models.embedding_dims,
            project.models.document_template,
        )
        cards = _cards(project, store)
        if not cards:
            raise RuntimeError("No cards yet. Run `rai cards` first.")
        single_pass = len(cards) <= project.limits.corpus_single_pass_cards
        if single_pass:
            progress_section(
                say,
                f"Building the corpus map from {plural(len(cards), 'card')} "
                "in one pass...",
            )
            groups: list[dict[str, Any]] = []
            total_steps = 1
        else:
            progress_section(
                say,
                f"Building the corpus map from {plural(len(cards), 'card')} "
                "(clustering themes)...",
            )
            progress_status(say, f"clustering {plural(len(cards), 'card')} into themes")
            groups = _groups(project, store, cards)
            total_steps = len(groups) + 1
            progress_status(
                say,
                f"building corpus map ({plural(len(groups), 'theme')} + synthesis)",
            )
        progress_status(say, "preparing corpus map inputs")
        questions = open_questions(project)
        project_text = relevance_spec(project)
        input_hashes = _hashes(
            cards, questions, relevance_spec_text(project), _embedding_key(project)
        )
        coverage_hits = _coverage_hits(store, questions) if questions else "(none)"
        question_text = format_questions(questions)
        spec_prov = Provenance(
            origin=Origin.PROJECT_SPEC,
            epistemic_status=EpistemicStatus.AUTHORITATIVE,
            voice=VoiceOwner.WRITER,
        )
        project_header = (
            render_xml_block(
                "writer_project_spec",
                project_text or "(project.md is empty)",
                provenance=spec_prov,
            )
            + "\n\nOpen questions, with the labels to use:\n"
            + (question_text or "(none)")
            + "\n\nSearch hits per question:\n"
            + coverage_hits
        )
        map_dir = project.corpus_dir
        map_dir.mkdir(parents=True, exist_ok=True)
        json_path = map_dir / "map.json"
        previous = read_json(json_path)
        map_note = store.note(project.rel(json_path))
        model_changed = bool(
            map_note is not None
            and not same_model(map_note["model"], project.models.summarising)
        )
        prompt_changed = not store.note_prompt_current(
            project.rel(json_path), "corpus_map"
        )
        theme_cache: dict[str, Any] = (
            {}
            if rebuild or model_changed or prompt_changed
            else previous.get("theme_cache", {})
        )

        cards_prov = pipeline_summary_provenance(stage="combining")
        if single_pass:
            progress_status(say, "summarising the corpus map in one pass")
            cards_json = json.dumps(
                [_format_card_payload(c) for c in cards], indent=2, ensure_ascii=False
            )
            result = chat_json(
                project,
                load_prompt("corpus_map"),
                project_header
                + "\n\n"
                + render_xml_block("source_cards", cards_json, provenance=cards_prov),
                MAP_SCHEMA,
                stage="summarising",
            )
            new_cache: dict[str, Any] = {}
        else:
            themes_by_idx: dict[int, Any] = {}
            new_cache = {}
            uncached: list[tuple[int, int, list[str], list[dict[str, Any]], str]] = []
            for idx, group in enumerate(groups):
                step_no = idx + 1
                ordered_cards = sorted(
                    group["cards"], key=lambda c: (c["cite_key"], c["source_key"])
                )
                keys = [c["cite_key"] for c in ordered_cards]
                payloads = [_format_card_payload(c) for c in ordered_cards]
                digest = json_hash(payloads)
                if digest in theme_cache:
                    cached_theme = theme_cache[digest]
                    themes_by_idx[idx] = cached_theme
                    new_cache[digest] = cached_theme
                    progress_step(
                        say,
                        step_no,
                        total_steps,
                        f"theme ({plural(len(keys), 'source')}): reused from cache",
                    )
                else:
                    uncached.append((idx, step_no, keys, payloads, digest))

            if uncached:
                theme_prompt = load_prompt("corpus_theme")
                for _, step_no, keys, _, _ in uncached:
                    progress_status(
                        say,
                        f"[{step_no}/{total_steps}] building corpus map theme "
                        f"({plural(len(keys), 'source')})",
                    )

                def run_one_theme(
                    item: tuple[int, int, list[str], list[dict[str, Any]], str],
                ) -> dict[str, Any]:
                    _, _, _, payloads, _ = item
                    return chat_json(
                        project,
                        theme_prompt,
                        render_xml_block(
                            "source_cards",
                            json.dumps(payloads, ensure_ascii=False),
                            provenance=cards_prov,
                        ),
                        THEME_SCHEMA,
                        stage="summarising",
                    )

                outcomes = map_model_calls(
                    project,
                    run_one_theme,
                    uncached,
                    workers=project.limits.unit_read_workers,
                    cancel_pending_on_error=True,
                )
                try:
                    for item_idx, outcome in outcomes:
                        if isinstance(outcome, Exception):
                            raise outcome
                        idx, step_no, keys, _, digest = uncached[item_idx]
                        themes_by_idx[idx] = outcome
                        new_cache[digest] = outcome
                        progress_step(
                            say,
                            step_no,
                            total_steps,
                            f"theme ({plural(len(keys), 'source')}): built",
                        )
                finally:
                    outcomes.close()

            themes = [themes_by_idx[i] for i in range(len(groups))]
            progress_status(
                say, "synthesising corpus map overview, debates, coverage and gaps"
            )
            summary_cards = [_claims_and_interlocutors(c) for c in cards]
            result = chat_json(
                project,
                load_prompt("corpus_map"),
                project_header
                + "\n\n"
                + render_xml_block(
                    "themes",
                    json.dumps(themes, ensure_ascii=False),
                    provenance=pipeline_summary_provenance(stage="corpus_theme"),
                )
                + "\n\n"
                + render_xml_block(
                    "claims_and_interlocutors",
                    json.dumps(summary_cards, ensure_ascii=False),
                    provenance=cards_prov,
                ),
                SYNTHESIS_SCHEMA,
                stage="summarising",
            )
            result["themes"] = themes

        inventory = _inventory(store)
        markdown = render_map(result, len(cards), inventory)
        (map_dir / "map.md").write_text(markdown, encoding="utf-8")
        write_json(
            json_path,
            {
                "inventory": inventory,
                "n_cards": len(cards),
                "overview": result.get("overview", ""),
                "themes": result.get("themes", []),
                "debates": result.get("debates", []),
                "coverage": result.get("coverage", []),
                "lineage": result.get("lineage", []),
                "gaps": result.get("gaps", []),
                "theme_cache": new_cache,
            },
        )
        if single_pass:
            progress_step(say, 1, 1, "corpus map built")
        else:
            progress_step(say, total_steps, total_steps, "synthesis: built")
        store.record_note(
            project.rel(json_path),
            "corpus_map",
            input_hashes,
            model_identity(project.models.summarising),
            artefact_prompt_version("corpus_map"),
        )
        return markdown
    finally:
        store.close()


def render_map(m: dict[str, Any], n_cards: int, inventory: str = "") -> str:
    parts = [
        f"# Corpus map\n\n{CORPUS_MAP_PROVENANCE}\n\n"
        "## What is in the library\n"
        + (inventory or f"{n_cards} source{'s' if n_cards != 1 else ''}.")
        + "\n\n## Coverage assessment\n"
        "Model's estimate of the library's contents, not a record of the writer's "
        "reading: " + m.get("overview", "")
    ]

    def cell(text: Any) -> str:
        return str(text).replace("|", "/")

    rows = "\n".join(
        f"| {cell(c['question'])} | {cell(c['rating'])} | "
        f"{cell(', '.join(c['sources']))} | {cell(c['note'])} |"
        for c in m.get("coverage", [])
    )
    parts.append(
        "### Coverage by question\n| Question | Coverage | Sources | Note |\n"
        "| --- | --- | --- | --- |\n" + rows
    )

    themes = []
    for t in m.get("themes", []):
        members = "\n".join(f"- {x['cite_key']}: {x['stance']}" for x in t["members"])
        themes.append(f"### {t['name']}\n{t['description']}\n\n{members}")
    parts.append("## Themes\n" + ("\n\n".join(themes) or "(none)"))
    debates = []
    for d in m.get("debates", []):
        positions = "\n".join(
            f"- {p['position']} ({', '.join(p['sources'])}; {p['where']})"
            for p in d["positions"]
        )
        debates.append(f"### {d['question']}\n{positions}")
    parts.append("## Debates\n" + ("\n\n".join(debates) or "(none found)"))
    lineage = "\n".join(
        f"- {x['source']} responds to {x['responds_to']}: {x['how']}"
        for x in m.get("lineage", [])
    )
    parts.append("## Lineage\n" + (lineage or "(none recorded)"))
    gaps = "\n".join(f"- {g}" for g in m.get("gaps", []))
    parts.append("## Gaps\n" + (gaps or "- (none noted)"))
    return "\n\n".join(parts) + "\n"
