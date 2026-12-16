"""Source cards: canonical JSON records plus one-way rendered Markdown views.

Pipeline: divide into units -> read each unit in full (structured JSON) ->
check every location and quote -> combine -> relate to the project's open
questions -> index card sections for search.

Canonical state lives in ``.rai/cards/<cite_key>.json`` and
``.rai/sources/<cite_key>.json``. The companion ``.md`` files are strictly
one-way rendered views for human inspection; internal pipelines never parse
generated Markdown back into data.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from .chunk import embedding_text, make_units, marked_text
from .config import Project, model_identity, same_model
from .embed import embed_texts
from .llm import (
    artefact_prompt_version,
    chat_json,
    load_prompt,
    map_model_calls,
    prompt_current,
)
from .output import MAX_TOOL_OUTPUT_BYTES, clip_tool_text
from .provenance import (
    EpistemicStatus,
    Origin,
    Provenance,
    VoiceOwner,
    pipeline_summary_provenance,
    primary_excerpt_provenance,
    render_xml_block,
)
from .search import resolve_location, resolve_location_parts
from .store import (
    Store,
    authors_list,
    held_without_text,
    is_metadata_only,
    now,
    read_input_hashes,
)
from .verify import verify_quote

UNIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "evidence": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": ["claim", "evidence", "location"],
            },
        },
        "concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "term": {"type": "string"},
                    "definition": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": ["term", "definition", "location"],
            },
        },
        "passages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "what": {"type": "string"},
                    "why": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["location", "what", "why"],
            },
        },
        "interlocutors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "who": {"type": "string"},
                    "relation": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": ["who", "relation", "location"],
            },
        },
        "limits": {"type": "array", "items": {"type": "string"}},
        # Optional: what a humanities reader wants to know about how a text
        # argues, and terms it keeps in another language.
        "method": {"type": "string"},
        "framework": {"type": "string"},
        "original_terms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "term": {"type": "string"},
                    "gloss": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": ["term", "gloss", "location"],
            },
        },
    },
    "required": ["summary", "claims", "concepts", "passages", "interlocutors"],
}

COMBINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thesis": {"type": "string"},
        "structure": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "part": {"type": "string"},
                    "locations": {"type": "string"},
                    "argument": {"type": "string"},
                },
                "required": ["part", "locations", "argument"],
            },
        },
        "concepts": UNIT_SCHEMA["properties"]["concepts"],
        "claims": UNIT_SCHEMA["properties"]["claims"],
        "passages": UNIT_SCHEMA["properties"]["passages"],
        "interlocutors": UNIT_SCHEMA["properties"]["interlocutors"],
        "limits": {"type": "array", "items": {"type": "string"}},
        "method": {"type": "string"},
        "framework": {"type": "string"},
        "original_terms": UNIT_SCHEMA["properties"]["original_terms"],
    },
    "required": ["thesis", "structure", "concepts", "claims", "passages"],
}

RELEVANCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "relevance": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "role": {
                        "type": "string",
                        "enum": [
                            "central",
                            "supports",
                            "complicates",
                            "contradicts",
                            "background",
                        ],
                    },
                    "note": {"type": "string"},
                    "read": {"type": "string"},
                },
                "required": ["question", "role", "note", "read"],
            },
        },
        "overall": {"type": "string"},
    },
    "required": ["relevance", "overall"],
}

FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n?", re.DOTALL)


def text_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def json_hash(data: Any) -> str:
    return text_hash(json.dumps(data, sort_keys=True, ensure_ascii=False))


def write_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.write_text(raw, encoding="utf-8")
    return raw


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        return {}


def card_model_signature(project: Project) -> str:
    """Both stages that shape a card; a change in either makes it stale."""
    return (
        f"reading={model_identity(project.models.reading)} "
        f"+ summarising={model_identity(project.models.summarising)}"
    )


def read_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    if not path.exists():
        return {}, ""
    text = path.read_text(encoding="utf-8")
    match = FRONTMATTER.match(text)
    if not match:
        return {}, text
    return yaml.safe_load(match.group(1)) or {}, text[match.end() :]


def write_with_frontmatter(path: Path, meta: dict[str, Any], body: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    head = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    text = f"---\n{head}\n---\n{body.strip()}\n"
    path.write_text(text, encoding="utf-8")
    return text


LIST_ITEM = re.compile(r"^(?:[-*+]|\d+[.)])\s+(.*)$")


def _open_question_items(project: Project) -> list[str]:
    """Top-level list items under the 'Open questions' heading of project.md."""
    if not project.project_md.exists():
        return []
    text = project.project_md.read_text(encoding="utf-8")
    match = re.search(
        r"^#+\s*Open questions\s*$(.*?)(?=^#+\s|\Z)",
        text,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return []
    questions: list[str] = []
    current: list[str] | None = None
    base_indent: int | None = None
    for raw in match.group(1).splitlines():
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        item = LIST_ITEM.match(raw.strip())
        if current is None:
            if item is None:
                continue
            base_indent = indent
            current = [item.group(1).strip()]
            continue
        if item is not None and indent <= (base_indent or 0):
            questions.append(" ".join(current))
            current = [item.group(1).strip()]
            base_indent = min(base_indent or indent, indent)
            continue
        if item is not None or indent > (base_indent or 0):
            current.append(item.group(1).strip() if item else raw.strip())
            continue
        break
    if current is not None:
        questions.append(" ".join(current))
    return [q for q in questions if q]


# The parts of project.md that decide how a source bears on the project. The
# outline, say, does not: fixing a typo there should not re-run relevance for the
# whole library.
RELEVANCE_SECTIONS = ("Thesis", "Reader", "Open questions", "Scope notes")


def _section_body(text: str, heading: str) -> str:
    match = re.search(
        rf"^#+\s*{re.escape(heading)}\s*$(.*?)(?=^#+\s|\Z)",
        text,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


def relevance_spec(project: Project) -> str:
    """What the relevance and corpus-map prompts are shown of project.md.

    The thesis, reader, open questions and scope notes. A project.md with none
    of those headings is shown whole.
    """
    text = project.project_text.strip()
    parts = [
        f"## {heading}\n{body}"
        for heading in RELEVANCE_SECTIONS
        if (body := _section_body(text, heading))
    ]
    return "\n\n".join(parts) if parts else text


def relevance_spec_text(project: Project) -> str:
    """The spec with whitespace collapsed: what staleness hashes cover."""
    return " ".join(relevance_spec(project).split())


QUESTION_TAG = re.compile(r"^\[([a-z][a-z0-9-]{1,40})\]\s*")
# A tag that looks like a position (`q3`) would be indistinguishable from the
# positional id Q3, and a link to it would silently mean whatever is third.
POSITIONAL_LOOKING = re.compile(r"q\d+")


def open_questions(project: Project) -> list[tuple[str, str]]:
    """The open questions as ``(id, text)``.

    A question may start with a tag in square brackets, as in
    ``- [q-autonomy] How far does ...``: the tag is its id and survives
    reordering. An untagged question's id is its position, ``Q3``, which
    changes when questions are inserted above it.
    """
    out: list[tuple[str, str]] = []
    for position, raw in enumerate(_open_question_items(project), start=1):
        tag = QUESTION_TAG.match(raw)
        if tag and POSITIONAL_LOOKING.fullmatch(tag.group(1)):
            # Not accepted as a name: the question keeps its position.
            out.append((f"Q{position}", raw[tag.end() :].strip()))
        elif tag:
            out.append((tag.group(1), raw[tag.end() :].strip()))
        else:
            out.append((f"Q{position}", raw))
    return out


def ignored_question_tags(project: Project) -> list[str]:
    """Tags on open questions that look like positions and so are not used."""
    found = []
    for raw in _open_question_items(project):
        tag = QUESTION_TAG.match(raw)
        if tag and POSITIONAL_LOOKING.fullmatch(tag.group(1)):
            found.append(tag.group(1))
    return found


def open_question_texts(project: Project) -> list[str]:
    return [text for _, text in open_questions(project)]


def format_questions(questions: list[tuple[str, str]]) -> str:
    """The questions as the models see them, one ``id: text`` per line."""
    return "\n".join(f"{qid}: {text}" for qid, text in questions)


def questions_digest_text(questions: list[tuple[str, str]]) -> str:
    """What the questions hash covers: the ids as well as the texts, since the
    models are shown both."""
    return format_questions(questions)


def card_path(project: Project, cite_key: str) -> Path:
    return project.cards_dir / f"{cite_key}.md"


def card_json_path(project: Project, cite_key: str) -> Path:
    return project.cards_dir / f"{cite_key}.json"


def project_note_path(project: Project, cite_key: str) -> Path:
    return project.sources_notes_dir / f"{cite_key}.md"


def project_note_json_path(project: Project, cite_key: str) -> Path:
    return project.sources_notes_dir / f"{cite_key}.json"


def read_card_data(project: Project, cite_key: str) -> dict[str, Any]:
    return read_json(card_json_path(project, cite_key))


def read_project_note_data(project: Project, cite_key: str) -> dict[str, Any]:
    return read_json(project_note_json_path(project, cite_key))


# Checks ----------------------------------------------------------------------
def _location_ok(
    store: Store, source_id: int, loc: str, unit: dict | None = None
) -> bool:
    parts = resolve_location_parts(store, source_id, loc)
    if parts is not None:
        if unit is None:
            return True
        return any(
            not (last < unit["first_block"] or first > unit["last_block"])
            for first, last in parts
        )
    span = resolve_location(store, source_id, loc)
    if span is None:
        return False
    if unit is None:
        return True
    first, last = span
    return not (last < unit["first_block"] or first > unit["last_block"])


# Entries that carry a location, which must resolve to a real place in the text.
CHECKED_FIELDS = ("claims", "concepts", "passages", "interlocutors", "original_terms")


def _entry_count(output: dict[str, Any]) -> int:
    return sum(len(output.get(field, [])) for field in CHECKED_FIELDS)


def _check_entries(
    store: Store, source_id: int, output: dict[str, Any], unit: dict | None = None
) -> tuple[int, int]:
    ok = dropped = 0
    for field in CHECKED_FIELDS:
        kept = []
        for entry in output.get(field, []):
            if _location_ok(store, source_id, entry.get("location", ""), unit):
                ok += 1
                kept.append(entry)
            else:
                dropped += 1
        output[field] = kept
    return ok, dropped


def _check_passage_quotes(store: Store, source_id: int, output: dict[str, Any]) -> int:
    dropped = 0
    kept = []
    for passage in output.get("passages", []):
        quote = (passage.get("quote") or "").strip()
        if not quote:
            kept.append(passage)
            continue
        result = verify_quote(store, source_id, quote, passage["location"])
        if result["status"] == "exact":
            kept.append(passage)
        elif result["status"] == "near" and result.get("actual_wording"):
            passage["quote"] = result["actual_wording"]
            kept.append(passage)
        else:
            dropped += 1
    output["passages"] = kept
    return dropped


def _check_structure(store: Store, source_id: int, card: dict[str, Any]) -> int:
    dropped = 0
    kept = []
    for row in card.get("structure", []):
        if _location_ok(store, source_id, row.get("locations", "")):
            kept.append(row)
        else:
            dropped += 1
    card["structure"] = kept
    return dropped


def check_unit(
    store: Store, source_id: int, unit: dict, output: dict[str, Any]
) -> tuple[dict[str, Any], int, int]:
    """Drop entries with impossible locations; verify or drop quotes."""
    ok, dropped = _check_entries(store, source_id, output, unit)
    dropped += _check_passage_quotes(store, source_id, output)
    return output, ok, dropped


def check_combined_card(
    store: Store, source_id: int, card: dict[str, Any]
) -> tuple[dict[str, Any], int, int, int]:
    """Re-check the model's combined card, which can reintroduce bad entries."""
    ok, dropped = _check_entries(store, source_id, card)
    structure_dropped = _check_structure(store, source_id, card)
    dropped += _check_passage_quotes(store, source_id, card)
    return card, ok, dropped, structure_dropped


# Rendering -------------------------------------------------------------------
def _bullets(items: list[dict], fmt: Callable[[dict], str]) -> str:
    return "\n".join(f"- {fmt(i)}" for i in items) or "- (none recorded)"


def render_card(source: Any, card: dict[str, Any]) -> str:
    def cell(text: Any) -> str:
        return str(text).replace("|", "/")

    rows = (
        "\n".join(
            f"| {cell(s['part'])} | {cell(s['locations'])} | {cell(s['argument'])} |"
            for s in card.get("structure", [])
        )
        or "| (none recorded) | | |"
    )

    def passage(p: dict) -> str:
        quote = f' Quote: "{p["quote"]}"' if p.get("quote") else ""
        return f"{p['location']}: {p['what']} Why it matters: {p['why']}.{quote}"

    approach = "\n".join(
        f"- {label}: {card[key].strip()}"
        for label, key in (("Method", "method"), ("Framework", "framework"))
        if str(card.get(key, "")).strip()
    )
    terms = card.get("original_terms") or []
    extras = []
    if approach:
        extras.append("## Approach\n" + approach)
    if terms:
        extras.append(
            "## Terms in the original language\n"
            + _bullets(
                terms, lambda t: f"**{t['term']}**: {t['gloss']} ({t['location']})"
            )
        )
    return "\n\n".join(
        [
            f"# {source['title']}",
            f"## Thesis\n{card.get('thesis', '').strip()}",
            *extras,
            "## Structure\n| Part | Locations | What it argues |\n| --- | --- | --- |\n"
            + rows,
            "## Key concepts\n"
            + _bullets(
                card.get("concepts", []),
                lambda c: f"**{c['term']}**: {c['definition']} ({c['location']})",
            ),
            "## Main claims and evidence\n"
            + _bullets(
                card.get("claims", []),
                lambda c: f"{c['claim']} Evidence: {c['evidence']} ({c['location']})",
            ),
            "## Notable passages\n" + _bullets(card.get("passages", []), passage),
            "## Interlocutors\n"
            + _bullets(
                card.get("interlocutors", []),
                lambda i: f"{i['who']}: {i['relation']} ({i['location']})",
            ),
            "## Limits\n"
            + ("\n".join(f"- {x}" for x in card.get("limits", [])) or "- (none noted)"),
        ]
    )


def render_project_note(note_data: dict[str, Any]) -> str:
    overall = str(note_data.get("overall", "")).strip()
    relevance = note_data.get("relevance") or []
    if relevance or overall:
        lines = [f"## Relevance\n{overall}".strip()]
        if lines[0] == "## Relevance" and relevance:
            lines = ["## Relevance"]
        for r in relevance:
            lines.append(
                f"- {r['question']} ({r['role']}): {r['note']} Read: {r['read']}"
            )
        rel_block = "\n".join(lines)
    else:
        rel_block = "## Relevance\nproject.md has no 'Open questions' section yet."

    uses = note_data.get("cited_in_drafts")
    if uses is None:
        cited = "- (run rai manuscript to fill this in)"
    elif not uses:
        cited = "- Not cited yet"
    else:
        cited = "\n".join(f"- {f}: {n} time(s)" for f, n in sorted(uses.items()))
    return f"{rel_block}\n\n## Cited in drafts\n{cited}"


# Pipeline --------------------------------------------------------------------
def raw_role(source: Any) -> str:
    return str(source["role"] or "")


def has_card(source: Any) -> bool:
    """Whether a source gets a card and a project note.

    The writer's own notes do not: they are not literature, and a card would
    summarise them with the secondary-literature prompt and count them towards
    what the library covers. Metadata-only sources have no text to read, so they
    get no card either.
    """
    return raw_role(source) != "writer_notes" and not is_metadata_only(source)


def no_card_message(cite_key: str, source: Any = None) -> str:
    if source is not None and is_metadata_only(source):
        return (
            f"{held_without_text(cite_key)}, so it has no card. Its bibliographic "
            "record, the writer's Zotero notes and their reading status are "
            "available; its contents are not."
        )
    return (
        f"{cite_key} is the writer's own writing, so it gets no card; "
        "search_passages and read_location read it directly."
    )


def remove_card(project: Project, store: Store, source: Any) -> bool:
    """Delete everything generated about a source that should have no card.

    The card and project note (and their previous versions), the card's chunks in
    search, and the build records. The source's own text and its annotations are
    untouched. Returns whether anything was removed.
    """
    key = source["cite_key"]
    card_json = card_json_path(project, key)
    note_json = project_note_json_path(project, key)
    card_md = card_path(project, key)
    note_md = project_note_path(project, key)
    files = [
        card_md,
        card_md.with_suffix(".prev.md"),
        card_json,
        card_json.with_suffix(".prev.json"),
        note_md,
        note_json,
    ]
    had_files = any(p.exists() for p in files)
    for path in files:
        path.unlink(missing_ok=True)
    had_chunks = bool(
        store.conn.execute(
            "SELECT 1 FROM chunks WHERE source_id=? AND kind='card' LIMIT 1",
            (source["id"],),
        ).fetchone()
    )
    store.remove_card_chunks(source["id"])
    store.forget_notes([project.rel(card_json), project.rel(note_json)])
    return had_files or had_chunks


def remove_cards_without_a_card(project: Project, store: Store) -> list[str]:
    """Clear cards for sources that no longer qualify: writer notes, no text.

    A changed file is re-ingested and loses its card with it, but one that has
    not changed keeps its card, its search chunks and its build records.
    """
    removed = []
    for source in store.sources():
        if not has_card(source) and remove_card(project, store, source):
            removed.append(source["cite_key"])
    return removed


def card_role(source: Any) -> str:
    """How a source is read: `primary`, `theory` or (for everything else,
    including the writer's own notes) `secondary`."""
    try:
        role = str(source["role"] or "")
    except (KeyError, IndexError, TypeError):
        role = ""
    return role if role in {"primary", "theory"} else "secondary"


def card_prompt_kinds(source: Any) -> tuple[str, str]:
    """The (unit, card) artefact kinds whose prompts a source's card is built from."""
    if card_role(source) == "primary":
        return "unit_primary", "card_primary"
    return "unit", "card"


THEORY_NOTE = "Weight concepts over claims; record definitions precisely."


def unit_cache_version(unit_kind: str, role: str) -> str:
    """The version stamped on a unit reading. A theory text is read with an extra
    instruction, so its readings must not be reused for a differently-read source
    (or the other way round)."""
    return artefact_prompt_version(unit_kind) + ("+theory" if role == "theory" else "")


def unit_cache_valid(stored: str | None, unit_kind: str, role: str) -> bool:
    if stored is None:
        return False
    theory = stored.endswith("+theory")
    base = stored[: -len("+theory")] if theory else stored
    return theory == (role == "theory") and prompt_current(base, unit_kind)


def _source_header(source: Any) -> str:
    authors = ", ".join(authors_list(source)) or "unknown author"
    return f"{source['title']} by {authors} ({source['year'] or 'n.d.'})"


COMBINE_BATCH_UNITS = 25


def _compact(value: Any) -> Any:
    """Drop empty values from JSON sent to the combiner; keep every real entry."""
    if isinstance(value, dict):
        return {
            key: compact
            for key, item in value.items()
            if (compact := _compact(item)) not in ("", [], {}, None)
        }
    if isinstance(value, list):
        return [_compact(item) for item in value]
    return value


def _combine_units(
    project: Project,
    source: Any,
    outputs: list[dict[str, Any]],
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Combine unit readings, batching very long books to bound the payload."""
    header = f"Source: {_source_header(source)}"
    card: dict[str, Any] | None = None
    batches = [
        outputs[start : start + COMBINE_BATCH_UNITS]
        for start in range(0, len(outputs), COMBINE_BATCH_UNITS)
    ] or [[]]
    if len(batches) > 1:
        say(f"  combining {len(outputs)} unit readings in {len(batches)} batches")
    for n, batch in enumerate(batches, start=1):
        payload = json.dumps(_compact(batch), ensure_ascii=False)
        if card is None:
            comb_user = f"{header}\n\n" + render_xml_block(
                "unit_readings",
                payload,
                provenance=pipeline_summary_provenance(stage="reading"),
            )
            card = chat_json(
                project,
                load_prompt("card_combine"),
                comb_user,
                COMBINE_SCHEMA,
                stage="summarising",
            )
            continue
        say(f"    merging batch {n}/{len(batches)}")
        merge_user = (
            f"{header}\n\n"
            + render_xml_block(
                "existing_card",
                json.dumps(_compact(card), ensure_ascii=False),
                provenance=pipeline_summary_provenance(stage="combining"),
            )
            + "\n\nFurther unit readings (JSON):\n"
            + render_xml_block(
                "unit_readings",
                payload,
                provenance=pipeline_summary_provenance(stage="reading"),
            )
            + "\n\nReturn the merged card."
        )
        card = chat_json(
            project,
            load_prompt("card_merge"),
            merge_user,
            COMBINE_SCHEMA,
            stage="summarising",
        )
    return card or {}


def _read_unit(
    project: Project, system: str, user: str
) -> tuple[dict[str, Any], float]:
    """Read one unit and return its output and the model's share of the time.

    This is the only part of a unit read that runs in a worker thread. It
    touches no database connection and no mutable module state.
    """
    started = time.monotonic()
    output = chat_json(project, system, user, UNIT_SCHEMA, stage="reading")
    return output, time.monotonic() - started


def build_card(
    project: Project,
    store: Store,
    source: Any,
    say: Callable[[str], None] = print,
    reuse_units: bool = True,
) -> Path:
    if not has_card(source):
        raise ValueError(no_card_message(str(source["cite_key"]), source))
    store.check_embedding_model(
        project.models.embedding,
        project.models.embedding_dims,
        project.models.document_template,
    )
    blocks = store.blocks(source["id"])
    units = make_units(
        blocks,
        project.limits.unit_min_tokens,
        project.limits.unit_max_tokens,
        project.limits.single_unit_tokens,
    )
    role = card_role(source)
    unit_kind, card_kind = card_prompt_kinds(source)
    system_unit = load_prompt(
        "card_unit_primary" if unit_kind == "unit_primary" else "card_unit"
    )
    outputs_by_unit: dict[int, dict[str, Any]] = {}
    checked = dropped_total = 0
    jobs: list[tuple[int, dict[str, Any], str]] = []
    for n, unit in enumerate(units):
        cached = store.conn.execute(
            "SELECT * FROM units WHERE source_id=? AND unit_no=?", (source["id"], n)
        ).fetchone()
        if (
            reuse_units
            and cached
            and unit_cache_valid(cached["prompt_version"], unit_kind, role)
            and same_model(cached["model"], project.models.reading)
            and cached["first_block"] == unit["first_block"]
            and cached["last_block"] == unit["last_block"]
        ):
            cached_output = json.loads(cached["output_json"])
            outputs_by_unit[n] = cached_output
            checked += _entry_count(cached_output)
            continue
        user = (
            f"Source: {_source_header(source)}\n"
            f"Unit {n + 1} of {len(units)}: {unit['title']} ({unit['loc_label']})\n"
            + (f"{THEORY_NOTE}\n" if role == "theory" else "")
            + "\n"
            + render_xml_block(
                "primary_source_unit",
                marked_text(unit["blocks"]),
                provenance=primary_excerpt_provenance(
                    source_key=source["key"], verified=True
                ),
                loc=unit["loc_label"],
            )
        )
        jobs.append((n, unit, user))

    if jobs:
        workers = min(len(jobs), max(1, project.limits.unit_read_workers))
        if len(jobs) > 1:
            say(f"  reading {len(jobs)} units, up to {workers} at once")
        for n, unit, _user in jobs:
            say(
                f"  reading unit {n + 1}/{len(units)}: "
                f"{unit['title']} ({unit['loc_label']})"
            )

        def _store_unit(
            n: int,
            unit: dict[str, Any],
            output: dict[str, Any],
            model_elapsed: float,
        ) -> None:
            nonlocal checked, dropped_total
            # Only the model call runs in a worker. The SQLite connection,
            # check_unit, and cache writes stay on this thread.
            check_started = time.monotonic()
            output, ok, dropped = check_unit(store, source["id"], unit, output)
            check_elapsed = time.monotonic() - check_started
            checked += ok
            dropped_total += dropped
            output["_unit"] = {"title": unit["title"], "loc": unit["loc_label"]}
            outputs_by_unit[n] = output
            store.conn.execute(
                "INSERT OR REPLACE INTO units"
                "(source_id, unit_no, first_block, last_block, title, output_json, "
                "prompt_version, model) VALUES(?,?,?,?,?,?,?,?)",
                (
                    source["id"],
                    n,
                    unit["first_block"],
                    unit["last_block"],
                    unit["title"],
                    json.dumps(output),
                    unit_cache_version(unit_kind, role),
                    model_identity(project.models.reading),
                ),
            )
            store.conn.commit()
            total_elapsed = model_elapsed + check_elapsed
            say(
                f"    unit {n + 1}/{len(units)}: {ok} locations verified, "
                f"{dropped} dropped ({total_elapsed:.1f}s model+check: "
                f"model {model_elapsed:.1f}s, check {check_elapsed:.2f}s)"
            )

        failure: BaseException | None = None

        def read_job(job: tuple[int, dict[str, Any], str]) -> Any:
            return _read_unit(project, system_unit, job[2])

        for index, outcome in map_model_calls(
            project,
            read_job,
            jobs,
            workers=workers,
            cancel_pending_on_error=True,
        ):
            n, unit, _user = jobs[index]
            if isinstance(outcome, Exception):
                if failure is None:
                    outcome.add_note(
                        f"while reading unit {n + 1}/{len(units)} ({unit['title']})"
                    )
                    failure = outcome
                continue
            try:
                _store_unit(n, unit, *outcome)
            except Exception as exc:
                if failure is None:
                    failure = exc
        if failure is not None:
            raise failure

    outputs = [outputs_by_unit[n] for n in range(len(units))]
    store.conn.execute(
        "DELETE FROM units WHERE source_id=? AND unit_no>=?", (source["id"], len(units))
    )

    say("  combining")
    combined = _combine_units(project, source, outputs, say=say)
    combined, ok, dropped, structure_dropped = check_combined_card(
        store, source["id"], combined
    )
    checked += ok
    dropped_total += dropped
    checks = f"{checked} locations ok, {dropped_total} entries or quotes dropped"
    if structure_dropped:
        rows = "row" if structure_dropped == 1 else "rows"
        checks += f", {structure_dropped} structure {rows} dropped"

    json_file = card_json_path(project, source["cite_key"])
    md_file = card_path(project, source["cite_key"])
    if md_file.exists():
        md_file.with_suffix(".prev.md").write_text(
            md_file.read_text(encoding="utf-8"), encoding="utf-8"
        )
    if json_file.exists():
        json_file.with_suffix(".prev.json").write_text(
            json_file.read_text(encoding="utf-8"), encoding="utf-8"
        )

    meta = {
        "source_key": source["key"],
        "cite_key": source["cite_key"],
        "title": source["title"],
        "authors": authors_list(source),
        "year": source["year"],
        "kind": source["kind"],
        "source_hash": "sha256:" + (source["file_sha256"] or "")[:16],
        "model": card_model_signature(project),
        "prompt_version": artefact_prompt_version(card_kind),
        "role": role,
        "generated": now()[:10],
        "checks": checks,
    }
    card_record = {**meta, "card": combined}
    write_json(json_file, card_record)
    write_with_frontmatter(md_file, meta, render_card(source, combined))

    store.record_note(
        project.rel(json_file),
        "card",
        {"source": source["file_sha256"] or ""},
        card_model_signature(project),
        artefact_prompt_version(card_kind),
    )
    _index_card(project, store, source, combined)
    build_project_note(project, store, source, card_record, say=say)
    return md_file


def _index_card(project: Project, store: Store, source: Any, card: dict) -> None:
    store.check_embedding_model(
        project.models.embedding,
        project.models.embedding_dims,
        project.models.document_template,
    )
    sections = [
        (
            "Thesis and structure",
            card.get("thesis", "")
            + "\n"
            + "\n".join(
                f"{s['part']}: {s['argument']}" for s in card.get("structure", [])
            ),
        ),
        (
            "Concepts",
            "\n".join(
                f"{c['term']}: {c['definition']}" for c in card.get("concepts", [])
            ),
        ),
        ("Claims", "\n".join(c["claim"] for c in card.get("claims", []))),
    ]
    chunks = [
        {"heading_path": f"Card > {name}", "text": text, "loc_label": "card"}
        for name, text in sections
        if text.strip()
    ]
    meta = {
        "title": source["title"],
        "authors": authors_list(source),
        "year": source["year"],
    }
    vectors = embed_texts(project, [embedding_text(meta, c) for c in chunks])
    store.replace_card_chunks(source["id"], chunks, vectors)


def build_project_note(
    project: Project,
    store: Store,
    source: Any,
    card_record: dict[str, Any] | None = None,
    say: Callable[[str], None] = print,
) -> Path:
    if not has_card(source):
        raise ValueError(no_card_message(str(source["cite_key"]), source))
    md_path = project_note_path(project, source["cite_key"])
    json_file = project_note_json_path(project, source["cite_key"])
    card_record = card_record or read_card_data(project, source["cite_key"])
    card_digest = json_hash(card_record)
    questions = open_questions(project)
    questions_digest = text_hash(questions_digest_text(questions))
    project_text = relevance_spec(project)
    project_digest = text_hash(relevance_spec_text(project))

    existing = read_json(json_file)
    reuse = (
        bool(existing)
        and existing.get("card_hash") == card_digest
        and existing.get("questions_hash") == questions_digest
        and existing.get("project_hash") == project_digest
        and same_model(existing.get("model"), project.models.summarising)
        and store.note_prompt_current(project.rel(json_file), "project_note")
    )
    if reuse:
        overall = existing.get("overall", "")
        relevance = existing.get("relevance", [])
    elif questions:
        say("  relating to the project's open questions")
        spec_prov = Provenance(
            origin=Origin.PROJECT_SPEC,
            epistemic_status=EpistemicStatus.AUTHORITATIVE,
            voice=VoiceOwner.WRITER,
        )
        rel_user = (
            render_xml_block(
                "writer_project_spec",
                project_text or "(project.md is empty)",
                provenance=spec_prov,
            )
            + "\n\nOpen questions, with the labels to use:\n"
            + format_questions(questions)
            + "\n\n"
            + render_xml_block(
                "source_card",
                json.dumps(card_record, indent=2, ensure_ascii=False),
                provenance=pipeline_summary_provenance(
                    stage="combining", source_key=source["key"]
                ),
            )
        )
        rel = chat_json(
            project,
            load_prompt("card_relevance"),
            rel_user,
            RELEVANCE_SCHEMA,
            stage="summarising",
        )
        overall = str(rel.get("overall", "")).strip()
        relevance = list(rel.get("relevance", []))
    else:
        overall = ""
        relevance = []

    cited_uses = _cited_in_drafts_map(project, source["cite_key"])
    citations_digest = _citations_hash(project, source["cite_key"])
    meta = {
        "source_key": source["key"],
        "cite_key": source["cite_key"],
        "card_hash": card_digest,
        "questions_hash": questions_digest,
        "project_hash": project_digest,
        "citations_hash": citations_digest,
        "model": model_identity(project.models.summarising),
    }
    note_record = {
        **meta,
        "overall": overall,
        "relevance": relevance,
        "cited_in_drafts": cited_uses,
    }
    write_json(json_file, note_record)
    write_with_frontmatter(md_path, meta, render_project_note(note_record))
    store.record_note(
        project.rel(json_file),
        "project_note",
        {
            "card": card_digest,
            "questions": questions_digest,
            "project": project_digest,
            "citations": citations_digest,
        },
        model_identity(project.models.summarising),
        artefact_prompt_version("project_note"),
    )
    return md_path


def _cited_in_drafts_map(project: Project, cite_key: str) -> dict[str, int] | None:
    index = project.state_dir / "citations.json"
    if not index.exists():
        return None
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    uses = data.get(cite_key, {})
    return uses if isinstance(uses, dict) else {}


def _citations_hash(project: Project, cite_key: str) -> str:
    index = project.state_dir / "citations.json"
    if not index.exists():
        return ""
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return ""
    return text_hash(json.dumps(data.get(cite_key, {}), sort_keys=True))


CARD_MODEL_CHANGED_REASON = "card model changed"
PROJECT_NOTE_MODEL_CHANGED_REASON = "project-note model changed"


def partition_model_only(
    details: list[tuple[Any, list[str]]], model_reason: str
) -> tuple[list[tuple[Any, list[str]]], list[tuple[Any, list[str]]]]:
    """Split stale details into (rebuild, deferred), preserving order.

    Deferred entries are stale *only* because the configured model
    changed (their sole reason is ``model_reason``); every other entry
    rebuilds. One scan, so a selector and its deferred count cannot drift.
    """
    rebuild: list[tuple[Any, list[str]]] = []
    deferred: list[tuple[Any, list[str]]] = []
    for item, reasons in details:
        (deferred if reasons == [model_reason] else rebuild).append((item, reasons))
    return rebuild, deferred


def stale_card_details(project: Project, store: Store) -> list[tuple[Any, list[str]]]:
    """Sources whose canonical card is stale, with the reasons."""
    out = []
    for source in store.sources():
        if not has_card(source):
            continue
        json_file = card_json_path(project, source["cite_key"])
        note = store.note(project.rel(json_file))
        if note is None:
            out.append(
                (
                    source,
                    ["no card build record" if json_file.exists() else "no card yet"],
                )
            )
            continue
        hashes = read_input_hashes(note)
        reasons = []
        if hashes.get("source") != (source["file_sha256"] or ""):
            reasons.append("source file changed")
        if not prompt_current(note["prompt_version"], card_prompt_kinds(source)[1]):
            reasons.append("prompt version changed")
        if read_json(json_file).get("role") != card_role(source):
            reasons.append("source role changed")
        if note["model"] != card_model_signature(project):
            reasons.append(CARD_MODEL_CHANGED_REASON)
        if reasons:
            out.append((source, reasons))
    return out


def stale_sources(
    project: Project, store: Store, *, defer_model_only: bool = False
) -> list[Any]:
    details = stale_card_details(project, store)
    if defer_model_only:
        details, _deferred = partition_model_only(details, CARD_MODEL_CHANGED_REASON)
    return [source for source, _ in details]


def stale_project_note_details(
    project: Project, store: Store
) -> list[tuple[Any, list[str]]]:
    """Sources whose project note is stale, with the reasons."""
    questions_hash = text_hash(questions_digest_text(open_questions(project)))
    project_hash = text_hash(relevance_spec_text(project))
    out = []
    for source in store.sources():
        if not has_card(source):
            continue
        c_json = card_json_path(project, source["cite_key"])
        if not c_json.exists():
            continue
        n_json = project_note_json_path(project, source["cite_key"])
        if not n_json.exists():
            out.append((source, ["no project note yet"]))
            continue
        if store.note(project.rel(n_json)) is None:
            out.append((source, ["no project-note build record"]))
            continue
        meta = read_json(n_json)
        card_digest = json_hash(read_json(c_json))
        reasons = []
        if meta.get("card_hash") != card_digest:
            reasons.append("card changed")
        if meta.get("questions_hash") != questions_hash:
            reasons.append("open questions changed")
        if (
            meta.get("project_hash") != project_hash
            and "open questions changed" not in reasons
        ):
            reasons.append("project.md changed")
        if meta.get("citations_hash") != _citations_hash(project, source["cite_key"]):
            reasons.append("draft citations changed")
        if not same_model(meta.get("model"), project.models.summarising):
            reasons.append(PROJECT_NOTE_MODEL_CHANGED_REASON)
        if not store.note_prompt_current(project.rel(n_json), "project_note"):
            reasons.append("prompt version changed")
        if reasons:
            out.append((source, reasons))
    return out


def stale_project_notes(
    project: Project, store: Store, *, defer_model_only: bool = False
) -> list[Any]:
    details = stale_project_note_details(project, store)
    if defer_model_only:
        details, _deferred = partition_model_only(
            details, PROJECT_NOTE_MODEL_CHANGED_REASON
        )
    return [source for source, _ in details]


def card_diff(project: Project, cite_key: str) -> str:
    current = card_path(project, cite_key)
    previous = current.with_suffix(".prev.md")
    if not previous.exists():
        return "No previous version of this card."
    return "".join(
        difflib.unified_diff(
            previous.read_text(encoding="utf-8").splitlines(keepends=True),
            current.read_text(encoding="utf-8").splitlines(keepends=True),
            fromfile="previous",
            tofile="current",
        )
    )


def read_card(project: Project, cite_key: str, part: str = "both") -> str:
    from .candidates import effective_reading

    reading = effective_reading(project).by_source.get(cite_key)
    status = reading["status"] if reading else "not recorded"
    if reading:
        scope = str(reading.get("scope") or "")
        if scope == "recommended":
            status += " (the recommended part)"
        elif scope:
            status += f" ({scope})"
        if reading.get("note"):
            status += f" ({reading['note']})"
    role = read_json(card_json_path(project, cite_key)).get("role")
    out = [
        "Writer's reading status: "
        + status
        + ". Reading status records only what the writer has read."
        + (f" Source role: {role}." if role else "")
    ]
    if part in {"general", "both"}:
        json_file = card_json_path(project, cite_key)
        md_file = card_path(project, cite_key)
        content = (
            md_file.read_text(encoding="utf-8")
            if md_file.exists()
            else (
                json_file.read_text(encoding="utf-8")
                if json_file.exists()
                else "No card yet."
            )
        )
        out.append(
            "Generated card: a model's summary of the source text, not the source "
            "itself. Verify facts with read_location and quotations with "
            f"verify_quote.\n\n{content}"
        )
    if part in {"project", "both"}:
        json_file = project_note_json_path(project, cite_key)
        md_file = project_note_path(project, cite_key)
        content = (
            md_file.read_text(encoding="utf-8")
            if md_file.exists()
            else (
                json_file.read_text(encoding="utf-8")
                if json_file.exists()
                else "No project note yet."
            )
        )
        out.append(
            "Project note: generated by rai from the card and project.md; it is a "
            f"model's relevance assessment, not the writer's view.\n\n{content}"
        )
    text = "\n\n---\n\n".join(out)
    text, _omitted = clip_tool_text(
        text,
        limit_bytes=MAX_TOOL_OUTPUT_BYTES - 500,
        hint=(
            "Card truncated; use search_passages(kind=card) or read_location "
            "to inspect a smaller part."
        ),
    )
    return text


def rename_source_notes(project: Project, store: Store, old: str, new: str) -> None:
    """Follow a citation key change in Zotero: move JSON and rendered views."""

    json_pairs = [
        (card_json_path(project, old), card_json_path(project, new)),
        (
            card_json_path(project, old).with_suffix(".prev.json"),
            card_json_path(project, new).with_suffix(".prev.json"),
        ),
        (project_note_json_path(project, old), project_note_json_path(project, new)),
    ]
    for src, dest in json_pairs:
        if not src.exists():
            continue
        data = read_json(src)
        if data:
            data["cite_key"] = new
            write_json(dest, data)
        else:
            dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        src.unlink()
        store.conn.execute(
            "UPDATE notes SET path=? WHERE path=?",
            (project.rel(dest), project.rel(src)),
        )

    md_pairs = [
        (card_path(project, old), card_path(project, new)),
        (
            card_path(project, old).with_suffix(".prev.md"),
            card_path(project, new).with_suffix(".prev.md"),
        ),
        (project_note_path(project, old), project_note_path(project, new)),
    ]
    for src, dest in md_pairs:
        if not src.exists():
            continue
        text = src.read_text(encoding="utf-8")
        text = re.sub(
            rf"^cite_key: {re.escape(old)}$", f"cite_key: {new}", text, flags=re.M
        )
        dest.write_text(text, encoding="utf-8")
        src.unlink()
        store.conn.execute(
            "UPDATE notes SET path=? WHERE path=?",
            (project.rel(dest), project.rel(src)),
        )
    store.conn.commit()
