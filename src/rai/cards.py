"""Source cards: canonical JSON records plus one-way rendered Markdown views.

Pipeline: divide into units -> read each unit in full (structured JSON) ->
check every location and quote -> combine -> relate to the project's open
questions -> index card sections for search. Card builds run as three global
stage maps (unit reads, combines, project-note relevance) capped by
``unit_read_workers``; SQLite checks and writes stay on the main thread, worker
threads only make model calls or construct pure prompt text, and sources are
deduplicated by source id. Partial progress is stage-granular: unit readings
stay cached even if another unit fails, cards from a batch are written only
after its unit-read stage succeeds, and completed cards and project notes are
kept as each combine or relevance result finishes.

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
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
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
    body = _section_body(
        project.project_md.read_text(encoding="utf-8"), "Open questions"
    )
    if not body:
        return []
    questions: list[str] = []
    current: list[str] | None = None
    base_indent: int | None = None
    for raw in body.splitlines():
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


_SUBHEADING_RE = re.compile(r"^#{2,6}[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_ANY_HEADING_RE = re.compile(r"^#+[ \t]+(.+?)[ \t]*$", re.MULTILINE)


def parse_project_sections(text: str) -> list[tuple[str, str]]:
    """Parse non-empty Markdown sections from project.md in document order."""
    headings = list(_SUBHEADING_RE.finditer(text))
    if not headings:
        headings = list(_ANY_HEADING_RE.finditer(text))
    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(headings):
        start = match.end()
        end = headings[idx + 1].start() if idx + 1 < len(headings) else len(text)
        heading = match.group(1).strip()
        lines = text[start:end].splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        body = "\n".join(lines).rstrip()
        if heading and body:
            sections.append((heading, body))
    return sections


def _section_body(text: str, heading: str) -> str:
    target = heading.strip().casefold()
    for name, body in parse_project_sections(text):
        if name.casefold() == target:
            return body
    return ""


def relevance_spec(project: Project) -> str:
    """What the relevance and corpus-map prompts are shown of project.md.

    Every non-empty section except the outline. A project.md with no non-outline
    sections is shown whole.
    """
    text = project.project_text.strip()
    parts = [
        f"## {heading}\n{body}"
        for heading, body in parse_project_sections(text)
        if heading.casefold() != "outline"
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


def _check_passage_quotes(
    store: Store, source_id: int, output: dict[str, Any], unit: dict | None = None
) -> int:
    dropped = 0
    kept = []
    for passage in output.get("passages", []):
        quote = (passage.get("quote") or "").strip()
        if not quote:
            kept.append(passage)
            continue
        result = verify_quote(
            store, source_id, quote, passage["location"], with_block_seq=True
        )
        if result["status"] == "exact":
            kept.append(passage)
        elif result["status"] == "near" and result.get("actual_wording"):
            passage["quote"] = result["actual_wording"]
            kept.append(passage)
        elif (
            result["status"] == "elsewhere"
            and result.get("match") == "exact"
            and result.get("location")
            and (
                unit is None
                or not (
                    result["end_block_seq"] < unit["first_block"]
                    or result["block_seq"] > unit["last_block"]
                )
            )
        ):
            passage["location"] = result["location"]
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
    dropped += _check_passage_quotes(store, source_id, output, unit)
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


@dataclass
class _CardPlan:
    source: Any
    units: list[dict[str, Any]]
    unit_count: int
    role: str
    unit_kind: str
    card_kind: str
    system_unit: str
    outputs_by_unit: dict[int, dict[str, Any]] = dataclass_field(default_factory=dict)
    checked: int = 0
    dropped_total: int = 0


@dataclass(frozen=True)
class _UnitJob:
    plan_index: int
    unit_no: int


@dataclass(frozen=True)
class _CombineJob:
    source: dict[str, Any]
    outputs: tuple[dict[str, Any], ...]


def unique_sources(sources: Iterable[Any]) -> list[Any]:
    seen: set[int] = set()
    out: list[Any] = []
    for source in sources:
        source_id = int(source["id"])
        if source_id in seen:
            continue
        seen.add(source_id)
        out.append(source)
    return out


def unit_cache_hit(
    project: Project,
    cached: Any,
    unit: dict[str, Any],
    source: Any,
) -> bool:
    return bool(
        cached
        and unit_cache_valid(
            cached["prompt_version"],
            card_prompt_kinds(source)[0],
            card_role(source),
        )
        and same_model(cached["model"], project.models.reading)
        and cached["first_block"] == unit["first_block"]
        and cached["last_block"] == unit["last_block"]
    )


def _unit_user_message(
    source: Any,
    role: str,
    unit_no: int,
    unit_count: int,
    unit: dict[str, Any],
) -> str:
    return (
        f"Source: {_source_header(source)}\n"
        f"Unit {unit_no + 1} of {unit_count}: {unit['title']} "
        f"({unit['loc_label']})\n"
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
    say: Callable[[str], None] | None = print,
    *,
    combine_system: str | None = None,
    merge_system: str | None = None,
) -> dict[str, Any]:
    """Combine unit readings, batching very long books to bound the payload."""
    if combine_system is None:
        combine_system = load_prompt("card_combine")
    if merge_system is None:
        merge_system = load_prompt("card_merge")
    header = f"Source: {_source_header(source)}"
    try:
        cite_key = str(source["cite_key"])
    except (KeyError, IndexError):
        cite_key = str(source["title"])
    card: dict[str, Any] | None = None
    batches = [
        outputs[start : start + COMBINE_BATCH_UNITS]
        for start in range(0, len(outputs), COMBINE_BATCH_UNITS)
    ] or [[]]
    progress_status(
        say,
        f"{cite_key}: combining {plural(len(outputs), 'unit reading')}"
        + (f" in {len(batches)} batches" if len(batches) > 1 else ""),
    )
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
                combine_system,
                comb_user,
                COMBINE_SCHEMA,
                stage="summarising",
            )
            continue
        progress_status(say, f"[{n}/{len(batches)}] {cite_key}: merging batch")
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
            merge_system,
            merge_user,
            COMBINE_SCHEMA,
            stage="summarising",
        )
    return card or {}


def _read_unit(project: Project, system: str, user: str) -> dict[str, Any]:
    """Read one unit and return its output.

    This is the only part of a unit read that runs in a worker thread. It
    touches no database connection and no mutable module state.
    """
    return chat_json(project, system, user, UNIT_SCHEMA, stage="reading")


def _prepare_cards(
    project: Project,
    store: Store,
    sources: Iterable[Any],
    *,
    reuse_units: bool = True,
) -> tuple[list[_CardPlan], list[_UnitJob]]:
    plans: list[_CardPlan] = []
    jobs: list[_UnitJob] = []
    sources = unique_sources(sources)
    if not sources:
        return plans, jobs
    # Validate every source BEFORE check_embedding_model(), which can mutate or
    # commit embedding metadata and raise the wrong error for invalid sources.
    for source in sources:
        if not has_card(source):
            raise ValueError(no_card_message(str(source["cite_key"]), source))
    store.check_embedding_model(
        project.models.embedding,
        project.models.embedding_dims,
        project.models.document_template,
    )
    unit_prompts: dict[str, str] = {}
    for source in sources:
        blocks = store.blocks(source["id"])
        units = make_units(
            blocks,
            project.limits.unit_min_tokens,
            project.limits.unit_max_tokens,
            project.limits.single_unit_tokens,
        )
        role = card_role(source)
        unit_kind, card_kind = card_prompt_kinds(source)
        if unit_kind not in unit_prompts:
            unit_prompts[unit_kind] = load_prompt(
                "card_unit_primary" if unit_kind == "unit_primary" else "card_unit"
            )
        plan = _CardPlan(
            source=source,
            units=units,
            unit_count=len(units),
            role=role,
            unit_kind=unit_kind,
            card_kind=card_kind,
            system_unit=unit_prompts[unit_kind],
        )
        plan_index = len(plans)
        for n, unit in enumerate(units):
            cached = store.conn.execute(
                "SELECT * FROM units WHERE source_id=? AND unit_no=?",
                (source["id"], n),
            ).fetchone()
            if reuse_units and unit_cache_hit(project, cached, unit, source):
                cached_output = json.loads(cached["output_json"])
                plan.outputs_by_unit[n] = cached_output
                plan.checked += _entry_count(cached_output)
                continue
            jobs.append(_UnitJob(plan_index, n))
        plans.append(plan)
    return plans, jobs


def _run_stage_map(
    project: Project,
    items: list[Any],
    workers: int,
    work: Callable[[Any], Any],
    on_success: Callable[[int, Any], None],
    on_error: Callable[[int, BaseException], None],
) -> None:
    if not items:
        return
    failure: BaseException | None = None
    outcomes = map_model_calls(
        project,
        work,
        items,
        workers=workers,
        cancel_pending_on_error=True,
    )
    try:
        for index, outcome in outcomes:
            if isinstance(outcome, Exception):
                if failure is None:
                    on_error(index, outcome)
                    failure = outcome
                continue
            try:
                on_success(index, outcome)
            except Exception as exc:  # noqa: BLE001
                if failure is None:
                    on_error(index, exc)
                    failure = exc
                # Close the generator so its finally-block cancels queued
                # paid model calls; already-consumed successes stay persisted.
                break
    finally:
        outcomes.close()
    if failure is not None:
        raise failure


def _store_unit(
    project: Project,
    store: Store,
    plan: _CardPlan,
    n: int,
    output: dict[str, Any],
) -> None:
    unit = plan.units[n]
    # Only the model call runs in a worker. The SQLite connection, check_unit,
    # and cache writes stay on this thread.
    output, ok, dropped = check_unit(store, plan.source["id"], unit, output)
    plan.checked += ok
    plan.dropped_total += dropped
    output["_unit"] = {"title": unit["title"], "loc": unit["loc_label"]}
    plan.outputs_by_unit[n] = output
    store.conn.execute(
        "INSERT OR REPLACE INTO units"
        "(source_id, unit_no, first_block, last_block, title, output_json, "
        "prompt_version, model) VALUES(?,?,?,?,?,?,?,?)",
        (
            plan.source["id"],
            n,
            unit["first_block"],
            unit["last_block"],
            unit["title"],
            json.dumps(output),
            unit_cache_version(plan.unit_kind, plan.role),
            model_identity(project.models.reading),
        ),
    )
    store.conn.commit()


def _run_unit_reads(
    project: Project,
    store: Store,
    plans: list[_CardPlan],
    jobs: list[_UnitJob],
    say: Callable[[str], None],
) -> None:
    if not jobs:
        return
    workers = min(len(jobs), max(1, project.limits.unit_read_workers))
    total = len(jobs)
    done = 0
    progress_status(
        say,
        f"[{done}/{total}] reading {plural(total, 'unit')} across "
        f"{plural(len(plans), 'card')} ({workers} at once)",
    )

    def read_job(job: _UnitJob) -> dict[str, Any]:
        plan = plans[job.plan_index]
        unit = plan.units[job.unit_no]
        user = _unit_user_message(
            plan.source, plan.role, job.unit_no, plan.unit_count, unit
        )
        return _read_unit(project, plan.system_unit, user)

    def on_error(index: int, exc: BaseException) -> None:
        job = jobs[index]
        plan = plans[job.plan_index]
        unit = plan.units[job.unit_no]
        if len(plans) == 1:
            context = (
                f"while reading unit {job.unit_no + 1}/"
                f"{plan.unit_count} ({unit['title']})"
            )
        else:
            context = (
                f"while reading {plan.source['cite_key']} unit "
                f"{job.unit_no + 1}/{plan.unit_count} ({unit['title']})"
            )
        exc.add_note(context)

    def on_success(index: int, outcome: dict[str, Any]) -> None:
        nonlocal done
        job = jobs[index]
        _store_unit(
            project,
            store,
            plans[job.plan_index],
            job.unit_no,
            outcome,
        )
        done += 1
        progress_status(
            say,
            f"[{done}/{total}] reading {plural(total, 'unit')} across "
            f"{plural(len(plans), 'card')} ({workers} at once)",
        )

    _run_stage_map(project, jobs, workers, read_job, on_success, on_error)


def _write_combined_card(
    project: Project,
    store: Store,
    plan: _CardPlan,
    combined: dict[str, Any],
) -> dict[str, Any]:
    source = plan.source
    combined, ok, dropped, structure_dropped = check_combined_card(
        store, source["id"], combined
    )
    plan.checked += ok
    plan.dropped_total += dropped
    checks = (
        f"{plan.checked} locations ok, {plan.dropped_total} entries or quotes dropped"
    )
    if structure_dropped:
        rows = "row" if structure_dropped == 1 else "rows"
        checks += f", {structure_dropped} structure {rows} dropped"

    # Embed and update search chunks before overwriting files or notes, so an
    # embedding failure leaves the previous card, backups, and note row intact.
    _index_card(project, store, source, combined)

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
        "prompt_version": artefact_prompt_version(plan.card_kind),
        "role": plan.role,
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
        artefact_prompt_version(plan.card_kind),
    )
    return card_record


def _run_card_combines(
    project: Project,
    store: Store,
    plans: list[_CardPlan],
    say: Callable[[str], None],
) -> None:
    if not plans:
        return
    total = len(plans)
    workers = min(total, max(1, project.limits.unit_read_workers))
    progress_section(say, f"Combining and writing {plural(total, 'card')}...")
    if len(plans) == 1:
        # Preserve old single-card behaviour: combine directly on the main thread.
        plan = plans[0]
        progress_status(say, f"combining {plan.source['cite_key']}")
        outputs = [plan.outputs_by_unit[n] for n in range(plan.unit_count)]
        combined = _combine_units(project, plan.source, outputs, say=say)
        _write_combined_card(project, store, plan, combined)
        progress_step(say, 1, 1, f"{plan.source['cite_key']}: card built")
        return

    combine_system = load_prompt("card_combine")
    merge_system = load_prompt("card_merge")
    jobs = [
        _CombineJob(
            source=dict(plan.source),
            outputs=tuple(plan.outputs_by_unit[n] for n in range(plan.unit_count)),
        )
        for plan in plans
    ]
    done = 0
    progress_status(say, f"[0/{total}] combining cards ({workers} at once)")

    def combine_job(job: _CombineJob) -> dict[str, Any]:
        return _combine_units(
            project,
            job.source,
            list(job.outputs),
            say=None,
            combine_system=combine_system,
            merge_system=merge_system,
        )

    def on_error(index: int, exc: BaseException) -> None:
        exc.add_note(f"while combining {plans[index].source['cite_key']}")

    def on_success(index: int, outcome: dict[str, Any]) -> None:
        nonlocal done
        plan = plans[index]
        cite_key = plan.source["cite_key"]
        _write_combined_card(project, store, plan, outcome)
        done += 1
        progress_step(say, done, total, f"{cite_key}: card built")
        progress_status(say, f"[{done}/{total}] combining cards ({workers} at once)")

    _run_stage_map(project, jobs, workers, combine_job, on_success, on_error)


def build_cards(
    project: Project,
    store: Store,
    sources: Iterable[Any],
    say: Callable[[str], None] = print,
    *,
    reuse_units: bool = True,
) -> list[Path]:
    """Build cards (not project notes) for sources using global stage maps."""
    sources = unique_sources(sources)
    if not sources:
        return []
    progress_status(say, f"preparing {plural(len(sources), 'card')}...")
    plans, jobs = _prepare_cards(project, store, sources, reuse_units=reuse_units)
    cached = sum(plan.unit_count for plan in plans) - len(jobs)
    detail = f"{plural(len(jobs), 'unit')} to read"
    if cached:
        detail += f", {plural(cached, 'unit')} cached"
    progress_section(
        say,
        f"Rebuilding {plural(len(plans), 'card')} ({detail})...",
    )
    _run_unit_reads(project, store, plans, jobs, say=say)
    for plan in plans:
        store.conn.execute(
            "DELETE FROM units WHERE source_id=? AND unit_no>=?",
            (plan.source["id"], plan.unit_count),
        )
        plan.units = []
    store.conn.commit()
    _run_card_combines(project, store, plans, say=say)
    return [card_path(project, plan.source["cite_key"]) for plan in plans]


def build_card(
    project: Project,
    store: Store,
    source: Any,
    say: Callable[[str], None] = print,
    reuse_units: bool = True,
) -> Path:
    paths = build_cards(project, store, [source], say=say, reuse_units=reuse_units)
    build_project_note(project, store, source, say=say)
    return paths[0]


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


@dataclass(frozen=True)
class _ProjectNoteContext:
    questions: list[tuple[str, str]]
    questions_digest: str
    project_text: str
    project_digest: str


@dataclass
class _ProjectNotePlan:
    source: Any
    md_path: Path
    json_file: Path
    card_record: dict[str, Any]
    card_digest: str
    questions_digest: str
    project_digest: str
    citations_digest: str
    cited_in_drafts: dict[str, int] | None
    reuse: bool
    existing: dict[str, Any]
    rel_user: str | None = None
    system: str = ""


def _project_note_context(project: Project) -> _ProjectNoteContext:
    questions = open_questions(project)
    return _ProjectNoteContext(
        questions=questions,
        questions_digest=text_hash(questions_digest_text(questions)),
        project_text=relevance_spec(project),
        project_digest=text_hash(relevance_spec_text(project)),
    )


def _citations_snapshot(
    project: Project, cite_key: str
) -> tuple[dict[str, int] | None, str]:
    index = project.state_dir / "citations.json"
    if not index.exists():
        return None, ""
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None, ""
    uses = data.get(cite_key, {})
    cited = uses if isinstance(uses, dict) else {}
    digest = text_hash(json.dumps(uses, sort_keys=True))
    return cited, digest


def _prepare_project_note(
    project: Project,
    store: Store,
    source: Any,
    card_record: dict[str, Any] | None = None,
    *,
    context: _ProjectNoteContext | None = None,
) -> _ProjectNotePlan:
    if not has_card(source):
        raise ValueError(no_card_message(str(source["cite_key"]), source))
    if context is None:
        context = _project_note_context(project)
    md_path = project_note_path(project, source["cite_key"])
    json_file = project_note_json_path(project, source["cite_key"])
    card_record = card_record or read_card_data(project, source["cite_key"])
    card_digest = json_hash(card_record)
    existing = read_json(json_file)
    reuse = (
        bool(existing)
        and existing.get("card_hash") == card_digest
        and existing.get("questions_hash") == context.questions_digest
        and existing.get("project_hash") == context.project_digest
        and same_model(existing.get("model"), project.models.summarising)
        and store.note_prompt_current(project.rel(json_file), "project_note")
    )
    cited_uses, citations_digest = _citations_snapshot(project, source["cite_key"])
    rel_user: str | None = None
    system = ""
    if not reuse and context.questions:
        spec_prov = Provenance(
            origin=Origin.PROJECT_SPEC,
            epistemic_status=EpistemicStatus.AUTHORITATIVE,
            voice=VoiceOwner.WRITER,
        )
        rel_user = (
            render_xml_block(
                "writer_project_spec",
                context.project_text or "(project.md is empty)",
                provenance=spec_prov,
            )
            + "\n\nOpen questions, with the labels to use:\n"
            + format_questions(context.questions)
            + "\n\n"
            + render_xml_block(
                "source_card",
                json.dumps(card_record, indent=2, ensure_ascii=False),
                provenance=pipeline_summary_provenance(
                    stage="combining", source_key=source["key"]
                ),
            )
        )
        system = load_prompt("card_relevance")
    return _ProjectNotePlan(
        source=source,
        md_path=md_path,
        json_file=json_file,
        card_record=card_record,
        card_digest=card_digest,
        questions_digest=context.questions_digest,
        project_digest=context.project_digest,
        citations_digest=citations_digest,
        cited_in_drafts=cited_uses,
        reuse=reuse,
        existing=existing,
        rel_user=rel_user,
        system=system,
    )


def _write_project_note(
    project: Project,
    store: Store,
    plan: _ProjectNotePlan,
    relevance_result: dict[str, Any] | None,
) -> Path:
    if relevance_result is not None:
        overall = str(relevance_result.get("overall", "")).strip()
        relevance = list(relevance_result.get("relevance", []))
    elif plan.reuse:
        overall = plan.existing.get("overall", "")
        relevance = plan.existing.get("relevance", [])
    else:
        overall = ""
        relevance = []
    source = plan.source
    meta = {
        "source_key": source["key"],
        "cite_key": source["cite_key"],
        "card_hash": plan.card_digest,
        "questions_hash": plan.questions_digest,
        "project_hash": plan.project_digest,
        "citations_hash": plan.citations_digest,
        "model": model_identity(project.models.summarising),
    }
    note_record = {
        **meta,
        "overall": overall,
        "relevance": relevance,
        "cited_in_drafts": plan.cited_in_drafts,
    }
    write_json(plan.json_file, note_record)
    write_with_frontmatter(plan.md_path, meta, render_project_note(note_record))
    store.record_note(
        project.rel(plan.json_file),
        "project_note",
        {
            "card": plan.card_digest,
            "questions": plan.questions_digest,
            "project": plan.project_digest,
            "citations": plan.citations_digest,
        },
        model_identity(project.models.summarising),
        artefact_prompt_version("project_note"),
    )
    return plan.md_path


def _run_project_notes(
    project: Project,
    store: Store,
    plans: list[_ProjectNotePlan],
    say: Callable[[str], None],
) -> list[Path]:
    immediate = [plan for plan in plans if plan.rel_user is None]
    jobs = [plan for plan in plans if plan.rel_user is not None]
    total = len(plans)
    done = 0
    if total:
        progress_section(
            say,
            f"Updating {plural(total, 'project note')} "
            f"({len(jobs)} to write with the model)...",
        )
    for plan in immediate:
        try:
            _write_project_note(project, store, plan, None)
        except Exception as exc:  # noqa: BLE001
            exc.add_note(f"while writing project note {plan.source['cite_key']}")
            raise
        done += 1
        label = "project note reused" if plan.reuse else "project note updated"
        progress_step(
            say,
            done,
            total,
            f"{plan.source['cite_key']}: {label}",
        )
    if len(jobs) == 1:
        plan = jobs[0]
        progress_status(say, f"summarising project note {plan.source['cite_key']}")
        try:
            result = chat_json(
                project,
                plan.system,
                plan.rel_user,
                RELEVANCE_SCHEMA,
                stage="summarising",
            )
            _write_project_note(project, store, plan, result)
        except Exception as exc:  # noqa: BLE001
            exc.add_note(
                f"while relating {plan.source['cite_key']} "
                "to the project's open questions"
            )
            raise
        done += 1
        progress_step(
            say,
            done,
            total,
            f"{plan.source['cite_key']}: project note built",
        )
    elif jobs:
        workers = min(len(jobs), max(1, project.limits.unit_read_workers))
        progress_status(
            say,
            f"[{done}/{total}] summarising project notes ({workers} at once)",
        )

        def relevance_job(plan: _ProjectNotePlan) -> dict[str, Any]:
            return chat_json(
                project,
                plan.system,
                plan.rel_user,
                RELEVANCE_SCHEMA,
                stage="summarising",
            )

        def on_error(index: int, exc: BaseException) -> None:
            exc.add_note(
                f"while relating {jobs[index].source['cite_key']} "
                "to the project's open questions"
            )

        def on_success(index: int, result: dict[str, Any]) -> None:
            nonlocal done
            plan = jobs[index]
            _write_project_note(project, store, plan, result)
            done += 1
            progress_step(
                say,
                done,
                total,
                f"{plan.source['cite_key']}: project note built",
            )
            progress_status(
                say,
                f"[{done}/{total}] summarising project notes ({workers} at once)",
            )

        _run_stage_map(project, jobs, workers, relevance_job, on_success, on_error)
    return [plan.md_path for plan in plans]


def build_project_notes(
    project: Project,
    store: Store,
    sources: Iterable[Any],
    say: Callable[[str], None] = print,
) -> list[Path]:
    sources = unique_sources(sources)
    if not sources:
        return []
    progress_status(say, f"preparing {plural(len(sources), 'project note')}...")
    for source in sources:
        if not has_card(source):
            raise ValueError(no_card_message(str(source["cite_key"]), source))
    context = _project_note_context(project)
    plans = [
        _prepare_project_note(project, store, source, context=context)
        for source in sources
    ]
    return _run_project_notes(project, store, plans, say=say)


def build_project_note(
    project: Project,
    store: Store,
    source: Any,
    card_record: dict[str, Any] | None = None,
    say: Callable[[str], None] = print,
) -> Path:
    plan = _prepare_project_note(project, store, source, card_record=card_record)
    return _run_project_notes(project, store, [plan], say=say)[0]


def _cited_in_drafts_map(project: Project, cite_key: str) -> dict[str, int] | None:
    return _citations_snapshot(project, cite_key)[0]


def _citations_hash(project: Project, cite_key: str) -> str:
    return _citations_snapshot(project, cite_key)[1]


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
        if not json_file.exists():
            out.append((source, ["no card yet"]))
            continue
        note = store.note(project.rel(json_file))
        if note is None:
            out.append((source, ["no card build record"]))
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


def stale_sources(project: Project, store: Store) -> list[Any]:
    return [source for source, _ in stale_card_details(project, store)]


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


def stale_project_notes(project: Project, store: Store) -> list[Any]:
    return [source for source, _ in stale_project_note_details(project, store)]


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
    # Unclipped: the MCP server pages this string at the agent budget.
    return "\n\n---\n\n".join(out)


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
