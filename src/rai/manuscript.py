"""Chapter notes, the project-level manuscript map, and claim extraction.

Drafts are Markdown (Pandoc citations, ``[@key, p. 79]``) or Typst
(``@key[p. 79]``). Both are parsed with ``pandoc -t json`` into the same tree,
which gives exact citations and paragraph numbers.

Canonical structured state lives in ``.rai/manuscript/<chapter>.json`` and
``.rai/manuscript/map.json``; Markdown files are one-way rendered views.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .cards import (
    json_hash,
    partition_model_only,
    read_json,
    text_hash,
    write_json,
    write_with_frontmatter,
)
from .config import Project, model_identity, same_model
from .llm import artefact_prompt_version, chat_json, load_prompt
from .memory import CommitmentsStore
from .provenance import (
    CHAPTER_NOTE_PROVENANCE,
    MANUSCRIPT_MAP_PROVENANCE,
    EpistemicStatus,
    Origin,
    Provenance,
    VoiceOwner,
    pipeline_summary_provenance,
    render_xml_block,
    writer_prose_provenance,
)
from .store import Store, now, read_input_hashes

DRAFT_SUFFIXES = {".md": "markdown", ".markdown": "markdown", ".typ": "typst"}

CHAPTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "argument": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"step": {"type": "string"}, "paras": {"type": "string"}},
                "required": ["step", "paras"],
            },
        },
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": [
                            "empirical",
                            "interpretive",
                            "normative",
                            "definitional",
                        ],
                    },
                    "para": {"type": "integer"},
                },
                "required": ["claim", "type", "para"],
            },
        },
        "terms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"term": {"type": "string"}, "para": {"type": "integer"}},
                "required": ["term", "para"],
            },
        },
        "threads": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["argument", "claims", "terms", "threads"],
}

MAP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "files": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["file", "summary"],
            },
        },
        "argument_line": {"type": "string"},
        "glossary": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "term": {"type": "string"},
                    "meaning": {"type": "string"},
                    "where": {"type": "string"},
                },
                "required": ["term", "meaning", "where"],
            },
        },
        "promises": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "promise": {"type": "string"},
                    "where": {"type": "string"},
                    "kept": {"type": "string"},
                },
                "required": ["promise", "where", "kept"],
            },
        },
        "overlaps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["files", "argument_line", "glossary", "promises", "overlaps"],
}


# Parsing ---------------------------------------------------------------------
def _stringify(inlines: list[dict]) -> str:
    out: list[str] = []
    for node in inlines:
        t = node.get("t")
        c = node.get("c")
        if t == "Str":
            out.append(c)
        elif t in {"Space", "SoftBreak", "LineBreak"}:
            out.append(" ")
        elif t in {"Emph", "Strong", "Strikeout", "Underline", "SmallCaps", "Span"}:
            out.append(_stringify(c[-1] if t == "Span" else c))
        elif t == "Quoted":
            out.append('"' + _stringify(c[1]) + '"')
        elif t == "Cite":
            out.append(_stringify(c[1]))
        elif t in {"Code", "Math"}:
            out.append(c[-1])
        elif t == "Link":
            out.append(_stringify(c[1]))
        elif t == "Note":
            pass
    return "".join(out).replace("\xa0", " ")


def _citations(inlines: list[dict]) -> list[str]:
    found: list[str] = []
    for node in inlines:
        t, c = node.get("t"), node.get("c")
        if t == "Cite":
            for cit in c[0]:
                locator = _stringify(cit.get("citationSuffix", [])).strip(" ,")
                found.append(
                    f"@{cit['citationId']}" + (f", {locator}" if locator else "")
                )
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, list) and part and isinstance(part[0], dict):
                    found.extend(_citations(part))
    return found


def _paragraphs(blocks: list[dict], out: list[dict]) -> None:
    for block in blocks:
        t, c = block.get("t"), block.get("c")
        if t in {"Para", "Plain"}:
            text = _stringify(c).strip()
            if text:
                out.append({"text": text, "citations": _citations(c)})
        elif t == "Header":
            out.append(
                {"text": _stringify(c[2]).strip(), "heading": True, "citations": []}
            )
        elif t == "BlockQuote":
            _paragraphs(c, out)
        elif t in {"BulletList", "OrderedList"}:
            items = c if t == "BulletList" else c[1]
            for item in items:
                _paragraphs(item, out)
        elif t == "Div":
            _paragraphs(c[1], out)


def parse_draft(path: Path) -> list[dict[str, Any]]:
    """Numbered paragraphs (headings unnumbered) with their citations."""
    fmt = DRAFT_SUFFIXES[path.suffix.lower()]
    if shutil.which("pandoc"):
        proc = subprocess.run(
            ["pandoc", "-f", fmt, "-t", "json", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            items: list[dict] = []
            _paragraphs(json.loads(proc.stdout)["blocks"], items)
            raw = path.read_text(encoding="utf-8")
            has_cites = any(i["citations"] for i in items)
            if fmt == "markdown" or has_cites or not TYPST_CITE.search(raw):
                return _number(items)
    return _number(_fallback_parse(path.read_text(encoding="utf-8"), fmt))


TYPST_CITE = re.compile(r"(?<![\w.])@([\w:\-]+\w)(?:\[([^\]]*)\])?")
MD_CITE = re.compile(r"(?<![\w.])@([\w:.#$%&\-+?<>~/]+\w)(?:,\s*([^;\]]+))?")


def _fallback_parse(text: str, fmt: str) -> list[dict]:
    items = []
    heading = r"^#{1,6}\s" if fmt == "markdown" else r"^=+\s"
    pattern = MD_CITE if fmt == "markdown" else TYPST_CITE
    for raw in re.split(r"\n\s*\n", text):
        chunk = raw.strip()
        if not chunk:
            continue
        cites = [
            f"@{key}" + (f", {loc.strip()}" if loc and loc.strip() else "")
            for key, loc in pattern.findall(chunk)
        ]
        items.append(
            {
                "text": re.sub(r"\s+", " ", re.sub(r"^(#+|=+)\s+", "", chunk)),
                "heading": bool(re.match(heading, chunk)),
                "citations": cites,
            }
        )
    return items


def _number(items: list[dict]) -> list[dict]:
    n = 0
    for item in items:
        if not item.get("heading"):
            n += 1
            item["para"] = n
    return items


def draft_files(project: Project) -> list[Path]:
    if not project.drafts_dir.exists():
        return []
    return sorted(
        p
        for p in project.drafts_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in DRAFT_SUFFIXES
    )


def chapter_id(path: Path, project: Project) -> str:
    rel = path.relative_to(project.drafts_dir).with_suffix("")
    return re.sub(r"[^a-z0-9]+", "-", str(rel).lower()).strip("-")


def note_path(project: Project, path: Path) -> Path:
    return project.manuscript_dir / f"{chapter_id(path, project)}.md"


def chapter_json_path(project: Project, path: Path) -> Path:
    return project.manuscript_dir / f"{chapter_id(path, project)}.json"


# Chapter notes ---------------------------------------------------------------
def render_chapter_note(record: dict[str, Any]) -> str:
    argument = "\n".join(
        f"{i}. {a['step']} (paras {a['paras']})"
        for i, a in enumerate(record.get("argument", []), start=1)
    )
    claims = "\n".join(
        f"- {c['id']}: {c['claim']} ({c['type']}, para {c['para']})"
        for c in record.get("claims", [])
    )
    sources = "\n".join(
        f"- {k} ({n} times)"
        for k, n in sorted((record.get("sources_cited") or {}).items())
    )
    terms = "\n".join(
        f"- {t['term']}: para {t['para']}" for t in record.get("terms", [])
    )
    threads = "\n".join(f"- {t}" for t in record.get("threads", []))
    return "\n\n".join(
        [
            f"# {record['file']}\n\n{CHAPTER_NOTE_PROVENANCE}",
            "## Argument\n" + (argument or "(no argument steps found)"),
            "## Claims\n" + (claims or "- none"),
            "## Sources cited\n" + (sources or "- none"),
            "## Terms introduced\n" + (terms or "- none"),
            "## Threads\n" + (threads or "- none"),
        ]
    )


def map_chapter(
    project: Project, store: Store, path: Path, say: Callable[[str], None] = print
) -> Path:
    text = path.read_text(encoding="utf-8")
    file_hash = text_hash(text)
    paragraphs = parse_draft(path)
    numbered = {p["para"]: p for p in paragraphs if "para" in p}
    lines = []
    for p in paragraphs:
        lines.append(
            f"## {p['text']}" if p.get("heading") else f"[para {p['para']}] {p['text']}"
        )
    say(f"  mapping {project.rel(path)} ({len(numbered)} paragraphs)")
    result = chat_json(
        project,
        load_prompt("chapter_note"),
        render_xml_block(
            "draft_file",
            "\n\n".join(lines),
            provenance=writer_prose_provenance(),
            file=project.rel(path),
        ),
        CHAPTER_SCHEMA,
        stage="summarising",
    )
    chapter = chapter_id(path, project)
    claim_ids = CommitmentsStore(project).sync_draft_claims(
        chapter, project.rel(path), file_hash, result["claims"], numbered
    )
    cites: dict[str, int] = defaultdict(int)
    for p in numbered.values():
        for c in p["citations"]:
            cites[c.split(",")[0].lstrip("@")] += 1
    todos = [n for n, p in numbered.items() if "TODO" in p["text"]]
    threads = [*result["threads"]]
    if todos:
        threads.append(f"TODO markers the writer left: {len(todos)} (paras {todos})")

    meta = {
        "file": project.rel(path),
        "file_hash": file_hash,
        "words": len(re.findall(r"\w+", text)),
        "mapped": now()[:10],
        "model": model_identity(project.models.summarising),
    }
    record = {
        **meta,
        "argument": result["argument"],
        "claims": [
            {
                "id": cid,
                "claim": c["claim"],
                "type": c["type"],
                "para": c["para"],
            }
            for cid, c in zip(claim_ids, result["claims"], strict=True)
        ],
        "sources_cited": dict(sorted(cites.items())),
        "terms": result["terms"],
        "threads": threads,
    }
    jpath = chapter_json_path(project, path)
    out = note_path(project, path)
    write_json(jpath, record)
    write_with_frontmatter(out, meta, render_chapter_note(record))
    store.record_note(
        project.rel(jpath),
        "chapter",
        {"file": file_hash},
        model_identity(project.models.summarising),
        artefact_prompt_version("chapter"),
    )
    return out


CHAPTER_NOTE_MODEL_CHANGED_REASON = "chapter-note model changed"
MANUSCRIPT_MAP_MODEL_CHANGED_REASON = "map model changed"


def stale_chapter_details(
    project: Project, store: Store
) -> list[tuple[Path, list[str]]]:
    """Draft files whose canonical chapter note is stale, with the reasons."""
    out = []
    for path in draft_files(project):
        jpath = chapter_json_path(project, path)
        if not jpath.exists():
            out.append((path, ["no chapter note yet"]))
            continue
        if store.note(project.rel(jpath)) is None:
            out.append((path, ["no chapter-note build record"]))
            continue
        meta = read_json(jpath)
        reasons = []
        if meta.get("file_hash") != text_hash(path.read_text(encoding="utf-8")):
            reasons.append("draft file changed")
        if not same_model(meta.get("model"), project.models.summarising):
            reasons.append(CHAPTER_NOTE_MODEL_CHANGED_REASON)
        if not store.note_prompt_current(project.rel(jpath), "chapter"):
            reasons.append("prompt version changed")
        if reasons:
            out.append((path, reasons))
    return out


def stale_chapters(
    project: Project, store: Store, *, defer_model_only: bool = False
) -> list[Path]:
    details = stale_chapter_details(project, store)
    if defer_model_only:
        details, _deferred = partition_model_only(
            details, CHAPTER_NOTE_MODEL_CHANGED_REASON
        )
    return [path for path, _ in details]


def write_citation_index(project: Project) -> None:
    index: dict[str, dict[str, int]] = defaultdict(dict)
    for path in draft_files(project):
        for p in parse_draft(path):
            for c in p.get("citations", []):
                key = c.split(",")[0].lstrip("@")
                rel = project.rel(path)
                index[key][rel] = index[key].get(rel, 0) + 1
    (project.state_dir / "citations.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )


def _note_hashes(project: Project) -> dict[str, str]:
    out = {}
    for path in draft_files(project):
        jpath = chapter_json_path(project, path)
        if jpath.exists():
            out[project.rel(jpath)] = json_hash(read_json(jpath))
    out["project.md"] = text_hash(project.project_text.strip())
    return out


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def manuscript_map_stale_reasons(project: Project, store: Store) -> list[str]:
    """Why the manuscript map no longer matches its notes, project.md or model."""
    out = project.manuscript_dir / "map.json"
    note = store.note(project.rel(out))
    current = _note_hashes(project)
    if note is None:
        return ["no map build record"] if out.exists() else []
    recorded = read_input_hashes(note)
    reasons: list[str] = []
    if recorded != current:
        for key, digest in current.items():
            if recorded.get(key) != digest:
                reasons.append(
                    "project.md changed" if key == "project.md" else "draft changed"
                )
        for key in recorded:
            if key not in current:
                reasons.append(
                    "project.md changed"
                    if key == "project.md"
                    else "a draft note was removed"
                )
        if not reasons:
            reasons.append("inputs changed")
    if not same_model(note["model"], project.models.summarising):
        reasons.append(MANUSCRIPT_MAP_MODEL_CHANGED_REASON)
    if not store.note_prompt_current(project.rel(out), "book_map"):
        reasons.append("prompt version changed")
    return _unique(reasons)


def manuscript_map_stale(project: Project, store: Store) -> bool:
    """Whether the project map no longer matches its notes, project.md or model."""
    return bool(manuscript_map_stale_reasons(project, store))


def build_manuscript(
    project: Project,
    only: Path | None = None,
    force: bool = False,
    say: Callable[[str], None] = print,
    *,
    defer_model_only: bool = False,
) -> list[Path]:
    store = Store(project)
    files = [only] if only else draft_files(project)
    # Precedence: force > explicit only= > deferral.
    deferring = defer_model_only and not force and only is None
    stale = set(stale_chapters(project, store, defer_model_only=deferring))
    map_reasons = manuscript_map_stale_reasons(project, store)
    map_stale = bool(map_reasons)
    done = []
    for path in files:
        if force or path in stale:
            done.append(map_chapter(project, store, path, say=say))
    live = {chapter_id(p, project) for p in draft_files(project)}
    commitments = CommitmentsStore(project)
    commitments.deactivate_missing_chapters(live)
    write_citation_index(project)
    # Deferral skips only a map stale solely by model when nothing was
    # rebuilt in this call; a missing map still builds — even when a
    # surviving build record makes its reasons exactly [model changed].
    map_missing = bool(files) and not (project.manuscript_dir / "map.json").exists()
    defer_map = (
        deferring
        and not done
        and not map_missing
        and (project.manuscript_dir / "map.json").exists()
        and map_reasons == [MANUSCRIPT_MAP_MODEL_CHANGED_REASON]
    )
    if (done or map_stale or map_missing) and not defer_map:
        build_project_map(project, store, say=say)
    commitments.render_claims()
    store.close()
    return done


def render_manuscript_map(result: dict[str, Any]) -> str:
    files = "\n\n".join(f"### {f['file']}\n{f['summary']}" for f in result["files"])
    glossary = "\n".join(
        f"- **{g['term']}**: {g['meaning']} ({g['where']})" for g in result["glossary"]
    )
    promises = "\n".join(
        f"- {p['promise']} ({p['where']}); kept: {p['kept']}"
        for p in result["promises"]
    )
    overlaps = "\n".join(f"- {o}" for o in result["overlaps"])
    return (
        "\n\n".join(
            [
                f"# Manuscript map\n\n{MANUSCRIPT_MAP_PROVENANCE}",
                "## Argument across the draft\n" + result["argument_line"],
                "## Files\n" + files,
                "## Glossary\n" + (glossary or "- none"),
                "## Promises\n" + (promises or "- none"),
                "## Overlaps\n" + (overlaps or "- none"),
            ]
        )
        + "\n"
    )


def build_project_map(
    project: Project, store: Store, say: Callable[[str], None] = print
) -> Path | None:
    jnotes = [chapter_json_path(project, p) for p in draft_files(project)]
    jnotes = [n for n in jnotes if n.exists()]
    md_out = project.manuscript_dir / "map.md"
    json_out = project.manuscript_dir / "map.json"
    if not jnotes:
        md_out.unlink(missing_ok=True)
        json_out.unlink(missing_ok=True)
        store.conn.execute("DELETE FROM notes WHERE path=?", (project.rel(json_out),))
        store.conn.commit()
        return None
    say("  writing the project-level manuscript map")
    records = [read_json(n) for n in jnotes]
    project_text = project.project_text.strip()
    spec_prov = Provenance(
        origin=Origin.PROJECT_SPEC,
        epistemic_status=EpistemicStatus.AUTHORITATIVE,
        voice=VoiceOwner.WRITER,
    )
    map_user = (
        render_xml_block(
            "writer_project_spec",
            project_text or "(project.md is empty)",
            provenance=spec_prov,
        )
        + "\n\n"
        + render_xml_block(
            "chapter_notes",
            json.dumps(records, indent=2, ensure_ascii=False),
            provenance=pipeline_summary_provenance(stage="chapter_note"),
        )
    )
    result = chat_json(
        project,
        load_prompt("manuscript_map"),
        map_user,
        MAP_SCHEMA,
        stage="summarising",
    )
    write_json(json_out, result)
    md_out.write_text(render_manuscript_map(result), encoding="utf-8")
    input_hashes = {
        project.rel(n): json_hash(r) for n, r in zip(jnotes, records, strict=True)
    }
    input_hashes["project.md"] = text_hash(project_text)
    store.record_note(
        project.rel(json_out),
        "book_map",
        input_hashes,
        model_identity(project.models.summarising),
        artefact_prompt_version("book_map"),
    )
    return md_out
