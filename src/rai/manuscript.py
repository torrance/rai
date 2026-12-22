"""Deterministic draft parsing, section index, and citation tracking.

Drafts are Markdown (Pandoc citations, ``[@key, p. 79]``) or Typst
(``@key[p. 79]``). ``parse_draft`` uses ``pandoc -t json`` (with a regex
fallback) to produce numbered paragraphs and exact citations.

``build_section_index`` scans raw source lines to attach exact 1-based line
ranges (for targeted reads via OpenCode's built-in ``read`` tool), paragraph
ranges (aligned with ``parse_draft`` for Critic objections), word counts, cite
keys, ``TODO`` paragraph numbers, and opening sentence(s) from the raw source — zero LLM
calls, zero model-generated paraphrases.

Canonical JSON lives in ``.rai/manuscript/<id>.json`` with a one-way rendered
Markdown view at ``.rai/manuscript/<id>.md`` and the cross-draft citation
index at ``.rai/citations.json``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .cards import text_hash
from .config import Project
from .io_utils import read_json, write_json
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
from .store import now

DRAFT_SUFFIXES = {".md": "markdown", ".markdown": "markdown", ".typ": "typst"}

TYPST_CITE = re.compile(r"(?<![\w.])@([\w:\-]*\w)(?:\[([^\]]*)\])?")
MD_CITE = re.compile(r"(?<![\w.])@([\w:.#$%&\-+?<>~/]*\w)(?:,\s*([^;\]]+))?")

_MD_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)(?:\s+#+\s*)?$")
_TYPST_HEADING_RE = re.compile(r"^ {0,3}(=+)\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")

PREVIEW_MAX_CHARS = 240
_TODO_RE = re.compile(r"\b(?:TODO|TO DO)\b")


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


def _citations(inlines: Any) -> list[str]:
    """Every Cite node under ``inlines`` (paragraphs, headings, tables, notes)."""
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("t") == "Cite":
                for cit in node["c"][0]:
                    locator = _stringify(cit.get("citationSuffix", [])).strip(" ,")
                    found.append(
                        f"@{cit['citationId']}" + (f", {locator}" if locator else "")
                    )
                return
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(inlines)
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
                {
                    "text": _stringify(c[2]).strip(),
                    "heading": True,
                    "citations": _citations(c[2]),
                }
            )
        elif t == "BlockQuote":
            _paragraphs(c, out)
        elif t in {"BulletList", "OrderedList"}:
            items = c if t == "BulletList" else c[1]
            for item in items:
                _paragraphs(item, out)
        elif t == "Div":
            _paragraphs(c[1], out)
        elif t == "Table":
            cites = _citations(c)
            if cites:
                out.append({"text": "", "citations": cites, "table": True})


def _parse_draft_with_mode(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Numbered paragraphs (headings unnumbered) and whether Pandoc made them."""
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
                return _number(items), True
    return _number(_fallback_parse(path.read_text(encoding="utf-8"), fmt)), False


def parse_draft(path: Path) -> list[dict[str, Any]]:
    """Numbered paragraphs (headings unnumbered) with their citations."""
    return _parse_draft_with_mode(path)[0]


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
        if not item.get("heading") and not item.get("table"):
            n += 1
            item["para"] = n
    return items


def draft_files(project: Project) -> list[Path]:
    if not project.drafts_dir.exists():
        return []
    root = project.drafts_dir.resolve()
    seen: set[Path] = set()
    seen_inodes: set[tuple[int, int]] = set()
    out: list[Path] = []
    for p in sorted(project.drafts_dir.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in DRAFT_SUFFIXES):
            continue
        try:
            resolved = p.resolve()
            resolved.relative_to(root)
        except ValueError:
            continue  # symlink out of drafts/: not a draft of this project
        if resolved in seen:
            continue  # symlink alias of an already-listed draft
        try:
            st = resolved.stat()
            inode = (st.st_dev, st.st_ino)
        except OSError:
            inode = None
        if inode is not None and inode in seen_inodes:
            continue  # hardlink alias of an already-listed draft
        seen.add(resolved)
        if inode is not None:
            seen_inodes.add(inode)
        out.append(resolved)
    return sorted(out)


def chapter_id(path: Path, project: Project) -> str:
    resolved = path.resolve()
    rel = resolved.relative_to(project.drafts_dir.resolve()).with_suffix("")
    stem = re.sub(r"[^a-z0-9]+", "-", str(rel).lower()).strip("-")
    # The suffix keeps drafts/ch1.md and drafts/ch1.typ from sharing one index.
    return f"{stem}-{resolved.suffix.lower().lstrip('.')}"


def index_json_path(project: Project, path: Path) -> Path:
    return project.manuscript_dir / f"{chapter_id(path, project)}.json"


def index_md_path(project: Project, path: Path) -> Path:
    return project.manuscript_dir / f"{chapter_id(path, project)}.md"


# Deterministic section index -------------------------------------------------
def _clip_preview(text: str, max_chars: int = PREVIEW_MAX_CHARS) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return ""
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
    parts = _SENTENCE_END_RE.split(clean)
    preview = parts[0]
    for part in parts[1:]:
        if len(preview) >= 120:
            break
        candidate = f"{preview} {part}"
        preview = candidate
        if len(candidate) > max_chars:
            break
    if len(preview) > max_chars:
        room = max_chars - 1  # leave room for the ellipsis
        cut = preview[:room].rsplit(" ", 1)[0].rstrip(",;:")
        preview = (cut if len(cut) >= room // 2 else preview[:room]) + "…"
    return preview


def _norm_title(title: str) -> str:
    # Match what pandoc's _stringify produces for a heading: strip Pandoc
    # attribute blocks, link targets, images, footnote refs, HTML tags,
    # and emphasis markers.
    cleaned = re.sub(r"\s*\{[^{}]*\}\s*$", "", title)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cleaned)
    cleaned = re.sub(r"\[\^[^\]]*\]", "", cleaned)
    cleaned = re.sub(r"@[\w:\-]+(?:\[[^\]]*\])?", " ", cleaned)
    cleaned = re.sub(r"<((?:https?|mailto):[^>]+)>", r"\1", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    cleaned = re.sub(r"[*_`~]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _fence_opens(line: str, m: re.Match[str]) -> bool:
    """True if a fence match can open a code fence on this line.

    A fence's info string may not contain the fence character (pandoc
    agrees for both backtick and tilde fences): a line like ```code```
    (or ~~~code~~~) is a paragraph with a code span, not a fence.
    """
    return m.group(1)[0] not in line[m.end() :]


def _scan_raw_sections(
    text: str, fmt: str, scan_cites: bool = True
) -> list[dict[str, Any]]:
    lines = re.split(r"\r\n|\n|\r", text)
    if lines and lines[-1] == "" and text.endswith(("\n", "\r")):
        lines.pop()
    if lines and lines[0].startswith("\ufeff"):
        lines[0] = lines[0].lstrip("\ufeff")
    if not lines:
        return []
    start_idx = 0
    if fmt == "markdown" and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() in ("---", "..."):
                start_idx = i + 1
                break
    if start_idx >= len(lines):
        return []

    heading_re = _MD_HEADING_RE if fmt == "markdown" else _TYPST_HEADING_RE
    cite_re = MD_CITE if fmt == "markdown" else TYPST_CITE
    fence_char: str | None = None
    fence_len = 0
    headings: list[tuple[int, int, str]] = []  # (1-based line, level, title)

    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        m_fence = _FENCE_RE.match(line)
        if m_fence and (fence_char is not None or _fence_opens(line, m_fence)):
            tok = m_fence.group(1)
            if fence_char is None:
                fence_char, fence_len = tok[0], len(tok)
            elif (
                tok[0] == fence_char
                and len(tok) >= fence_len
                and not line.strip().lstrip(tok[0])
            ):
                fence_char, fence_len = None, 0
            continue
        if fence_char is not None:
            continue
        m_head = heading_re.match(line)
        if m_head:
            headings.append((idx + 1, len(m_head.group(1)), m_head.group(2).strip()))

    raw_sections: list[dict[str, Any]] = []
    if not headings:
        if not any(lines[i].strip() for i in range(start_idx, len(lines))):
            return []
        raw_sections.append(
            {
                "level": 0,
                "title": "(opening)",
                "start_line": start_idx + 1,
                "end_line": len(lines),
                "is_heading": False,
            }
        )
    else:
        first_line = headings[0][0]
        if any(lines[i].strip() for i in range(start_idx, first_line - 1)):
            raw_sections.append(
                {
                    "level": 0,
                    "title": "(opening)",
                    "start_line": start_idx + 1,
                    "end_line": first_line - 1,
                    "is_heading": False,
                }
            )
        for pos, (ln, lvl, title) in enumerate(headings):
            end_ln = headings[pos + 1][0] - 1 if pos + 1 < len(headings) else len(lines)
            raw_sections.append(
                {
                    "level": lvl,
                    "title": title,
                    "start_line": ln,
                    "end_line": end_ln,
                    "is_heading": True,
                }
            )

    sections: list[dict[str, Any]] = []
    for sec in raw_sections:
        s, e = sec["start_line"], sec["end_line"]
        if not sec["is_heading"]:
            while s < e and not lines[s - 1].strip():
                s += 1
        while e > s and not lines[e - 1].strip():
            e -= 1
        body_start = s if sec["is_heading"] else s - 1
        body_lines = lines[body_start:e]

        prose_chunks: list[str] = []
        count_lines: list[str] = []
        fc: str | None = None
        fl = 0
        prose_done = False
        for bl in body_lines:
            mf = _FENCE_RE.match(bl)
            if mf and (fc is not None or _fence_opens(bl, mf)):
                tok = mf.group(1)
                if fc is None:
                    fc, fl = tok[0], len(tok)
                elif tok[0] == fc and len(tok) >= fl and not bl.strip().lstrip(tok[0]):
                    fc, fl = None, 0
                continue
            if fc is not None:
                continue
            count_lines.append(bl)
            if prose_done:
                continue
            if bl.strip():
                prose_chunks.append(bl.strip())
            elif prose_chunks:
                prose_done = True

        # Word/citation counts cover the section's whole line range (heading
        # line included) but skip fenced code, matching the preview's scan.
        if sec["is_heading"]:
            count_lines.insert(0, lines[s - 1])
        body_text = "\n".join(count_lines)
        cites = (
            sorted({key for key, _loc in cite_re.findall(body_text)})
            if scan_cites
            else []
        )
        sections.append(
            {
                "level": sec["level"],
                "title": sec["title"],
                "start_line": s,
                "end_line": e,
                "start_para": None,
                "end_para": None,
                "words": len(re.findall(r"\w+", body_text)),
                "citations": cites,
                "todos": [],
                "preview": _clip_preview(" ".join(prose_chunks)),
            }
        )
    return sections


def _merge_citations(sec: dict[str, Any], citations: list[str]) -> None:
    for cite in citations:
        key = cite.split(",")[0].lstrip("@")
        if key not in sec["citations"]:
            sec["citations"].append(key)
    sec["citations"].sort()


def _attach_paragraphs(
    sections: list[dict[str, Any]], paragraphs: list[dict[str, Any]]
) -> None:
    if not sections:
        return
    heading_indices = [i for i, s in enumerate(sections) if s["level"] > 0]
    current = 0 if sections[0]["level"] == 0 else None
    next_heading_pos = 0
    for item in paragraphs:
        if item.get("table"):
            if current is None:
                current = 0
            _merge_citations(sections[current], item.get("citations", []))
            continue
        if item.get("heading"):
            norm = _norm_title(item.get("text", ""))
            matched = None
            for pos in range(next_heading_pos, len(heading_indices)):
                sec_idx = heading_indices[pos]
                if _norm_title(sections[sec_idx]["title"]) == norm:
                    matched = pos
                    break
            if matched is not None:
                current = heading_indices[matched]
                next_heading_pos = matched + 1
                _merge_citations(sections[current], item.get("citations", []))
            # Unmatched pandoc heading (e.g. a setext heading the scanner
            # cannot see): keep `current` and do not advance, so later
            # sections stay aligned instead of desyncing by one.
            continue
        if "para" not in item:
            continue
        if current is None:
            current = 0
        sec = sections[current]
        pno = int(item["para"])
        if sec["start_para"] is None:
            sec["start_para"] = pno
        sec["end_para"] = pno
        if _TODO_RE.search(item.get("text", "")):
            sec["todos"].append(pno)
        _merge_citations(sec, item.get("citations", []))


def build_section_index(project: Project, path: Path) -> dict[str, Any]:
    """Build a deterministic section index for one draft file (no LLM call)."""
    text = path.read_text(encoding="utf-8")
    fmt = DRAFT_SUFFIXES[path.suffix.lower()]
    paragraphs, used_pandoc = _parse_draft_with_mode(path)
    numbered = [p for p in paragraphs if "para" in p]
    cites: dict[str, int] = defaultdict(int)
    for p in paragraphs:
        for c in p.get("citations", []):
            cites[c.split(",")[0].lstrip("@")] += 1
    sections = _scan_raw_sections(text, fmt, scan_cites=not used_pandoc)
    _attach_paragraphs(sections, paragraphs)
    return {
        "file": project.rel(path),
        "file_hash": text_hash(text),
        "words": sum(s["words"] for s in sections),
        "paragraphs": len(numbered),
        "indexed": now()[:10],
        "sections": sections,
        "sources_cited": dict(sorted(cites.items())),
    }


def _para_label(sec: dict[str, Any]) -> str:
    sp, ep = sec.get("start_para"), sec.get("end_para")
    if sp is None:
        return ""
    return f"para {sp}" if sp == ep else f"paras {sp}-{ep}"


def render_draft_index(record: dict[str, Any]) -> str:
    header = (
        f"# {record['file']}\n\n"
        f"Deterministic section index ({record['words']} words, "
        f"{record['paragraphs']} paragraphs). Previews are opening text from "
        "the draft (raw source, link URLs stripped). Use the `read` tool with "
        "the line range for a targeted read "
        "(`offset=start_line`, `limit=end_line - start_line + 1`)."
    )
    sections = record.get("sections") or []
    if not sections:
        return header + "\n\n(empty draft file)\n"
    blocks = []
    for sec in sections:
        indent = "  " * max(0, min(sec["level"] - 1, 8))
        loc_parts = [f"lines {sec['start_line']}-{sec['end_line']}"]
        plabel = _para_label(sec)
        if plabel:
            loc_parts.append(plabel)
        loc_parts.append(f"{sec['words']} words")
        lines = [f"{indent}- **{sec['title']}** *({', '.join(loc_parts)})*"]
        meta_bits = []
        if sec.get("citations"):
            meta_bits.append("Cites: " + ", ".join(f"@{k}" for k in sec["citations"]))
        if sec.get("todos"):
            todos = ", ".join(str(n) for n in sec["todos"])
            meta_bits.append(f"TODO: para {todos}")
        if meta_bits:
            lines.append(f"{indent}  " + " · ".join(meta_bits))
        if sec.get("preview"):
            lines.append(f"{indent}  > {sec['preview']}")
        blocks.append("\n".join(lines))
    return header + "\n\n" + "\n".join(blocks) + "\n"


_SECTION_KEYS = {"level", "title", "start_line", "end_line", "words", "citations"}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_section(section: Any) -> bool:
    if not isinstance(section, dict) or not _SECTION_KEYS <= section.keys():
        return False
    return (
        _is_int(section["level"])
        and isinstance(section["title"], str)
        and _is_int(section["start_line"])
        and _is_int(section["end_line"])
        and _is_int(section["words"])
        and isinstance(section["citations"], list)
        and all(isinstance(c, str) for c in section["citations"])
        and (section.get("start_para") is None or _is_int(section["start_para"]))
        and (section.get("end_para") is None or _is_int(section["end_para"]))
        and (
            section.get("todos") is None
            or (
                isinstance(section["todos"], list)
                and all(_is_int(t) for t in section["todos"])
            )
        )
        and (section.get("preview") is None or isinstance(section["preview"], str))
    )


def _valid_index(record: Any) -> bool:
    """A cached index with the keys and types brief/render/citations rely on."""
    if not isinstance(record, dict):
        return False
    if (
        not {
            "file",
            "file_hash",
            "words",
            "paragraphs",
            "sections",
            "sources_cited",
        }
        <= record.keys()
    ):
        return False
    sections = record.get("sections")
    sources_cited = record.get("sources_cited")
    return (
        isinstance(record["file"], str)
        and isinstance(record["file_hash"], str)
        and _is_int(record["words"])
        and _is_int(record["paragraphs"])
        and isinstance(sections, list)
        and all(_valid_section(s) for s in sections)
        and isinstance(sources_cited, dict)
        and all(isinstance(k, str) and _is_int(v) for k, v in sources_cited.items())
    )


def load_or_index_draft(project: Project, path: Path) -> dict[str, Any]:
    """Return cached index if hash matches, else compute in memory (read-only)."""
    current_hash = text_hash(path.read_text(encoding="utf-8"))
    jpath = index_json_path(project, path)
    if jpath.exists():
        cached = read_json(jpath)
        if cached.get("file_hash") == current_hash and _valid_index(cached):
            return cached
    return build_section_index(project, path)


def indexed_on(project: Project, path: Path) -> str:
    """Date a draft was indexed, for 'changed since' checks.

    The cached ``indexed`` date when the cached index matches the file;
    the file's UTC modification date when a usable cached index exists but
    the file has changed since (edited, not yet re-indexed); "" when there
    is no usable cached index (never indexed), so untouched drafts are not
    flagged as changed. UTC matches ``store.now()`` and the session dates
    this is compared against.
    """
    jpath = index_json_path(project, path)
    if not jpath.exists():
        return ""
    cached = read_json(jpath)
    if not _valid_index(cached):
        return ""
    if cached.get("file_hash") == text_hash(path.read_text(encoding="utf-8")):
        indexed = cached.get("indexed", "")
        if isinstance(indexed, str):
            try:
                return datetime.fromisoformat(indexed).date().isoformat()
            except ValueError:
                return ""
        return ""
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).date().isoformat()


def _write_draft_index(project: Project, path: Path, record: dict[str, Any]) -> Path:
    jpath = index_json_path(project, path)
    out = index_md_path(project, path)
    write_json(jpath, record)
    out.write_text(render_draft_index(record), encoding="utf-8")
    return out


def write_citation_index(project: Project) -> None:
    index: dict[str, dict[str, int]] = defaultdict(dict)
    for path in draft_files(project):
        record = load_or_index_draft(project, path)
        rel = project.rel(path)
        for key, count in record["sources_cited"].items():
            if count:
                index[key][rel] = count
    write_json(project.state_dir / "citations.json", index)


def build_manuscript(
    project: Project,
    only: Path | None = None,
    say: Callable[[str], None] = print,
) -> list[Path]:
    """Update deterministic draft indexes and citations.json (no LLM calls)."""
    all_files = draft_files(project)
    if only is not None:
        # A hardlink alias resolves differently from its canonical draft, so
        # its index would be pruned as non-live; index the canonical path.
        resolved = only.resolve()
        canonical = next((p for p in all_files if p == resolved), None)
        if canonical is None:
            try:
                st = only.stat()
                target_inode = (st.st_dev, st.st_ino)
            except OSError:
                target_inode = None
            if target_inode is not None:
                for candidate in all_files:
                    try:
                        st = candidate.stat()
                    except OSError:
                        continue
                    if (st.st_dev, st.st_ino) == target_inode:
                        canonical = candidate
                        break
        targets = [canonical or only]
    else:
        targets = all_files
    changed: list[Path] = []
    for path in targets:
        jpath = index_json_path(project, path)
        current_hash = text_hash(path.read_text(encoding="utf-8"))
        cached = read_json(jpath) if jpath.exists() else {}
        if cached.get("file_hash") != current_hash or not _valid_index(cached):
            changed.append(path)
    done: list[Path] = []
    if changed:
        total = len(changed)
        progress_section(say, f"Indexing {plural(total, 'draft file')}...")
        for index, path in enumerate(changed, start=1):
            progress_status(say, f"[{index}/{total}] indexing {project.rel(path)}")
            record = build_section_index(project, path)
            done.append(_write_draft_index(project, path, record))
            progress_step(
                say,
                index,
                total,
                f"{record['file']}: indexed "
                f"({plural(len(record['sections']), 'section')})",
            )
    # Prune index files for drafts that were deleted or renamed.
    live_ids = {chapter_id(p, project) for p in all_files}
    if project.manuscript_dir.exists():
        for ext in ("*.json", "*.md"):
            for existing in project.manuscript_dir.glob(ext):
                if existing.stem not in live_ids:
                    existing.unlink(missing_ok=True)
    write_citation_index(project)
    return done
