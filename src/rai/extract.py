"""Turn source files into ordered blocks with citable locations.

Every extractor returns the same shape: a list of dicts with ``seq``, ``kind``,
``heading_path``, ``text`` and whichever location fields the format supports
(``page_index``/``page_label`` for PDF, ``chapter``/``para`` for EPUB,
``para``/``anchor`` for HTML and text).
"""

from __future__ import annotations

import os
import posixpath
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

PDF_SUFFIXES = {".pdf"}
EPUB_SUFFIXES = {".epub"}
HTML_SUFFIXES = {".html", ".htm", ".xhtml"}
TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
SUPPORTED = PDF_SUFFIXES | EPUB_SUFFIXES | HTML_SUFFIXES | TEXT_SUFFIXES

SKIP_LABELS = {"page_header", "page_footer", "picture"}
HEADING_LABELS = {"title", "section_header"}


@dataclass
class Extracted:
    blocks: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    detail: str = ""
    pages: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Rejoin line-end hyphenation and collapse whitespace."""
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class _Headings:
    """Track the current heading path as headings of different levels appear."""

    def __init__(self) -> None:
        self.stack: list[tuple[int, str]] = []

    def push(self, level: int, title: str) -> None:
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, title))

    @property
    def path(self) -> str:
        return " > ".join(t for _, t in self.stack)


def extract(path: Path, pdf_engine: str = "docling") -> Extracted:
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        result = _pdf_docling(path) if pdf_engine == "docling" else _pdf_pymupdf(path)
        _apply_page_labels(path, result)
        _quality_gate(result)
        return result
    if suffix in EPUB_SUFFIXES:
        return _epub(path)
    if suffix in HTML_SUFFIXES:
        return _html(path.read_text(encoding="utf-8", errors="replace"))
    if suffix in TEXT_SUFFIXES:
        return _plain(path.read_text(encoding="utf-8", errors="replace"))
    return Extracted(status="failed", detail=f"unsupported file type {suffix}")


# PDF -------------------------------------------------------------------------
def _docling_options(*, enabled: bool = False):
    """The PDF pipeline options shared by extraction and its tests."""
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.pipeline_options import (
        HeadingHierarchyOptions,
        PdfPipelineOptions,
    )

    options = PdfPipelineOptions(
        # The PDF layout model flags section headers without a level. Only run
        # Docling's hierarchy pass when the PDF outline has depth to anchor it;
        # otherwise typography and numbering invent parents from bylines,
        # copyright pages and numbered prose.
        heading_hierarchy_options=HeadingHierarchyOptions(enabled=enabled),
    )
    options.do_ocr = False  # scanned PDFs are flagged; OCR them with OCRmyPDF
    # The installed PyTorch build chooses the available backend. Construct this
    # here, after the project's .env is loaded, so DOCLING_DEVICE is honoured;
    # `cpu` is useful while Ollama is using the GPU.
    options.accelerator_options = AcceleratorOptions()
    return options


def _has_hierarchical_outline(path: Path) -> bool:
    """Whether the PDF outline has at least two levels to anchor hierarchy."""
    import pymupdf

    try:
        with pymupdf.open(path) as doc:
            toc = doc.get_toc(simple=True)
    except Exception:  # noqa: BLE001 - an unreadable outline means flat headings
        return False
    levels = {level for level, title, _page in toc if (title or "").strip()}
    return len(levels) > 1


def _pdf_options(path: Path):
    return _docling_options(enabled=_has_hierarchical_outline(path))


_DOCLING_LOCK = threading.Lock()
_DOCLING_CONVERTERS: dict[bool, Any] = {}


def _get_docling_converter(enabled: bool) -> Any:
    from .config import MODEL_CACHE

    os.environ.setdefault("HF_HOME", str(MODEL_CACHE))  # before Docling imports
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, PdfFormatOption

    with _DOCLING_LOCK:
        converter = _DOCLING_CONVERTERS.get(enabled)
        if converter is None:
            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_options=_docling_options(enabled=enabled)
                    )
                }
            )
            _DOCLING_CONVERTERS[enabled] = converter
        return converter


def _pdf_docling(path: Path) -> Extracted:
    converter = _get_docling_converter(_has_hierarchical_outline(path))
    doc = converter.convert(str(path)).document
    result = Extracted(pages=len(getattr(doc, "pages", {}) or {}))
    headings = _Headings()
    for item, _level in doc.iterate_items():
        raw_label = getattr(item, "label", "")
        label = str(getattr(raw_label, "value", raw_label))
        if label in SKIP_LABELS:
            continue
        if label == "table" and hasattr(item, "export_to_markdown"):
            text = item.export_to_markdown(doc)
        else:
            text = getattr(item, "text", "") or ""
        text = clean_text(text)
        if not text:
            continue
        prov = getattr(item, "prov", None) or []
        page_no = prov[0].page_no if prov else None
        if label in HEADING_LABELS:
            level = 0 if label == "title" else int(getattr(item, "level", 1) or 1)
            headings.push(level, text[:120])
            kind = "heading"
        elif label == "footnote":
            kind = "footnote"
        elif label == "table":
            kind = "table"
        else:
            kind = "paragraph"
        result.blocks.append(
            {
                "seq": len(result.blocks),
                "kind": kind,
                "heading_path": headings.path,
                "text": text,
                "page_index": page_no,
            }
        )
    return result


def _pdf_pymupdf(path: Path) -> Extracted:
    import pymupdf

    result = Extracted()
    with pymupdf.open(path) as doc:
        result.pages = doc.page_count
        for index, page in enumerate(doc, start=1):
            for block in page.get_text("blocks", sort=True):
                text = clean_text(block[4])
                if not text or re.fullmatch(r"[\divxlc]+", text, re.IGNORECASE):
                    continue  # bare page numbers
                result.blocks.append(
                    {
                        "seq": len(result.blocks),
                        "kind": "paragraph",
                        "heading_path": "",
                        "text": text,
                        "page_index": index,
                    }
                )
    return result


def _apply_page_labels(path: Path, result: Extracted) -> None:
    """Map 1-based page indices to printed page labels where the PDF has them."""
    labels: dict[int, str] = {}
    try:
        import pymupdf

        with pymupdf.open(path) as doc:
            result.pages = result.pages or doc.page_count
            for index, page in enumerate(doc, start=1):
                label = page.get_label()
                if label:
                    labels[index] = label
    except Exception:  # noqa: BLE001 - labels are a nicety, not a requirement
        labels = {}
    for block in result.blocks:
        index = block.get("page_index")
        if index is None:
            continue
        # Without printed labels, fall back to the file's page number.
        block["page_label"] = labels.get(index, str(index))
    if not labels:
        note = "no printed page labels; locations use the file's page numbers"
        result.detail = f"{result.detail}; {note}".strip("; ")


def _quality_gate(result: Extracted) -> None:
    words = sum(len(b["text"].split()) for b in result.blocks)
    pages = max(result.pages, 1)
    per_page = words / pages
    if per_page < 30:
        result.status = "needs_ocr"
        result.detail = f"{per_page:.0f} words per page; run OCRmyPDF and re-ingest"
    elif per_page < 100:
        result.status = "low_text"
        result.detail = f"only {per_page:.0f} words per page; check with rai inspect"


# EPUB ------------------------------------------------------------------------
_EPUB_HEADING_TAGS = {f"h{level}" for level in range(1, 7)}
_EPUB_BLOCK_TAGS = {
    "address",
    "article",
    "aside",
    "blockquote",
    "body",
    "caption",
    "colgroup",
    "dd",
    "details",
    "div",
    "dl",
    "dt",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "header",
    "hgroup",
    "hr",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "summary",
    "table",
    "tbody",
    "td",
    "tfoot",
    "th",
    "thead",
    "tr",
    "ul",
}
_EPUB_SKIP_TAGS = {
    "head",
    "image",
    "img",
    "link",
    "meta",
    "script",
    "style",
    "svg",
    "title",
}
_EPUB_BLOCK_NAMES = tuple(_EPUB_BLOCK_TAGS | _EPUB_HEADING_TAGS)
_EPUB_SKIP_NAMES = tuple(_EPUB_SKIP_TAGS)


@dataclass
class _EpubChapter:
    """Collect the blocks of one spine document and number its paragraphs."""

    blocks: list[dict[str, Any]]
    number: int
    headings: _Headings = field(default_factory=_Headings)
    para: int = 0

    def add(self, text: str, kind: str, quote: bool = False) -> None:
        if kind != "heading":
            self.para += 1
        self.blocks.append(
            {
                "seq": len(self.blocks),
                "kind": "quote" if quote and kind != "heading" else kind,
                "heading_path": self.headings.path,
                "text": text,
                "chapter": self.number,
                "para": self.para if kind != "heading" else None,
            }
        )


def _epub_name(href: str) -> str:
    """The manifest path in a TOC href, without its fragment or escapes."""
    return posixpath.normpath(unquote(urlsplit(href).path))


def _epub_toc_titles(book: Any) -> dict[str, str]:
    """Map each spine document to the title its TOC entry gives it."""
    from ebooklib import epub

    # EbookLib resolves EPUB 3 nav links against the nav document, but leaves
    # NCX content src values as written, i.e. relative to the NCX file.
    items = list(book.get_items())
    base = ""
    if not any(isinstance(item, epub.EpubNav) for item in items):
        ncx = next((item for item in items if isinstance(item, epub.EpubNcx)), None)
        if ncx is not None:
            base = posixpath.dirname(ncx.get_name())

    def path_of(href: str) -> str:
        path = unquote(urlsplit(href).path)
        if base:
            path = posixpath.join(base, path)
        return posixpath.normpath(path)

    titles: dict[str, str] = {}

    def visit(entries: Any) -> None:
        for item in entries:
            if isinstance(item, tuple):
                visit([item[0]])  # the section's own href/title comes first
                visit(item[1])
            elif isinstance(item, (epub.Link, epub.Section)) and item.href:
                title = clean_text(item.title or "")
                if title:
                    titles.setdefault(path_of(item.href), title)

    visit(book.toc)
    return titles


def _epub_metadata(book: Any) -> dict[str, Any]:
    titles = book.get_metadata("DC", "title")
    creators = book.get_metadata("DC", "creator")
    dates = book.get_metadata("DC", "date")
    return {
        "title": str(titles[0][0]) if titles and titles[0][0] else "",
        "authors": [str(c[0]) for c in creators if c and c[0]],
        "year": str(dates[0][0])[:4] if dates and dates[0][0] else "",
    }


def _epub(path: Path) -> Extracted:
    from bs4 import BeautifulSoup, Comment, NavigableString, Tag
    from ebooklib import ITEM_DOCUMENT, epub

    def has_block(el: Any) -> bool:
        return el.find(_EPUB_BLOCK_NAMES) is not None

    def walk(el: Any, chapter: _EpubChapter, quote: bool = False) -> None:
        for child in el.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                text = clean_text(str(child))
                if text:
                    chapter.add(text, "paragraph", quote)
                continue
            if not isinstance(child, Tag) or child.name in _EPUB_SKIP_TAGS:
                continue
            if child.name in _EPUB_HEADING_TAGS:
                text = clean_text(child.get_text(" "))
                if text:
                    chapter.headings.push(int(child.name[1]), text[:120])
                    chapter.add(text, "heading")
                continue
            # A leaf block is the paragraph unit. Calibre/Kobo EPUBs often use
            # <div> where a normal EPUB uses <p>; both become one block here.
            # Containers are walked so their text is emitted exactly once.
            if has_block(child):
                walk(child, chapter, quote or child.name == "blockquote")
            else:
                text = clean_text(child.get_text(" "))
                if text:
                    chapter.add(text, "paragraph", quote or child.name == "blockquote")

    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    result = Extracted(metadata=_epub_metadata(book))
    titles = _epub_toc_titles(book)
    chapter = 0
    for idref, _linear in book.spine:
        item = book.get_item_with_id(idref)
        if item is None or item.get_type() != ITEM_DOCUMENT:
            continue
        soup = BeautifulSoup(item.get_content(), "html.parser")
        body = soup.body
        if body is None:
            continue
        for tag in body.find_all(_EPUB_SKIP_NAMES):
            tag.decompose()
        chapter_no = chapter + 1
        section = _EpubChapter(result.blocks, chapter_no)
        title = titles.get(_epub_name(item.get_name()))
        if title:
            # The TOC is the EPUB-native chapter structure. A real <h1> in the
            # document replaces this seed because push(1, ...) pops it.
            section.headings.push(1, clean_text(title)[:120])
        start = len(result.blocks)
        walk(body, section)
        if len(result.blocks) > start:
            chapter = chapter_no
    return result


# HTML and text ---------------------------------------------------------------
def _html(html: str) -> Extracted:
    import trafilatura

    markdown = trafilatura.extract(
        html,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        favor_recall=True,
    )
    metadata = trafilatura.extract_metadata(html)
    result = _plain(markdown or "", anchors=True)
    if metadata is not None:
        result.metadata = {
            "title": metadata.title or "",
            "authors": [a.strip() for a in (metadata.author or "").split(";") if a],
            "year": (metadata.date or "")[:4],
            "url": metadata.url or "",
        }
    if not result.blocks:
        result.status = "low_text"
        result.detail = "no main text found in the page"
    return result


def _plain(text: str, anchors: bool = False) -> Extracted:
    result = Extracted()
    headings = _Headings()
    para = 0
    for raw in re.split(r"\n\s*\n", text):
        chunk = raw.strip()
        if not chunk:
            continue
        match = re.match(r"^(#{1,6})\s+(.*)", chunk)
        if match and "\n" not in chunk:
            title = clean_text(match.group(2))
            headings.push(len(match.group(1)), title[:120])
            result.blocks.append(
                {
                    "seq": len(result.blocks),
                    "kind": "heading",
                    "heading_path": headings.path,
                    "text": title,
                    "anchor": title if anchors else None,
                }
            )
            continue
        para += 1
        result.blocks.append(
            {
                "seq": len(result.blocks),
                "kind": "quote" if chunk.startswith(">") else "paragraph",
                "heading_path": headings.path,
                "text": clean_text(chunk.lstrip("> ")),
                "para": para,
                "anchor": (
                    headings.stack[-1][1] if anchors and headings.stack else None
                ),
            }
        )
    return result


def extract_html_string(html: str) -> Extracted:
    """Used by the candidate reader for fetched web pages."""
    return _html(html)
