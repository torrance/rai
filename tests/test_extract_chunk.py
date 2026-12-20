import posixpath
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf
import pytest

import rai.extract as extract_module
from rai.chunk import make_chunks, make_units, marked_text
from rai.extract import _plain, extract

from .conftest import SAMPLE


def _make_epub(
    path: Path,
    chapters: list[tuple[str, str, str]],
    *,
    toc: list[str] | None = None,
    nav_map: str | None = None,
    ncx_path: str = "toc.ncx",
    title: str = "Test Book",
    creator: str | None = "A. Writer",
    date: str | None = "2024",
) -> Path:
    """A minimal EPUB 2 with one XHTML file per chapter."""
    manifest = "\n".join(
        f'<item id="{cid}" href="{name}" media-type="application/xhtml+xml"/>'
        for cid, name, _ in chapters
    )
    spine = "\n".join(f'<itemref idref="{cid}"/>' for cid, _, _ in chapters)
    ncx_dir = posixpath.dirname(ncx_path)
    nav_points = nav_map or ""
    if nav_map is None and toc:
        nav_points = "\n".join(
            f'<navPoint id="n{i}" playOrder="{i}"><navLabel><text>{escape(label)}'
            "</text></navLabel>"
            f'<content src="{posixpath.relpath(name, ncx_dir or ".")}"/>'
            "</navPoint>"
            for i, (label, (_, name, _)) in enumerate(
                zip(toc, chapters, strict=False), 1
            )
        )
    creator_xml = (
        f"<dc:creator>{escape(creator)}</dc:creator>" if creator is not None else ""
    )
    date_xml = f"<dc:date>{escape(date)}</dc:date>" if date is not None else ""
    opf = f"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="id" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>{escape(title)}</dc:title>
    {creator_xml}
    {date_xml}
    <dc:identifier id="id">test-book</dc:identifier>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="ncx" href="{ncx_path}" media-type="application/x-dtbncx+xml"/>
    {manifest}
  </manifest>
  <spine toc="ncx">{spine}</spine>
</package>"""
    ncx = f"""<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="test-book"/></head>
  <docTitle><text>{escape(title)}</text></docTitle>
  <navMap>{nav_points}</navMap>
</ncx>"""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
        z.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?>'
            '<container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        z.writestr("OEBPS/content.opf", opf)
        z.writestr(f"OEBPS/{ncx_path}", ncx)
        for cid, name, body in chapters:
            z.writestr(
                f"OEBPS/{name}",
                '<?xml version="1.0" encoding="utf-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml">'
                f"<head><title>{escape(cid)}</title></head><body>{body}</body></html>",
            )
    return path


def test_plain_text_blocks_have_headings_and_paras():
    result = _plain(SAMPLE)
    paras = [b for b in result.blocks if b["kind"] == "paragraph"]
    assert len(paras) == 3
    assert paras[0]["para"] == 1
    assert paras[-1]["heading_path"] == "Labour and platforms > Evidence"
    assert "algorithmic management. Workers are" in paras[0]["text"]


def test_hyphenation_is_rejoined():
    result = _plain("A long word: algo-\nrithmic management.")
    assert "algorithmic" in result.blocks[0]["text"]


def test_epub_div_paragraphs_use_toc_heading(tmp_path: Path):
    path = _make_epub(
        tmp_path / "div.epub",
        [
            (
                "c1",
                "ch1.xhtml",
                '<div class="heading">Chapter One</div>'
                '<div class="body">First paragraph.</div>'
                '<div class="body">Second <span>paragraph</span> continues.</div>',
            )
        ],
        toc=["Chapter One"],
    )
    result = extract(path)
    assert result.status == "ok"
    assert [b["text"] for b in result.blocks] == [
        "Chapter One",
        "First paragraph.",
        "Second paragraph continues.",
    ]
    assert [b["kind"] for b in result.blocks] == ["paragraph"] * 3
    assert [b["para"] for b in result.blocks] == [1, 2, 3]
    assert all(b["chapter"] == 1 for b in result.blocks)
    assert all(b["heading_path"] == "Chapter One" for b in result.blocks)


def test_epub_semantic_markup_is_walked_once(tmp_path: Path):
    path = _make_epub(
        tmp_path / "semantic.epub",
        [
            (
                "c1",
                "ch1.xhtml",
                "<h1>Chapter One</h1>"
                "<p>Opening paragraph.</p>"
                "<!-- editorial note, not text -->"
                "<blockquote><p>Quoted text.</p></blockquote>"
                "<ul><li>List item.</li></ul>"
                "<section><hgroup><h2>Subsection</h2></hgroup>"
                "<p>Nested paragraph.</p></section>",
            )
        ],
        toc=["Chapter One"],
    )
    result = extract(path)
    assert [b["text"] for b in result.blocks] == [
        "Chapter One",
        "Opening paragraph.",
        "Quoted text.",
        "List item.",
        "Subsection",
        "Nested paragraph.",
    ]
    assert [b["kind"] for b in result.blocks] == [
        "heading",
        "paragraph",
        "quote",
        "paragraph",
        "heading",
        "paragraph",
    ]
    assert result.blocks[2]["heading_path"] == "Chapter One"
    assert result.blocks[5]["heading_path"] == "Chapter One > Subsection"


def test_epub_nested_selected_tags_are_not_duplicated(tmp_path: Path):
    path = _make_epub(
        tmp_path / "nested.epub",
        [
            (
                "c1",
                "ch1.xhtml",
                "<blockquote><p>Quoted text.</p></blockquote>"
                "<ol><li><p>Nested item.</p></li></ol>",
            )
        ],
        toc=["Chapter One"],
    )
    result = extract(path)
    assert [b["text"] for b in result.blocks] == ["Quoted text.", "Nested item."]
    assert [b["kind"] for b in result.blocks] == ["quote", "paragraph"]
    assert sum(len(b["text"].split()) for b in result.blocks) == 4


def test_epub_missing_metadata_does_not_crash(tmp_path: Path):
    path = _make_epub(
        tmp_path / "metadata.epub",
        [("c1", "ch1.xhtml", "<p>Text.</p>")],
        creator="",
        date="",
    )
    result = extract(path)
    assert result.metadata == {"title": "Test Book", "authors": [], "year": ""}
    assert result.blocks[0]["text"] == "Text."


def test_epub_without_toc_still_extracts(tmp_path: Path):
    path = _make_epub(
        tmp_path / "no-toc.epub",
        [("c1", "ch1.xhtml", '<div class="body">Text.</div>')],
    )
    result = extract(path)
    assert result.blocks[0]["text"] == "Text."
    assert result.blocks[0]["heading_path"] == ""


def test_epub_nested_toc_section_title_wins(tmp_path: Path):
    nav_map = (
        '<navPoint id="n1" playOrder="1">'
        "<navLabel><text>Part One</text></navLabel>"
        '<content src="ch1.xhtml"/>'
        '<navPoint id="n1a" playOrder="2">'
        "<navLabel><text>First</text></navLabel>"
        '<content src="ch1.xhtml#first"/>'
        "</navPoint></navPoint>"
    )
    path = _make_epub(
        tmp_path / "nested-toc.epub",
        [("c1", "ch1.xhtml", '<div class="body">Text.</div>')],
        nav_map=nav_map,
    )
    result = extract(path)
    assert result.blocks[0]["heading_path"] == "Part One"


def test_epub_ncx_in_subdirectory_resolves_its_links(tmp_path: Path):
    path = _make_epub(
        tmp_path / "subdir-ncx.epub",
        [("c1", "ch1.xhtml", "<p>Text.</p>")],
        toc=["Chapter One"],
        ncx_path="nav/toc.ncx",
    )
    result = extract(path)
    assert result.blocks[0]["heading_path"] == "Chapter One"


def test_pdf_page_labels(tmp_path: Path):
    path = tmp_path / "doc.pdf"
    doc = pymupdf.open()
    for i in range(4):
        page = doc.new_page()
        page.insert_text((72, 72), f"Paragraph text on page {i}. " * 12)
    doc.set_page_labels(
        [
            {"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
            {"startpage": 2, "prefix": "", "style": "D", "firstpagenum": 1},
        ]
    )
    doc.save(path)
    result = extract(path, pdf_engine="pymupdf")
    labels = [b["page_label"] for b in result.blocks]
    assert labels[0] == "i"
    assert "1" in labels and "2" in labels


def test_docling_import_errors_are_not_silently_replaced(tmp_path: Path, monkeypatch):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4")

    def fail(_path):
        raise ImportError("no docling")

    monkeypatch.setattr(extract_module, "_pdf_docling", fail)
    with pytest.raises(ImportError):
        extract(path, pdf_engine="docling")


def _pdf_with_toc(path: Path, toc: list[list]) -> Path:
    doc = pymupdf.open()
    doc.new_page()
    if toc:
        doc.set_toc(toc)
    doc.save(path)
    doc.close()
    return path


def test_pdf_docling_heading_hierarchy_is_opt_in():
    pytest.importorskip("docling", reason="run `uv sync` to install Docling")
    default = extract_module._docling_options()
    assert default.heading_hierarchy_options.enabled is False

    options = extract_module._docling_options(enabled=True)
    assert options.heading_hierarchy_options.enabled is True
    assert options.heading_hierarchy_options.use_bookmarks is True
    assert options.heading_hierarchy_options.use_numbering is True
    assert options.heading_hierarchy_options.use_style is True


def test_pdf_hierarchical_outline_detection(tmp_path: Path):
    plain = _pdf_with_toc(tmp_path / "plain.pdf", [])
    assert extract_module._has_hierarchical_outline(plain) is False

    flat = _pdf_with_toc(tmp_path / "flat.pdf", [[1, "Chapter One", 1]])
    assert extract_module._has_hierarchical_outline(flat) is False

    hierarchical = _pdf_with_toc(
        tmp_path / "hierarchical.pdf",
        [[1, "Part One", 1], [2, "Chapter One", 1]],
    )
    assert extract_module._has_hierarchical_outline(hierarchical) is True


def test_pdf_options_follow_outline_depth(tmp_path: Path):
    pytest.importorskip("docling", reason="run `uv sync` to install Docling")
    flat = _pdf_with_toc(tmp_path / "flat.pdf", [[1, "Chapter One", 1]])
    hierarchical = _pdf_with_toc(
        tmp_path / "hierarchical.pdf",
        [[1, "Part One", 1], [2, "Chapter One", 1]],
    )
    assert extract_module._pdf_options(flat).heading_hierarchy_options.enabled is False
    assert (
        extract_module._pdf_options(hierarchical).heading_hierarchy_options.enabled
        is True
    )


def test_chunks_cover_every_block_and_respect_size():
    blocks = _plain(SAMPLE * 20).blocks
    chunks = make_chunks(blocks, min_tokens=30, max_tokens=120)
    covered = set()
    for c in chunks:
        covered.update(range(c["first_block"], c["last_block"] + 1))
    assert covered == {b["seq"] for b in blocks}
    assert all(c["loc_label"] for c in chunks)


def test_units_and_markers():
    blocks = _plain(SAMPLE).blocks
    units = make_units(blocks, 10, 40, single_unit_tokens=10)
    assert len(units) >= 1
    text = marked_text(units[0]["blocks"])
    assert "[para 1]" in text


def test_epub_front_matter_and_toc_headings_with_div_bodies(tmp_path: Path):
    nav_map = "".join(
        f'<navPoint id="n{i}" playOrder="{i}"><navLabel><text>{label}</text>'
        f'</navLabel><content src="{name}"/></navPoint>'
        for i, (label, name) in enumerate(
            [("Chapter One", "ch1.xhtml"), ("Chapter Two", "ch2.xhtml")], 1
        )
    )
    path = _make_epub(
        tmp_path / "front-matter.epub",
        [
            ("front", "front.xhtml", '<div class="body">Title page.</div>'),
            (
                "c1",
                "ch1.xhtml",
                '<div class="body">Chapter one body.</div>'
                '<div class="body">More one.</div>',
            ),
            (
                "c2",
                "ch2.xhtml",
                '<div class="body">Chapter two body.</div>',
            ),
        ],
        nav_map=nav_map,
    )
    result = extract(path)
    assert result.status == "ok"
    by_text = {b["text"]: b for b in result.blocks}
    assert by_text["Title page."]["heading_path"] == ""
    assert by_text["Chapter one body."]["heading_path"] == "Chapter One"
    assert by_text["Chapter two body."]["heading_path"] == "Chapter Two"
