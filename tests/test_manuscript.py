import shutil

import pytest

from rai.manuscript import chapter_id, parse_draft

needs_pandoc = pytest.mark.skipif(not shutil.which("pandoc"), reason="pandoc missing")


@needs_pandoc
def test_markdown_citations_and_numbering(project):
    path = project.drafts_dir / "01-intro.md"
    path.write_text(
        "# Introduction\n\nPlatforms rate workers [@ruiz2021, p. 4].\n\n"
        "Second paragraph cites two [@ruiz2021; @smith2019, ch. 2]. TODO check.\n"
    )
    paras = parse_draft(path)
    numbered = [p for p in paras if "para" in p]
    assert [p["para"] for p in numbered] == [1, 2]
    assert numbered[0]["citations"] == ["@ruiz2021, p. 4"]
    assert "@smith2019, ch. 2" in numbered[1]["citations"]
    assert chapter_id(path, project) == "01-intro-md"


@needs_pandoc
def test_typst_citations(project):
    path = project.drafts_dir / "essay.typ"
    path.write_text("= Essay\n\nA claim @ruiz2021[p. 4].\n\nAnother claim.\n")
    paras = [p for p in parse_draft(path) if "para" in p]
    if not paras or not paras[0]["citations"]:
        pytest.skip("this pandoc build has no Typst citation support")
    assert paras[0]["citations"][0].startswith("@ruiz2021")


def test_section_index_tracks_lines_paras_fences_and_frontmatter(project):
    from rai.manuscript import build_section_index, render_draft_index
    from rai.notes import read_notes

    path = project.drafts_dir / "article.md"
    path.write_text(
        "---\n"
        "title: Sample\n"
        "---\n\n"
        "Opening prose before any heading. Short second sentence.\n\n"
        "# First Section\n\n"
        "First claim with [a link](https://example.com) [@ruiz2021, p. 4]. "
        "TODO fix.\n\n"
        "```python\n"
        "# NOT a heading\n"
        "x = 1\n"
        "```\n\n"
        "## Second Section\n\n" + ("word " * 80).strip() + ".\n",
        encoding="utf-8",
    )
    record = build_section_index(project, path)
    titles = [s["title"] for s in record["sections"]]
    assert titles == ["(opening)", "First Section", "Second Section"]
    opening, first, second = record["sections"]
    assert opening["start_line"] == 5 and opening["end_line"] == 5
    assert (
        opening["preview"] == "Opening prose before any heading. Short second sentence."
    )
    assert first["start_line"] == 7 and first["end_line"] == 14
    assert first["citations"] == ["ruiz2021"]
    assert first["todos"] == [first["start_para"]]
    assert first["preview"].startswith("First claim with a link")
    assert len(second["preview"]) <= 240 and second["preview"].endswith("…")

    rendered = render_draft_index(record)
    assert "lines 7-14" in rendered and "Cites: @ruiz2021" in rendered
    assert read_notes(project, "draft_index", file="drafts/article.md") == rendered
    assert "drafts/article.md" in read_notes(project, "draft_index")
    assert "isn't a file under" in read_notes(
        project, "draft_index", file="../secret.md"
    )


def test_build_manuscript_prunes_deleted_draft_indexes(project):
    from rai.manuscript import build_manuscript, index_json_path, index_md_path

    path = project.drafts_dir / "essay.md"
    path.write_text("# Essay\n\nOne paragraph.\n", encoding="utf-8")
    done = build_manuscript(project, say=lambda _: None)
    assert len(done) == 1
    assert index_json_path(project, path).exists()
    assert index_md_path(project, path).exists()
    # Unchanged draft is skipped.
    assert build_manuscript(project, say=lambda _: None) == []
    # Deleted draft removes its index files.
    path.unlink()
    build_manuscript(project, say=lambda _: None)
    assert not index_json_path(project, path).exists()
    assert not index_md_path(project, path).exists()


def test_indexed_on_distinguishes_never_indexed_cached_and_edited(project):
    import os

    from rai.cards import read_json
    from rai.manuscript import build_manuscript, index_json_path, indexed_on

    path = project.drafts_dir / "a.md"
    path.write_text("# A\n\nBody.\n", encoding="utf-8")
    # Never indexed: no cache, so not flagged as changed.
    assert indexed_on(project, path) == ""
    build_manuscript(project, say=lambda _: None)
    cached = read_json(index_json_path(project, path))
    assert indexed_on(project, path) == cached["indexed"]
    # Edited since indexing (hash differs): the file's mtime date wins.
    path.write_text("# A\n\nEdited.\n", encoding="utf-8")
    os.utime(path, (1_700_000_000, 1_700_000_000))
    assert indexed_on(project, path) == "2023-11-14"


def test_draft_path_guards_reject_non_drafts(project):
    from typer.testing import CliRunner

    from rai.cli import app
    from rai.notes import read_notes

    (project.drafts_dir / "notes.txt").write_text("hi", encoding="utf-8")
    assert "isn't a draft file under" in read_notes(
        project, "draft_index", file="drafts/notes.txt"
    )
    assert "isn't a draft file under" in read_notes(
        project, "draft_index", file="drafts"
    )
    result = CliRunner().invoke(
        app,
        [
            "--project",
            str(project.root),
            "manuscript",
            str(project.drafts_dir / "notes.txt"),
        ],
    )
    assert result.exit_code == 1
    assert "is not a draft file under" in result.output
    draft = project.drafts_dir / "ok.md"
    draft.write_text("# OK\n\nBody.\n", encoding="utf-8")
    result = CliRunner().invoke(
        app, ["--project", str(project.root), "manuscript", str(draft)]
    )
    assert result.exit_code == 0, result.output
    assert "1 draft file(s) indexed." in result.output
