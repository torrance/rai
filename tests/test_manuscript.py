import shutil

import pytest

from rai.manuscript import chapter_id, parse_draft

needs_pandoc = pytest.mark.skipif(not shutil.which("pandoc"), reason="pandoc missing")


def test_manuscript_cli_reports_progress(project):
    from typer.testing import CliRunner

    from rai.cli import app

    path = project.drafts_dir / "article.md"
    path.write_text("# Introduction\n\nOpening prose.\n")
    out = CliRunner().invoke(app, ["--project", str(project.root), "manuscript"])
    assert out.exit_code == 0, out.output
    assert "Indexing 1 draft file..." in out.output
    assert "[1/1] drafts/article.md: indexed" in out.output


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

    from rai.io_utils import read_json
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


def test_symlink_alias_with_wrong_extension_renders_canonical_draft(project):
    import os

    from rai.notes import read_notes

    draft = project.drafts_dir / "real.md"
    draft.write_text("# Real\n\nBody [@k1].\n", encoding="utf-8")
    try:
        os.symlink(draft, project.drafts_dir / "alias.txt")
    except OSError:
        pytest.skip("symlinks unavailable")
    # Resolved target validates as a draft; the canonical draft renders.
    rendered = read_notes(project, "draft_index", file="drafts/alias.txt")
    assert rendered.startswith("# drafts/real.md")


def test_draft_files_dedupes_symlink_aliases(project):
    import json
    import os

    from rai.manuscript import build_manuscript, draft_files

    sub = project.drafts_dir / "sub"
    sub.mkdir()
    real = sub / "real.typ"
    real.write_text("= Real\n\nBody @k2[p. 1].\n", encoding="utf-8")
    try:
        os.symlink(real, project.drafts_dir / "alias.md")
    except OSError:
        pytest.skip("symlinks unavailable")
    assert [p.name for p in draft_files(project)] == ["real.typ"]
    from rai.manuscript import index_md_path

    done = build_manuscript(
        project, only=project.drafts_dir / "alias.md", say=lambda _: None
    )
    assert done == [index_md_path(project, real)]
    build_manuscript(project, say=lambda _: None)
    cites = json.loads(
        (project.state_dir / "citations.json").read_text(encoding="utf-8")
    )
    assert cites == {"k2": {"drafts/sub/real.typ": 1}}


def test_build_manuscript_only_hardlink_indexes_canonical_draft(project):
    import os

    from rai.manuscript import build_manuscript, index_json_path, index_md_path

    a = project.drafts_dir / "hardlink_a.md"
    b = project.drafts_dir / "hardlink_b.md"
    a.write_text("# T\n\nBody.\n", encoding="utf-8")
    try:
        os.link(a, b)
    except OSError:
        pytest.skip("hardlinks unavailable")
    done = build_manuscript(project, only=b.resolve(), say=lambda _: None)
    assert done == [index_md_path(project, a)]
    assert index_json_path(project, a).exists()
    assert not index_json_path(project, b).exists()


def test_malformed_cache_recomputes_and_bad_indexed_date_is_empty(project):
    import json

    from rai.io_utils import write_json
    from rai.manuscript import (
        _valid_index,
        build_manuscript,
        index_json_path,
        indexed_on,
        load_or_index_draft,
    )

    path = project.drafts_dir / "a.md"
    path.write_text("# A\n\nBody.\n", encoding="utf-8")
    build_manuscript(project, say=lambda _: None)
    jpath = index_json_path(project, path)
    record = json.loads(jpath.read_text(encoding="utf-8"))
    record["sections"][0]["level"] = None
    write_json(jpath, record)
    assert _valid_index(record) is False
    # Recomputes instead of raising TypeError in render/brief.
    assert load_or_index_draft(project, path)["sections"][0]["level"] == 1
    record["sections"][0]["level"] = 1
    for bad in (None, "bad", "2026-13-45"):
        record["indexed"] = bad
        write_json(jpath, record)
        assert indexed_on(project, path) == ""


def test_indented_fence_does_not_swallow_headings(project):
    from rai.manuscript import build_section_index

    path = project.drafts_dir / "a.md"
    path.write_text("# A\n\n    ```\n\n# B\n\nBody.\n", encoding="utf-8")
    record = build_section_index(project, path)
    assert [s["title"] for s in record["sections"]] == ["A", "B"]


@needs_pandoc
def test_pandoc_heading_attributes_attach_paragraphs(project):
    from rai.manuscript import build_section_index

    path = project.drafts_dir / "a.md"
    path.write_text(
        "# Pre\n\nLead para.\n\n# Intro {#sec:intro}\n\nFirst para.\n\n"
        "# Next\n\nSecond para.\n",
        encoding="utf-8",
    )
    record = build_section_index(project, path)
    pre, intro, nxt = record["sections"]
    assert (pre["start_para"], pre["end_para"]) == (1, 1)
    assert (intro["start_para"], intro["end_para"]) == (2, 2)
    assert (nxt["start_para"], nxt["end_para"]) == (3, 3)


def test_clip_preview_keeps_long_token_after_short_sentence():
    from rai.manuscript import _clip_preview

    preview = _clip_preview("Short. " + "x" * 300)
    assert len(preview) == 240
    assert preview.endswith("…")
    assert preview.startswith("Short. xxx")


def test_vertical_tab_does_not_inflate_line_numbers():
    from rai.manuscript import _scan_raw_sections

    sections = _scan_raw_sections("# A\nline with \v tab\n# B\nnext\n", "markdown")
    by_title = {s["title"]: s for s in sections}
    assert by_title["B"]["start_line"] == 3


@needs_pandoc
def test_section_citations_have_no_regex_noise(project):
    from rai.manuscript import build_section_index

    path = project.drafts_dir / "a.md"
    # NB: a bare https://example.com/@handle IS a Pandoc citation (AuthorInText
    # node in the autolink text), so the URL case uses the angle form, which
    # Pandoc parses as a plain Link.
    path.write_text(
        "# Head\n\n"
        "Text `@fake1` <!-- @fake2 --> <https://example.com/@fake3> "
        "[-@suppressed2020] real [@real2020].\n",
        encoding="utf-8",
    )
    record = build_section_index(project, path)
    cites = record["sections"][0]["citations"]
    assert "real2020" in cites
    assert "suppressed2020" in cites
    assert not {"fake1", "fake2", "fake3"} & set(cites)


def test_record_words_equal_sum_of_section_words(project):
    from rai.manuscript import build_section_index

    path = project.drafts_dir / "a.md"
    path.write_text(
        "---\ntitle: Some Frontmatter Words\n---\n\n"
        "# Sec\n\nBody words here.\n\n```\ncode fence words galore\n```\n",
        encoding="utf-8",
    )
    record = build_section_index(project, path)
    assert record["words"] == sum(s["words"] for s in record["sections"]) == 4


def test_todo_flags_word_boundaries_only(project):
    from rai.manuscript import build_section_index

    path = project.drafts_dir / "a.md"
    path.write_text(
        "# S\n\nTODOs are fine.\n\nTODO fix this.\n\n"
        "TO DO later.\n\nThings to do here.\n",
        encoding="utf-8",
    )
    record = build_section_index(project, path)
    assert record["sections"][0]["todos"] == [2, 3]


def test_build_manuscript_reuses_draft_cache_for_citations(project, monkeypatch):
    import json

    import rai.manuscript as ms

    d1 = project.drafts_dir / "ch1.md"
    d2 = project.drafts_dir / "ch2.md"
    d1.write_text("# One\n\nText [@alpha, p. 1; @beta].\n", encoding="utf-8")
    d2.write_text("# Two\n\nText [@beta, p. 2].\n", encoding="utf-8")

    calls: list[str] = []
    real_parse = ms._parse_draft_with_mode

    def spy_parse(path):
        calls.append(path.name)
        return real_parse(path)

    monkeypatch.setattr(ms, "_parse_draft_with_mode", spy_parse)

    ms.build_manuscript(project, say=lambda _: None)
    assert len(calls) == 2
    assert json.loads(
        (project.state_dir / "citations.json").read_text(encoding="utf-8")
    ) == {
        "alpha": {"drafts/ch1.md": 1},
        "beta": {"drafts/ch1.md": 1, "drafts/ch2.md": 1},
    }

    calls.clear()
    ms.build_manuscript(project, say=lambda _: None)
    assert calls == []

    d1.write_text("# One\n\nUpdated [@alpha, p. 1] and [@gamma].\n", encoding="utf-8")
    calls.clear()
    ms.build_manuscript(project, say=lambda _: None)
    assert calls == ["ch1.md"]
    assert json.loads(
        (project.state_dir / "citations.json").read_text(encoding="utf-8")
    ) == {
        "alpha": {"drafts/ch1.md": 1},
        "beta": {"drafts/ch2.md": 1},
        "gamma": {"drafts/ch1.md": 1},
    }


def test_valid_index_requires_valid_sources_cited(project):
    from rai.manuscript import _valid_index, build_section_index

    path = project.drafts_dir / "a.md"
    path.write_text("# A\n\nBody [@k1].\n", encoding="utf-8")
    record = build_section_index(project, path)
    assert _valid_index(record) is True

    missing = dict(record)
    missing.pop("sources_cited")
    assert _valid_index(missing) is False

    for bad in (None, [], {"k1": "1"}, {"k1": True}, {1: 1}):
        mutated = dict(record)
        mutated["sources_cited"] = bad
        assert _valid_index(mutated) is False
