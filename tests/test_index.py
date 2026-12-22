import json

import numpy as np
import pytest

from rai.ingest import ingest_local, reembed_library
from rai.locate import (
    locate,
    outline,
    read_location,
    resolve_location,
    resolve_location_parts,
)
from rai.memory import CommitmentsStore
from rai.notes import read_notes
from rai.output import AGENT_MAX_BYTES, MAX_TOOL_OUTPUT_BYTES, tool_result_bytes
from rai.provenance import ToolResult, primary_excerpt_provenance
from rai.search import search, search_with_status
from rai.status import embedding_problem
from rai.store import Store
from rai.verify import verify_quote

from .conftest import SAMPLE, fake_vectors


def _ingest(project):
    (project.sources_local_dir / "riders.md").write_text(SAMPLE)
    (project.sources_local_dir / "riders.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: writer2024\n"
    )
    return ingest_local(project, say=lambda _: None)


def test_local_ingest_skips_readme_and_is_idempotent(project, fake_ollama):
    report = _ingest(project)
    assert report.added == ["writer2024"]
    again = ingest_local(project, say=lambda _: None)
    assert again.unchanged == ["writer2024"] and not again.added


def test_local_ingest_prints_section_and_item_progress(project, fake_ollama):
    (project.sources_local_dir / "riders.md").write_text(SAMPLE)
    (project.sources_local_dir / "riders.md.yaml").write_text("cite_key: writer2024\n")
    messages: list[str] = []
    ingest_local(project, say=messages.append)
    assert messages[0].startswith("Ingesting 1 local source from ")
    assert messages[0].endswith("...")
    assert any(line.startswith("  [1/1] writer2024: added") for line in messages)
    messages.clear()
    ingest_local(project, say=messages.append)
    assert any(line == "  [1/1] writer2024: unchanged" for line in messages)


def test_local_ingest_reports_removed_sources(project, fake_ollama):
    for name in ("one", "two"):
        (project.sources_local_dir / f"{name}.md").write_text(SAMPLE)
        (project.sources_local_dir / f"{name}.md.yaml").write_text(
            f"cite_key: {name}2024\n"
        )
    ingest_local(project, say=lambda _: None)
    (project.sources_local_dir / "two.md").unlink()
    (project.sources_local_dir / "two.md.yaml").unlink()
    messages: list[str] = []
    report = ingest_local(project, say=messages.append)
    assert report.removed == ["two2024"]
    assert "  [1/1] two2024: removed" in messages


def test_reembed_can_change_the_model_and_dimensions(project, fake_ollama, monkeypatch):
    _ingest(project)
    project.models.embedding = "ollama/e2"
    project.models.embedding_dims = 8
    monkeypatch.setattr(
        "rai.ingest.embed_texts",
        lambda p, texts: np.zeros((len(texts), 8), dtype=np.float32),
    )
    assert reembed_library(project) > 0
    store = Store(project)
    assert store.get_meta("embed_ref") == "ollama/e2"
    assert store.get_meta("embed_dims") == "8"
    blob = store.conn.execute("SELECT embedding FROM chunks LIMIT 1").fetchone()[0]
    assert len(blob) == 8 * 4
    store.close()


def test_reembed_on_an_empty_index_updates_the_vector_setup(project):
    project.models.embedding = "ollama/e2"
    project.models.embedding_dims = 8
    assert reembed_library(project) == 0
    store = Store(project)
    assert store.get_meta("embed_ref") == "ollama/e2"
    assert store.get_meta("embed_dims") == "8"
    store.close()


def test_reembed_closes_store_when_embed_texts_raises(
    project, fake_ollama, monkeypatch
):
    _ingest(project)
    closed = []
    orig_close = Store.close

    def tracking_close(self):
        closed.append(True)
        orig_close(self)

    monkeypatch.setattr(Store, "close", tracking_close)
    monkeypatch.setattr(
        "rai.ingest.embed_texts",
        lambda p, texts: (_ for _ in ()).throw(RuntimeError("embed failed")),
    )
    with pytest.raises(RuntimeError, match="embed failed"):
        reembed_library(project)
    assert closed == [True]


def test_search_falls_back_to_keywords_on_an_embedding_change(project, fake_ollama):
    _ingest(project)
    project.models.embedding_dims = 8
    store = Store(project)
    hits, degraded, _warning = search_with_status(store, "deactivation")
    assert hits and "rai reembed" in degraded
    store.close()


def test_search_read_and_verify(project, fake_ollama):
    _ingest(project)
    store = Store(project)
    hits = search(store, "deactivation threat income", limit=3)
    assert hits and hits[0]["cite_key"] == "writer2024"
    assert hits[0]["citation"].startswith("[@writer2024, para")

    read = read_location(store, "writer2024", "para 2", radius=0)
    assert "deactivation" in read["text"]

    exact = verify_quote(
        store, "writer2024", "flexibility is largely illusory", "para 3"
    )
    assert exact["status"] == "exact"
    punctuated = verify_quote(
        store, "writer2024", "flexibility is largely illusory.", "para 3"
    )
    assert punctuated["status"] == "exact"
    near = verify_quote(
        store,
        "writer2024",
        "flexibility is mostly illusory for full-time riders",
        "para 3",
    )
    assert near["status"] in {"near", "not_found"}
    store.close()
    filler = "\n\n".join(
        f"Filler paragraph number {i} about nothing." for i in range(12)
    )
    (project.sources_local_dir / "long.md").write_text(
        "Customers rate every courier after delivery.\n\n" + filler
    )
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    elsewhere = verify_quote(store, "local-long", "rate every courier", "para 12")
    assert elsewhere["status"] == "elsewhere" and elsewhere["location"] == "para 1"
    missing = verify_quote(store, "writer2024", "nothing like this appears anywhere")
    assert missing["status"] == "not_found"
    store.close()


def test_verify_quote_corrects_an_unmarked_mid_sentence_omission(project, fake_ollama):
    (project.sources_local_dir / "quoting.md").write_text(
        "# Quoting\n\n"
        'A note mentions "meditations on anarchism, radical democracy and violence" '
        "before the passage that matters.\n\n"
        'Critics dismiss the positioning. "Even in most convivial communities," '
        'Ruth Kinna points out, "individuals will organize themselves in ways that '
        "advantage some members over others. When it comes to decision-making, "
        'the more articulate, charismatic or knowledgeable are likely to dominate."\n\n'
        'In the same vein, "Anarchism," he declares, "represents not the most '
        "radical form of democracy, but an altogether different paradigm of "
        'collective action."\n'
    )
    (project.sources_local_dir / "quoting.md.yaml").write_text(
        "title: Quoting\nauthors: [A. Writer]\nyear: 2024\ncite_key: quoting2024\n"
    )
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    try:
        elided = verify_quote(
            store,
            "quoting2024",
            '"Even in most convivial communities, individuals will organize '
            "themselves in ways that advantage some members over others. When it "
            "comes to decision-making, the more articulate, charismatic or "
            'knowledgeable are likely to dominate"',
        )
        assert elided["status"] == "near"
        assert "ruth kinna points out" in elided["actual_wording"]
        marked = verify_quote(
            store,
            "quoting2024",
            '"Even in most convivial communities," … "individuals will organize '
            'themselves in ways that advantage some members over others."',
        )
        assert marked["status"] == "near"
        assert "ruth kinna points out" in marked["actual_wording"]
        # The same short prefix occurs earlier in the source; the verifier must
        # keep looking until the suffix is close behind it.
        gordon = verify_quote(
            store,
            "quoting2024",
            '"Anarchism, represents not the most radical form of democracy, but an '
            'altogether different paradigm of collective action."',
        )
        assert gordon["status"] == "near"
        assert "he declares" in gordon["actual_wording"]
        nearest = verify_quote(
            store,
            "quoting2024",
            '"Even in most convivial communities, Ruth Kinna notes, individuals '
            'will arrange themselves to benefit a few members."',
        )
        assert nearest["status"] == "not_found"
        assert nearest["overlap"] >= 70
        assert "convivial" in nearest["nearest_match"]
        assert nearest["nearest_citation"].startswith("[@quoting2024")
        assert nearest["nearest_match"].lstrip('"').startswith("even")
        assert "nearest_location" in nearest
        absent = verify_quote(
            store, "quoting2024", "nothing like this is in the source at all"
        )
        assert absent["status"] == "not_found"
        assert "nearest_match" not in absent
        assert "not verbatim" in absent["advice"]
    finally:
        store.close()


def test_search_can_be_restricted_and_balanced_across_sources(project, fake_ollama):
    _ingest(project)
    (project.sources_local_dir / "other.md").write_text(
        "# Other work\n\nPlatform labour is debated. Managers use dashboards, "
        "and workers organise around scheduling and pay.\n"
    )
    (project.sources_local_dir / "other.md.yaml").write_text(
        "title: Other work\nauthors: [B. Writer]\nyear: 2023\ncite_key: other2023\n"
    )
    ingest_local(project, say=lambda _: None)
    store = Store(project)

    one = search(store, "platform", sources=["writer2024"], limit=10)
    assert one and {hit["cite_key"] for hit in one} == {"writer2024"}
    other = search(store, "platform", sources=["other2023"], limit=10)
    assert other and {hit["cite_key"] for hit in other} == {"other2023"}

    balanced = search(store, "platform", limit=10, per_source_limit=1)
    keys = [hit["cite_key"] for hit in balanced]
    assert len(keys) == len(set(keys))
    assert set(keys) <= {"writer2024", "other2023"}

    with pytest.raises(ValueError, match="No source matches"):
        search(store, "platform", sources=["missing"])
    store.close()


def test_read_location_toc_returns_the_heading_outline(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:toc', 'Book', 'b')"
    )
    source_id = cur.lastrowid
    rows = [
        (source_id, 0, "Preface", "Preface", 1, "i"),
        (source_id, 1, "Preface > Chapter 1", "Chapter 1", 2, "1"),
        (source_id, 2, "Preface > Chapter 1 > Section 1.1", "Section 1.1", 3, "2"),
    ]
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, "
        "page_index, page_label) VALUES(?,?,?,?,?,?,?)",
        [
            (sid, seq, "heading", path, text, page, label)
            for sid, seq, path, text, page, label in rows
        ],
    )
    store.conn.commit()
    toc = read_location(store, source_id, "toc")
    assert toc["range"] == "toc" and toc["cite_key"] == "b"
    assert [h["level"] for h in toc["headings"]] == [1, 2, 3]
    assert [h["location"] for h in toc["headings"]] == ["p. i", "p. 1", "p. 2"]
    assert "text" not in toc
    assert read_location(store, source_id, "TOC")["headings"] == toc["headings"]
    assert read_location(store, source_id, "TOC ")["headings"] == toc["headings"]
    store.close()


def test_toc_level_ignores_separators_inside_a_title(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:toc2', 'T', 't')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, "
        "page_index, page_label) VALUES(?,?,?,?,?,?,?)",
        [
            (
                source_id,
                0,
                "heading",
                "Book > Part > Piece > Two",
                "Piece > Two",
                1,
                "1",
            ),
            (source_id, 1, "heading", "", "Loose heading", 2, "2"),
        ],
    )
    store.conn.commit()
    toc = read_location(store, source_id, "toc")
    assert [h["level"] for h in toc["headings"]] == [3, 1]
    store.close()


def test_read_location_toc_handles_sources_without_headings(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:plain', 'P', 'p')"
    )
    source_id = cur.lastrowid
    store.conn.execute(
        "INSERT INTO blocks(source_id, seq, kind, text, para) "
        "VALUES(?, 0, 'paragraph', 'No headings here.', 1)",
        (source_id,),
    )
    store.conn.commit()
    toc = read_location(store, source_id, "toc")
    assert toc["headings"] == [] and "No headings were extracted" in toc["text"]
    assert "error" in read_location(store, "missing", "toc")
    store.close()


def test_read_location_accepts_the_locations_toc_prints(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:sections', 'S', 's')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, anchor) VALUES(?,?,?,?,?)",
        [
            (
                source_id,
                0,
                "heading",
                "Anarchist Reclamation",
                "Anarchist Reclamation",
            ),
            (source_id, 1, "paragraph", "The text under the heading.", None),
        ],
    )
    store.conn.commit()
    toc = read_location(store, source_id, "toc")
    location = toc["headings"][0]["location"]
    assert location == "section 'Anarchist Reclamation'"
    read = read_location(store, source_id, location, radius=0)
    assert "error" not in read
    assert "text under the heading" in read["text"]
    bare = read_location(store, source_id, "Anarchist Reclamation", radius=0)
    assert "text under the heading" in bare["text"]
    store.close()


def test_chapter_paragraph_ranges_resolve_to_the_whole_range(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:ch', 'C', 'c')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, chapter, para) "
        "VALUES(?,?,?,?,?,?)",
        [(source_id, seq, "paragraph", f"p{seq}", 8, seq) for seq in range(35, 46)],
    )
    store.conn.commit()
    assert resolve_location(store, source_id, "ch. 8, paras 36-44") == (36, 44)
    assert resolve_location(store, source_id, "chapter 8, paragraphs 36-44") == (
        36,
        44,
    )
    # A reversed or absent range must fail, not fall back to one paragraph.
    assert resolve_location(store, source_id, "ch. 8, paras 44-36") is None
    assert resolve_location(store, source_id, "ch. 9, paras 1-4") is None
    store.close()


def test_bare_heading_titles_win_over_directive_words(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:heads', 'H', 'h')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, anchor) VALUES(?,?,?,?,?)",
        [
            (source_id, 0, "heading", "Chapter Overview", "Chapter Overview"),
            (source_id, 1, "heading", "Section Overview", "Section Overview"),
            (source_id, 2, "heading", "100X Renewable", "100X Renewable"),
            (source_id, 3, "heading", "100% Renewable", "100% Renewable"),
        ],
    )
    store.conn.commit()
    assert resolve_location(store, source_id, "Section Overview") == (1, 1)
    assert resolve_location(store, source_id, "section 'Chapter Overview'") == (0, 0)
    # LIKE wildcards in a title must be literal.
    assert resolve_location(store, source_id, "100% Renewable") == (3, 3)
    store.close()


def test_a_missing_location_error_shows_the_toc_headings(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:err', 'E', 'e')"
    )
    source_id = cur.lastrowid
    store.conn.execute(
        "INSERT INTO blocks(source_id, seq, kind, text, anchor) "
        "VALUES(?, 0, 'heading', 'Anarchist Reclamation', 'Anarchist Reclamation')",
        (source_id,),
    )
    store.conn.commit()
    result = read_location(store, source_id, "no such place", radius=0)
    assert "error" in result
    assert "Anarchist Reclamation" in result["error"]
    assert "toc" in result["error"]
    store.close()


def test_toc_for_markdown_uses_seq_locations(project, fake_ollama):
    _ingest(project)
    store = Store(project)
    toc = read_location(store, "writer2024", "toc")
    assert [h["title"] for h in toc["headings"]] == [
        "Labour and platforms",
        "Introduction",
        "Evidence",
    ]
    assert all(h["location"].startswith("seq:") for h in toc["headings"])
    store.close()


def test_read_notes_sources_inventory(project, fake_ollama):
    _ingest(project)
    CommitmentsStore(project).set_reading_status("writer2024", "read")
    (project.state_dir / "citations.json").write_text(
        json.dumps({"writer2024": {"drafts/intro.md": 2}})
    )
    text = read_notes(project, "sources")
    assert text.startswith("Reading status is the writer's record only")
    assert "1 source indexed." in text
    assert "Writer's reading" in text
    assert "| Cite key | Author (year) | Title | Kind |" in text
    assert "| writer2024 | A. Writer (2024) | Riders | note |" in text
    assert "| read | 2 |" in text


def test_embedding_status_on_empty_index_is_read_only(project):
    store = Store(project)
    assert (
        store.embedding_mismatch(
            project.models.embedding,
            project.models.embedding_dims,
            project.models.document_template,
        )
        == ""
    )
    assert store.get_meta("embed_ref") is None
    store.close()


def test_embedding_settings_can_change_before_ingest(project):
    store = Store(project)
    store.check_embedding_model(project.models.embedding, project.models.embedding_dims)
    store.check_embedding_model(project.models.embedding, 8)
    store.close()


def test_status_reports_an_embedding_mismatch(project, fake_ollama):
    _ingest(project)
    project.models.embedding_dims = 8
    assert "rai reembed" in embedding_problem(project)


def test_source_filter_uses_exact_vector_search(project, fake_ollama, monkeypatch):
    monkeypatch.setattr("rai.search.CANDIDATES", 1)
    store = Store(project)
    if not store.has_vec:
        pytest.skip("sqlite-vec is not available")
    target_id = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:target', 'Target', 'target')"
    ).lastrowid
    filler_id = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:filler', 'Filler', 'filler')"
    ).lastrowid
    qvec = fake_vectors(["targetword"])[0]
    target_vec = fake_vectors(["unrelated text"])[0]
    store._insert_chunks(
        target_id,
        [
            {
                "first_block": 0,
                "last_block": 0,
                "heading_path": "",
                "text": "unrelated text",
                "loc_label": "para 1",
            }
        ],
        np.array([target_vec], dtype=np.float32),
        kind="text",
    )
    filler = [
        {
            "first_block": n,
            "last_block": n,
            "heading_path": "",
            "text": "targetword",
            "loc_label": f"para {n + 1}",
        }
        for n in range(5)
    ]
    store._insert_chunks(
        filler_id,
        filler,
        np.array([qvec] * len(filler), dtype=np.float32),
        kind="text",
    )
    store.conn.commit()
    hits = search(store, "targetword", sources=["target"], limit=1)
    assert hits and hits[0]["cite_key"] == "target"
    store.close()


def test_store_sets_a_busy_timeout(project):
    store = Store(project)
    assert store.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    store.close()


def test_outline_is_bounded_and_reports_what_it_hid(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:longtoc', 'L', 'l')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, anchor) VALUES(?,?,?,?,?)",
        [
            (
                source_id,
                seq,
                "heading",
                f"Chapter {seq}: A reasonably long heading title",
                f"Chapter {seq}",
            )
            for seq in range(1000)
        ],
    )
    store.conn.commit()
    toc = outline(store, source_id)
    assert toc["total_headings"] == 1000
    assert toc["truncated"] is True
    assert toc["headings"] and len(toc["headings"]) < 1000
    assert "next" in toc
    assert "resume_at" in toc
    assert (
        len(json.dumps(toc, ensure_ascii=False).encode("utf-8"))
        <= MAX_TOOL_OUTPUT_BYTES
    )
    wrapped = ToolResult(
        provenance=primary_excerpt_provenance(source_key="local:longtoc"),
        data=toc,
    )
    assert tool_result_bytes(wrapped) <= MAX_TOOL_OUTPUT_BYTES
    # The rendered text duplicate is omitted entirely when headings are shown.
    assert "text" not in toc
    store.close()


def test_read_location_toc_honours_its_budget(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:longtoc2', 'L', 'l')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, anchor) VALUES(?,?,?,?,?)",
        [
            (source_id, seq, "heading", f"Chapter {seq}", f"Chapter {seq}")
            for seq in range(40)
        ],
    )
    store.conn.commit()
    toc = read_location(store, source_id, "toc", max_tokens=2)
    assert toc["truncated"] is True
    assert len(toc["headings"]) < 40
    assert toc["resume_at"]
    assert (
        len(json.dumps(toc, ensure_ascii=False).encode("utf-8"))
        <= MAX_TOOL_OUTPUT_BYTES
    )
    wrapped = ToolResult(
        provenance=primary_excerpt_provenance(source_key="local:longtoc2"),
        data=toc,
    )
    assert tool_result_bytes(wrapped) <= MAX_TOOL_OUTPUT_BYTES
    store.close()


def test_toc_at_agent_cap_is_json_bounded_and_keeps_last_top_level_heading(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:bigtoc', 'T', 'bt')"
    )
    source_id = cur.lastrowid
    rows = []
    seq = 0
    for chapter in range(100):
        rows.append(
            (source_id, seq, "heading", f"Chapter {chapter}", f"Chapter {chapter}")
        )
        seq += 1
        for section in range(15):
            rows.append(
                (
                    source_id,
                    seq,
                    "heading",
                    f"Chapter {chapter} > Section {section}",
                    f"Section {section}",
                )
            )
            seq += 1
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text) "
        "VALUES(?, ?, ?, ?, ?)",
        rows,
    )
    store.conn.commit()
    toc = read_location(
        store, source_id, "toc", max_tokens=4000, max_bytes=AGENT_MAX_BYTES
    )
    assert toc["total_headings"] == 1600
    assert len(toc["headings"]) < 1600
    titles = [h["title"] for h in toc["headings"]]
    assert "Chapter 99" in titles
    wrapped = ToolResult(
        provenance=primary_excerpt_provenance(source_key="local:bigtoc"), data=toc
    )
    assert tool_result_bytes(wrapped) <= AGENT_MAX_BYTES
    store.close()


def test_read_location_handles_a_first_block_bigger_than_the_budget(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:huge', 'H', 'h')"
    )
    source_id = cur.lastrowid
    store.conn.execute(
        "INSERT INTO blocks(source_id, seq, kind, text, para) "
        "VALUES(?, 0, 'paragraph', ?, 1)",
        (source_id, "x" * 100_000),
    )
    store.conn.commit()
    read = read_location(store, source_id, "seq:0", radius=0, max_tokens=1)
    assert read["truncated"] is True
    # First block is clip-consumed: partial text, no cursor past it (it was
    # the last block, so there is nothing to resume).
    assert read["text"].startswith("[para 1]")
    assert "truncated" in read["text"]
    assert len(read["text"].encode("utf-8")) <= 512
    assert read["range"] == "seq:0-0"
    assert "resume_at" not in read and "next" not in read
    store.close()


def _block_source(store, key, cite_key, rows, title="T"):
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES(?, ?, ?)",
        (key, title, cite_key),
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, para, page_index, page_label) "
        "VALUES(?, ?, 'paragraph', ?, ?, ?, ?)",
        [(source_id, *row) for row in rows],
    )
    store.conn.commit()
    return source_id


def test_read_location_pdf_resume_pages_partition_the_page(project):
    store = Store(project)
    rows = [(seq, f"Block {seq} " + "x" * 300, seq + 1, 0, "1") for seq in range(10)]
    source_id = _block_source(store, "local:pdfpage", "pdfpage", rows)
    pages = []
    result = read_location(store, source_id, "p. 1", radius=0, max_tokens=100)
    while True:
        pages.append(result)
        if not result["truncated"]:
            break
        assert result["resume_at"].startswith("seq:")
        result = read_location(
            store, source_id, result["resume_at"], radius=0, max_tokens=100
        )
        assert len(pages) <= 12
    ranges = [tuple(map(int, p["range"][4:].split("-"))) for p in pages]
    assert ranges[0][0] == 0 and ranges[-1][1] == 9
    for (_, prev_end), (next_start, _) in zip(ranges, ranges[1:], strict=False):
        assert next_start == prev_end + 1
    joined = "".join(p["text"] for p in pages)
    for seq in range(10):
        assert joined.count(f"Block {seq} x") == 1
    store.close()


def test_read_location_oversized_mid_page_block_is_deferred(project):
    store = Store(project)
    rows = [
        (0, "small zero", 1, None, None),
        (1, "y" * 5_000, 2, None, None),
        (2, "small two", 3, None, None),
    ]
    source_id = _block_source(store, "local:defer", "defer", rows)
    first = read_location(store, source_id, "paras 1-3", radius=0, max_tokens=10)
    assert "small zero" in first["text"] and "yyyy" not in first["text"]
    assert first["resume_at"] == "seq:1-2"
    # The deferred block now starts a page: it is clip-consumed there.
    second = read_location(
        store, source_id, first["resume_at"], radius=0, max_tokens=10
    )
    assert second["text"].startswith("[para 2]")
    assert second["truncated"] is True
    assert second["resume_at"] == "seq:2-2"
    third = read_location(
        store, source_id, second["resume_at"], radius=0, max_tokens=10
    )
    assert "small two" in third["text"] and third["truncated"] is False
    # Deferred last block still produces a cursor.
    only = read_location(store, source_id, "paras 1-2", radius=0, max_tokens=10)
    assert only["resume_at"] == "seq:1-1"
    store.close()


def test_read_location_seq_radius_zero_skips_widen_radius_one_does_not(project):
    store = Store(project)
    rows = [
        (seq, f"Block {seq}", seq + 1, 0 if seq < 5 else 1, "1" if seq < 5 else "2")
        for seq in range(10)
    ]
    source_id = _block_source(store, "local:wid", "wid", rows)
    narrow = read_location(store, source_id, "seq:0", radius=0, max_tokens=9000)
    assert "Block 0" in narrow["text"] and "Block 1" not in narrow["text"]
    wide = read_location(store, source_id, "seq:0", radius=1, max_tokens=6)
    assert wide["truncated"] is True
    assert wide["resume_at"].endswith("-9")
    store.close()


def test_read_location_maximal_cjk_title_and_citation_fit_max_bytes(project):
    store = Store(project)
    source_id = _block_source(
        store,
        "local:cjk",
        "k" * 400,
        [(0, "x" * 30_000, 1, None, None)],
        title="題" * 500,
    )
    result = read_location(
        store, source_id, "seq:0", radius=0, max_tokens=9000, max_bytes=20_000
    )
    assert len(result["title"].encode("utf-8")) <= 200
    assert len(result["citation"].encode("utf-8")) <= 300
    assert result["truncated"] is True
    assert "resume_at" not in result
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= 20_000
    wrapped = ToolResult(
        provenance=primary_excerpt_provenance(source_key="local:cjk"), data=result
    )
    assert tool_result_bytes(wrapped) <= 20_000
    store.close()


def test_search_offset_pages_partition_ranked_results(project, fake_ollama):
    filler = "\n\n".join(
        f"Paragraph {n} about quokkas. " + "quokka marsupial island " * 120
        for n in range(30)
    )
    (project.sources_local_dir / "quokka.md").write_text(filler)
    (project.sources_local_dir / "quokka.md.yaml").write_text(
        "title: Quokkas\nauthors: [A. Writer]\nyear: 2024\ncite_key: quokka2024\n"
    )
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    full, _, _ = search_with_status(store, "quokka", limit=10)
    assert len(full) >= 6
    page1, _, _ = search_with_status(store, "quokka", limit=5)
    page2, _, _ = search_with_status(store, "quokka", limit=5, offset=5)

    def keys(hits):
        return [(h["cite_key"], h["location"]) for h in hits]

    assert keys(page1) == keys(full[:5])
    assert keys(page2) == keys(full[5:10])
    # Sweep mode: consecutive pages at the same limit partition one sweep
    # call (two sources interleaved by per_source_limit=1).
    (project.sources_local_dir / "quokka2.md").write_text(filler)
    (project.sources_local_dir / "quokka2.md.yaml").write_text(
        "title: More Quokkas\nauthors: [B. Writer]\nyear: 2025\ncite_key: quokka2025\n"
    )
    ingest_local(project, say=lambda _: None)
    store.close()
    store = Store(project)
    sweep_all, _, _ = search_with_status(
        store, "quokka", limit=4, per_source_limit=1, offset=0
    )
    sweep1, _, _ = search_with_status(
        store, "quokka", limit=2, per_source_limit=1, offset=0
    )
    sweep2, _, _ = search_with_status(
        store, "quokka", limit=2, per_source_limit=1, offset=2
    )
    assert keys(sweep1 + sweep2) == keys(sweep_all)
    assert not (set(keys(sweep1)) & set(keys(sweep2)))
    store.close()


def test_read_location_oversized_first_heading_block_is_clipped(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:bigh', 'H', 'bigh')"
    )
    source_id = cur.lastrowid
    store.conn.execute(
        "INSERT INTO blocks(source_id, seq, kind, text, anchor) "
        "VALUES(?, 0, 'heading', ?, 'Big Heading')",
        (source_id, "H" * 100_000),
    )
    store.conn.commit()
    read = read_location(store, source_id, "seq:0", radius=0, max_tokens=1)
    assert read["truncated"] is True
    assert read["text"].startswith("[section 'Big Heading'] ## HHH")
    assert len(read["text"].encode("utf-8")) <= 512
    assert "resume_at" not in read and "next" not in read
    store.close()


def test_numbered_and_lightly_reworded_headings_resolve(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:headings', 'H', 'h')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, anchor) VALUES(?,?,?,?,?)",
        [
            (source_id, 0, "heading", "Reproductive Labor", "Reproductive Labor"),
            (source_id, 1, "paragraph", "Care work is work.", None),
            (
                source_id,
                2,
                "heading",
                "Why the State Has No Origin",
                "Why the State Has No Origin",
            ),
            (source_id, 3, "paragraph", "The state is not a thing.", None),
        ],
    )
    store.conn.commit()
    numbered = read_location(store, source_id, "10 Reproductive labor", radius=0)
    assert "error" not in numbered
    assert "Care work is work." in numbered["text"]
    reworded = read_location(
        store,
        source_id,
        "Why the State Has No Origin sovereignty bureaucracy",
        radius=0,
    )
    assert "error" not in reworded
    assert "The state is not a thing." in reworded["text"]
    store.close()


def test_short_or_ambiguous_headings_do_not_fuzzy_match(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:fuzzy', 'F', 'f')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, anchor) VALUES(?,?,?,?,?)",
        [
            (source_id, 0, "heading", "State", "State"),
            (source_id, 1, "paragraph", "A short generic section.", None),
            (source_id, 2, "heading", "Why the State Has No Origin", "a"),
            (source_id, 3, "paragraph", "First origin argument.", None),
            (source_id, 4, "heading", "Why the State Has No Origin Story", "b"),
            (source_id, 5, "paragraph", "Second origin argument.", None),
        ],
    )
    store.conn.commit()
    generic = read_location(
        store, source_id, "the role of the state in late capitalism", radius=0
    )
    assert "error" in generic
    ambiguous = read_location(store, source_id, "why state no origin", radius=0)
    assert "error" in ambiguous
    store.close()


def test_read_location_reports_only_the_blocks_it_shows(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:table', 'Table', 't')"
    )
    source_id = cur.lastrowid
    blocks = [
        (source_id, 0, "paragraph", "A short block."),
        (source_id, 1, "table", "Row one.\n\nRow two."),
        (source_id, 2, "paragraph", "x " * 2000),
    ]
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text) VALUES(?,?,?,?)", blocks
    )
    store.conn.commit()
    read = read_location(store, source_id, "seq:0-2", radius=0, max_tokens=20)
    assert read["truncated"] is True
    assert read["range"] == "seq:0-1"
    assert "Row two." in read["text"] and "x x x" not in read["text"]
    store.close()


def test_page_locations_handle_roman_cover_and_missing_end_pages(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:pages', 'P', 'p')"
    )
    source_id = cur.lastrowid
    labels = ["C1", "i", "iv", "v", "viii", "1", "2", "79", "80", "82"]
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, page_index, page_label) "
        "VALUES(?,?,?,?,?,?)",
        [
            (source_id, seq, "paragraph", f"text {label}", seq + 1, label)
            for seq, label in enumerate(labels)
        ],
    )
    store.conn.commit()
    assert resolve_location(store, source_id, "pp. C1-2") == (0, 6)
    assert resolve_location(store, source_id, "pp. IV-VIII") == (2, 4)
    assert resolve_location(store, source_id, "IV-VIII") == (2, 4)
    assert resolve_location(store, source_id, "pp. 79-81") == (7, 8)
    assert resolve_location(store, source_id, "pp. 79-81.") == (7, 8)
    assert resolve_location(store, source_id, "pp. 79-81;") == (7, 8)
    assert resolve_location(store, source_id, "pp. 79-81 (whole article)") == (
        7,
        8,
    )
    assert resolve_location(store, source_id, "pp. 79, 82") == (7, 7)
    assert resolve_location_parts(store, source_id, "pp. 79, 82") == [(7, 7), (9, 9)]
    assert resolve_location(store, source_id, "p. 0") is None
    assert resolve_location(store, source_id, "pp. 79-999") is None
    read = read_location(store, source_id, "pp. C1-2", radius=0)
    assert read["range"] == "seq:0-6" and read["text"].startswith("[p. C1]")
    store.close()


def test_discontinuous_page_locations_do_not_bridge(project):
    from rai.cards import _location_ok

    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:gap', 'G', 'g')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, page_index, page_label) "
        "VALUES(?,?,?,?,?,?)",
        [
            (source_id, 0, "paragraph", "page five", 1, "5"),
            (source_id, 1, "paragraph", "page one ten", 2, "110"),
            (source_id, 2, "paragraph", "page three ten", 3, "310"),
        ],
    )
    store.conn.commit()
    assert resolve_location(store, source_id, "pp. 5, 310") == (0, 0)
    assert not _location_ok(
        store, source_id, "pp. 5, 310", {"first_block": 1, "last_block": 1}
    )
    assert _location_ok(
        store, source_id, "pp. 5, 310", {"first_block": 0, "last_block": 0}
    )
    store.close()


def test_removed_local_file_leaves_index(project, fake_ollama):
    _ingest(project)
    (project.sources_local_dir / "riders.md").unlink()
    report = ingest_local(project, say=lambda _: None)
    assert report.removed == ["writer2024"]


def test_removed_source_cleans_up_cards_notes_and_index(project, fake_ollama):
    from rai.cards import (
        card_json_path,
        card_path,
        project_note_json_path,
        project_note_path,
        write_with_frontmatter,
    )
    from rai.io_utils import write_json

    _ingest(project)
    card = card_path(project, "writer2024")
    previous = card.with_suffix(".prev.md")
    note = project_note_path(project, "writer2024")
    c_json = card_json_path(project, "writer2024")
    p_json = c_json.with_suffix(".prev.json")
    n_json = project_note_json_path(project, "writer2024")
    for path in (card, previous, note):
        write_with_frontmatter(path, {"cite_key": "writer2024"}, "x")
    for path in (c_json, p_json, n_json):
        write_json(path, {"cite_key": "writer2024"})
    store = Store(project)
    for path in (c_json, p_json, n_json):
        store.record_note(project.rel(path), "card", {}, "m", "1")
    store.close()

    (project.sources_local_dir / "riders.md").unlink()
    report = ingest_local(project, say=lambda _: None)
    assert report.removed == ["writer2024"]
    assert not any(
        path.exists() for path in (card, previous, note, c_json, p_json, n_json)
    )
    store = Store(project)
    assert all(
        store.note(project.rel(path)) is None for path in (c_json, p_json, n_json)
    )
    store.close()


def test_content_change_with_a_new_key_moves_the_card(project, fake_ollama):
    from rai.cards import (
        card_json_path,
        card_path,
        project_note_json_path,
        project_note_path,
        write_with_frontmatter,
    )
    from rai.io_utils import read_json, write_json

    _ingest(project)
    old_card = card_path(project, "writer2024")
    old_note = project_note_path(project, "writer2024")
    old_card_js = card_json_path(project, "writer2024")
    old_note_js = project_note_json_path(project, "writer2024")
    write_with_frontmatter(old_card, {"cite_key": "writer2024"}, "card")
    write_with_frontmatter(old_note, {"cite_key": "writer2024"}, "note")
    write_json(old_card_js, {"cite_key": "writer2024"})
    write_json(old_note_js, {"cite_key": "writer2024"})

    (project.sources_local_dir / "riders.md").write_text(
        SAMPLE + "\n\nA new paragraph.\n"
    )
    (project.sources_local_dir / "riders.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: writer2024new\n"
    )
    report = ingest_local(project, say=lambda _: None)
    assert report.renamed == [("writer2024", "writer2024new")]
    assert report.updated == ["writer2024new"]
    assert not old_card.exists() and not old_note.exists()
    assert not old_card_js.exists() and not old_note_js.exists()
    assert "cite_key: writer2024new" in card_path(project, "writer2024new").read_text()
    assert (
        "cite_key: writer2024new"
        in project_note_path(project, "writer2024new").read_text()
    )
    assert (
        read_json(card_json_path(project, "writer2024new"))["cite_key"]
        == "writer2024new"
    )


def test_key_change_in_zotero_moves_card_and_note(project, fake_ollama):
    from rai.cards import card_path, project_note_path, write_with_frontmatter
    from rai.status import compute

    _ingest(project)
    cs = CommitmentsStore(project)
    cs.set_reading_status("writer2024", "read")
    write_with_frontmatter(
        card_path(project, "writer2024"), {"cite_key": "writer2024"}, "x"
    )
    write_with_frontmatter(
        project_note_path(project, "writer2024"),
        {"cite_key": "writer2024"},
        "y",
    )
    (project.sources_local_dir / "riders.md.yaml").write_text(
        "title: Riders\nauthors: [A. Writer]\nyear: 2024\ncite_key: writer2024riders\n"
    )
    report = ingest_local(project, say=lambda _: None)
    assert report.renamed == [("writer2024", "writer2024riders")]
    assert not report.added and not report.updated
    assert not card_path(project, "writer2024").exists()
    note = project_note_path(project, "writer2024riders").read_text()
    assert "cite_key: writer2024riders" in note
    assert cs.reading_statuses()["writer2024riders"]["status"] == "read"
    assert "writer2024" not in cs.reading_statuses()
    store = Store(project)
    assert store.source("writer2024riders") is not None
    store.close()

    (project.state_dir / "citations.json").write_text('{"writer2024": {"d.md": 1}}')
    assert compute(project).unknown_citations == ["writer2024"]


def test_heading_path_sections_are_canonical_and_report_coverage(project):
    from rai.locate import locate
    from rai.store import loc_label

    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) "
        "VALUES('local:chapters', 'C', 'chapters')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        [
            (source_id, 0, "paragraph", "", "Front matter.", 1, 1),
            (source_id, 1, "paragraph", "Chapter 1", "First.", 2, 1),
            (source_id, 2, "paragraph", "Chapter 1", "Second.", 2, 2),
            (source_id, 3, "paragraph", "Chapter 2", "Other chapter.", 3, 1),
        ],
    )
    store.conn.commit()

    toc = read_location(store, source_id, "toc", radius=0)
    titles = [h["title"] for h in toc["headings"]]
    assert "Chapter 1" in titles and "Chapter 2" in titles
    ch1 = next(h for h in toc["headings"] if h["title"] == "Chapter 1")
    assert ch1["paragraphs"] == 2 and ch1["para_range"] == "1-2"
    assert ch1["location"] == "Chapter 1"
    assert loc_label(store.blocks(source_id, 1, 1)) == "Chapter 1, para 1"

    assert resolve_location(store, source_id, "Chapter 1") == (1, 2)
    assert resolve_location(store, source_id, "ch. 1") == (1, 2)
    assert resolve_location(store, source_id, "ch. 1, para 2") == (2, 2)
    assert resolve_location(store, source_id, "Chapter 1, paragraphs 1-2") == (1, 2)
    assert resolve_location(store, source_id, "seq:999") is None

    read = read_location(store, source_id, "Chapter 1", radius=0)
    cov = read["coverage"]
    assert cov["mode"] == "location" and cov["section"] == "Chapter 1"
    assert (cov["start_para"], cov["end_para"], cov["total_paras"]) == (1, 2, 2)
    assert cov["truncated"] is False and cov["clamped"] is False

    short = read_location(store, source_id, "Chapter 1", radius=0, max_tokens=1)
    assert short["coverage"]["truncated"] is True
    assert short["resume_at"] and short["next"]
    assert "Read only" in short["notice"]

    clamped = read_location(store, source_id, "Chapter 1, paras 2-50", radius=0)
    cov = clamped["coverage"]
    assert cov["clamped"] is True and cov["truncated"] is False
    assert (cov["start_para"], cov["end_para"]) == (2, 2)
    assert "Requested paras 2-50" in clamped["notice"]

    missing = read_location(store, source_id, "Chapter 9, paras 1-2", radius=0)
    assert "error" in missing and "Chapter 9" in missing["error"]

    malformed = locate(store, source_id, "seq:-5-10")
    assert malformed.span is None and malformed.error
    assert resolve_location(store, source_id, "seq:2-1") is None
    store.close()


def _chaptered_source(store, rows, *, key="chaptered"):
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES(?, 'C', ?)",
        (f"local:{key}", key),
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        [(source_id, *row) for row in rows],
    )
    store.conn.commit()
    return source_id


def test_bare_paragraph_is_rejected_on_chaptered_source_and_markers_resolve(project):
    from rai.chunk import marked_text
    from rai.locate import locate

    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter 1", "One.", 2, 1),
            (1, "paragraph", "Chapter 1", "Two.", 2, 2),
            (2, "paragraph", "Chapter 2", "Also one.", 3, 1),
            (3, "paragraph", "Chapter 2", "Also two.", 3, 2),
        ],
    )
    assert locate(store, source_id, "para 2").span is None
    assert "per chapter" in locate(store, source_id, "para 2").error
    assert resolve_location(store, source_id, "Chapter 1, para 2") == (1, 1)
    blocks = store.blocks(source_id)
    text = marked_text(blocks)
    assert "[Chapter 1, para 1]" in text and "[Chapter 2, para 2]" in text
    for marker in ("Chapter 1, para 1", "Chapter 1, para 2", "Chapter 2, para 1"):
        assert resolve_location(store, source_id, marker) is not None
    store.close()


def test_bare_heading_punctuation_and_word_boundaries(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter 10", "Ten.", 2, 1),
            (1, "paragraph", "Chapter 1", "One.", 3, 1),
            (2, "paragraph", "Part 1 > Chapter 1", "Part one.", 4, 1),
        ],
    )
    assert resolve_location(store, source_id, "Chapter 1") == (1, 1)
    assert resolve_location(store, source_id, "Chapter 1.") == (1, 1)
    assert resolve_location(store, source_id, "ch. 1,") == (1, 1)
    assert resolve_location(store, source_id, "Chapter 10") == (0, 0)
    # A numbered leaf under a Part counts as a canonical chapter title.
    assert resolve_location(store, source_id, "Part 1 > Chapter 1") == (2, 2)
    store.close()


def test_repeated_heading_path_is_not_merged_into_first_span(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Intro", "First intro.", 1, 1),
            (1, "paragraph", "Intro > Sub", "Sub text.", 1, 2),
            (2, "paragraph", "Other", "Other text.", 1, 3),
            (3, "paragraph", "Intro", "Second intro.", 1, 4),
        ],
    )
    from rai.locate import _source_sections

    sections = _source_sections(store, source_id)
    intros = [s for s in sections if s.path == "Intro"]
    assert len(intros) == 2
    assert (intros[0].first_seq, intros[0].last_seq) == (0, 1)
    assert (intros[1].first_seq, intros[1].last_seq) == (3, 3)
    store.close()


def test_outline_long_path_explicit_heading_prefers_unique_path(project):
    store = Store(project)
    long_title = (
        "A very long chapter heading that exceeds the eighty byte location cap easily"
    )
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:longhead', 'L', 'lh')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?,?,?,?,?,?,?)",
        [
            (source_id, 0, "heading", f"Part > {long_title}", long_title, 1, None),
            (source_id, 1, "paragraph", f"Part > {long_title}", "Body.", 1, 1),
        ],
    )
    store.conn.commit()
    toc = read_location(store, source_id, "toc")
    heading = toc["headings"][0]
    assert not heading["location"].startswith("seq:")
    read = read_location(store, source_id, heading["location"])
    assert "error" not in read and "Body." in read["text"]
    store.close()


def test_outline_repeated_explicit_and_synthetic_sections_use_safe_ranges(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "heading", "Introduction", "Introduction", 1, None),
            (1, "paragraph", "Introduction", "First intro.", 1, 1),
            (2, "heading", "Other", "Other", 2, None),
            (3, "paragraph", "Other", "Other body.", 2, 1),
            (4, "heading", "Introduction", "Introduction", 3, None),
            (5, "paragraph", "Introduction", "Second intro.", 3, 1),
        ],
        key="repeat-headings",
    )
    toc = read_location(store, source_id, "toc")
    locations = [h["location"] for h in toc["headings"]]
    assert locations == ["seq:0-1", "Other", "seq:4-5"]
    first = read_location(store, source_id, locations[0])
    second = read_location(store, source_id, locations[2])
    assert "First intro." in first["text"]
    assert "Second intro." in second["text"]
    ambiguous = locate(store, source_id, "Introduction")
    assert ambiguous.span is None and "matches multiple sections" in ambiguous.error

    synthetic_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Intro", "One.", 1, 1),
            (1, "paragraph", "Intro", "Two.", 1, 2),
            (2, "paragraph", "Other", "Other.", 2, 1),
            (3, "paragraph", "Intro", "Three.", 3, 1),
            (4, "paragraph", "Intro", "Four.", 3, 2),
        ],
        key="repeat-synthetic",
    )
    synthetic_toc = read_location(store, synthetic_id, "toc")
    locations = [h["location"] for h in synthetic_toc["headings"]]
    assert locations == ["seq:0-1", "Other", "seq:3-4"]
    second_intro = read_location(store, synthetic_id, locations[2])
    assert "Three." in second_intro["text"] and "Four." in second_intro["text"]
    store.close()


def test_raw_heading_precedence_over_cleaned_headings(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Introduction", "Plain.", 1, 1),
            (1, "paragraph", "Introduction.", "With period.", 2, 1),
            (2, "paragraph", "Intro", "Short.", 3, 1),
            (3, "paragraph", "Intro (Revised)", "Revised.", 4, 1),
        ],
        key="raw-precedence",
    )
    assert resolve_location(store, source_id, "Introduction.") == (1, 1)
    assert resolve_location(store, source_id, "Intro (Revised)") == (3, 3)
    store.close()


def test_ambiguous_part_qualified_chapter_titles_error(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Part 1 > Chapter 1", "First part.", 2, 1),
            (1, "paragraph", "Part 2 > Chapter 1", "Second part.", 3, 1),
        ],
        key="ambiguous-parts",
    )
    assert resolve_location(store, source_id, "Part 1 > Chapter 1") == (0, 0)
    assert resolve_location(store, source_id, "Part 2 > Chapter 1") == (1, 1)
    result = locate(store, source_id, "Chapter 1")
    assert result.span is None
    assert "matches multiple chapters" in result.error
    assert "Part 1 > Chapter 1" in result.error and "Part 2 > Chapter 1" in result.error
    assert locate(store, source_id, "ch. 1").span is None
    store.close()


def test_word_and_roman_chapter_titles_are_canonical_not_internal(project):
    store = Store(project)
    rows = [
        (seq, "paragraph", "Chapter One", f"One {seq}.", 10, seq + 1)
        for seq in range(12)
    ] + [
        (12, "paragraph", "Chapter Two", "Two 1.", 11, 1),
        (13, "paragraph", "Chapter Two", "Two 2.", 11, 2),
    ]
    source_id = _chaptered_source(store, rows, key="word-chapters")
    assert resolve_location(store, source_id, "Chapter One") == (0, 11)
    assert resolve_location(store, source_id, "ch. 1") == (0, 11)
    assert resolve_location(store, source_id, "Chapter 1") == (0, 11)
    for query in ("Chapter One", "Chapter 1", "ch. 1"):
        read = read_location(store, source_id, query, max_tokens=1)
        assert read["coverage"]["total_paras"] == 12
        assert "of 12" in read["notice"]
    assert resolve_location(store, source_id, "ch. 2, para 1") == (12, 12)
    clamped = locate(store, source_id, "Chapter One, paragraphs 10-20")
    assert clamped.span == (9, 11) and clamped.clamped and clamped.notice
    assert locate(store, source_id, "Chapter One, paragraphs 10-12.").span == (9, 11)
    missing = locate(store, source_id, "Chapter 16")
    assert missing.span is None
    assert "Chapter One" in missing.error and "Chapter Two" in missing.error
    assert resolve_location(store, source_id, "Chapter 16") is None

    roman_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter I", "First.", 6, 1),
            (1, "paragraph", "Chapter II", "Second.", 7, 1),
        ],
        key="roman-chapters",
    )
    assert resolve_location(store, roman_id, "ch. 1") == (0, 0)
    assert resolve_location(store, roman_id, "Chapter II") == (1, 1)
    assert resolve_location(store, roman_id, "Chapter 1") == (0, 0)
    store.close()


def test_legacy_chapter_fallback_still_clamps_with_notice(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [(seq, "paragraph", "Intro", f"Legacy {seq}.", 5, seq + 1) for seq in range(3)],
        key="legacy-clamp",
    )
    match = locate(store, source_id, "ch. 5, paras 2-99")
    assert match.span == (1, 2)
    assert match.clamped is True
    assert match.notice and "Requested paras 2-99" in match.notice
    assert match.total_paras == 3
    assert resolve_location(store, source_id, "ch. 5, paras 2-2") == (1, 1)
    store.close()


def test_same_path_runs_split_at_chapter_boundaries_and_parent_scope(project):
    store = Store(project)
    adjacent = _chaptered_source(
        store,
        [
            (0, "paragraph", "Introduction", "First chapter.", 2, 1),
            (1, "paragraph", "Introduction", "Second chapter.", 3, 1),
        ],
        key="adjacent-paths",
    )
    from rai.locate import _source_sections

    sections = _source_sections(store, adjacent)
    assert [(s.first_seq, s.last_seq) for s in sections] == [(0, 0), (1, 1)]

    parent_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Part", "Parent.", 2, 1),
            (1, "paragraph", "Part > Chapter A", "Child one.", 3, 1),
            (2, "paragraph", "Part > Chapter A", "Child two.", 3, 2),
        ],
        key="multi-scope-parent",
    )
    parent_match = locate(store, parent_id, "Part, para 1")
    assert parent_match.span is None
    assert "spans multiple chapters" in parent_match.error
    toc = read_location(store, parent_id, "toc")
    part = next(h for h in toc["headings"] if h["title"] == "Part")
    assert part["paragraphs"] == 3 and "para_range" not in part
    child = next(h for h in toc["headings"] if h["title"] == "Chapter A")
    assert child["para_range"] == "1-2"
    store.close()


def test_loc_label_nested_cross_chapter_and_standalone_spans(project):
    from rai.store import loc_label

    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter 1 > Subsection", "One.", 2, 12),
            (1, "paragraph", "Chapter 2", "Two.", 3, 1),
        ],
        key="labels",
    )
    blocks = store.blocks(source_id)
    assert loc_label(blocks[:1]) == "Chapter 1 > Subsection, para 12"
    assert loc_label(blocks) == "seq:0-1"

    standalone = _chaptered_source(
        store,
        [
            (0, "heading", "", "First", None, None),
            (1, "paragraph", "", "First body.", None, 1),
            (2, "heading", "", "Second", None, None),
            (3, "paragraph", "", "Second body.", None, 2),
        ],
        key="standalone",
    )
    toc = read_location(store, standalone, "toc")
    assert [h["location"] for h in toc["headings"]] == ["seq:0-1", "seq:2-3"]
    read = read_location(store, standalone, toc["headings"][0]["location"])
    assert "First body." in read["text"]
    synthetic = _chaptered_source(
        store,
        [(0, "paragraph", "Book > Part > Piece", "Deep.", 1, 1)],
        key="synthetic-level",
    )
    synthetic_toc = read_location(store, synthetic, "toc")
    assert synthetic_toc["headings"][0]["level"] == 3
    store.close()


def test_outline_token_budget_includes_paragraph_metadata(project):
    from rai.config import estimate_tokens

    store = Store(project)
    rows = []
    for index in range(1, 13):
        base = (index - 1) * 2
        rows.append((base, "paragraph", f"Chapter {index}", "First.", index, 1))
        rows.append((base + 1, "paragraph", f"Chapter {index}", "Second.", index, 2))
    source_id = _chaptered_source(store, rows, key="outline-budget")
    toc = outline(store, source_id, max_tokens=80)
    assert toc["truncated"] is True
    assert toc["headings"] and len(toc["headings"]) < 12
    assert all("paragraphs" in h and "para_range" in h for h in toc["headings"])
    used = sum(
        estimate_tokens(json.dumps(h, ensure_ascii=False)) for h in toc["headings"]
    )
    assert used <= 80
    store.close()


def test_exact_full_heading_precedes_shorter_aliases(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter 1: Introduction", "Full chapter.", 1, 1),
            (1, "paragraph", "Introduction", "Loose intro.", 2, 1),
            (2, "paragraph", "Chapter 1", "Plain chapter.", 3, 1),
            (3, "paragraph", "10 Reproductive Labor", "Numbered.", 4, 1),
            (4, "paragraph", "Reproductive Labor", "Unnumbered.", 5, 1),
        ],
        key="exact-alias",
    )
    assert resolve_location(store, source_id, "Chapter 1: Introduction") == (0, 0)
    assert resolve_location(store, source_id, "10 Reproductive labor") == (3, 3)
    toc = read_location(store, source_id, "toc")
    assert not any(
        h["title"] == "Chapter 1: Introduction" and h["location"].startswith("seq:")
        for h in toc["headings"]
    )
    store.close()


def test_toc_seeded_chapter_paths_with_subheadings_resolve_as_chapters(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter 1 > Sub A", "One A.", 10, 1),
            (1, "paragraph", "Chapter 1 > Sub A", "One B.", 10, 2),
            (2, "paragraph", "Chapter 1 > Sub B", "One C.", 10, 3),
            (3, "paragraph", "Chapter 2 > Sub", "Two A.", 11, 1),
        ],
        key="chapter-subheads",
    )
    assert resolve_location(store, source_id, "Chapter 1") == (0, 2)
    assert resolve_location(store, source_id, "ch. 1") == (0, 2)
    assert resolve_location(store, source_id, "Chapter 1, para 2") == (1, 1)
    assert resolve_location(store, source_id, "Chapter 2") == (3, 3)
    missing = locate(store, source_id, "Chapter 16, para 1")
    assert missing.span is None
    assert "Chapter 1" in missing.error and "Chapter 2" in missing.error
    store.close()


def test_exact_full_title_beats_shorter_root_path_alias(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter 1", "Root chapter.", 1, 1),
            (
                1,
                "paragraph",
                "Book > Chapter 1: Introduction",
                "Nested full title.",
                2,
                1,
            ),
        ],
        key="full-title-precedence",
    )
    assert resolve_location(store, source_id, "Chapter 1: Introduction") == (1, 1)
    store.close()


def test_radius_coverage_reports_the_wider_shown_span(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (seq, "paragraph", "Chapter 1", f"Para {seq + 1}.", 2, seq + 1)
            for seq in range(10)
        ],
    )
    exact = read_location(store, source_id, "Chapter 1, para 5")
    assert exact["coverage"]["start_para"] == 5
    assert exact["coverage"]["end_para"] == 5
    wide = read_location(store, source_id, "Chapter 1, para 5", radius=1)
    cov = wide["coverage"]
    assert cov["requested"] == "Chapter 1, para 5"
    assert cov["start_para"] < 5 < cov["end_para"]
    assert cov["total_paras"] == 10
    assert cov["truncated"] is False
    store.close()


def test_truncation_notice_formats_seq_and_unresumable_reads(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:seq', 'S', 'seq')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, para) VALUES(?,?,?,?,?)",
        [
            (source_id, 0, "paragraph", "First paragraph. " * 20, 1),
            (source_id, 1, "paragraph", "Second paragraph. " * 20, 2),
        ],
    )
    store.conn.commit()
    read = read_location(store, source_id, "paras 1-2", radius=0, max_tokens=20)
    assert read["coverage"]["section"] == ""
    assert "None" not in read["notice"]
    assert "of " not in read["notice"]
    assert "see next/resume_at" in read["notice"]

    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:huge2', 'H', 'huge2')"
    )
    huge_id = cur.lastrowid
    store.conn.execute(
        "INSERT INTO blocks(source_id, seq, kind, text, para) VALUES(?,?,?,?,?)",
        (huge_id, 0, "paragraph", "x" * 100_000, 1),
    )
    store.conn.commit()
    clipped = read_location(store, huge_id, "seq:0", radius=0, max_tokens=1)
    assert clipped["truncated"] is True
    assert "no continuation" in clipped["notice"]
    assert "None" not in clipped["notice"]
    store.close()


def test_read_location_internal_token_budget_is_not_clamped(project, monkeypatch):
    from rai import locate as locate_module

    store = Store(project)
    source_id = _chaptered_source(
        store, [(0, "paragraph", "Chapter 1", "Short.", 2, 1)]
    )
    seen = {}

    def fake_format(blocks, max_tokens, *, max_bytes):
        seen["tokens"] = max_tokens
        return "x", blocks[:1], False, None, False

    monkeypatch.setattr(locate_module, "_format_blocks", fake_format)
    read_location(store, source_id, "Chapter 1", radius=0, max_tokens=40_000)
    assert seen["tokens"] == 40_000
    store.close()


def test_read_location_budget_clips_long_requested_notice_and_error(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:nop', 'N', 'nop')"
    )
    source_id = cur.lastrowid
    store.conn.execute(
        "INSERT INTO blocks(source_id, seq, kind, text) "
        "VALUES(?, 0, 'paragraph', 'Body.')",
        (source_id,),
    )
    store.conn.commit()
    huge = "seq:0" + " " * 20_000
    res = read_location(store, source_id, huge, radius=0, max_bytes=20_000)
    assert len(json.dumps(res, ensure_ascii=False).encode("utf-8")) <= 20_000
    wrapped = ToolResult(
        provenance=primary_excerpt_provenance(source_key="local:nop"),
        data=res,
    )
    assert tool_result_bytes(wrapped) <= 20_000

    long_path = "Chapter " + "X" * 5_000
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:longpath', 'L', 'lp')"
    )
    long_id = cur.lastrowid
    store.conn.execute(
        "INSERT INTO blocks(source_id, seq, kind, heading_path, text, chapter, para) "
        "VALUES(?, 0, 'paragraph', ?, 'Text.', 1, 1)",
        (long_id, long_path),
    )
    store.conn.commit()
    clamped = read_location(
        store, long_id, f"{long_path}, paras 1-50", radius=0, max_bytes=20_000
    )
    assert len(json.dumps(clamped, ensure_ascii=False).encode("utf-8")) <= 20_000
    assert "notice" in clamped and len(clamped["notice"].encode("utf-8")) <= 1_500
    missing = read_location(store, long_id, " " * 5_000 + "nope", max_bytes=20_000)
    assert len(json.dumps(missing, ensure_ascii=False).encode("utf-8")) <= 20_000
    store.close()


def test_read_location_radius_coverage_omits_total_outside_section(project):
    store = Store(project)
    rows = [
        (seq, "paragraph", "Chapter 1 > A", f"A{seq}.", 2, seq + 1) for seq in range(5)
    ] + [
        (seq, "paragraph", "Chapter 1 > B", f"B{seq}.", 2, seq + 1)
        for seq in range(5, 10)
    ]
    source_id = _chaptered_source(store, rows, key="radius-scope")
    exact = read_location(store, source_id, "Chapter 1 > A, para 5", radius=0)
    assert exact["coverage"]["total_paras"] == 5
    wide = read_location(store, source_id, "Chapter 1 > A, para 5", radius=1)
    cov = wide["coverage"]
    assert cov["section"] == "Chapter 1 > A"
    assert cov["start_para"] == 2 and cov["end_para"] == 8
    assert "total_paras" not in cov
    store.close()


def test_read_location_missing_para_bounds_and_scope_omissions(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter 1", "One.", 2, 1),
            (1, "paragraph", "Chapter 1", "Two.", 2, 2),
        ],
        key="missing-para",
    )
    missing = read_location(store, source_id, "Chapter 1, para 50")
    assert "error" in missing and "paragraphs 1-2" in missing["error"]

    multi = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter 1", "One.", 2, 1),
            (1, "paragraph", "Chapter 2", "Two.", 3, 1),
        ],
        key="multi-coverage",
    )
    read = read_location(store, multi, "seq:0-1")
    cov = read["coverage"]
    assert "start_para" not in cov and "end_para" not in cov
    assert "total_paras" not in cov

    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:lead', 'L', 'lead')"
    )
    lead_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text, chapter, para) "
        "VALUES(?,?,?,?,?,?)",
        [
            (lead_id, 0, "heading", "Lead heading", 2, None),
            (lead_id, 1, "paragraph", "Paragraph.", 2, 1),
        ],
    )
    store.conn.commit()
    lead = read_location(store, lead_id, "seq:0-1")
    assert lead["coverage"]["start_para"] == 1
    assert lead["coverage"]["end_para"] == 1
    assert "total_paras" not in lead["coverage"]
    store.close()


def test_read_location_errors_are_clipped_and_notice_promoted_shape(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [(0, "paragraph", "Chapter 1", "Long " * 2_000, 2, 1)],
        key="notice-clip",
    )
    read = read_location(store, source_id, "Chapter 1, para 1", radius=0, max_tokens=1)
    assert read["truncated"] is True
    assert len(read["notice"].encode("utf-8")) <= 1_500
    assert "Read only" in read["notice"]
    store.close()


def test_read_location_page_coverage_and_json_escaped_text_budget(project):
    store = Store(project)
    page_id = _block_source(
        store,
        "local:pages",
        "pages",
        [
            (0, "Page one.", 1, 0, "1"),
            (1, "Page two.", 2, 1, "2"),
        ],
    )
    read = read_location(store, page_id, "pp. 1-2", radius=0)
    cov = read["coverage"]
    assert cov["start_page"] == "1" and cov["end_page"] == "2"
    assert "total_paras" not in cov

    quote_rows = [(seq, '"' * 1_000, seq + 1, None, None) for seq in range(12)]
    quote_id = _block_source(store, "local:quotes", "quotes", quote_rows)
    quoted = read_location(store, quote_id, "seq:0-11", radius=0, max_bytes=20_000)
    assert quoted["truncated"] is True
    assert len(json.dumps(quoted, ensure_ascii=False).encode("utf-8")) <= 20_000
    wrapped = ToolResult(
        provenance=primary_excerpt_provenance(source_key="local:quotes"),
        data=quoted,
    )
    assert tool_result_bytes(wrapped) <= 20_000

    one_id = _block_source(
        store,
        "local:onequote",
        "onequote",
        [(0, '"' * 30_000, 1, None, None)],
    )
    one = read_location(store, one_id, "seq:0", radius=0, max_bytes=20_000)
    assert len(json.dumps(one, ensure_ascii=False).encode("utf-8")) <= 20_000
    store.close()


def test_clamped_truncated_notice_does_not_claim_unread_range_was_read(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [(seq, "paragraph", "Chapter 1", f"P{seq}.", 2, seq + 1) for seq in range(4)],
        key="clamped-truncated",
    )
    read = read_location(
        store, source_id, "Chapter 1, paras 2-50", radius=0, max_tokens=1
    )
    assert read["coverage"]["clamped"] is True
    assert read["coverage"]["truncated"] is True
    assert "available range is 2-4" in read["notice"]
    assert "so only 2-4 were read" not in read["notice"]
    assert "Read only" in read["notice"]
    store.close()


def test_missing_location_hints_prefer_chapter_level_sections(project):
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (seq, "paragraph", f"Chapter 1 > Sub {seq}", f"Text {seq}.", 2, seq + 1)
            for seq in range(4)
        ]
        + [(4, "paragraph", "Chapter 2 > Sub", "Other.", 3, 1)],
        key="hint-chapters",
    )
    result = read_location(store, source_id, "no such place")
    assert "Chapter 1" in result["error"]
    assert "Chapter 2" in result["error"]
    assert "Sub 0" not in result["error"]
    store.close()


def test_verify_quote_restrict_span_and_block_end_seq(project):
    store = Store(project)
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:rep', 'R', 'rep')"
    )
    source_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text) VALUES(?,?,?,?)",
        [
            (source_id, 0, "paragraph", "A refrain repeated here."),
            (source_id, 1, "paragraph", "Middle words."),
            (source_id, 2, "paragraph", "A refrain repeated here."),
            (source_id, 3, "paragraph", "End words."),
        ],
    )
    store.conn.commit()
    public = verify_quote(store, source_id, "A refrain repeated here.")
    assert public["match"] == "exact"
    assert "block_seq" not in public and "end_block_seq" not in public
    restricted = verify_quote(
        store,
        source_id,
        "A refrain repeated here.",
        with_block_seq=True,
        restrict_span=(2, 2),
    )
    assert restricted["block_seq"] == 2 and restricted["end_block_seq"] == 2
    # A quote crossing a block boundary reports both blocks.
    cur = store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:two', 'T', 'two')"
    )
    two_id = cur.lastrowid
    store.conn.executemany(
        "INSERT INTO blocks(source_id, seq, kind, text) VALUES(?,?,?,?)",
        [
            (two_id, 0, "paragraph", "Alpha beta."),
            (two_id, 1, "paragraph", "Gamma delta."),
        ],
    )
    store.conn.commit()
    cross = verify_quote(store, two_id, "Alpha beta. Gamma delta.", with_block_seq=True)
    assert cross["block_seq"] == 0 and cross["end_block_seq"] == 1
    store.close()


def test_ingest_local_skips_invalid_role_without_indexing(project, fake_ollama):
    (project.sources_local_dir / "bad.md").write_text("Some local text.\n")
    (project.sources_local_dir / "bad.md.yaml").write_text(
        "cite_key: badrole\nrole: bogus\n"
    )
    msgs: list[str] = []
    report = ingest_local(project, say=msgs.append)
    assert any("unknown role" in why for _, why in report.skipped)
    assert any("skipped: unknown role" in m for m in msgs)
    assert not report.added
    store = Store(project)
    assert store.source("badrole") is None
    store.close()

    # An already-indexed source whose sidecar gets an invalid role is preserved.
    (project.sources_local_dir / "keep.md").write_text("Existing local text.\n")
    (project.sources_local_dir / "keep.md.yaml").write_text(
        "cite_key: keeprole\nrole: primary\n"
    )
    assert ingest_local(project, say=lambda _: None).added
    (project.sources_local_dir / "keep.md.yaml").write_text(
        "cite_key: keeprole\nrole: bogus\n"
    )
    msgs.clear()
    again = ingest_local(project, say=msgs.append)
    assert any("unknown role" in why for _, why in again.skipped)
    assert any("skipped: unknown role" in m for m in msgs)
    assert not again.removed
    store = Store(project)
    assert store.source("keeprole")["role"] == "primary"
    store.close()


def test_set_source_role_commits_immediately(project):
    store = Store(project)
    store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:r', 'R', 'r')"
    )
    store.conn.commit()
    store.set_source_role("local:r", "theory")
    store.close()

    reopened = Store(project)
    assert reopened.source("r")["role"] == "theory"
    reopened.close()


def test_single_block_markers_use_only_single_block_location_forms(project):
    from rai.chunk import marked_text

    store = Store(project)
    long_path = "Chapter " + "X" * 100
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "Chapter 1", "One.", 2, 1),
            (1, "paragraph", long_path, "Long one.", 3, 1),
            (2, "paragraph", long_path, "Long two.", 3, 2),
        ],
        key="single-markers",
    )
    text = marked_text(store.blocks(source_id))
    assert "[Chapter 1, para 1]" in text
    assert "[seq:1]" in text and "[seq:2]" in text
    assert "seq:1-2" not in text
    store.close()


def test_section_directive_paragraph_range_does_not_widen_to_whole_chapter(project):
    store = Store(project)
    rows = [
        (
            seq,
            "paragraph",
            "Chapter 1: The Wall",
            f"Paragraph {seq + 1}.",
            2,
            seq + 1,
        )
        for seq in range(10)
    ]
    source_id = _chaptered_source(store, rows, key="section-para")
    for query in (
        "section Chapter 1: The Wall, paras 2-4",
        "section 'Chapter 1: The Wall', paras 2-4",
    ):
        match = locate(store, source_id, query)
        assert match.span == (1, 3), (query, match)
        assert match.section == "Chapter 1: The Wall"
        assert match.total_paras == 10
    store.close()


def test_clip_consumed_uses_formatter_flag_not_literal_marker_text(project):
    from rai.locate import read_from_match

    store = Store(project)
    marker_text = "Literal \n\n[... truncated: fake] text"
    source_id = _block_source(
        store,
        "local:literal-marker",
        "literal",
        [
            (0, marker_text, 1, None, None),
            (1, "Second paragraph survives.", 2, None, None),
        ],
    )
    source = store.source(source_id)
    match = locate(store, source_id, "para 1-2")
    result, meta = read_from_match(
        store, source, match, requested="para 1-2", max_tokens=12
    )
    assert result["truncated"] is True
    assert meta.clip_consumed_first_block is False
    assert meta.evidence_parts[0] == marker_text

    short_id = _block_source(
        store,
        "local:short-noop-clip",
        "short",
        [(0, "Visible text.", 1, None, None)],
    )
    short_source = store.source(short_id)
    short_match = locate(store, short_id, "para 1")
    short_result, short_meta = read_from_match(
        store,
        short_source,
        short_match,
        requested="para 1",
        max_tokens=1,
    )
    assert short_result["truncated"] is True
    assert short_meta.clip_consumed_first_block is False
    assert short_meta.evidence_parts == ("Visible text.",)
    store.close()


def test_word_chapter_numbers_over_ninety_nine(project):
    from rai.locate import _leading_chapter_number

    assert _leading_chapter_number("Chapter One Hundred And One") == 101
    assert _leading_chapter_number("Chapter One Hundred-and-One") == 101
    store = Store(project)
    source_id = _chaptered_source(
        store,
        [(0, "paragraph", "Chapter One Hundred One", "Text.", 5, 1)],
        key="chapter-101",
    )
    assert resolve_location(store, source_id, "ch. 101") == (0, 0)
    assert resolve_location(store, source_id, "Chapter One Hundred One") == (0, 0)
    assert resolve_location(store, source_id, "Chapter One Hundred and One") == (0, 0)
    store.close()


def test_unheaded_chapter_blocks_use_seq_labels_and_shallow_chapter_wins(project):
    from rai.chunk import marked_text
    from rai.store import loc_label

    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (0, "paragraph", "", "Front matter one.", 3, 50),
            (1, "paragraph", "", "Front matter two.", 3, 51),
            (
                2,
                "paragraph",
                "3 Topic > Chapter 3 Topic",
                "Actual body chapter.",
                4,
                1,
            ),
            (
                3,
                "paragraph",
                "References > References > Chapter 3",
                "Reference list item.",
                5,
                1,
            ),
            (
                4,
                "paragraph",
                "Further reading > Further reading > Chapter 3",
                "Further reading item.",
                6,
                1,
            ),
        ],
        key="unheaded-chapter",
    )
    blocks = store.blocks(source_id)
    front = blocks[:2]
    assert loc_label(front) == "seq:0-1"
    assert resolve_location(store, source_id, loc_label(front)) == (0, 1)
    assert loc_label(blocks[:1]) == "seq:0"
    assert resolve_location(store, source_id, "seq:0") == (0, 0)
    markers = marked_text(front)
    assert "[seq:0]" in markers and "[seq:1]" in markers
    assert "ch." not in markers

    # The body chapter is shallower than back-matter Chapter 3 subheadings,
    # so canonical chapter queries resolve to it, not to References/Further reading.
    assert resolve_location(store, source_id, "Chapter 3") == (2, 2)
    assert resolve_location(store, source_id, "ch. 3") == (2, 2)
    assert resolve_location(store, source_id, "Chapter 3, para 1") == (2, 2)
    body = read_location(store, source_id, "Chapter 3")
    assert "error" not in body and "Actual body chapter." in body["text"]
    assert resolve_location(
        store, source_id, "References > References > Chapter 3"
    ) == (3, 3)
    store.close()


def test_unheaded_legacy_chapter_labels_still_resolve_by_sequence(project):
    from rai.store import loc_label

    store = Store(project)
    source_id = _chaptered_source(
        store,
        [
            (10, "paragraph", "", "Legacy one.", 5, 1),
            (11, "paragraph", "", "Legacy two.", 5, 2),
        ],
        key="unheaded-legacy",
    )
    blocks = store.blocks(source_id)
    assert loc_label(blocks) == "seq:10-11"
    assert resolve_location(store, source_id, "seq:10-11") == (10, 11)
    # Manual legacy chapter queries still work when there are no canonical chapters.
    assert resolve_location(store, source_id, "ch. 5, paras 1-2") == (10, 11)
    store.close()


def test_local_html_preserves_extracted_metadata_across_reingest(
    project, fake_ollama, monkeypatch
):
    from rai.extract import Extracted

    html = project.sources_local_dir / "article.html"
    html.write_text("<html><body><p>Body text.</p></body></html>", encoding="utf-8")
    (project.sources_local_dir / "article.html.yaml").write_text(
        "title:\n", encoding="utf-8"
    )
    extracted = Extracted(
        blocks=[
            {
                "seq": 0,
                "kind": "paragraph",
                "heading_path": "",
                "text": "Body text about platforms and regulation.",
                "para": 1,
            }
        ],
        metadata={
            "title": "Extracted Article Title",
            "authors": ["Jane Doe"],
            "year": "2022",
            "url": "https://example.org/article",
        },
    )
    monkeypatch.setattr("rai.ingest.extract", lambda *a, **kw: extracted)

    first = ingest_local(project, say=lambda _: None)
    assert first.added == ["local-article"]
    store = Store(project)
    try:
        row = store.source("local-article")
        assert row["title"] == "Extracted Article Title"
        assert json.loads(row["authors"]) == ["Jane Doe"]
        assert row["year"] == "2022"
        assert row["url"] == "https://example.org/article"
        assert store.source_identifiers().get(row["id"]) == [
            "https://example.org/article"
        ]
    finally:
        store.close()

    second = ingest_local(project, say=lambda _: None)
    assert second.unchanged == ["local-article"]
    store = Store(project)
    try:
        row = store.source("local-article")
        assert row["title"] == "Extracted Article Title"
        assert json.loads(row["authors"]) == ["Jane Doe"]
        assert row["year"] == "2022"
        assert row["url"] == "https://example.org/article"
        assert store.source_identifiers().get(row["id"]) == [
            "https://example.org/article"
        ]
    finally:
        store.close()


def test_local_sidecar_clearing_doi_clears_stored_doi(project, fake_ollama):
    md = project.sources_local_dir / "paper.md"
    side = project.sources_local_dir / "paper.md.yaml"
    md.write_text(SAMPLE, encoding="utf-8")
    side.write_text(
        "title: Paper\ncite_key: paper2024\ndoi: 10.1000/xyz\n", encoding="utf-8"
    )
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    assert store.source("paper2024")["doi"] == "10.1000/xyz"
    store.close()

    side.write_text("title: Paper\ncite_key: paper2024\n", encoding="utf-8")
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    row = store.source("paper2024")
    assert row["doi"] == ""
    assert store.source_identifiers().get(row["id"]) is None
    store.close()


def test_unique_cite_key_uses_alpha_suffix_past_z(project):
    from rai.ingest import _unique_cite_key

    store = Store(project)
    try:
        existing = ["dup"] + [f"dup{chr(ord('a') + i)}" for i in range(26)]
        for i, ck in enumerate(existing):
            store.conn.execute(
                "INSERT INTO sources(key, title, cite_key) VALUES(?, ?, ?)",
                (f"local:{i}", f"Title {i}", ck),
            )
        store.conn.commit()
        assert _unique_cite_key(store, "dup", "local:new") == "dupaa"
        store.conn.execute(
            "INSERT INTO sources(key, title, cite_key) VALUES(?, ?, ?)",
            ("local:27", "Title 27", "dupaa"),
        )
        store.conn.commit()
        assert _unique_cite_key(store, "dup", "local:new2") == "dupab"
    finally:
        store.close()


def test_verify_quote_reports_multi_block_page_and_para_spans(project):
    store = Store(project)
    try:
        pdf_id = store.conn.execute(
            "INSERT INTO sources(key, title, cite_key) "
            "VALUES('local:pdfspan', 'PDF Span', 'pdfspan')"
        ).lastrowid
        store.conn.executemany(
            "INSERT INTO blocks(source_id, seq, kind, text, page_index, page_label) "
            "VALUES(?, ?, 'paragraph', ?, ?, ?)",
            [
                (pdf_id, 0, "First sentence begins on", 42, "42"),
                (pdf_id, 1, "the following printed page.", 43, "43"),
            ],
        )
        para_id = store.conn.execute(
            "INSERT INTO sources(key, title, cite_key) "
            "VALUES('local:paraspan', 'Para Span', 'paraspan')"
        ).lastrowid
        store.conn.executemany(
            "INSERT INTO blocks(source_id, seq, kind, text, para) "
            "VALUES(?, ?, 'paragraph', ?, ?)",
            [
                (para_id, 0, "Earlier paragraph.", 4),
                (para_id, 1, "Later continuation.", 5),
            ],
        )
        store.conn.commit()

        pdf_res = verify_quote(
            store,
            "pdfspan",
            "First sentence begins on the following printed page.",
            "p. 42",
        )
        assert pdf_res["status"] == "exact"
        assert pdf_res["location"] == "pp. 42-43"

        para_res = verify_quote(
            store,
            "paraspan",
            "Earlier paragraph. Later continuation.",
            "para 4",
        )
        assert para_res["status"] == "exact"
        assert para_res["location"] == "paras 4-5"
    finally:
        store.close()


def test_verify_quote_checks_all_discontinuous_location_intervals(project):
    store = Store(project)
    try:
        sid = store.conn.execute(
            "INSERT INTO sources(key, title, cite_key) "
            "VALUES('local:disc', 'Discontinuous', 'disc')"
        ).lastrowid
        store.conn.executemany(
            "INSERT INTO blocks(source_id, seq, kind, text, page_index, page_label) "
            "VALUES(?, ?, 'paragraph', ?, ?, ?)",
            [
                (sid, 0, "Opening on page five.", 5, "5"),
                (sid, 1, "Middle on page one hundred.", 100, "100"),
                (sid, 2, "Closing insight on page three ten.", 310, "310"),
            ],
        )
        store.conn.commit()
        res = verify_quote(
            store,
            sid,
            "Closing insight on page three ten.",
            "pp. 5, 310",
        )
        assert res["status"] == "exact"
        assert res["location"] == "p. 310"
    finally:
        store.close()


def test_source_sections_cache_and_invalidation(project):
    from rai.locate import _source_sections

    store = Store(project)
    try:
        source_id = _chaptered_source(
            store,
            [
                (1, "heading", "Chapter 1", "Chapter 1", 1, None),
                (2, "paragraph", "Chapter 1", "First para.", 1, 1),
            ],
            key="sections-cache",
        )
        first = _source_sections(store, source_id)
        second = _source_sections(store, source_id)
        assert first is second
        assert len(first) == 1

        store.record_note("cards/x.json", "card", {}, "m", "1")
        assert _source_sections(store, source_id) is first

        store.conn.execute(
            "INSERT INTO blocks(source_id, seq, kind, heading_path, text, "
            "chapter, para) "
            "VALUES(?, 3, 'heading', 'Chapter 2', 'Chapter 2', 2, NULL)",
            (source_id,),
        )
        store.conn.commit()
        after_insert = _source_sections(store, source_id)
        assert after_insert is not first
        assert [s.title for s in after_insert] == ["Chapter 1", "Chapter 2"]

        store.conn.execute(
            "DELETE FROM blocks WHERE source_id=? AND seq=3", (source_id,)
        )
        store.conn.commit()
        after_delete = _source_sections(store, source_id)
        assert after_delete is not after_insert
        assert [s.title for s in after_delete] == ["Chapter 1"]

        with store.conn:
            store.delete_source(source_id)
        assert source_id not in store._sections_cache
    finally:
        store.close()


def test_chapter_para_match_filters_in_sql(project):
    from rai.locate import _chapter_para_match

    store = Store(project)
    try:
        source_id = _chaptered_source(
            store,
            [
                (1, "paragraph", "Chapter 1", "Ch1 p1.", 1, 1),
                (2, "heading", "Chapter 2", "Chapter 2", 2, None),
                (3, "paragraph", "Chapter 2", "Ch2 p1.", 2, 1),
                (4, "paragraph", "Chapter 2", "Ch2 p2.", 2, 2),
                (5, "paragraph", "Chapter 2", "Ch2 p3.", 2, 3),
            ],
            key="chapter-sql",
        )
        match = _chapter_para_match(store, source_id, chapter=2, lo=1, hi=2)
        assert match.error == ""
        assert match.span == (3, 4)
        assert match.section == "ch. 2 (Chapter 2)"
        assert match.total_paras == 3
    finally:
        store.close()


def test_docling_converter_cached_per_outline_mode(tmp_path, monkeypatch):
    import sys
    import types

    import pymupdf

    import rai.extract as extract_mod

    monkeypatch.setattr(extract_mod, "_DOCLING_CONVERTERS", {})

    init_modes: list[bool] = []
    convert_paths: list[str] = []

    class FakeAcceleratorOptions:
        pass

    class FakeHeadingHierarchyOptions:
        def __init__(self, enabled=False):
            self.enabled = enabled

    class FakePdfPipelineOptions:
        def __init__(self, heading_hierarchy_options=None):
            self.heading_hierarchy_options = heading_hierarchy_options
            self.do_ocr = True
            self.accelerator_options = None

    class FakeInputFormat:
        PDF = "pdf"

    class FakePdfFormatOption:
        def __init__(self, pipeline_options=None):
            self.pipeline_options = pipeline_options

    class FakeProv:
        page_no = 1

    class FakeItem:
        label = "text"
        text = "Extracted body paragraph. " * 40
        prov = [FakeProv()]

    class FakeDoc:
        pages = {1: object()}

        def iterate_items(self):
            return [(FakeItem(), 0)]

    class FakeResult:
        document = FakeDoc()

    class FakeDocumentConverter:
        def __init__(self, format_options=None):
            pdf_opt = format_options[FakeInputFormat.PDF]
            init_modes.append(
                pdf_opt.pipeline_options.heading_hierarchy_options.enabled
            )

        def convert(self, path_str):
            convert_paths.append(path_str)
            return FakeResult()

    docling_pkg = types.ModuleType("docling")
    datamodel_pkg = types.ModuleType("docling.datamodel")
    accel_mod = types.ModuleType("docling.datamodel.accelerator_options")
    accel_mod.AcceleratorOptions = FakeAcceleratorOptions
    pipe_mod = types.ModuleType("docling.datamodel.pipeline_options")
    pipe_mod.HeadingHierarchyOptions = FakeHeadingHierarchyOptions
    pipe_mod.PdfPipelineOptions = FakePdfPipelineOptions
    base_mod = types.ModuleType("docling.datamodel.base_models")
    base_mod.InputFormat = FakeInputFormat
    conv_mod = types.ModuleType("docling.document_converter")
    conv_mod.DocumentConverter = FakeDocumentConverter
    conv_mod.PdfFormatOption = FakePdfFormatOption

    for name, mod in (
        ("docling", docling_pkg),
        ("docling.datamodel", datamodel_pkg),
        ("docling.datamodel.accelerator_options", accel_mod),
        ("docling.datamodel.pipeline_options", pipe_mod),
        ("docling.datamodel.base_models", base_mod),
        ("docling.document_converter", conv_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    def _make_pdf(name, toc):
        p = tmp_path / name
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Sample text for extraction.")
        if toc:
            doc.set_toc(toc)
        doc.save(p)
        doc.close()
        return p

    flat1 = _make_pdf("flat1.pdf", [])
    flat2 = _make_pdf("flat2.pdf", [[1, "Chapter One", 1]])
    hier = _make_pdf("hier.pdf", [[1, "Part One", 1], [2, "Chapter One", 1]])

    for pdf in (flat1, flat2, hier):
        res = extract_mod.extract(pdf, pdf_engine="docling")
        assert res.status == "ok"

    assert init_modes == [False, True]
    assert len(convert_paths) == 3
