import json

import numpy as np
import pytest

from rai.ingest import ingest_local, reembed_library
from rai.memory import CommitmentsStore
from rai.notes import read_notes
from rai.output import AGENT_MAX_BYTES, MAX_TOOL_OUTPUT_BYTES, tool_result_bytes
from rai.provenance import ToolResult, primary_excerpt_provenance
from rai.search import (
    outline,
    read_location,
    resolve_location,
    resolve_location_parts,
    search,
    search_with_status,
)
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
    assert resolve_location(store, source_id, "Section Overview") == (1, 21)
    assert resolve_location(store, source_id, "section 'Chapter Overview'") == (0, 20)
    # LIKE wildcards in a title must be literal.
    assert resolve_location(store, source_id, "100% Renewable") == (3, 23)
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
    assert len(result["title"]) == 200
    assert len(result["citation"]) == 300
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
        write_json,
        write_with_frontmatter,
    )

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
        read_json,
        write_json,
        write_with_frontmatter,
    )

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
