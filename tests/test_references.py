"""The local citation graph, from footnotes and bibliographies."""

from __future__ import annotations

import httpx
import numpy as np
from typer.testing import CliRunner

from rai import candidates, scholarly_api
from rai.cli import app
from rai.ingest import ingest_local
from rai.memory import CommitmentsStore
from rai.output import MAX_TOOL_OUTPUT_BYTES, tool_result_bytes
from rai.references import local_graph, parse_entry, rebuild_references
from rai.store import Store

runner = CliRunner()


def seed(project, cite_key, title, year, *, doi="", blocks=None, authors=None, role=""):
    store = Store(project)
    try:
        rows = blocks or [{"seq": 0, "text": "Opening paragraph.", "page_index": 0}]
        store.write_source(
            meta={
                "key": f"zotero:{cite_key.upper()}",
                "cite_key": cite_key,
                "doi": doi,
                "title": title,
                "authors": authors or ["A. Author"],
                "year": year,
                "kind": "book",
            },
            blocks=rows,
            chunks=[
                {
                    "first_block": 0,
                    "last_block": len(rows) - 1,
                    "heading_path": "",
                    "text": "x",
                    "loc_label": "p. 1",
                }
            ],
            vectors=np.zeros((1, project.models.embedding_dims), dtype=np.float32),
        )
        if role:
            store.set_source_role(f"zotero:{cite_key.upper()}", role)
            store.conn.commit()
    finally:
        store.close()


BIBLIOGRAPHY = (
    "Smith, J. (2020). The Long Road of Platform Work. London: Verso.\n"
    "Jones, K. (2019) 'Algorithmic Management and Worker Voice', Work and Society, "
    "doi:10.5555/xyz.1\n"
    "Ng, T. (2018). Delivery Work in Southeast Asian Cities. Singapore: NUS Press. "
    "https://doi.org/10.1234/Abc.9\n"
    "Rao, P. (2017). Rooms Without Doors in the Archive. Delhi: Orient."
)


def build(project):
    seed(project, "smith2020", "The Long Road of Platform Work", "2020")
    seed(project, "jones2019", "Algorithmic Management", "2019", doi="10.5555/XYZ.1")
    seed(project, "other1999", "The Long Road of Platform Work", "1999")
    seed(
        project,
        "lundstrom2024",
        "Riders and Ratings",
        "2024",
        blocks=[
            {
                "seq": 0,
                "text": "Body text of the book.",
                "page_index": 0,
                "heading_path": "Chapter 1",
            },
            {
                "seq": 1,
                "kind": "footnote",
                "page_index": 1,
                "page_label": "213",
                "heading_path": "Chapter 1",
                "text": "See Smith, J. (2020). The Long Road of Platform Work. "
                "London, p. 41.",
            },
            {
                "seq": 2,
                "kind": "paragraph",
                "page_index": 2,
                "page_label": "255",
                "heading_path": "Bibliography",
                "text": BIBLIOGRAPHY,
            },
        ],
    )
    # A book that cites the 1999 edition only.
    seed(
        project,
        "later2025",
        "A Later Book",
        "2025",
        blocks=[
            {
                "seq": 0,
                "kind": "footnote",
                "page_index": 0,
                "page_label": "7",
                "text": "Anon (1999). The Long Road of Platform Work. Nowhere Press.",
            },
        ],
    )
    store = Store(project)
    n = rebuild_references(project, store)
    store.close()
    return n


def test_entries_are_parsed_into_year_doi_and_title():
    year, doi, title = parse_entry(
        "Smith, J. (2020). The Long Road of Platform Work. London: Verso."
    )
    assert (year, doi, title) == ("2020", "", "The Long Road of Platform Work")
    year, doi, title = parse_entry(
        'Jones, K. 2019. "Algorithmic Management and Worker Voice." doi:10.5555/xyz.1.'
    )
    assert year == "2019" and doi == "10.5555/xyz.1"
    assert title == "Algorithmic Management and Worker Voice"
    assert parse_entry("Ibid., p. 12.") == ("", "", "")


def test_what_a_book_cites_is_matched_to_the_library(project, fake_ollama):
    build(project)
    graph = local_graph(project, "lundstrom2024")
    back = {b["raw"][:12]: b for b in graph["local_backward"]}
    assert len(graph["local_backward"]) == 5  # one footnote and four entries
    foot = next(b for b in graph["local_backward"] if "(footnote)" in b["loc"])
    assert foot["in_library"] == "smith2020" and foot["loc"] == "p. 213 (footnote)"
    assert back["Smith, J. (2"]["in_library"] == "smith2020"
    # A DOI beats any title, and is normalised (case, prefix).
    assert back["Jones, K. (2"]["in_library"] == "jones2019"
    assert back["Jones, K. (2"]["score"] == 100.0
    # An entry that is not in the library keeps its DOI, offered as a candidate.
    assert back["Ng, T. (2018"]["in_library"] is None
    assert [u["doi"] for u in graph["unmatched_with_doi"]] == ["10.1234/abc.9"]
    assert back["Rao, P. (201"]["in_library"] is None
    assert "heuristic" in graph["local_note"]


def test_who_in_the_library_cites_a_book_comes_with_the_citing_location(
    project, fake_ollama
):
    build(project)
    forward = local_graph(project, "smith2020")["local_forward"]
    assert {(f["cited_in"], f["loc"]) for f in forward} == {
        ("lundstrom2024", "p. 213 (footnote)"),
        ("lundstrom2024", "p. 255"),
    }
    assert "cited in lundstrom2024 at p. 213 (footnote)" in {
        f["where"] for f in forward
    }
    # The 1999 citation does not match the 2020 book, only the 1999 one.
    assert "later2025" not in {f["cited_in"] for f in forward}
    other = local_graph(project, "other1999")["local_forward"]
    assert [f["cited_in"] for f in other] == ["later2025"]
    assert local_graph(project, "nobody") is None


def test_candidates_are_matched_too(project, fake_ollama):
    CommitmentsStore(project).add_candidate(
        {
            "url_or_doi": "https://example.org/rooms",
            "title": "Rooms Without Doors in the Archive",
        },
        status="shortlisted",
    )
    build(project)
    back = local_graph(project, "lundstrom2024")["local_backward"]
    rao = next(b for b in back if b["raw"].startswith("Rao"))
    assert rao["candidate"] == "C1" and rao["in_library"] is None


def test_a_book_is_not_its_own_citation(project, fake_ollama):
    seed(
        project,
        "self2020",
        "A Study of Riders and Their Platforms",
        "2020",
        blocks=[
            {
                "seq": 0,
                "kind": "footnote",
                "page_label": "1",
                "page_index": 0,
                "text": (
                    "Self, A. (2020). A Study of Riders and Their Platforms. Press."
                ),
            },
        ],
    )
    store = Store(project)
    rebuild_references(project, store)
    store.close()
    assert local_graph(project, "self2020")["local_backward"][0]["in_library"] is None


def test_a_writer_notes_source_is_never_a_doi_target(project, fake_ollama):
    seed(
        project,
        "notes2024",
        "My Notes",
        "2024",
        doi="10.1234/x",
        role="writer_notes",
    )
    seed(
        project,
        "citing2024",
        "A Citing Book",
        "2024",
        blocks=[
            {
                "seq": 0,
                "kind": "paragraph",
                "heading_path": "Bibliography",
                "text": "Jones, K. (2019). Algorithmic Management. London. "
                "doi:10.1234/x",
            },
        ],
    )
    store = Store(project)
    rebuild_references(project, store)
    row = store.conn.execute(
        "SELECT r.matched_source_id FROM references_out r "
        "JOIN sources s ON s.id=r.source_id "
        "WHERE s.cite_key='citing2024' AND r.doi='10.1234/x'"
    ).fetchone()
    store.close()
    assert row is not None and row["matched_source_id"] is None


def test_a_writer_notes_source_is_never_a_title_target(project, fake_ollama):
    seed(
        project,
        "notes2024",
        "Notes on Platform Labour and Its Discontents",
        "2020",
        role="writer_notes",
    )
    seed(
        project,
        "citing2024",
        "A Citing Book",
        "2024",
        blocks=[
            {
                "seq": 0,
                "kind": "paragraph",
                "heading_path": "Bibliography",
                "text": "Writer, A. (2020). Notes on Platform Labour and Its "
                "Discontents. London: Press.",
            },
        ],
    )
    store = Store(project)
    rebuild_references(project, store)
    row = store.conn.execute(
        "SELECT r.matched_source_id FROM references_out r "
        "JOIN sources s ON s.id=r.source_id WHERE s.cite_key='citing2024'"
    ).fetchone()
    store.close()
    assert row is not None and row["matched_source_id"] is None


def test_a_writer_notes_source_still_cites_library_works(project, fake_ollama):
    seed(project, "smith2020", "The Long Road of Platform Work", "2020")
    seed(
        project,
        "notes2024",
        "My Notes",
        "2024",
        role="writer_notes",
        blocks=[
            {
                "seq": 0,
                "kind": "paragraph",
                "heading_path": "Bibliography",
                "text": "Smith, J. (2020). The Long Road of Platform Work. "
                "London: Verso.",
            },
        ],
    )
    store = Store(project)
    rebuild_references(project, store)
    store.close()
    forward = local_graph(project, "smith2020")["local_forward"]
    assert [f["cited_in"] for f in forward] == ["notes2024"]


def test_trace_citations_adds_the_local_graph_even_when_openalex_cannot_help(
    project, fake_ollama, monkeypatch
):
    build(project)
    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(404))
        ),
    )
    res = candidates.trace_citations(project, "smith2020")
    data = res.data
    assert data["ok"] is True and "openalex_error" in data
    assert {f["cited_in"] for f in data["local_forward"]} == {"lundstrom2024"}
    assert res.warnings and "OpenAlex" in res.warnings[0]
    # Nothing local for an external target: the old error stands.
    gone = candidates.trace_citations(project, "10.9999/nothing")
    assert gone.data["ok"] is False and "local_forward" not in gone.data


def test_trace_citations_bounds_the_local_only_path(project, fake_ollama, monkeypatch):
    seed(project, "smith2020", "The Long Road of Platform Work", "2020")
    foot = [
        {
            "seq": i + 1,
            "kind": "footnote",
            "page_index": 0,
            "page_label": str(i + 1),
            "text": (
                "Smith, J. (2020). The Long Road of Platform Work and Its "
                "Discontents. London: Verso. " + "x" * 2_000
            ),
        }
        for i in range(120)
    ]
    seed(
        project,
        "big2024",
        "A Huge Book",
        "2024",
        blocks=[{"seq": 0, "text": "x", "page_index": 0}, *foot],
    )
    store = Store(project)
    rebuild_references(project, store)
    store.close()
    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(404))
        ),
    )
    res = candidates.trace_citations(project, "big2024", limit=25)
    assert res.data["ok"] is True
    assert res.data["truncated"] is True
    assert res.data["omitted"]
    assert res.data["next"]
    assert tool_result_bytes(res) <= MAX_TOOL_OUTPUT_BYTES


def test_ingest_builds_the_graph_and_rai_refs_prints_it(project, fake_ollama):
    (project.sources_local_dir / "smith.md").write_text(
        "# The Long Road of Platform Work\n\nPlatforms recruit riders.\n"
    )
    (project.sources_local_dir / "smith.md.yaml").write_text(
        "title: The Long Road of Platform Work\nyear: 2020\ncite_key: smith2020\n"
    )
    (project.sources_local_dir / "lund.md").write_text(
        "# Riders and Ratings\n\nThe body of the book.\n\n# Bibliography\n\n"
        "Smith, J. (2020). The Long Road of Platform Work. London: Verso.\n"
    )
    (project.sources_local_dir / "lund.md.yaml").write_text(
        "title: Riders and Ratings\nyear: 2024\ncite_key: lund2024\n"
    )
    ingest_local(project, say=lambda _: None)
    out = runner.invoke(app, ["--project", str(project.root), "refs", "lund2024"])
    assert out.exit_code == 0, out.output
    assert "lund2024 cites (1 entries):" in out.output and "-> smith2020" in out.output
    cited = runner.invoke(app, ["--project", str(project.root), "refs", "smith2020"])
    assert "cited in lund2024 at" in cited.output
    assert (
        runner.invoke(app, ["--project", str(project.root), "refs", "nobody"]).exit_code
        == 1
    )


def test_a_monograph_with_hundreds_of_footnotes_does_not_flood_the_trace(
    project, fake_ollama
):
    seed(project, "smith2020", "The Long Road of Platform Work", "2020")
    foot = [
        {
            "seq": i + 1,
            "kind": "footnote",
            "page_index": 0,
            "page_label": str(i + 1),
            "text": f"Writer, A. ({1900 + i % 90}). Some Unrelated Title Number {i} "
            "of the Series. Place: Press.",
        }
        for i in range(120)
    ]
    # Every tenth footnote cites the library book, so matches sit among the rest.
    for i in range(0, 120, 10):
        foot[i]["text"] = "Smith, J. (2020). The Long Road of Platform Work. London."
    seed(
        project,
        "big2024",
        "A Huge Book",
        "2024",
        blocks=[{"seq": 0, "text": "x", "page_index": 0}, *foot],
    )
    store = Store(project)
    rebuild_references(project, store)
    store.close()

    full = local_graph(project, "big2024")
    assert len(full["local_backward"]) == 120 and "local_truncated" not in full
    capped = local_graph(project, "big2024", limit=5)
    assert len(capped["local_backward"]) == 5
    # The library's own books come first, whatever the order in the book.
    assert all(b["in_library"] == "smith2020" for b in capped["local_backward"])
    assert capped["backward_total"] == 120 and capped["forward_total"] == 0
    assert "rai refs big2024" in capped["local_truncated"]
    small = local_graph(project, "smith2020", limit=5)
    assert len(small["local_forward"]) == 5 and small["forward_total"] == 12
    assert "local_truncated" in small


def test_trace_citations_applies_its_limit_to_the_local_lists(
    project, fake_ollama, monkeypatch
):
    seed(project, "smith2020", "The Long Road of Platform Work", "2020")
    foot = [
        {
            "seq": i + 1,
            "kind": "footnote",
            "page_index": 0,
            "page_label": str(i + 1),
            "text": "Smith, J. (2020). The Long Road of Platform Work. London.",
        }
        for i in range(30)
    ]
    seed(
        project,
        "big2024",
        "A Huge Book",
        "2024",
        blocks=[{"seq": 0, "text": "x", "page_index": 0}, *foot],
    )
    store = Store(project)
    rebuild_references(project, store)
    store.close()
    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(404))
        ),
    )
    data = candidates.trace_citations(project, "smith2020", limit=3).data
    assert len(data["local_forward"]) == 3 and data["forward_total"] == 30
    assert "local_truncated" in data


def test_a_long_reference_title_does_not_match_a_one_word_library_title(
    project, fake_ollama
):
    seed(project, "capital2014", "Capital", "2014")
    seed(project, "piketty2014", "Capital in the Twenty-First Century", "2014")
    seed(
        project,
        "book2024",
        "A Book",
        "2024",
        blocks=[
            {
                "seq": 0,
                "kind": "footnote",
                "page_index": 0,
                "page_label": "1",
                "text": "Piketty, T. Capital in the Twenty-First Century. Cambridge, "
                "MA: Harvard University Press, 2014.",
            },
        ],
    )
    store = Store(project)
    rebuild_references(project, store)
    store.close()
    entry = local_graph(project, "book2024")["local_backward"][0]
    # Not the one-word "Capital", though that contains the same word: the longer
    # book it actually names.
    assert entry["in_library"] == "piketty2014"


def test_a_short_title_after_the_author_is_found_and_matches_a_subtitled_book(
    project, fake_ollama
):
    year, doi, title = parse_entry(
        "Foucault, Michel. Discipline and Punish. New York: Vintage, 1977."
    )
    assert (year, doi, title) == ("1977", "", "Discipline and Punish")
    # Several authors, a signpost, a year and initials do not become the title.
    assert (
        parse_entry(
            "See Smith, J., and Jones, K. (2020). Platform Labour Revisited. London."
        )[2]
        == "Platform Labour Revisited"
    )
    assert parse_entry("Ibid., p. 12.")[2] == ""

    seed(
        project,
        "foucault1977",
        "Discipline and Punish: The Birth of the Prison",
        "1977",
        authors=["Michel Foucault"],
    )
    seed(
        project,
        "book2024",
        "A Book",
        "2024",
        blocks=[
            {
                "seq": 0,
                "kind": "footnote",
                "page_index": 0,
                "page_label": "9",
                "text": "Foucault, Michel. Discipline and Punish. New York: "
                "Vintage, 1977.",
            },
        ],
    )
    store = Store(project)
    rebuild_references(project, store)
    store.close()
    entry = local_graph(project, "book2024")["local_backward"][0]
    assert entry["in_library"] == "foucault1977"


def test_an_unrelated_short_title_is_not_matched_by_accident(project, fake_ollama):
    seed(project, "deleuze1990", "Difference and Repetition", "1990")
    seed(
        project,
        "book2024",
        "A Book",
        "2024",
        blocks=[
            {
                "seq": 0,
                "kind": "footnote",
                "page_index": 0,
                "page_label": "2",
                "text": "Marx, Karl. Capital. London: Penguin, 1990.",
            },
        ],
    )
    store = Store(project)
    rebuild_references(project, store)
    store.close()
    assert local_graph(project, "book2024")["local_backward"][0]["in_library"] is None


def _cites(project, text, *, library):
    """Seed the library, then a book whose one footnote is `text`; what it matched."""
    for cite_key, title, year, authors in library:
        seed(project, cite_key, title, year, authors=authors)
    seed(
        project,
        "book2024",
        "A Book",
        "2024",
        blocks=[
            {
                "seq": 0,
                "kind": "footnote",
                "page_index": 0,
                "page_label": "5",
                "text": text,
            },
        ],
    )
    store = Store(project)
    rebuild_references(project, store)
    store.close()
    entry = local_graph(project, "book2024")["local_backward"][0]
    return entry["in_library"], entry["candidate"]


GRAMSCI = "Gramsci, Antonio. Selected Writings. London, 1977."


def test_a_short_generic_title_does_not_match_a_different_authors_work(
    project, fake_ollama
):
    matched = _cites(
        project,
        GRAMSCI,
        library=[("marx1977", "Selected Writings", "1977", ["Karl Marx"])],
    )
    assert matched == (None, None)


def test_the_same_short_title_matches_when_the_author_is_named(project, fake_ollama):
    matched = _cites(
        project,
        GRAMSCI,
        library=[
            ("marx1977", "Selected Writings", "1977", ["Karl Marx"]),
            ("gramsci1977", "Selected Writings", "1977", ["Antonio Gramsci"]),
        ],
    )
    assert matched == ("gramsci1977", None)


def test_a_short_title_still_matches_its_subtitled_book_by_the_same_author(
    project, fake_ollama
):
    matched = _cites(
        project,
        "Foucault, Michel. Discipline and Punish. New York: Vintage, 1977.",
        library=[
            (
                "foucault1977",
                "Discipline and Punish: The Birth of the Prison",
                "1977",
                ["Michel Foucault"],
            )
        ],
    )
    assert matched == ("foucault1977", None)


def test_a_short_title_needs_an_author_on_both_sides(project, fake_ollama):
    # A library source with no authors cannot be checked, so it is not matched.
    seed(project, "anon1977", "Selected Writings", "1977")
    store = Store(project)
    store.conn.execute("UPDATE sources SET authors='[]' WHERE cite_key='anon1977'")
    store.conn.commit()
    store.close()
    matched = _cites(project, GRAMSCI, library=[])
    assert matched == (None, None)


def test_candidates_never_match_on_a_short_title(project, fake_ollama):
    # A candidate has no author on record to check the reference against.
    CommitmentsStore(project).add_candidate(
        {"url_or_doi": "https://example.org/sw", "title": "Selected Writings"},
        status="shortlisted",
    )
    assert _cites(project, GRAMSCI, library=[]) == (None, None)
    # (Longer titles do match candidates: see test_candidates_are_matched_too.)


def test_authors_are_compared_without_accents_or_name_order(project, fake_ollama):
    from rai.references import author_surnames

    assert author_surnames(["Anna Lundström", "Foucault, Michel", "Third Author"]) == [
        "lundstrom",
        "foucault",
    ]
    matched = _cites(
        project,
        "Lundstrom, Anna. Riders and Ratings. Oslo, 2021.",
        library=[("lundstrom2021", "Riders and Ratings", "2021", ["Anna Lundström"])],
    )
    assert matched == ("lundstrom2021", None)


def test_candidate_doi_matches_when_ref_has_surrounding_text(project, fake_ollama):
    CommitmentsStore(project).add_candidate(
        {
            "url_or_doi": "https://doi.org/10.5555/embedded-doi (preprint)",
            "title": "Unrelated Short Label",
        },
        status="shortlisted",
    )
    seed(
        project,
        "citing2024",
        "A Citing Book",
        "2024",
        blocks=[
            {
                "seq": 0,
                "kind": "paragraph",
                "heading_path": "Bibliography",
                "text": "Author, A. (2023). Some Paper. doi:10.5555/embedded-doi.",
            },
        ],
    )
    store = Store(project)
    rebuild_references(project, store)
    row = store.conn.execute(
        "SELECT r.matched_candidate FROM references_out r "
        "JOIN sources s ON s.id=r.source_id WHERE s.cite_key='citing2024'"
    ).fetchone()
    store.close()
    assert row is not None and row["matched_candidate"] == "C1"
