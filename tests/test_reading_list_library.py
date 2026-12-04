"""The reading list reflects works that are now in the library."""

from __future__ import annotations

import json

import numpy as np
from typer.testing import CliRunner

import rai.candidates as candidates
import rai.ingest as ingest
from rai.brief import build_brief
from rai.cli import app
from rai.ingest import IngestReport
from rai.memory import CommitmentsStore
from rai.notes import read_notes
from rai.store import METADATA_ONLY, Store

runner = CliRunner()


def add_source(
    project,
    *,
    key: str,
    cite_key: str,
    title: str,
    authors: list[str],
    doi: str = "",
    url: str = "",
    year: str = "1963",
    status: str = "ok",
) -> None:
    store = Store(project)
    store.write_source(
        {
            "key": key,
            "title": title,
            "authors": authors,
            "year": year,
            "kind": "book",
            "cite_key": cite_key,
            "doi": doi,
            "url": url,
            "status": status,
        },
        [],
        [],
        np.zeros((0, project.models.embedding_dims), dtype=np.float32),
    )
    store.close()


def add_candidate(
    project,
    *,
    ref: str,
    title: str,
    authors: list[str] | None = None,
    status: str = "shortlisted",
) -> dict:
    return CommitmentsStore(project).add_candidate(
        {"title": title, "authors": authors or [], "url_or_doi": ref},
        status=status,
    )


def test_a_doi_candidate_moves_to_now_in_your_library(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lundstrom2024",
        title="Couriers and the clock",
        authors=["A. Lundström"],
        doi="10.1/X",
    )
    add_candidate(
        project,
        ref="https://doi.org/10.1/x",
        title="Couriers and the clock",
        authors=["A. Lundström"],
    )
    CommitmentsStore(project).set_reading_status("lundstrom2024", "read")
    before = project.commitments_path.read_text().count("\n")
    text = candidates.render_reading_list(project).read_text()
    assert "## Now in your library (1)" in text
    assert "## Shortlisted" not in text
    assert "No works added yet." not in text
    assert "→ `lundstrom2024`" in text and "· read" in text
    assert project.commitments_path.read_text().count("\n") == before


def test_held_works_show_the_librarys_author_year_and_title(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Deliberation, Participation, and Democratic Legitimacy",
        authors=["Cristina Lafont"],
        year="2015",
        doi="10.1/lafont",
    )
    add_candidate(
        project,
        ref="10.1/lafont",
        title="A stale candidate title",
        authors=[],
    )
    text = candidates.render_reading_list(project).read_text()
    assert (
        "- C1 · Cristina Lafont (2015) — "
        "Deliberation, Participation, and Democratic Legitimacy"
    ) in text
    assert "Unknown author" not in text
    notes = read_notes(project, "candidates", status="in_library")
    assert "C1 [in library: lafont2015" in notes
    assert "Cristina Lafont (2015)" in notes
    assert "Unknown author" not in notes


def test_an_isbn_candidate_matches_a_library_source(project):
    add_source(
        project,
        key="zotero:W9JEK6FY",
        cite_key="graeber2004",
        title="Fragments of an anarchist anthropology",
        authors=["David Graeber"],
        year="2004",
    )
    store = Store(project)
    store.set_source_identifiers("zotero:W9JEK6FY", ["isbn:9780972819640"])
    store.close()
    add_candidate(
        project,
        ref="ISBN 978-0-9728196-4-0",
        title="Fragments of an Anarchist Anthropology",
        authors=[],
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] == "graeber2004"
    text = candidates.render_reading_list(project).read_text()
    assert "## Now in your library (1)" in text
    assert "→ `graeber2004`" in text


def test_a_url_candidate_matches_the_library_url(project):
    add_source(
        project,
        key="zotero:U1",
        cite_key="example2024",
        title="A Web Work",
        authors=["A. Author"],
        url="https://example.org/work",
    )
    add_candidate(
        project,
        ref="https://example.org/work/",
        title="A Web Work",
        authors=["A. Author"],
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] == "example2024"


def test_an_openalex_candidate_matches_a_library_doi(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lundstrom2024",
        title="Couriers and the clock",
        authors=["A. Lundström"],
        doi="10.1/x",
    )
    add_candidate(
        project,
        ref="W777",
        title="Couriers and the clock",
        authors=["A. Lundström"],
    )
    folder = project.candidates_dir / candidates.candidate_id("W777")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metadata.json").write_text(
        json.dumps(
            {
                "ref": "W777",
                "doi": "10.1/x",
                "metadata": {
                    "title": "Couriers and the clock",
                    "authors": ["A. Lundström"],
                    "year": 2024,
                },
            }
        ),
        encoding="utf-8",
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] == "lundstrom2024"


def test_a_book_title_and_author_match_a_metadata_only_source(project):
    add_source(
        project,
        key="zotero:B1",
        cite_key="thompson1963",
        title="The Making of the English Working Class",
        authors=["Thompson, E. P."],
        status=METADATA_ONLY,
    )
    add_candidate(
        project,
        ref="https://example.org/thompson",
        title="The Making of the English Working Class",
        authors=["E. P. Thompson"],
        status="maybe",
    )
    text = candidates.render_reading_list(project).read_text()
    assert "## Maybe pile" not in text
    assert "→ `thompson1963` (no text)" in text
    assert "reading not recorded" in text
    held = read_notes(project, "candidates", status="in_library")
    assert "[in library: thompson1963, reading not recorded]" in held
    assert "(no text)" in held


def test_title_matches_need_an_author_on_both_sides(project):
    add_source(
        project,
        key="zotero:M1",
        cite_key="marx1848",
        title="Selected Writings",
        authors=["Karl Marx"],
    )
    add_candidate(
        project,
        ref="https://example.org/gramsci",
        title="Selected Writings",
        authors=["Antonio Gramsci"],
    )
    add_candidate(
        project,
        ref="https://example.org/anon",
        title="Selected Writings",
        authors=[],
        status="maybe",
    )
    add_source(
        project,
        key="zotero:N1",
        cite_key="anon2020",
        title="Selected Writings",
        authors=[],
    )
    add_candidate(
        project,
        ref="https://example.org/library-without-authors",
        title="Selected Writings",
        authors=["Someone Else"],
        status="maybe",
    )
    text = candidates.render_reading_list(project).read_text()
    assert "## Now in your library" not in text
    assert "0 now in your library" in build_brief(project)


def test_held_works_keep_ledger_order_in_the_list_and_notes(project):
    add_source(
        project,
        key="zotero:A",
        cite_key="first2020",
        title="First",
        authors=["A. Author"],
        doi="10.1/a",
    )
    add_source(
        project,
        key="zotero:B",
        cite_key="second2020",
        title="Second",
        authors=["B. Author"],
        doi="10.1/b",
    )
    add_candidate(
        project,
        ref="10.1/a",
        title="First",
        authors=["A. Author"],
        status="dismissed",
    )
    add_candidate(
        project,
        ref="10.1/b",
        title="Second",
        authors=["B. Author"],
    )
    text = candidates.render_reading_list(project).read_text()
    assert text.index("- C1") < text.index("- C2")
    notes = read_notes(project, "candidates")
    assert notes.index("C1 [in library:") < notes.index("C2 [in library:")


def test_a_dismissed_work_now_in_the_library_moves_sections(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lundstrom2024",
        title="Couriers and the clock",
        authors=["A. Lundström"],
        doi="10.1/x",
    )
    add_candidate(
        project,
        ref="10.1/x",
        title="Couriers and the clock",
        authors=["A. Lundström"],
        status="dismissed",
    )
    text = candidates.render_reading_list(project).read_text()
    assert "## Not shown again" not in text
    assert "## Now in your library (1)" in text


def test_briefing_counts_held_and_read_notes_orders_all_four_groups(project):
    add_source(
        project,
        key="zotero:H",
        cite_key="held2020",
        title="Held Work",
        authors=["H. Author"],
        doi="10.1/h",
    )
    add_candidate(
        project,
        ref="https://example.org/short",
        title="Shortlisted Work",
        authors=["A. Author"],
    )
    add_candidate(
        project,
        ref="https://example.org/maybe",
        title="Maybe Work",
        authors=["M. Author"],
        status="maybe",
    )
    add_candidate(
        project,
        ref="https://example.org/dismissed",
        title="Dismissed Work",
        authors=["D. Author"],
        status="dismissed",
    )
    add_candidate(
        project,
        ref="10.1/h",
        title="Held Work",
        authors=["H. Author"],
        status="dismissed",
    )
    CommitmentsStore(project).set_reading_status("held2020", "read")
    candidates.render_reading_list(project)
    before = project.commitments_path.read_text().count("\n")

    brief = build_brief(project)
    assert (
        "Reading list: 1 shortlisted, 1 on the maybe pile, 1 dismissed; "
        "1 now in your library"
    ) in brief
    text = read_notes(project, "candidates")
    assert text.index("C1 [shortlisted]") < text.index("C2 [maybe]")
    assert text.index("C2 [maybe]") < text.index("C3 [dismissed]")
    assert text.index("C3 [dismissed]") < text.index("C4 [in library:")
    assert "[in library: held2020, read]" in text
    shortlisted = read_notes(project, "candidates", status="shortlisted")
    assert "C1 [shortlisted]" in shortlisted and "[in library:" not in shortlisted
    dismissed = read_notes(project, "candidates", status="dismissed")
    assert "C3 [dismissed]" in dismissed and "[in library:" not in dismissed
    held = read_notes(project, "candidates", status="in_library")
    assert "[in library:" in held and "C1 [shortlisted]" not in held
    assert project.commitments_path.read_text().count("\n") == before


def test_refresh_prints_candidates_that_just_entered_the_library(
    project, fake_ollama, monkeypatch
):
    add_candidate(
        project,
        ref="10.1/x",
        title="Couriers and the clock",
        authors=["A. Lundström"],
    )

    def fake_ingest(project, **kwargs):
        add_source(
            project,
            key="zotero:L1",
            cite_key="lundstrom2024",
            title="Couriers and the clock",
            authors=["A. Lundström"],
            doi="10.1/x",
            status=METADATA_ONLY,
        )
        return IngestReport(added=["lundstrom2024"], metadata_only=["lundstrom2024"])

    monkeypatch.setattr(ingest, "ingest_zotero", fake_ingest)
    result = runner.invoke(app, ["--project", str(project.root), "refresh"])
    assert result.exit_code == 0, result.output
    assert "C1 is now in your library as lundstrom2024" in result.output
    assert "## Now in your library (1)" in project.reading_list.read_text()

    again = runner.invoke(app, ["--project", str(project.root), "refresh"])
    assert again.exit_code == 0, again.output
    assert "C1 is now in your library as lundstrom2024" not in again.output
