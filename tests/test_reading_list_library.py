"""The reading list is the writer's list of works to read, held or not."""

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
    role: str = "",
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
    if role:
        store.set_source_role(key, role)
        store.conn.commit()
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


def save_entry(ref: str, title: str = "Work", **overrides) -> dict:
    return {
        "title": title,
        "url_or_doi": ref,
        "serves": "q1",
        "claim": "c",
        "evidence": "e",
        "standing": "s",
        "fit": "f",
        "read_depth": "full text",
        "access": "library",
        "verdict": "read in full",
        **overrides,
    }


def test_candidate_detail_returns_full_assessment_and_limit_works(project):
    for n in range(3):
        candidates.save_candidate(
            project,
            save_entry(f"10.1/c{n}", f"Work {n}"),
            status="shortlisted",
            note="read ch. 2" if n == 1 else "",
        )
    detail = read_notes(project, "candidates", candidate="C2")
    for label in (
        "Assessment basis:",
        "Verdict:",
        "Serves:",
        "Claim:",
        "Evidence:",
        "Standing:",
        "Fit:",
        "Access:",
    ):
        assert label in detail
    assert "C2" in detail
    assert "Writer's note: read ch. 2" in detail
    listing = read_notes(project, "candidates", status="shortlisted", limit=2)
    assert listing.count("[shortlisted]") == 2
    assert "1 more" in listing
    assert "candidate=." in listing


def test_sources_limit_stops_at_whole_rows(project):
    for n in range(3):
        add_source(
            project,
            key=f"zotero:S{n}",
            cite_key=f"source{n}",
            title=f"Source {n}",
            authors=["A. Author"],
        )
    view = read_notes(project, "sources", limit=2)
    assert "3 sources indexed." in view
    assert "source0" in view and "source1" in view
    assert "source2" not in view
    assert "1 more; pass limit=." in view


def test_a_read_doi_candidate_appears_under_read_with_a_library_marker(project):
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
    assert "## Read (1)" in text
    assert "## Now in your library" not in text
    assert "## Shortlisted" not in text
    assert "No works added yet." not in text
    assert "**In your library:** `lundstrom2024`" in text
    assert "**You read:** the whole work — read," in text
    assert "may already be in your library" not in build_brief(project)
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
    assert "### C1 · Cristina Lafont (2015)" in text
    assert "**Title:** Deliberation, Participation, and Democratic Legitimacy" in text
    assert "**In your library:** `lafont2015`" in text
    assert "Unknown author" not in text
    notes = read_notes(project, "candidates", status="shortlisted")
    assert "C1 [shortlisted] [in library: lafont2015]" in notes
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
    assert "## Shortlisted (1)" in text
    assert "**In your library:** `graeber2004`" in text


def test_a_close_title_without_authors_is_a_possible_library_match(project):
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        doi="10.1080/other",
        year="2010",
    )
    add_candidate(
        project,
        ref="10.1257/aer.100.3.641",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=[],
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    c = items[0]
    assert c["in_library"] is None
    assert c["match_basis"] == ""
    assert [m["cite_key"] for m in c["possible_matches"]] == ["ostrom2010"]
    possible = c["possible_matches"][0]
    assert possible["source_key"] == "zotero:O1"
    assert possible["authors"] == ["Elinor Ostrom"]
    assert possible["score"] >= candidates.POSSIBLE_SCORE
    text = candidates.render_reading_list(project).read_text()
    assert (
        "**Possibly in your library:** `ostrom2010` (Elinor Ostrom, 2010) — "
        "tell an agent whether it's the same work"
    ) in text


def test_the_writer_can_confirm_a_possible_match(project):
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        doi="10.1080/other",
        year="2010",
    )
    add_candidate(
        project,
        ref="10.1257/aer.100.3.641",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=[],
    )
    cs = CommitmentsStore(project)
    cs.set_reading_status("ostrom2010", "read")
    result = cs.judge_library_match(
        "C1", "zotero:O1", "same", writer_utterance="yes, that's the one"
    )
    assert result["ok"]
    items = candidates.with_library_status(project, cs.candidates())
    c = items[0]
    assert c["in_library"] == "ostrom2010"
    assert c["match_basis"] == "confirmed_by_writer"
    assert c["reading_status"] == "read"
    assert c["possible_matches"] == []
    text = candidates.render_reading_list(project).read_text()
    assert "## Read (1)" in text
    assert "**In your library:** `ostrom2010`" in text
    assert "you confirmed it's the same work" in text
    notes = read_notes(project, "candidates", status="read")
    assert "C1 [read] [in library: ostrom2010]" in notes
    assert "you confirmed it's the same work" in notes


def test_a_rejected_possible_match_is_not_proposed_again(project):
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        doi="10.1080/other",
        year="2010",
    )
    add_candidate(
        project,
        ref="10.1257/aer.100.3.641",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=[],
    )
    cs = CommitmentsStore(project)
    result = cs.judge_library_match(
        "C1", "zotero:O1", "different", writer_utterance="no, a different work"
    )
    assert result["ok"]
    items = candidates.with_library_status(project, cs.candidates())
    assert items[0]["in_library"] is None
    assert items[0]["possible_matches"] == []
    text = candidates.render_reading_list(project).read_text()
    assert "Possibly in your library" not in text
    assert (
        "Possibly in your library"
        not in candidates.render_reading_list(project).read_text()
    )
    assert "No candidates with status 'possible_match'" in read_notes(
        project, "candidates", status="possible_match"
    )


def test_a_later_same_judgement_after_a_different_one_matches(project):
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        doi="10.1080/other",
        year="2010",
    )
    add_candidate(
        project,
        ref="10.1257/aer.100.3.641",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=[],
    )
    cs = CommitmentsStore(project)
    cs.judge_library_match(
        "C1", "zotero:O1", "different", writer_utterance="not that one"
    )
    cs.judge_library_match("C1", "zotero:O1", "same", writer_utterance="actually yes")
    items = candidates.with_library_status(project, cs.candidates())
    assert items[0]["in_library"] == "ostrom2010"
    assert items[0]["match_basis"] == "confirmed_by_writer"


def test_several_same_judgements_take_the_newest(project):
    add_source(
        project,
        key="zotero:A",
        cite_key="first2020",
        title="First",
        authors=["A. Author"],
    )
    add_source(
        project,
        key="zotero:B",
        cite_key="second2020",
        title="Second",
        authors=["B. Author"],
    )
    add_candidate(
        project,
        ref="https://example.org/unmatched",
        title="A work with no certain match",
        authors=[],
    )
    cs = CommitmentsStore(project)
    cs.judge_library_match("C1", "zotero:A", "same", writer_utterance="the first one")
    cs.judge_library_match(
        "C1", "zotero:B", "same", writer_utterance="no, the second one"
    )
    items = candidates.with_library_status(project, cs.candidates())
    assert items[0]["in_library"] == "second2020"
    assert items[0]["match_basis"] == "confirmed_by_writer"


def test_writer_same_overrides_an_automatic_match(project):
    add_source(
        project,
        key="zotero:A",
        cite_key="automatic2020",
        title="Automatic Work",
        authors=["A. Author"],
        doi="10.1/automatic",
    )
    add_source(
        project,
        key="zotero:B",
        cite_key="confirmed2020",
        title="Writer Confirmed Work",
        authors=["B. Author"],
    )
    add_candidate(
        project,
        ref="10.1/automatic",
        title="Writer Confirmed Work",
        authors=[],
    )
    CommitmentsStore(project).judge_library_match(
        "C1", "zotero:B", "same", writer_utterance="yes, that's the one"
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] == "confirmed2020"
    assert items[0]["match_basis"] == "confirmed_by_writer"


def test_newest_present_same_beats_a_newer_missing_same(project):
    add_source(
        project,
        key="zotero:A",
        cite_key="present2020",
        title="First Work",
        authors=["A. Author"],
    )
    add_source(
        project,
        key="zotero:B",
        cite_key="missing2020",
        title="Second Work",
        authors=["B. Author"],
    )
    add_candidate(
        project,
        ref="https://example.org/same",
        title="A work with no certain match",
        authors=[],
    )
    cs = CommitmentsStore(project)
    cs.judge_library_match("C1", "zotero:A", "same", writer_utterance="the first one")
    cs.judge_library_match(
        "C1", "zotero:MISSING", "same", writer_utterance="no, the missing one"
    )
    items = candidates.with_library_status(project, cs.candidates())
    assert items[0]["in_library"] == "present2020"
    assert items[0]["match_basis"] == "confirmed_by_writer"


def test_writer_same_for_a_missing_source_does_not_use_an_automatic_match(project):
    add_source(
        project,
        key="zotero:A",
        cite_key="automatic2020",
        title="Automatic Work",
        authors=["A. Author"],
        doi="10.1/automatic",
    )
    add_candidate(
        project,
        ref="10.1/automatic",
        title="Automatic Work",
        authors=[],
    )
    CommitmentsStore(project).judge_library_match(
        "C1", "zotero:MISSING", "same", writer_utterance="yes, that's the one"
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] is None
    assert items[0]["match_basis"] == ""


def test_the_writer_can_override_an_automatic_match(project):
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
    )
    cs = CommitmentsStore(project)
    assert (
        candidates.with_library_status(project, cs.candidates())[0]["match_basis"]
        == "identifier"
    )
    cs.judge_library_match(
        "C1", "zotero:L1", "different", writer_utterance="not that work"
    )
    items = candidates.with_library_status(project, cs.candidates())
    assert items[0]["in_library"] is None
    assert items[0]["possible_matches"] == []
    assert (
        "**In your library:**"
        not in candidates.render_reading_list(project).read_text()
    )


def test_briefing_counts_works_with_possible_matches_once(project):
    add_source(
        project,
        key="zotero:S1",
        cite_key="shared1",
        title="Shared Work",
        authors=["A. Author"],
    )
    add_source(
        project,
        key="zotero:S2",
        cite_key="shared2",
        title="Shared Work",
        authors=["B. Author"],
    )
    add_source(
        project,
        key="zotero:S3",
        cite_key="other2020",
        title="Other Work",
        authors=["C. Author"],
    )
    add_candidate(project, ref="https://example.org/shared", title="Shared Work")
    add_candidate(
        project,
        ref="https://example.org/other",
        title="Other Work",
        status="maybe",
    )
    brief = build_brief(project)
    assert (
        "; 2 listed works may already be in your library: ask the writer "
        '(read_notes("candidates", status="possible_match"))'
    ) in brief


def test_briefing_uses_singular_for_one_possible_work(project):
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        year="2010",
    )
    add_candidate(
        project,
        ref="https://example.org/ostrom",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
    )
    brief = build_brief(project)
    assert "; 1 listed work may already be in your library" in brief
    assert "1 listed works may" not in brief


def test_read_notes_possible_match_lists_both_records(project):
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        year="2010",
    )
    add_candidate(
        project,
        ref="https://example.org/ostrom",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
    )
    add_candidate(
        project,
        ref="https://example.org/other",
        title="Unrelated Work",
        status="maybe",
    )
    text = read_notes(project, "candidates", status="possible_match")
    assert "C1 [shortlisted]" in text
    assert "C2 [maybe]" not in text
    assert (
        "possibly in library as ostrom2010 (Elinor Ostrom, 2010, "
        '"Beyond Markets and States: Polycentric Governance of Complex '
        'Economic Systems")'
    ) in text


def test_all_possible_matches_are_kept_but_three_are_shown(project):
    for index in range(4):
        add_source(
            project,
            key=f"zotero:S{index}",
            cite_key=f"copy{index}",
            title="A Distinctive Title",
            authors=["A. Author"],
        )
    add_candidate(
        project, ref="https://example.org/distinctive", title="A Distinctive Title"
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert len(items[0]["possible_matches"]) == 4
    text = candidates.render_reading_list(project).read_text()
    assert text.count("**Possibly in your library:**") == 3


def test_possible_matches_are_sorted_by_score(project):
    add_source(
        project,
        key="zotero:E1",
        cite_key="exact2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        year="2010",
    )
    add_source(
        project,
        key="zotero:E2",
        cite_key="near2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Institutions",
        authors=["Elinor Ostrom"],
        year="2010",
    )
    add_candidate(
        project,
        ref="https://example.org/ostrom",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    possible = items[0]["possible_matches"]
    scores = [match["score"] for match in possible]
    assert scores == sorted(scores, reverse=True)
    assert possible[0]["cite_key"] == "exact2010"


def test_a_rejected_automatic_match_tries_the_next_certain_source(project):
    add_source(
        project,
        key="zotero:A",
        cite_key="first2020",
        title="Duplicate Work",
        authors=["A. Author"],
    )
    add_source(
        project,
        key="zotero:B",
        cite_key="second2020",
        title="Duplicate Work",
        authors=["A. Author"],
    )
    add_candidate(
        project,
        ref="https://example.org/duplicate",
        title="Duplicate Work",
        authors=["A. Author"],
    )
    cs = CommitmentsStore(project)
    items = candidates.with_library_status(project, cs.candidates())
    assert items[0]["in_library"] == "first2020"
    cs.judge_library_match(
        "C1", "zotero:A", "different", writer_utterance="not that copy"
    )
    items = candidates.with_library_status(project, cs.candidates())
    assert items[0]["in_library"] == "second2020"
    assert items[0]["match_basis"] == "title_and_author"


def test_judging_library_matches_never_changes_candidate_status(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lundstrom2024",
        title="Couriers and the clock",
        authors=["A. Lundström"],
        doi="10.1/x",
    )
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        year="2010",
    )
    add_source(
        project,
        key="zotero:D1",
        cite_key="dismissed2020",
        title="Dismissed Work",
        authors=["D. Author"],
    )
    add_candidate(
        project,
        ref="10.1/x",
        title="Couriers and the clock",
        authors=["A. Lundström"],
    )
    add_candidate(
        project,
        ref="https://example.org/ostrom",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        status="maybe",
    )
    add_candidate(
        project,
        ref="https://example.org/dismissed",
        title="Dismissed Work",
        status="dismissed",
    )
    cs = CommitmentsStore(project)
    before = {c["id"]: c["status"] for c in cs.candidates()}
    cs.judge_library_match(
        "C1", "zotero:L1", "different", writer_utterance="not that work"
    )
    cs.judge_library_match("C2", "zotero:O1", "same", writer_utterance="yes, that's it")
    cs.judge_library_match("C3", "zotero:D1", "same", writer_utterance="yes, that's it")
    after = {c["id"]: c["status"] for c in cs.candidates()}
    assert after == before


def test_a_dismissed_work_can_be_confirmed_without_changing_its_status(project):
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        year="2010",
    )
    add_candidate(
        project,
        ref="https://example.org/ostrom",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        status="dismissed",
    )
    cs = CommitmentsStore(project)
    assert "listed work may" not in build_brief(project)
    text = candidates.render_reading_list(project).read_text()
    assert "## Not shown again (1)" in text
    assert "**Recommended:**" not in text
    assert "**Possibly in your library:**" not in text
    assert "C1 [dismissed] [not in library]" in read_notes(
        project, "candidates", status="dismissed"
    )
    assert "No candidates with status 'possible_match'" in read_notes(
        project, "candidates", status="possible_match"
    )
    cs.judge_library_match(
        "C1", "zotero:O1", "same", writer_utterance="yes, that's the one"
    )
    text = candidates.render_reading_list(project).read_text()
    assert "## Not shown again (1)" in text
    assert "· in your library `ostrom2010`" in text
    assert cs.candidates()[0]["status"] == "dismissed"
    assert "C1 [dismissed] [in library: ostrom2010]" in read_notes(
        project, "candidates", status="dismissed"
    )
    assert "No candidates with status 'possible_match'" in read_notes(
        project, "candidates", status="possible_match"
    )


def test_candidate_trailing_parentheticals_are_ignored_for_matching(project):
    add_source(
        project,
        key="zotero:H1",
        cite_key="vettese2022",
        title="Half-Earth Socialism: A Plan to Save the Future from Extinction, "
        "Climate Change and Pandemics",
        authors=["Troy Vettese", "Drew Pendergrass"],
        year="2022",
    )
    add_candidate(
        project,
        ref="https://example.org/half-earth",
        title="Half-Earth Socialism (Vettese & Pendergrass, 2022)",
        authors=[],
    )
    add_candidate(
        project,
        ref="https://example.org/half-earth-vettese",
        title="Half-Earth Socialism (Vettese & Pendergrass, 2022)",
        authors=["Troy Vettese"],
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] is None
    assert [m["cite_key"] for m in items[0]["possible_matches"]] == ["vettese2022"]
    assert items[1]["in_library"] == "vettese2022"
    assert items[1]["match_basis"] == "title_and_author"


def test_library_trailing_parentheticals_are_not_ignored(project):
    add_source(
        project,
        key="zotero:C1",
        cite_key="capital1",
        title="Capital (Volume 1)",
        authors=["Karl Marx"],
    )
    add_candidate(
        project,
        ref="https://example.org/capital2",
        title="Capital (Volume 2)",
        authors=["Karl Marx"],
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] is None
    assert items[0]["possible_matches"] == []


def test_writer_notes_are_not_offered_as_library_matches(project):
    add_source(
        project,
        key="local:notes",
        cite_key="notes2024",
        title="Democratic Confederalism",
        authors=[],
        role="writer_notes",
    )
    add_candidate(
        project,
        ref="https://example.org/ocalan",
        title="Democratic Confederalism",
        authors=[],
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["possible_matches"] == []

    add_source(
        project,
        key="zotero:O1",
        cite_key="ocalan2011",
        title="Democratic Confederalism",
        authors=["Abdullah Öcalan"],
        year="2011",
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert [m["cite_key"] for m in items[0]["possible_matches"]] == ["ocalan2011"]


def test_writer_notes_are_excluded_from_all_library_indexes(project):
    add_source(
        project,
        key="local:notes",
        cite_key="notes2024",
        title="Democratic Confederalism",
        authors=[],
        doi="10.1/notes",
        role="writer_notes",
    )
    add_candidate(
        project,
        ref="10.1/notes",
        title="Democratic Confederalism",
        authors=[],
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] is None
    CommitmentsStore(project).judge_library_match(
        "C1", "local:notes", "same", writer_utterance="yes"
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] is None


def test_a_title_that_is_only_a_parenthetical_keeps_its_text(project):
    add_source(
        project,
        key="zotero:U1",
        cite_key="untitled",
        title="(Untitled)",
        authors=["A. Author"],
    )
    add_candidate(
        project,
        ref="https://example.org/untitled",
        title="(Untitled)",
        authors=["A. Author"],
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    assert items[0]["in_library"] == "untitled"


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
    assert "## Maybe pile (1)" in text
    assert "**In your library:** `thompson1963` (no text)" in text
    held = read_notes(project, "candidates", status="maybe")
    assert "[in library: thompson1963]" in held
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
    assert "**In your library:**" not in text
    assert (
        "Reading list: 1 shortlisted (0 in your library), 2 on the maybe pile, "
        "0 read, 0 not shown again"
    ) in build_brief(project)


def test_held_works_keep_their_places_in_the_list_and_notes(project):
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
    assert text.index("## Shortlisted (1)") < text.index("## Not shown again (1)")
    assert text.index("### C2") < text.index("- C1")
    notes = read_notes(project, "candidates")
    assert notes.index("C2 [shortlisted]") < notes.index("C1 [dismissed]")
    assert "[in library: first2020]" in notes
    assert "[in library: second2020]" in notes


def test_a_dismissed_work_now_in_the_library_stays_dismissed(project):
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
    assert "## Not shown again (1)" in text
    assert "· in your library `lundstrom2024`" in text
    assert "**Recommended:**" not in text


def test_briefing_counts_held_and_read_notes_orders_all_four_groups(project):
    add_source(
        project,
        key="zotero:H1",
        cite_key="held2020",
        title="Held Work",
        authors=["H. Author"],
        doi="10.1/h1",
    )
    add_source(
        project,
        key="zotero:H2",
        cite_key="read2021",
        title="Read Work",
        authors=["R. Author"],
        doi="10.1/h2",
    )
    add_candidate(
        project,
        ref="10.1/h1",
        title="Held Work",
        authors=["H. Author"],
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
        ref="10.1/h2",
        title="Read Work",
        authors=["R. Author"],
    )
    CommitmentsStore(project).set_reading_status("read2021", "read")
    candidates.render_reading_list(project)
    text = project.reading_list.read_text()
    before = project.commitments_path.read_text().count("\n")

    brief = build_brief(project)
    assert (
        "Reading list: 1 shortlisted (1 in your library), 1 on the maybe pile, "
        "1 read, 1 not shown again"
    ) in brief
    assert text.index("## Shortlisted (1)") < text.index("## Maybe pile (1)")
    assert text.index("## Maybe pile (1)") < text.index("## Read (1)")
    assert text.index("## Read (1)") < text.index("## Not shown again (1)")
    notes = read_notes(project, "candidates")
    assert notes.index("C1 [shortlisted]") < notes.index("C2 [maybe]")
    assert notes.index("C2 [maybe]") < notes.index("C4 [read]")
    assert notes.index("C4 [read]") < notes.index("C3 [dismissed]")
    assert "[in library: held2020]" in notes
    assert "[in library: read2021]" in notes
    shortlisted = read_notes(project, "candidates", status="shortlisted")
    assert "C1 [shortlisted]" in shortlisted and "C4 [read]" not in shortlisted
    dismissed = read_notes(project, "candidates", status="dismissed")
    assert "C3 [dismissed]" in dismissed and "C1 [shortlisted]" not in dismissed
    read = read_notes(project, "candidates", status="read")
    assert "C4 [read]" in read and "C1 [shortlisted]" not in read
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
    text = project.reading_list.read_text()
    assert "## Shortlisted (1)" in text
    assert "**In your library:** `lundstrom2024` (no text)" in text

    again = runner.invoke(app, ["--project", str(project.root), "refresh"])
    assert again.exit_code == 0, again.output
    assert "C1 is now in your library as lundstrom2024" not in again.output


def test_the_four_sections_hold_every_candidate_once(project):
    add_source(
        project,
        key="zotero:R1",
        cite_key="read2020",
        title="Read Work",
        authors=["R. Author"],
        doi="10.1/read",
    )
    add_candidate(
        project,
        ref="https://example.org/short",
        title="Short Work",
        authors=["S. Author"],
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
        ref="10.1/read",
        title="Read Work",
        authors=["R. Author"],
    )
    CommitmentsStore(project).set_reading_status("read2020", "read")
    text = candidates.render_reading_list(project).read_text()
    headings = [
        "## Shortlisted (1)",
        "## Maybe pile (1)",
        "## Read (1)",
        "## Not shown again (1)",
    ]
    positions = [text.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert text.count("### C") == 3
    assert text.count("\n- C3 ·") == 1
    assert "## Now in your library" not in text


def test_read_section_is_newest_first(project, monkeypatch):
    import rai.memory as memory

    add_source(
        project,
        key="zotero:O",
        cite_key="older2020",
        title="Older Work",
        authors=["O. Author"],
        doi="10.1/older",
    )
    add_source(
        project,
        key="zotero:N",
        cite_key="newer2021",
        title="Newer Work",
        authors=["N. Author"],
        doi="10.1/newer",
    )
    add_candidate(
        project,
        ref="10.1/older",
        title="Older Work",
        authors=["O. Author"],
    )
    add_candidate(
        project,
        ref="10.1/newer",
        title="Newer Work",
        authors=["N. Author"],
    )
    stamps = iter(["2026-01-01T00:00:00+00:00", "2026-02-01T00:00:00+00:00"])
    monkeypatch.setattr(memory, "now", lambda: next(stamps))
    cs = CommitmentsStore(project)
    cs.set_reading_status("older2020", "read")
    cs.set_reading_status("newer2021", "read")
    text = candidates.render_reading_list(project).read_text()
    assert "## Read (2)" in text
    assert text.index("### C2") < text.index("### C1")


def test_read_section_breaks_same_day_ties_by_c_id(project, monkeypatch):
    import rai.memory as memory

    add_source(
        project,
        key="zotero:A",
        cite_key="first2020",
        title="First Work",
        authors=["A. Author"],
        doi="10.1/first",
    )
    add_source(
        project,
        key="zotero:B",
        cite_key="second2020",
        title="Second Work",
        authors=["B. Author"],
        doi="10.1/second",
    )
    add_candidate(
        project,
        ref="10.1/first",
        title="First Work",
        authors=["A. Author"],
    )
    add_candidate(
        project,
        ref="10.1/second",
        title="Second Work",
        authors=["B. Author"],
    )
    stamps = iter(["2026-01-01T01:00:00+00:00", "2026-01-01T02:00:00+00:00"])
    monkeypatch.setattr(memory, "now", lambda: next(stamps))
    cs = CommitmentsStore(project)
    cs.set_reading_status("first2020", "read")
    cs.set_reading_status("second2020", "read")
    text = candidates.render_reading_list(project).read_text()
    assert text.index("### C1") < text.index("### C2")


def test_in_progress_works_come_first_in_their_section(project):
    for key, cite, title, doi in (
        ("zotero:A", "first2020", "First Work", "10.1/first"),
        ("zotero:B", "second2020", "Second Work", "10.1/second"),
    ):
        add_source(
            project,
            key=key,
            cite_key=cite,
            title=title,
            authors=["A. Author"],
            doi=doi,
        )
    add_candidate(
        project,
        ref="10.1/first",
        title="First Work",
        authors=["A. Author"],
    )
    add_candidate(
        project,
        ref="10.1/second",
        title="Second Work",
        authors=["A. Author"],
    )
    add_candidate(
        project,
        ref="https://example.org/unrecorded",
        title="Unrecorded Work",
        authors=["U. Author"],
    )
    cs = CommitmentsStore(project)
    cs.set_reading_status("first2020", "not read")
    cs.set_reading_status("second2020", "skimmed")
    text = candidates.render_reading_list(project).read_text()
    assert text.index("### C2") < text.index("### C1")
    assert text.index("### C1") < text.index("### C3")


def test_a_dismissed_work_renders_one_line_with_its_note(project):
    CommitmentsStore(project).add_candidate(
        {
            "title": "Dismissed Work",
            "url_or_doi": "10.1/dismissed",
            "serves": "q1",
            "claim": "The objection rests on chapter 2.",
            "evidence": "Chapter 2 sets out the distinction.",
            "standing": "Peer-reviewed book.",
            "fit": "Relevant to chapter 3.",
            "read_depth": "full text",
            "access": "library",
            "verdict": "read chapter 2 for the objection",
        },
        status="dismissed",
        note="keep for later",
    )
    text = candidates.render_reading_list(project).read_text()
    assert "## Not shown again (1)" in text
    assert (
        "- C1 · Unknown author (n.d.) — Dismissed Work (your note: keep for later)"
        in text
    )
    assert text.count("- C1 ·") == 1
    for absent in (
        "**Title:**",
        "**Recommended:**",
        "Serves:",
        "Claim:",
        "Evidence:",
        "Standing:",
        "Fit:",
        "Access:",
    ):
        assert absent not in text
    notes = read_notes(project, "candidates", status="dismissed")
    assert "recommended: read chapter 2 for the objection" in notes
    assert "assessment basis: full text" in notes
    assert "(note: keep for later)" in notes


def test_candidate_notes_reject_the_retired_in_library_filter(project):
    result = read_notes(project, "candidates", status="in_library")
    assert "Unknown candidate status 'in_library'" in result
    assert "shortlisted, maybe, read, dismissed, possible_match" in result


def test_an_unheld_listed_work_uses_its_c_reading_record(project):
    add_candidate(
        project,
        ref="https://example.org/unheld",
        title="Unheld Work",
        authors=["U. Author"],
    )
    cs = CommitmentsStore(project)
    cs.set_reading_status("C1", "read", source_key="candidate:C1")
    items = candidates.with_library_status(project, cs.candidates())
    assert items[0]["reading"]["status"] == "read"
    assert items[0]["reading"]["from"] == "candidate"
    assert items[0]["reading_status"] == "read"
    assert "## Read (1)" in candidates.render_reading_list(project).read_text()
    view = read_notes(project, "reading")
    assert "C1 (not in your library: Unheld Work): read" in view


def test_a_held_work_uses_the_later_of_its_c_and_library_records(project, monkeypatch):
    import rai.memory as memory

    add_source(
        project,
        key="zotero:L",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_source(
        project,
        key="zotero:O",
        cite_key="ostrom2010",
        title="Ostrom Work",
        authors=["E. Ostrom"],
        doi="10.1/ostrom",
    )
    add_candidate(
        project, ref="10.1/lafont", title="Lafont Work", authors=["C. Lafont"]
    )
    add_candidate(
        project, ref="10.1/ostrom", title="Ostrom Work", authors=["E. Ostrom"]
    )
    stamps = iter(
        [
            "2026-01-01T00:00:00+00:00",
            "2026-02-01T00:00:00+00:00",
            "2026-01-01T00:00:00+00:00",
            "2026-02-01T00:00:00+00:00",
        ]
    )
    monkeypatch.setattr(memory, "now", lambda: next(stamps))
    cs = CommitmentsStore(project)
    cs.set_reading_status("C1", "read", source_key="candidate:C1")
    cs.set_reading_status("lafont2015", "skimmed")
    cs.set_reading_status("ostrom2010", "skimmed")
    cs.set_reading_status("C2", "read", source_key="candidate:C2")
    items = {
        item["id"]: item
        for item in candidates.with_library_status(project, cs.candidates())
    }
    assert items["C1"]["reading"]["status"] == "skimmed"
    assert items["C1"]["reading"]["from"] == "source"
    assert items["C2"]["reading"]["status"] == "read"
    assert items["C2"]["reading"]["from"] == "candidate"
    text = candidates.render_reading_list(project).read_text()
    assert "## Read (1)" in text and "### C2" in text
    assert "## Shortlisted (1)" in text


def test_a_held_work_prefers_the_library_record_on_a_timestamp_tie(
    project, monkeypatch
):
    import rai.memory as memory

    add_source(
        project,
        key="zotero:L",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project, ref="10.1/lafont", title="Lafont Work", authors=["C. Lafont"]
    )
    monkeypatch.setattr(memory, "now", lambda: "2026-01-01T00:00:00+00:00")
    cs = CommitmentsStore(project)
    cs.set_reading_status("C1", "read", source_key="candidate:C1")
    cs.set_reading_status("lafont2015", "skimmed")
    item = candidates.with_library_status(project, cs.candidates())[0]
    assert item["reading"]["status"] == "skimmed"
    assert item["reading"]["from"] == "source"


def test_briefing_counts_effective_library_records_and_outside_listed_works(project):
    add_source(
        project,
        key="zotero:H",
        cite_key="held2020",
        title="Held Work",
        authors=["H. Author"],
        doi="10.1/held",
    )
    add_candidate(project, ref="10.1/held", title="Held Work", authors=["H. Author"])
    add_candidate(
        project,
        ref="https://example.org/read",
        title="Read Outside",
        authors=["R. Author"],
    )
    add_candidate(
        project,
        ref="https://example.org/studied",
        title="Studied Outside",
        authors=["S. Author"],
        status="dismissed",
    )
    add_candidate(
        project,
        ref="https://example.org/skimmed",
        title="Skimmed Outside",
        authors=["K. Author"],
    )
    cs = CommitmentsStore(project)
    cs.set_reading_status("C1", "read", source_key="candidate:C1")
    cs.set_reading_status("C2", "read", scope="ch. 2", source_key="candidate:C2")
    cs.set_reading_status("C3", "studied", source_key="candidate:C3")
    cs.set_reading_status("C4", "skimmed", source_key="candidate:C4")
    brief = build_brief(project)
    assert "1 of 1 read or studied" in brief
    assert "0 skimmed" in brief
    assert "(+ 2 listed works read outside the library)" in brief


def test_reading_view_merges_a_held_candidates_c_record_under_the_library_key(
    project, monkeypatch
):
    import rai.memory as memory

    add_source(
        project,
        key="zotero:L",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project, ref="10.1/lafont", title="Lafont Work", authors=["C. Lafont"]
    )
    stamps = iter(["2026-01-01T00:00:00+00:00", "2026-02-01T00:00:00+00:00"])
    monkeypatch.setattr(memory, "now", lambda: next(stamps))
    cs = CommitmentsStore(project)
    cs.set_reading_status("C1", "read", source_key="candidate:C1")
    before = project.commitments_path.read_text().count("\n")
    view = read_notes(project, "reading")
    assert (
        "lafont2015 (recorded as C1 before it was in your library): read (2026-01-01)"
        in view
    )
    assert "C1 (not in your library" not in view
    assert view.count("lafont2015") == 1
    assert project.commitments_path.read_text().count("\n") == before

    cs.set_reading_status("lafont2015", "skimmed")
    before = project.commitments_path.read_text().count("\n")
    view = read_notes(project, "reading")
    assert "lafont2015: skimmed (2026-02-01)" in view
    assert "recorded as C1" not in view
    assert view.count("lafont2015") == 1
    assert project.commitments_path.read_text().count("\n") == before


def test_a_direct_candidate_record_is_not_also_counted_as_a_library_record(project):
    add_candidate(
        project,
        ref="https://example.org/direct",
        title="Direct Work",
        authors=["D. Author"],
    )
    cs = CommitmentsStore(project)
    cs.set_reading_status("C1", "read", source_key="candidate:C1")
    view = read_notes(project, "reading")
    assert view.count("C1") == 1
    assert "C1 (not in your library: Direct Work): read" in view
    brief = build_brief(project)
    assert "none recorded" in brief
    assert "(+ 1 listed work read outside the library)" in brief


def test_a_partial_read_stays_on_the_shortlist_and_shows_what_was_read(
    project, monkeypatch
):
    import rai.memory as memory

    add_source(
        project,
        key="zotero:L",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project, ref="10.1/lafont", title="Lafont Work", authors=["C. Lafont"]
    )
    monkeypatch.setattr(memory, "now", lambda: "2026-12-03T00:00:00+00:00")
    cs = CommitmentsStore(project)
    cs.set_reading_status("lafont2015", "read", scope="ch. 2")
    text = candidates.render_reading_list(project).read_text()
    assert "## Shortlisted (1)" in text
    assert "**Your reading:** read so far: ch. 2 (3 Dec 2026)" in text
    assert "## Read" not in text
    assert "lafont2015: read, ch. 2 (2026-12-03)" in read_notes(project, "reading")
    assert "C1 [read]" not in read_notes(project, "candidates", status="read")
    assert "C1 [shortlisted]" in read_notes(project, "candidates", status="shortlisted")


def test_an_existing_record_without_scope_counts_as_the_whole_work(project):
    add_source(
        project,
        key="zotero:L",
        cite_key="legacy2020",
        title="Legacy Work",
        authors=["L. Author"],
        doi="10.1/legacy",
    )
    add_candidate(
        project,
        ref="10.1/legacy",
        title="Legacy Work",
        authors=["L. Author"],
    )
    event = {
        "entity": "reading",
        "event": "set",
        "source_key": "zotero:L",
        "cite_key": "legacy2020",
        "status": "read",
        "author": "writer",
        "confirmed_by_writer": True,
        "ts": "2026-12-03T00:00:00+00:00",
    }
    with project.commitments_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
    record = CommitmentsStore(project).reading_statuses()["legacy2020"]
    assert record["scope"] == ""
    text = candidates.render_reading_list(project).read_text()
    assert "## Read (1)" in text
    assert "**You read:** the whole work — read, 3 Dec 2026" in text


def test_studied_and_skimmed_named_scopes_are_shown(project, monkeypatch):
    import rai.memory as memory

    for key, cite, title, doi in (
        ("zotero:A", "first2020", "First Work", "10.1/first"),
        ("zotero:B", "second2020", "Second Work", "10.1/second"),
    ):
        add_source(
            project,
            key=key,
            cite_key=cite,
            title=title,
            authors=["A. Author"],
            doi=doi,
        )
    add_candidate(
        project,
        ref="10.1/first",
        title="First Work",
        authors=["A. Author"],
    )
    add_candidate(
        project,
        ref="10.1/second",
        title="Second Work",
        authors=["A. Author"],
    )
    monkeypatch.setattr(memory, "now", lambda: "2026-12-03T00:00:00+00:00")
    cs = CommitmentsStore(project)
    cs.set_reading_status("first2020", "studied", scope="ch. 2")
    cs.set_reading_status("second2020", "skimmed", scope="pp. 40-80")
    text = candidates.render_reading_list(project).read_text()
    assert "## Shortlisted (2)" in text
    assert "**Your reading:** studied: ch. 2 (3 Dec 2026)" in text
    assert "**Your reading:** skimmed: pp. 40-80 (3 Dec 2026)" in text


def test_reading_the_recommended_part_moves_the_work_to_read(project, monkeypatch):
    import rai.memory as memory

    add_source(
        project,
        key="zotero:L",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project, ref="10.1/lafont", title="Lafont Work", authors=["C. Lafont"]
    )
    monkeypatch.setattr(memory, "now", lambda: "2026-12-03T00:00:00+00:00")
    cs = CommitmentsStore(project)
    cs.set_reading_status(
        "lafont2015",
        "read",
        note="chapter 2 was the key part",
        scope="recommended",
    )
    text = candidates.render_reading_list(project).read_text()
    assert "## Read (1)" in text
    assert "**You read:** the recommended part — read, 3 Dec 2026" in text
    assert "**Your note:** chapter 2 was the key part" in text
    assert "**Recommended:** -" in text
    view = read_notes(project, "reading")
    assert "lafont2015: read, the recommended part (2026-12-03)" in view


def test_reading_the_whole_work_moves_to_read(project, monkeypatch):
    import rai.memory as memory

    add_source(
        project,
        key="zotero:L",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project, ref="10.1/lafont", title="Lafont Work", authors=["C. Lafont"]
    )
    monkeypatch.setattr(memory, "now", lambda: "2026-12-03T00:00:00+00:00")
    CommitmentsStore(project).set_reading_status("lafont2015", "studied")
    text = candidates.render_reading_list(project).read_text()
    assert "## Read (1)" in text
    assert "**You read:** the whole work — studied, 3 Dec 2026" in text


def test_a_skimmed_work_stays_on_the_shortlist(project, monkeypatch):
    import rai.memory as memory

    add_source(
        project,
        key="zotero:L",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project, ref="10.1/lafont", title="Lafont Work", authors=["C. Lafont"]
    )
    monkeypatch.setattr(memory, "now", lambda: "2026-12-03T00:00:00+00:00")
    CommitmentsStore(project).set_reading_status("lafont2015", "skimmed")
    text = candidates.render_reading_list(project).read_text()
    assert "## Shortlisted (1)" in text
    assert "**Your reading:** skimmed (3 Dec 2026)" in text


def test_a_dismissed_work_does_not_show_a_reading_line(project, monkeypatch):
    import rai.memory as memory

    add_candidate(
        project,
        ref="https://example.org/dismissed",
        title="Dismissed Work",
        authors=["D. Author"],
        status="dismissed",
    )
    monkeypatch.setattr(memory, "now", lambda: "2026-12-03T00:00:00+00:00")
    CommitmentsStore(project).set_reading_status(
        "C1", "read", scope="ch. 2", source_key="candidate:C1"
    )
    text = candidates.render_reading_list(project).read_text()
    assert "## Not shown again (1)" in text
    assert text.count("- C1 ·") == 1
    assert "**Your reading:**" not in text


def test_saving_a_library_cite_key_creates_a_source_reference(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Deliberation, Participation, and Democratic Legitimacy",
        authors=["Cristina Lafont"],
        year="2015",
    )
    result = candidates.save_candidate(
        project,
        save_entry("lafont2015", "A stale candidate title"),
        status="shortlisted",
    )
    assert result["ok"] and result["id"] == "C1"
    saved = CommitmentsStore(project).candidates()[0]
    assert saved["ref"] == "source:zotero:L1"
    annotated = candidates.with_library_status(project, [saved])[0]
    assert annotated["in_library"] == "lafont2015"
    assert annotated["match_basis"] == "identifier"
    text = project.reading_list.read_text()
    assert "**In your library:** `lafont2015`" in text
    assert "**Reference:** lafont2015" in text
    assert "source:zotero" not in text
    notes = read_notes(project, "candidates")
    assert "<lafont2015>" in notes
    assert "source:zotero" not in notes

    store = Store(project)
    store.conn.execute(
        "UPDATE sources SET cite_key='lafont2015renamed' WHERE key='zotero:L1'"
    )
    store.conn.commit()
    store.close()
    annotated = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )[0]
    assert annotated["in_library"] == "lafont2015renamed"
    assert annotated["match_basis"] == "identifier"


def test_saving_the_same_held_work_by_doi_reuses_the_source_entry(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    first = candidates.save_candidate(
        project, save_entry("lafont2015", "Lafont Work"), status="shortlisted"
    )
    second = candidates.save_candidate(
        project, save_entry("10.1/lafont", "Lafont Work"), status="shortlisted"
    )
    assert first["id"] == second["id"] == "C1"
    assert second["ok"] and second["duplicate"]
    assert len(CommitmentsStore(project).candidates()) == 1
    assert CommitmentsStore(project).candidates()[0]["ref"] == "source:zotero:L1"


def test_writer_notes_do_not_match_external_doi_or_url(project):
    add_source(
        project,
        key="local:notes",
        cite_key="notes2024",
        title="My notes",
        authors=[],
        doi="10.1/notes",
        url="https://example.org/notes",
        role="writer_notes",
    )
    store = Store(project)
    assert store.source_by_doi_or_url("10.1/notes") is None
    assert store.source_by_doi_or_url("", "https://example.org/notes") is None
    assert store.source_by_doi_or_url("10.1/notes", include_writer_notes=True)
    assert store.source_by_doi_or_url(
        "", "https://example.org/notes", include_writer_notes=True
    )

    folder = project.candidates_dir / candidates.candidate_id("10.1/notes")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "candidate.json").write_text(
        json.dumps(
            {
                "ref": "10.1/notes",
                "doi": "10.1/notes",
                "url": "https://doi.org/10.1/notes",
                "metadata": {"title": "Notes", "authors": [], "year": 2024},
            }
        ),
        encoding="utf-8",
    )
    assert candidates.read_candidate(project, "10.1/notes")["in_library"] is None

    annotated = candidates._annotate_citation_work(
        {
            "id": "https://openalex.org/W1",
            "doi": "https://doi.org/10.1/notes",
            "display_name": "Notes",
        },
        store,
        CommitmentsStore(project),
    )
    assert annotated["in_library"] is None
    store.close()

    result = candidates.save_candidate(
        project, save_entry("10.1/notes", "Notes"), status="shortlisted"
    )
    assert result["ok"]
    assert CommitmentsStore(project).candidates()[0]["ref"] == "10.1/notes"


def test_a_writer_notes_source_cannot_be_added_by_cite_key(project):
    add_source(
        project,
        key="local:notes",
        cite_key="notes2024",
        title="My notes",
        authors=[],
        doi="10.9/notes",
        role="writer_notes",
    )
    result = candidates.save_candidate(
        project, save_entry("notes2024", "My notes"), status="shortlisted"
    )
    assert not result["ok"]
    assert "writer's own notes" in result["error"]
    assert CommitmentsStore(project).candidates() == []


def test_saving_a_library_source_reuses_its_definite_match(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project,
        ref="10.1/lafont",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    filled = candidates.save_candidate(
        project,
        save_entry("lafont2015", "Lafont Work"),
        status="shortlisted",
        reassess=True,
    )
    assert filled["ok"] and filled["reassessed"] and filled["id"] == "C1"
    candidates_now = CommitmentsStore(project).candidates()
    assert len(candidates_now) == 1
    assert candidates_now[0]["ref"] == "10.1/lafont"

    again = candidates.save_candidate(
        project, save_entry("lafont2015", "Lafont Work"), status="shortlisted"
    )
    assert again["ok"] and again["duplicate"] and again["id"] == "C1"

    moved = candidates.save_candidate(
        project, save_entry("lafont2015", "Lafont Work"), status="maybe"
    )
    assert moved["ok"] and moved["updated"] and moved["id"] == "C1"
    assert len(CommitmentsStore(project).candidates()) == 1


def test_a_fourth_possible_match_is_kept_but_only_three_are_shown(project):
    for index, cite in enumerate(
        ("first2020", "second2020", "third2020", "fourth2020"), start=1
    ):
        add_source(
            project,
            key=f"zotero:{index}",
            cite_key=cite,
            title="Shared Work",
            authors=[],
        )
    add_candidate(
        project,
        ref="https://example.org/shared",
        title="Shared Work",
        authors=[],
    )
    items = candidates.with_library_status(
        project, CommitmentsStore(project).candidates()
    )
    possible = items[0]["possible_matches"]
    assert len(possible) == 4
    hidden = possible[3]
    text = candidates.render_reading_list(project).read_text()
    assert text.count("**Possibly in your library:**") == 3
    assert f"`{hidden['cite_key']}`" not in text
    notes = read_notes(project, "candidates", status="possible_match")
    assert notes.count("possibly in library as") == 3
    assert hidden["cite_key"] not in notes

    result = candidates.save_candidate(
        project, save_entry(hidden["cite_key"], "Shared Work"), status="shortlisted"
    )
    assert not result["ok"]
    assert "possible match, not confirmed" in result["error"]
    assert "C1" in result["error"]


def test_saving_a_possible_match_asks_before_reusing_it(project):
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        year="2010",
    )
    add_candidate(
        project,
        ref="https://example.org/ostrom",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=[],
    )
    result = candidates.save_candidate(
        project,
        save_entry("ostrom2010", "Beyond Markets and States"),
        status="shortlisted",
    )
    assert not result["ok"]
    assert "possible match, not confirmed" in result["error"]
    assert "C1" in result["error"]
    assert len(CommitmentsStore(project).candidates()) == 1

    cs = CommitmentsStore(project)
    cs.judge_library_match(
        "C1", "zotero:O1", "same", writer_utterance="yes, that's the one"
    )
    result = candidates.save_candidate(
        project,
        save_entry("ostrom2010", "Beyond Markets and States"),
        status="shortlisted",
    )
    assert result["ok"] and result["id"] == "C1"
    assert len(CommitmentsStore(project).candidates()) == 1
    assert CommitmentsStore(project).candidates()[0]["ref"] == (
        "https://example.org/ostrom"
    )


def test_saving_after_a_different_judgement_creates_a_new_entry(project):
    add_source(
        project,
        key="zotero:O1",
        cite_key="ostrom2010",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=["Elinor Ostrom"],
        year="2010",
    )
    add_candidate(
        project,
        ref="https://example.org/ostrom",
        title="Beyond Markets and States: Polycentric Governance of Complex "
        "Economic Systems",
        authors=[],
    )
    CommitmentsStore(project).judge_library_match(
        "C1", "zotero:O1", "different", writer_utterance="no, a different work"
    )
    result = candidates.save_candidate(
        project,
        save_entry("ostrom2010", "Beyond Markets and States"),
        status="shortlisted",
    )
    assert result["ok"] and result["id"] == "C2"
    assert len(CommitmentsStore(project).candidates()) == 2
    assert CommitmentsStore(project).candidates()[1]["ref"] == "source:zotero:O1"


def test_batch_save_updates_a_held_work_with_only_reference_and_status(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project,
        ref="10.1/lafont",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    result = candidates.save_candidates(
        project, [{"url_or_doi": "lafont2015", "status": "maybe"}]
    )
    assert result["saved"] == 1 and result["errors"] == 0
    assert CommitmentsStore(project).candidates()[0]["status"] == "maybe"


def test_a_writer_notes_source_cannot_be_added_as_a_work(project):
    add_source(
        project,
        key="local:notes",
        cite_key="notes2024",
        title="My notes",
        authors=[],
        role="writer_notes",
    )
    result = candidates.save_candidate(
        project, save_entry("notes2024", "My notes"), status="shortlisted"
    )
    assert not result["ok"]
    assert "writer's own notes" in result["error"]
    assert CommitmentsStore(project).candidates() == []
    index = candidates.library_index(Store(project))
    assert "source:local:notes" not in index.by_key


def test_save_candidates_accepts_a_library_cite_key(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    result = candidates.save_candidates(
        project,
        [save_entry("lafont2015", "Lafont Work", status="shortlisted")],
    )
    assert result["saved"] == 1 and result["errors"] == 0
    assert CommitmentsStore(project).candidates()[0]["ref"] == "source:zotero:L1"


def test_several_definite_matches_warn_and_reuse_the_lowest(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project,
        ref="10.1/lafont",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    add_candidate(
        project,
        ref="https://example.org/lafont",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    result = candidates.save_candidate(
        project, save_entry("lafont2015", "Lafont Work"), status="shortlisted"
    )
    assert result["ok"] and result["id"] == "C1"
    assert result["warnings"] == ["Also matched C2; reusing C1."]
    assert len(CommitmentsStore(project).candidates()) == 2


def test_reading_target_resolves_held_unheld_and_library(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project,
        ref="10.1/lafont",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    add_candidate(
        project,
        ref="https://example.org/unheld",
        title="Unheld Work",
        authors=["U. Author"],
    )
    held = candidates.reading_target(project, "C1")
    assert held.source_key == "zotero:L1"
    assert held.cite_key == "lafont2015"
    assert held.listed
    unheld = candidates.reading_target(project, "C2")
    assert unheld.source_key == "candidate:C2"
    assert unheld.cite_key == "C2"
    assert unheld.listed
    library = candidates.reading_target(project, "lafont2015")
    assert library.source_key == "zotero:L1"
    assert library.cite_key == "lafont2015"
    assert library.listed
    assert candidates.reading_target(project, "nobody") is None


def test_effective_reading_reaches_card_sources_status_and_view(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project,
        ref="10.1/lafont",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    CommitmentsStore(project).set_reading_status(
        "C1", "read", scope="ch. 2", source_key="candidate:C1"
    )
    from rai.cards import read_card
    from rai.status import compute

    assert "Writer's reading status: read (ch. 2)" in read_card(project, "lafont2015")
    assert "read (ch. 2)" in read_notes(project, "sources")
    view = read_notes(project, "reading")
    assert (
        "lafont2015 (recorded as C1 before it was in your library): read, ch. 2" in view
    )
    assert "C1 (not in your library" not in view

    store = Store(project)
    source = store.source("lafont2015")
    store.replace_annotations(
        source["id"], [{"zotero_key": "A1", "kind": "highlight", "text": "x"}]
    )
    store.close()
    assert compute(project).annotated_unrecorded == 0


def test_candidate_view_orders_progress_and_shows_reading(project):
    candidates.save_candidate(
        project,
        save_entry("10.1/first", "First Work", verdict="read in full"),
        status="shortlisted",
    )
    candidates.save_candidate(
        project,
        save_entry("10.1/second", "Second Work", verdict="read chapter 2"),
        status="shortlisted",
    )
    CommitmentsStore(project).set_reading_status(
        "C2", "read", scope="ch. 2", source_key="candidate:C2"
    )
    view = read_notes(project, "candidates", status="shortlisted")
    assert view.index("C2 [") < view.index("C1 [")
    assert "your reading: read so far: ch. 2" in view
    assert "recommended: read chapter 2" in view


def test_saving_an_existing_work_without_reassess_keeps_the_assessment(project):
    first = candidates.save_candidate(
        project,
        save_entry("10.1/work", "Work", verdict="read in full"),
        status="shortlisted",
    )
    second = candidates.save_candidate(
        project,
        save_entry("10.1/work", "Work", verdict="read chapter 2"),
        status="maybe",
    )
    assert second["ok"] and second["updated"] and not second["reassessed"]
    candidate = CommitmentsStore(project).candidates()[0]
    assert candidate["verdict"] == "read in full"
    assert candidate["status"] == "maybe"
    assert first["id"] == second["id"]
    assert "**Recommended:** read in full" in project.reading_list.read_text()


def test_a_batch_save_without_reassess_keeps_an_existing_assessment(project):
    first = candidates.save_candidate(
        project,
        save_entry("10.1/work", "Work", verdict="read in full"),
        status="shortlisted",
    )
    result = candidates.save_candidates(
        project,
        [
            save_entry(
                "10.1/work", "Work", verdict="read chapter 2", status="shortlisted"
            )
        ],
    )
    assert result["duplicates"] == 1 and result["saved"] == 0
    assert result["results"][0]["id"] == first["id"]
    assert CommitmentsStore(project).candidates()[0]["verdict"] == "read in full"


def test_reassessment_keeps_a_read_work_in_read(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project,
        ref="10.1/lafont",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    CommitmentsStore(project).set_reading_status(
        "lafont2015", "read", scope="recommended"
    )
    result = candidates.save_candidate(
        project,
        save_entry("10.1/lafont", "Lafont Work", verdict="read chapter 3 instead"),
        status="shortlisted",
        reassess=True,
    )
    assert result["ok"] and result["reassessed"] and not result["updated"]
    text = project.reading_list.read_text()
    assert "## Read (1)" in text
    assert "**Recommended:** read chapter 3 instead" in text


def test_reassessment_of_a_source_entry_keeps_the_source_reference(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    first = candidates.save_candidate(
        project, save_entry("lafont2015", "Lafont Work"), status="shortlisted"
    )
    second = candidates.save_candidate(
        project,
        save_entry("lafont2015", "Lafont Work", verdict="read chapter 3"),
        status="shortlisted",
        reassess=True,
    )
    assert second["ok"] and second["reassessed"] and second["id"] == first["id"]
    candidates_now = CommitmentsStore(project).candidates()
    assert len(candidates_now) == 1
    assert candidates_now[0]["ref"] == "source:zotero:L1"
    assert candidates_now[0]["verdict"] == "read chapter 3"


def test_save_candidates_counts_a_reassessment_as_saved(project):
    add_source(
        project,
        key="zotero:L1",
        cite_key="lafont2015",
        title="Lafont Work",
        authors=["C. Lafont"],
        doi="10.1/lafont",
    )
    add_candidate(
        project,
        ref="10.1/lafont",
        title="Lafont Work",
        authors=["C. Lafont"],
    )
    result = candidates.save_candidates(
        project,
        [
            save_entry(
                "10.1/lafont",
                "Lafont Work",
                verdict="read chapter 3",
                status="shortlisted",
            )
        ],
        reassess=True,
    )
    assert result["saved"] == 1 and result["duplicates"] == 0
    assert CommitmentsStore(project).candidates()[0]["verdict"] == "read chapter 3"
