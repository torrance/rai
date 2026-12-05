import json
from pathlib import Path

import httpx
from typer.testing import CliRunner

from rai import candidates
from rai.cli import app
from rai.memory import CommitmentsStore

runner = CliRunner()


def assessed(title: str, ref: str, **overrides) -> dict:
    return {
        "title": title,
        "url_or_doi": ref,
        "serves": "q1",
        "claim": "c",
        "evidence": "e",
        "standing": "s",
        "fit": "f",
        "read_depth": "full text",
        "access": "open",
        "verdict": "read in full",
        **overrides,
    }


def test_status_and_brief_on_empty_project(project):
    for cmd in (["status"], ["brief"]):
        result = runner.invoke(app, ["--project", str(project.root), *cmd])
        assert result.exit_code == 0, result.output
    assert project.brief_path.read_text().startswith("<session_briefing ")


def test_status_warns_when_generated_files_are_out_of_sync(project):
    (project.root / "opencode.jsonc").unlink()
    result = runner.invoke(app, ["--project", str(project.root), "status"])
    assert result.exit_code == 0, result.output
    assert "out of sync" in result.output and "rai sync" in result.output


def test_show_help_lists_sources():
    result = runner.invoke(app, ["show", "--help"])
    assert result.exit_code == 0 and "sources" in result.output


def test_ingest_without_zotero_explains(project):
    project_toml = project.root / "rai.toml"
    project_toml.write_text(
        project_toml.read_text().replace(
            '# api = "http://127.0.0.1:23119/api"',
            'api = "http://127.0.0.1:9/api"',
        )
    )
    result = runner.invoke(app, ["--project", str(project.root), "ingest", "--dry-run"])
    assert result.exit_code == 1
    assert "local API" in result.output


ARTICLE = (
    "<html><head><title>Riders</title></head><body><article>"
    + "<h1>Riders and platforms</h1>"
    + "".join(
        f"<p>Paragraph {i} about couriers and ratings and pay.</p>" for i in range(30)
    )
    + "</article></body></html>"
)


def test_read_candidate_full_text_and_profile(project, monkeypatch, fake_ollama):
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.openalex.org":
            return httpx.Response(
                200,
                json={
                    "id": "https://openalex.org/W123",
                    "display_name": "Riders",
                    "publication_year": 2020,
                    "authorships": [{"author": {"display_name": "B. Author"}}],
                    "type": "article",
                    "cited_by_count": 12,
                    "is_retracted": False,
                    "primary_location": {
                        "source": {"display_name": "J. Work", "type": "journal"}
                    },
                    "open_access": {"is_oa": True},
                    "best_oa_location": {
                        "is_oa": True,
                        "landing_page_url": "https://example.org/a",
                    },
                    "abstract_inverted_index": {"Couriers": [0], "matter": [1]},
                },
            )
        if host == "api.unpaywall.org":
            return httpx.Response(404)
        return httpx.Response(200, text=ARTICLE, headers={"content-type": "text/html"})

    monkeypatch.setattr(
        candidates,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    full = candidates.read_candidate(project, "https://doi.org/10.1234/ABC")
    assert full["read_depth"] == "full text"
    assert full["metadata"]["abstract"] == "Couriers matter"
    assert full["metadata"]["cited_by_count"] == 12
    assert "Paragraph 3 about couriers" in full["text"]
    assert full["in_library"] is None

    profile = candidates.read_candidate(project, "10.1234/abc", max_tokens=50)
    assert profile["read_depth"].startswith("profile")
    cid = profile["candidate_id"]
    heading = profile["table_of_contents"][0]["heading"]
    section = candidates.read_candidate_section(project, cid, heading)
    assert "couriers" in section["text"]


def test_saved_candidate_keeps_bibliographic_metadata_in_the_reading_list(
    project, monkeypatch
):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org":
            return httpx.Response(
                200,
                json={
                    "id": "https://openalex.org/W123",
                    "display_name": "Riders",
                    "publication_year": 2020,
                    "authorships": [{"author": {"display_name": "B. Author"}}],
                    "type": "article",
                    "cited_by_count": 12,
                    "is_retracted": False,
                    "primary_location": {
                        "source": {"display_name": "J. Work", "type": "journal"}
                    },
                    "open_access": {"is_oa": True},
                    "best_oa_location": {
                        "is_oa": True,
                        "landing_page_url": "https://example.org/a",
                    },
                    "abstract_inverted_index": {"Couriers": [0], "matter": [1]},
                },
            )
        if request.url.host == "api.unpaywall.org":
            return httpx.Response(404)
        return httpx.Response(200, text=ARTICLE, headers={"content-type": "text/html"})

    monkeypatch.setattr(
        candidates,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    candidates.read_candidate(project, "https://doi.org/10.1234/ABC")
    alias = candidates.candidate_metadata(
        project, {"title": "alias", "ref": "https://openalex.org/W123"}
    )
    assert alias["authors"] == ["B. Author"]
    candidates.save_candidate(
        project,
        {
            "title": "Agent title",
            "url_or_doi": "10.1234/abc",
            "serves": "q1",
            "claim": "Riders matter.",
            "evidence": "The article says so.",
            "standing": "Journal article.",
            "fit": "Strong.",
            "read_depth": "full text",
            "access": "open access",
            "verdict": "read in full",
            "authors": ["Fake Author"],
            "year": "1999",
        },
        status="shortlisted",
        writer_utterance="add it to my shortlist",
        agent="peer",
    )

    saved = CommitmentsStore(project).candidates()[0]
    assert saved["authors"] == ["B. Author"]
    assert saved["year"] == "2020"
    assert saved["venue"] == "J. Work"
    zero = candidates.candidate_metadata(
        project, {"title": "x", "ref": "10.1234/abc", "cited_by_count": 0}
    )
    assert zero["cited_by_count"] == 0

    text = project.reading_list.read_text()
    assert "**Title:** Agent title" in text
    assert "Fake Author" not in text
    assert "B. Author (2020)" in text
    assert "**Venue:** J. Work" in text
    assert "**Type:** article" in text
    assert "**Cited by:** 12" in text
    assert "**Open access:** yes" in text
    assert "**Recommended:** read in full" in text
    assert "**Assessment basis:** full text" in text

    from rai.notes import read_notes

    assert "B. Author (2020)" in read_notes(project, "candidates")

    # Existing candidates saved before metadata capture still use their cached read.
    candidates.read_candidate(project, "10.1234/legacy")
    CommitmentsStore(project).add_candidate(
        {
            "title": "Legacy paper",
            "url_or_doi": "10.1234/legacy",
            "verdict": "read in full",
        },
        status="shortlisted",
        agent="peer",
    )
    legacy = candidates.render_reading_list(project).read_text()
    assert "### C2 · B. Author (2020)" in legacy


def test_save_candidate_records_the_status_and_writers_words(project):
    short = candidates.save_candidate(
        project,
        assessed("S", "10.1/s"),
        status="shortlisted",
        writer_utterance="add S to my shortlist",
        agent="peer",
    )
    maybe = candidates.save_candidate(
        project,
        assessed("M", "10.1/m"),
        status="maybe",
        writer_utterance="put M on the maybe pile",
        agent="peer",
    )
    saved = {c["id"]: c for c in CommitmentsStore(project).candidates()}
    assert short["status"] == "shortlisted" and maybe["status"] == "maybe"
    assert saved["C1"]["decision_utterance"] == "add S to my shortlist"
    assert saved["C2"]["decision_utterance"] == "put M on the maybe pile"
    updated = candidates.save_candidate(
        project,
        {"title": "M", "url_or_doi": "10.1/m"},
        status="shortlisted",
        writer_utterance="actually, shortlist it",
    )
    assert updated["ok"] and updated["updated"] and updated["id"] == "C2"
    rejected = candidates.save_candidate(
        project,
        {"title": "X", "url_or_doi": "10.1/x"},
        status="proposed",
    )
    assert not rejected["ok"] and "status must be" in rejected["error"]


def test_a_candidate_already_in_the_library_keeps_its_section(project):
    import numpy as np

    from rai.store import Store

    store = Store(project)
    store.write_source(
        {
            "key": "zotero:L1",
            "title": "Couriers and the clock",
            "authors": ["A. Lundström"],
            "year": "2024",
            "kind": "book",
            "cite_key": "lundstrom2024",
            "doi": "10.1/x",
            "status": "ok",
        },
        [],
        [],
        np.zeros((0, project.models.embedding_dims), dtype=np.float32),
    )
    store.close()
    candidates.save_candidate(
        project,
        assessed("Couriers and the clock", "10.1/X"),
        status="shortlisted",
    )
    text = project.reading_list.read_text()
    assert "## Shortlisted (1)" in text
    assert "**In your library:** `lundstrom2024`" in text
    assert text.count("### C1") == 1
    assert "## Maybe pile" not in text
    assert "## Read" not in text
    assert "## Not shown again" not in text
    assert "## Now in your library" not in text


def test_the_reading_list_header_reads_correctly(project):
    from rai import candidates as cand

    text = cand.render_reading_list(project).read_text()
    assert "Works recommended to you, wherever they are" in text
    assert "A work is listed only when you say so" in text
    assert "prior assessments, not memory" in text
    assert "may already be in your library" in text
    assert "Now in your library" not in text
    assert "works it proposed" not in text


def test_the_reading_list_shows_the_three_status_sections(project):
    cs = CommitmentsStore(project)
    cs.add_candidate({"title": "S", "url_or_doi": "10.1/s"}, status="shortlisted")
    cs.add_candidate({"title": "M", "url_or_doi": "10.1/m"}, status="maybe")
    cs.add_candidate(
        {"title": "D", "url_or_doi": "10.1/d"},
        status="dismissed",
        note="not relevant",
    )
    candidates.render_reading_list(project)
    text = project.reading_list.read_text()
    assert text.index("## Shortlisted (1)") < text.index("## Maybe pile (1)")
    assert text.index("## Maybe pile (1)") < text.index("## Not shown again (1)")
    assert "your note: not relevant" in text


def test_a_work_read_by_openalex_and_saved_by_doi_is_one_candidate(
    project, monkeypatch
):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org" and request.url.path.endswith(
            "/W777"
        ):
            return httpx.Response(
                200,
                json={
                    "id": "https://openalex.org/W777",
                    "doi": "https://doi.org/10.1234/alias",
                    "display_name": "Alias Work",
                    "publication_year": 2024,
                    "authorships": [{"author": {"display_name": "A. Author"}}],
                    "type": "article",
                    "cited_by_count": 1,
                    "is_retracted": False,
                    "primary_location": {
                        "source": {"display_name": "J. Work", "type": "journal"}
                    },
                    "open_access": {"is_oa": False},
                    "abstract_inverted_index": {"Alias": [0], "work": [1]},
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        candidates,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    candidates.read_candidate(project, "W777")
    first = candidates.save_candidate(
        project,
        assessed("Alias Work", "10.1234/alias"),
        status="shortlisted",
        agent="peer",
    )
    second = candidates.save_candidate(
        project,
        {"title": "Alias Work", "url_or_doi": "W777"},
        status="maybe",
        agent="peer",
    )
    assert first["id"] == second["id"] == "C1"
    assert second["updated"]
    assert len(CommitmentsStore(project).candidates()) == 1
    found = CommitmentsStore(project).find_candidate(
        "https://openalex.org/w777",
        aliases=candidates.candidate_aliases(project, "https://openalex.org/w777"),
    )
    assert found["id"] == "C1"


def test_reading_list_reads_each_metadata_sidecar_once(project, monkeypatch):
    cs = CommitmentsStore(project)
    for i in range(20):
        ref = f"10.1/{i}"
        read_ref = f"W{100 + i}"
        cs.add_candidate({"title": f"Work {i}", "url_or_doi": ref}, status="maybe")
        folder = project.candidates_dir / candidates.candidate_id(read_ref)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "metadata.json").write_text(
            json.dumps(
                {
                    "ref": read_ref,
                    "doi": ref,
                    "openalex_id": read_ref,
                    "metadata": {
                        "title": f"Work {i}",
                        "authors": ["A. Author"],
                        "year": 2020,
                    },
                }
            ),
            encoding="utf-8",
        )

    calls: list[Path] = []
    original = candidates._read_json

    def counting(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(candidates, "_read_json", counting)
    candidates.render_reading_list(project)
    assert len(calls) == 20
    assert len(set(calls)) == 20
    assert project.reading_list.read_text().count("A. Author (2020)") == 20

    from rai.notes import read_notes

    calls.clear()
    read_notes(project, "candidates")
    assert calls == []


def test_candidate_alias_lookups_share_one_index(project, monkeypatch):
    for i in range(20):
        folder = project.candidates_dir / candidates.candidate_id(f"W{i}")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "metadata.json").write_text(
            json.dumps(
                {
                    "ref": f"W{i}",
                    "doi": f"10.1/{i}",
                    "metadata": {
                        "title": f"Work {i}",
                        "authors": ["A. Author"],
                        "year": 2020,
                    },
                }
            ),
            encoding="utf-8",
        )

    candidates._ALIAS_INDEX.clear()
    calls: list[Path] = []
    original = candidates._read_json

    def counting(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(candidates, "_read_json", counting)
    for i in range(10):
        candidates.candidate_aliases(project, f"10.1/uncached-{i}")
    assert len(calls) == 20
    assert len(set(calls)) == 20

    folder = project.candidates_dir / candidates.candidate_id("Wnew")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metadata.json").write_text(
        json.dumps(
            {
                "ref": "Wnew",
                "doi": "10.1/new",
                "metadata": {"title": "New", "authors": ["N. Author"], "year": 2024},
            }
        ),
        encoding="utf-8",
    )
    aliases = candidates.candidate_aliases(project, "10.1/new")
    assert "doi:10.1/new" in aliases
    assert len(calls) == 41
    assert len(set(calls)) == 21

    calls.clear()
    rewritten = project.candidates_dir / candidates.candidate_id("W0")
    (rewritten / "metadata.json").write_text(
        json.dumps(
            {
                "ref": "W0",
                "doi": "10.1/rewritten",
                "metadata": {"title": "Rewritten", "authors": ["R. Author"]},
            }
        ),
        encoding="utf-8",
    )
    aliases = candidates.candidate_aliases(project, "10.1/rewritten")
    assert "doi:10.1/rewritten" in aliases
    assert len(calls) == 21
    assert len(set(calls)) == 21


def test_metadata_index_falls_back_to_candidate_json(project):
    ref = "10.1/only-candidate-json"
    CommitmentsStore(project).add_candidate(
        {"title": "Only", "url_or_doi": ref}, status="maybe"
    )
    folder = project.candidates_dir / candidates.candidate_id(ref)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "candidate.json").write_text(
        json.dumps(
            {
                "ref": ref,
                "metadata": {
                    "title": "Only",
                    "authors": ["B. Author"],
                    "year": 2021,
                },
            }
        ),
        encoding="utf-8",
    )
    index = candidates.candidate_metadata_index(project)
    candidate = CommitmentsStore(project).candidates()[0]
    meta = candidates.candidate_metadata(project, candidate, index=index)
    assert meta["authors"] == ["B. Author"]
    assert meta["year"] == "2021"


def test_previous_decisions_say_whose_decision_it_was():
    for status, phrase in (
        ("shortlisted", "The writer added this to their shortlist (C3)"),
        ("maybe", "The writer put this on their maybe pile (C3)"),
        ("dismissed", "The writer asked not to see this again (C3)"),
    ):
        found = {"id": "C3", "status": status, "note": "n"}
        decision = candidates.previous_decision(found)
        assert decision["status"] == phrase
        assert decision["decision"] == status


def test_reference_links_handle_doi_openalex_ids_and_plain_text():
    assert candidates.reference_link("10.1234/x") == (
        "[https://doi.org/10.1234/x](https://doi.org/10.1234/x)"
    )
    assert candidates.reference_link("W123") == (
        "[https://openalex.org/W123](https://openalex.org/W123)"
    )
    assert candidates.reference_link("not a reference") == "not a reference"
