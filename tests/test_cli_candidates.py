import json
from pathlib import Path
from types import SimpleNamespace

import httpx
from typer.testing import CliRunner

from rai import candidates, scholarly_api
from rai.cli import app
from rai.memory import CommitmentsStore
from rai.output import MAX_TOOL_OUTPUT_BYTES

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
        f"<p>Paragraph {i} about couriers and ratings and pay.</p>" for i in range(60)
    )
    + "</article></body></html>"
)


def _cache_candidate(project, ref: str, data: dict) -> tuple[str, Path]:
    cid = candidates.candidate_id(ref)
    folder = project.candidates_dir / cid
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "candidate.json").write_text(json.dumps(data), encoding="utf-8")
    return cid, folder


def test_build_candidate_records_unreadable_and_extracted_attempts(
    project, monkeypatch
):
    folder = project.candidates_dir / "build-test"
    folder.mkdir(parents=True, exist_ok=True)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".pdf"):
            return httpx.Response(
                200,
                content=b"%PDF-1.4",
                headers={"content-type": "application/pdf"},
            )
        return httpx.Response(
            200,
            text="<html><body>Text</body></html>",
            headers={"content-type": "text/html"},
        )

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(
        candidates,
        "extract",
        lambda *args, **kwargs: SimpleNamespace(blocks=[], status="ok", metadata={}),
    )
    unreadable = candidates._build_candidate(
        project, "https://example.org/paper.pdf", folder, "build-test"
    )
    attempt = unreadable["attempts"][0]
    assert attempt["status"] == "unreadable_pdf"
    assert attempt["http_status"] == 200
    assert "no extractable text" in attempt["detail"]

    monkeypatch.setattr(
        candidates,
        "extract_html_string",
        lambda *args, **kwargs: SimpleNamespace(
            blocks=[{"text": "word " * 450, "page_index": 0}],
            status="ok",
            metadata={},
        ),
    )
    extracted = candidates._build_candidate(
        project, "https://example.org/article", folder, "build-test"
    )
    attempt = extracted["attempts"][0]
    assert attempt["status"] == "extracted"
    assert extracted["blocks"]

    def missing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(missing_handler)),
    )
    missing = candidates._build_candidate(
        project, "https://example.org/missing", folder, "build-test"
    )
    assert missing["attempts"][0]["status"] == "http_error"
    assert missing["attempts"][0]["http_status"] == 404

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"", headers={"content-type": "text/html"})

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(empty_handler)),
    )
    empty = candidates._build_candidate(
        project, "https://example.org/empty", folder, "build-test"
    )
    assert empty["attempts"][0]["status"] == "empty_text"


def test_read_candidate_full_text_reports_access_and_attempts(project):
    ref = "10.1000/full"
    _cache_candidate(
        project,
        ref,
        {
            "ref": ref,
            "doi": ref,
            "url": "",
            "metadata": {"title": "Full", "abstract": "An abstract."},
            "blocks": [{"text": "Short text.", "heading_path": "One", "page_index": 0}],
            "attempts": [
                {
                    "url": "https://example.org/full",
                    "status": "extracted",
                    "http_status": 200,
                    "detail": "",
                }
            ],
        },
    )
    shown = candidates.read_candidate(project, ref)
    assert shown["access"] == "full text"
    assert shown["attempts"][0]["status"] == "extracted"
    assert shown["read_depth"] == "full text"


def test_read_candidate_clamps_a_large_text_and_caps_its_profile(project):
    ref = "10.1000/long"
    blocks = [
        {
            "text": f"Section {n} " + "x" * 4_000,
            "heading_path": f"Section {n}",
            "page_label": str(n + 1),
        }
        for n in range(20)
    ]
    _cache_candidate(
        project,
        ref,
        {
            "ref": ref,
            "doi": ref,
            "url": "",
            "metadata": {
                "title": "A long candidate",
                "abstract": "a" * 3_000,
            },
            "blocks": blocks,
        },
    )
    profile = candidates.read_candidate(project, ref, max_tokens=60_000)
    assert profile["read_depth"].startswith("profile")
    assert profile["table_of_contents"]
    assert profile["abstract_truncated"] is True
    assert len(profile["metadata"]["abstract"]) < 1_600
    assert len(json.dumps(profile, ensure_ascii=False).encode("utf-8")) <= (
        MAX_TOOL_OUTPUT_BYTES
    )


def test_read_candidate_caps_a_large_toc_and_section(project):
    ref = "10.1000/toc"
    blocks = [
        {
            "text": "x" * 200,
            "heading_path": f"Section {n}: " + "y" * 300,
            "page_label": str(n + 1),
        }
        for n in range(300)
    ]
    cid, _folder = _cache_candidate(
        project,
        ref,
        {
            "ref": ref,
            "doi": ref,
            "url": "",
            "metadata": {"title": "Many sections", "abstract": ""},
            "blocks": blocks,
        },
    )
    profile = candidates.read_candidate(project, ref)
    assert profile["truncated"] is True
    assert profile["table_of_contents_truncated"] is True
    assert profile["table_of_contents_total"] == 300
    assert len(profile["table_of_contents"]) < candidates.MAX_PROFILE_SECTIONS
    assert profile["next"]
    assert len(json.dumps(profile, ensure_ascii=False).encode("utf-8")) <= (
        MAX_TOOL_OUTPUT_BYTES
    )
    section = candidates.read_candidate_section(project, cid, "Section 1", max_tokens=1)
    assert section["truncated"] is True
    assert section["next"]
    assert len(section["text"].encode("utf-8")) <= MAX_TOOL_OUTPUT_BYTES
    missing = candidates.read_candidate_section(project, cid, "No such heading")
    assert missing["truncated"] is True
    assert len(missing["headings"]) == 40
    assert missing["headings_total"] == 300
    assert all(len(h) <= 120 for h in missing["headings"])
    assert len(json.dumps(missing, ensure_ascii=False).encode("utf-8")) <= (
        MAX_TOOL_OUTPUT_BYTES
    )


def test_read_candidate_section_offset_round_trip(project):
    ref = "10.1000/sectioned"
    blocks = [
        {"text": f"Block {n} " + "x" * 200, "heading_path": "Alpha"} for n in range(10)
    ] + [
        {"text": f"Beta block {n} " + "y" * 200, "heading_path": "Beta"}
        for n in range(3)
    ]
    cid, _folder = _cache_candidate(
        project,
        ref,
        {
            "ref": ref,
            "doi": ref,
            "url": "",
            "metadata": {"title": "Sections", "abstract": ""},
            "blocks": blocks,
        },
    )
    # First page via an empty heading (matches the first section) and a
    # substring heading both land in Alpha.
    for heading in ("", "lph"):
        first = candidates.read_candidate_section(project, cid, heading, max_tokens=250)
        assert first["heading"] == "Alpha"
        assert first["truncated"] is True
        assert first["next_offset"] > 0
        assert "read_candidate_section(" in first["next"]
        assert "heading='Alpha'" in first["next"]
    pages = []
    result = candidates.read_candidate_section(project, cid, "Alpha", max_tokens=250)
    while result.get("truncated"):
        pages.append(result["text"])
        result = candidates.read_candidate_section(
            project, cid, "Alpha", max_tokens=250, offset=result["next_offset"]
        )
        assert len(pages) <= 12
    pages.append(result["text"])
    assert "next_offset" not in result
    joined = "\n".join(pages)
    for n in range(10):
        assert joined.count(f"Block {n} ") == 1
    assert "[... truncated]" not in joined
    # A smaller explicit max_bytes bounds the serialized result.
    small = candidates.read_candidate_section(
        project, cid, "Alpha", max_tokens=250, max_bytes=6_000
    )
    assert len(json.dumps(small, ensure_ascii=False).encode("utf-8")) <= 6_000
    # Offset beyond the section is an empty, untruncated page.
    beyond = candidates.read_candidate_section(
        project, cid, "Alpha", max_tokens=250, offset=99
    )
    assert beyond["text"] == "" and "truncated" not in beyond
    assert "next_offset" not in beyond
    # Missing heading with few sections: full list, no truncation flag.
    missing_small = candidates.read_candidate_section(project, cid, "Nope")
    assert missing_small["headings"] == ["Alpha", "Beta"]
    assert missing_small["headings_total"] == 2
    assert "truncated" not in missing_small


def test_read_candidate_section_rejects_invalid_or_escaping_cid(project, tmp_path):
    outside = tmp_path / "secret"
    outside.mkdir()
    (outside / "candidate.json").write_text('{"blocks": []}', encoding="utf-8")
    for bad in ("../secret", "not-a-hex-id", "a" * 11, "A" * 12, "0123456789ab\n"):
        res = candidates.read_candidate_section(project, bad, "")
        assert "Invalid candidate id" in res["error"]
    link_cid = "0123456789ab"
    project.candidates_dir.mkdir(parents=True, exist_ok=True)
    (project.candidates_dir / link_cid).symlink_to(outside)
    res = candidates.read_candidate_section(project, link_cid, "")
    assert "No cached candidate" in res["error"]


def test_read_candidate_clips_inside_a_single_multibyte_block(project):
    ref = "10.1000/cjk"
    cid, _folder = _cache_candidate(
        project,
        ref,
        {
            "ref": ref,
            "doi": ref,
            "url": "",
            "metadata": {"title": "CJK", "abstract": ""},
            "blocks": [
                {
                    "text": "猫" * 18_000,
                    "heading_path": "Only section",
                    "page_index": 0,
                }
            ],
        },
    )
    shown = candidates.read_candidate(project, ref)
    assert shown["truncated"] is True
    assert shown["text"].strip() != "[... truncated]"
    assert "猫" in shown["text"]
    assert len(shown["text"].encode("utf-8")) <= MAX_TOOL_OUTPUT_BYTES
    section = candidates.read_candidate_section(project, cid, "Only section")
    assert section["truncated"] is True
    assert "猫" in section["text"]
    assert len(section["text"].encode("utf-8")) <= MAX_TOOL_OUTPUT_BYTES


def test_read_candidate_distinguishes_unreadable_fetches_from_no_copy(project):
    unreadable = "10.1000/unreadable"
    _cache_candidate(
        project,
        unreadable,
        {
            "ref": unreadable,
            "doi": unreadable,
            "metadata": {"title": "Unreadable", "abstract": ""},
            "attempts": [
                {
                    "url": "https://example.org/paper.pdf",
                    "status": "unreadable_pdf",
                    "http_status": 200,
                    "detail": "no extractable text",
                }
            ],
        },
    )
    shown = candidates.read_candidate(project, unreadable)
    assert shown["access"] == "full text fetched but not readable"
    assert shown["attempts"][0]["status"] == "unreadable_pdf"

    old = "10.1000/old"
    _cid, folder = _cache_candidate(
        project,
        old,
        {
            "ref": old,
            "doi": old,
            "metadata": {"title": "Old cache", "abstract": ""},
        },
    )
    (folder / "source.pdf").write_bytes(b"%PDF-1.4")
    assert candidates.read_candidate(project, old)["access"] == (
        "full text fetched but not readable"
    )

    missing = "10.1000/missing"
    _cache_candidate(
        project,
        missing,
        {
            "ref": missing,
            "doi": missing,
            "metadata": {"title": "Missing", "abstract": ""},
        },
    )
    assert candidates.read_candidate(project, missing)["access"].startswith(
        "no free copy found"
    )

    abstract_only = "10.1000/abstract"
    _cache_candidate(
        project,
        abstract_only,
        {
            "ref": abstract_only,
            "doi": abstract_only,
            "metadata": {"title": "Abstract", "abstract": "An abstract."},
        },
    )
    assert candidates.read_candidate(project, abstract_only)["access"] == (
        "abstract only"
    )


def test_read_candidate_bounds_attempts_and_metadata(project):
    ref = "10.1000/attempts"
    _cache_candidate(
        project,
        ref,
        {
            "ref": ref,
            "doi": ref,
            "metadata": {
                "title": "Attempts",
                "abstract": "",
                "authors": ["A. Author"] * 2_000,
            },
            "attempts": [
                {
                    "url": f"https://example.org/{n}",
                    "status": "http_error",
                    "http_status": 404,
                    "detail": "x" * 5_000,
                }
                for n in range(50)
            ],
        },
    )
    shown = candidates.read_candidate(project, ref)
    assert len(shown["attempts"]) < 50
    assert shown["truncated"] is True
    assert shown["next"]
    assert len(json.dumps(shown, ensure_ascii=False).encode("utf-8")) <= (
        MAX_TOOL_OUTPUT_BYTES
    )


def test_read_candidate_full_text_and_profile(project, monkeypatch, fake_ollama):
    assert project.limits.candidate_max_tokens == 9000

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
        scholarly_api,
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
        scholarly_api,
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
        scholarly_api,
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
    original = candidates.read_json

    def counting(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(candidates, "read_json", counting)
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
    original = candidates.read_json

    def counting(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(candidates, "read_json", counting)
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


def test_short_html_landing_page_falls_back_to_abstract_only(project, monkeypatch):
    doi = "10.1000/landing"
    monkeypatch.setattr(
        scholarly_api,
        "openalex",
        lambda client, d: {
            "doi": d,
            "url": f"https://doi.org/{d}",
            "title": "Landing Paper",
            "authors": ["A. Scholar"],
            "year": 2024,
            "abstract": "Real OpenAlex abstract for the paper.",
            "oa_urls": [
                "https://publisher.example/paper.pdf",
                "https://publisher.example/paper",
            ],
        },
    )
    monkeypatch.setattr(scholarly_api, "unpaywall", lambda client, d: [])

    short_body = " ".join(f"word{i}" for i in range(60))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".pdf"):
            return httpx.Response(403)
        return httpx.Response(
            200,
            text=f"<html><body><p>{short_body}</p></body></html>",
            headers={"content-type": "text/html"},
        )

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )

    shown = candidates.read_candidate(project, doi)
    assert shown["read_depth"] == "abstract only"
    assert shown["access"] == "abstract only"
    assert shown["abstract"] == "Real OpenAlex abstract for the paper."
    statuses = [a["status"] for a in shown["attempts"]]
    assert "http_error" in statuses
    assert "short_html" in statuses
    folder = project.candidates_dir / candidates.candidate_id(doi)
    assert not (folder / "source.html").exists()


def test_long_html_article_candidate_succeeds_as_full_text(project, monkeypatch):
    url = "https://blog.example/essay"
    long_body = " ".join(f"essayword{i}" for i in range(450))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                "<html><head><title>Long Essay</title></head>"
                f"<body><h1>Long Essay</h1><p>{long_body}</p></body></html>"
            ),
            headers={"content-type": "text/html"},
        )

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )

    shown = candidates.read_candidate(project, url)
    assert shown["read_depth"] == "full text"
    assert shown["access"].startswith("full text")
    assert shown["attempts"][0]["status"] == "extracted"


def test_read_candidate_handles_scholarly_http_errors_and_redacts_email(
    project, monkeypatch
):
    doi = "10.1000/unreachable"
    monkeypatch.setenv("UNPAYWALL_EMAIL", "secret@univ.edu")
    long_body = " ".join(f"fallbackword{i}" for i in range(450))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host in ("api.openalex.org", "api.unpaywall.org"):
            raise httpx.ConnectError(
                f"connect failed for {request.url} (email=secret@univ.edu)",
                request=request,
            )
        if str(request.url) == f"https://doi.org/{doi}":
            return httpx.Response(
                200,
                text=(
                    "<html><head><title>DOI Fallback</title></head>"
                    f"<body><h1>Fallback</h1><p>{long_body}</p></body></html>"
                ),
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )

    shown = candidates.read_candidate(project, doi)
    assert shown["read_depth"] == "full text"
    assert shown["full_text_source"] == f"https://doi.org/{doi}"
    assert shown["attempts"][0]["url"] == f"https://doi.org/{doi}"
    assert shown["attempts"][0]["status"] == "extracted"
    assert "OpenAlex lookup failed:" in shown["metadata"]["note"]
    assert "[REDACTED]" in shown["metadata"]["note"]
    assert "secret@univ.edu" not in json.dumps(shown)

    oa_shown = candidates.read_candidate(project, "W999999")
    assert oa_shown["read_depth"] == "abstract only"
    assert "OpenAlex lookup failed:" in oa_shown["metadata"]["note"]
    assert "secret@univ.edu" not in json.dumps(oa_shown)

    # Closed-access DOI where OpenAlex succeeds with no OA URLs keeps attempts empty.
    closed_doi = "10.1000/closed"

    def closed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org":
            return httpx.Response(
                200,
                json={
                    "id": "https://openalex.org/W1",
                    "doi": f"https://doi.org/{closed_doi}",
                    "display_name": "Closed Paper",
                    "open_access": {"is_oa": False},
                    "locations": [],
                },
            )
        if request.url.host == "api.unpaywall.org":
            return httpx.Response(404)
        raise AssertionError(f"Unexpected fallback request: {request.url}")

    monkeypatch.setattr(
        scholarly_api,
        "_client",
        lambda: httpx.Client(transport=httpx.MockTransport(closed_handler)),
    )
    closed_shown = candidates.read_candidate(project, closed_doi)
    assert closed_shown["attempts"] == []
    assert closed_shown["read_depth"] == "abstract only"
