import anyio

from rai.server import make_server


def test_server_exposes_the_tools(project):
    server = make_server(project)
    tools = anyio.run(server.list_tools)
    names = {t.name for t in tools}
    assert names == {
        "search_passages",
        "read_location",
        "verify_quote",
        "read_card",
        "read_notes",
        "read_note",
        "search_notes",
        "save_note",
        "save_notes",
        "revise_note",
        "set_note_status",
        "refresh_card",
        "refresh_chapter",
        "update_claim",
        "raise_objections",
        "resolve_objection",
        "record_decision",
        "revoke_decision",
        "set_reading_status",
        "decide_candidate",
        "record_session",
        "read_candidate",
        "read_candidate_section",
        "save_candidate",
        "save_candidates",
    }


def test_search_passages_description_names_its_scope(project):
    """A model looking for semantic search should land here, not on Zotero."""
    server = make_server(project)
    tool = next(
        t for t in anyio.run(server.list_tools) if t.name == "search_passages"
    )
    description = tool.description.lower()
    assert "semantic" in description
    assert "zotero" in description
    assert "read_location" in description


def call(server, name, **arguments):
    return anyio.run(lambda: server.call_tool(name, arguments))


def test_decision_tools_round_trip_through_the_server(project):
    """Calls the tools as an agent would, which checks their signatures too."""
    from rai.memory import CommitmentsStore

    cs = CommitmentsStore(project)
    server = make_server(project)
    (project.drafts_dir / "a.md").write_text("# A\n\nText.\n")
    call(
        server,
        "raise_objections",
        file="a.md",
        objections=[{"paras": "1", "summary": "Too sweeping"}],
    )
    assert cs.list_objections()[0]["file"] == "drafts/a.md"
    call(
        server, "resolve_objection", objection_id="o1", status="dismissed", note="fine"
    )
    assert cs.list_objections()[0]["status"] == "dismissed"
    call(server, "record_decision", text="Keep the Weber comparison", refs="ch. 3")
    call(server, "revoke_decision", decision_id="D1")
    assert cs.list_decisions() == []
    call(
        server,
        "save_candidate",
        title="A paper",
        url_or_doi="10.1/abc",
        serves="Q1",
        claim="c",
        evidence="e",
        standing="s",
        fit="f",
        read_depth="full",
        access="open",
        verdict="read in full",
    )
    call(server, "decide_candidate", candidate_id="C1", decision="shortlisted")
    text = project.reading_list.read_text()
    assert "## Shortlisted (1)" in text and "### C1: A paper" in text
    notes = call(server, "read_notes", what="decisions")
    assert notes is not None


def test_refresh_chapter_rejects_paths_outside_drafts(project):
    server = make_server(project)
    (project.root.parent / "outside.md").write_text("# Outside\n")
    (project.drafts_dir / ".gitkeep").write_text("")
    for path in ("project.md", "../outside.md", "drafts/.gitkeep"):
        result = call(server, "refresh_chapter", path=path)
        assert "not a draft file" in str(result)


def test_search_passages_reports_unknown_sources(project):
    server = make_server(project)
    result = call(server, "search_passages", query="x", sources=["missing"])
    assert "No source matches" in str(result)


def test_record_decision_refreshes_the_briefing(project):
    server = make_server(project)
    call(server, "record_decision", text="Keep the Weber comparison", refs="ch. 3")
    brief = project.brief_path.read_text()
    assert (
        '<decision id="D1" refs="ch. 3">\nKeep the Weber comparison\n</decision>'
        in brief
    )
    call(server, "revoke_decision", decision_id="D1")
    assert "Keep the Weber comparison" not in project.brief_path.read_text()


def test_search_passages_reports_index_errors(project, monkeypatch):
    import rai.server as server_module

    def broken(*args, **kwargs):
        raise RuntimeError("Index was built with another embedding setup.")

    monkeypatch.setattr(server_module, "search", broken)
    server = make_server(project)
    result = call(server, "search_passages", query="x")
    assert "another embedding setup" in str(result)


def test_set_reading_status_checks_the_source_exists(project):
    server = make_server(project)
    call(server, "set_reading_status", cite_key="nobody", status="read")
    from rai.memory import CommitmentsStore

    assert CommitmentsStore(project).reading_statuses() == {}


def test_save_candidate_builds_the_reading_list(project):
    from rai.candidates import save_candidate

    entry = {"title": "A paper", "url_or_doi": "10.1/abc", "verdict": "skip: old"}
    first = save_candidate(project, entry)
    assert first["ok"] and first["id"] == "C1"
    again = save_candidate(project, {**entry, "url_or_doi": "https://doi.org/10.1/ABC"})
    assert again["duplicate"] and again["id"] == "C1"
    text = project.reading_list.read_text()
    assert text.count("A paper") == 1 and "Verdict: skip: old" in text
    assert "Don't edit this file" in text


def test_save_candidates_batch_reports_each_entry(project):
    from rai.candidates import save_candidates

    def candidate(ref: str, title: str) -> dict[str, str]:
        return {
            "title": title,
            "url_or_doi": ref,
            "serves": "Q1",
            "claim": "c",
            "evidence": "e",
            "standing": "s",
            "fit": "f",
            "read_depth": "full",
            "access": "open",
            "verdict": "read in full",
        }

    result = save_candidates(
        project,
        [
            candidate("10.1/a", "A"),
            candidate("10.1/b", "B"),
            {"title": "Missing fields"},
        ],
    )
    assert (result["saved"], result["duplicates"], result["errors"]) == (2, 0, 1)
    assert [r.get("id") for r in result["results"][:2]] == ["C1", "C2"]
    assert "Missing required fields" in result["results"][2]["error"]

    again = save_candidates(project, [candidate("10.1/a", "A")])
    assert again["duplicates"] == 1 and again["results"][0]["duplicate"]
    text = project.reading_list.read_text()
    assert text.count("### C1: A") == 1 and "### C2: B" in text


def test_save_candidates_tool_accepts_a_batch(project):
    server = make_server(project)
    entry = {
        "title": "Batch paper",
        "url_or_doi": "10.1/batch",
        "serves": "Q1",
        "claim": "c",
        "evidence": "e",
        "standing": "s",
        "fit": "f",
        "read_depth": "full",
        "access": "open",
        "verdict": "read in full",
    }
    result = call(server, "save_candidates", candidates=[entry])
    assert "C1" in str(result) and "Batch paper" in project.reading_list.read_text()


def test_record_session_round_trips_and_refreshes_the_briefing(project):
    from rai.memory import KnowledgeStore

    server = make_server(project)
    call(
        server,
        "record_session",
        discussed="Looked at the Rosenblat seeds.",
        understandings=["The seeds overlap heavily."],
        left_off="About to search around the second seed.",
        agent="assistant",
        reports=["reports/research/seeds.md"],
    )
    item = KnowledgeStore(project).episodes()[0]
    assert item["agent"] == "assistant" and item["reports"] == [
        "reports/research/seeds.md"
    ]
    brief = project.brief_path.read_text()  # rebuilt by the tool, ready for next time
    assert "About to search around the second seed." in brief
