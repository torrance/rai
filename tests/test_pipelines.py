"""Cards, maps, manuscript and briefing with a scripted stand-in for the model."""

import json
import re
import shutil
import threading

import pytest

from rai import candidates, cards, corpus_map, manuscript
from rai.brief import _stale_summary, build_brief
from rai.check import check_quotes
from rai.ingest import ingest_local
from rai.memory import CommitmentsStore
from rai.notes import read_notes
from rai.output import MAX_TOOL_OUTPUT_BYTES
from rai.provenance import CORPUS_MAP_PROVENANCE
from rai.status import Status, compute
from rai.store import Store

from .conftest import SAMPLE

STAGES: list[str] = []


def fake_chat(project, system, user, schema, retries=1, *, stage=""):
    STAGES.append(stage)
    props = schema["properties"]
    if "summary" in props and "claims" in props:  # card unit
        return {
            "summary": "Argues flexibility is illusory.",
            "claims": [
                {
                    "claim": "Flexibility is illusory",
                    "evidence": "survey",
                    "location": "para 3",
                },
                {"claim": "Bogus", "evidence": "none", "location": "p. 999"},
            ],
            "concepts": [
                {"term": "deactivation", "definition": "removal", "location": "para 2"}
            ],
            "passages": [
                {
                    "location": "para 3",
                    "what": "key line",
                    "why": "thesis",
                    "quote": "flexibility is largely illusory",
                },
                {
                    "location": "para 2",
                    "what": "made up",
                    "why": "test",
                    "quote": "this sentence is not in the source at all",
                },
            ],
            "interlocutors": [],
            "limits": [],
        }
    if "thesis" in props:  # combine
        return {
            "thesis": "Platform work is less flexible than claimed.",
            "structure": [
                {"part": "Whole", "locations": "paras 1-3", "argument": "x"},
                {"part": "Bogus part", "locations": "p. 999", "argument": "bogus"},
            ],
            "concepts": [],
            "claims": [
                {
                    "claim": "Flexibility is illusory",
                    "evidence": "survey",
                    "location": "para 3",
                }
            ],
            "passages": [
                {
                    "location": "para 3",
                    "what": "key",
                    "why": "thesis",
                    "quote": "flexibility is largely illusory",
                },
                {
                    "location": "para 3",
                    "what": "hallucinated in the combine step",
                    "why": "test",
                    "quote": "this sentence is not in the source at all",
                },
                {
                    "location": "p. 999",
                    "what": "impossible location in the combine step",
                    "why": "test",
                },
            ],
            "interlocutors": [],
            "limits": [],
        }
    if "relevance" in props:
        return {
            "relevance": [
                {"question": "Q1", "role": "central", "note": "n", "read": "para 3"}
            ],
            "overall": "Useful.",
        }
    if "overview" in props:
        return {
            "overview": "One source.",
            "themes": [
                {
                    "name": "Flexibility",
                    "description": "d",
                    "members": [{"cite_key": "writer2024", "stance": "sceptical"}],
                }
            ],
            "debates": [],
            "coverage": [
                {
                    "question": "Q1",
                    "rating": "thin",
                    "sources": ["writer2024"],
                    "note": "one source",
                }
            ],
            "lineage": [],
            "gaps": ["Non-delivery platforms"],
        }
    raise AssertionError(f"unexpected schema {list(props)}")


@pytest.fixture
def scripted(monkeypatch, fake_ollama):
    STAGES.clear()
    for module in (cards, corpus_map):
        monkeypatch.setattr(module, "chat_json", fake_chat)


def test_local_sidecar_doi_and_url_are_stored_as_identifiers(project, fake_ollama):
    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text(
        "cite_key: local2024\ndoi: 10.1/local\nurl: https://example.org/local\n"
    )
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    source = store.source("local2024")
    idents = store.source_identifiers()[source["id"]]
    assert "doi:10.1/local" in idents
    assert "https://example.org/local" in idents
    store.close()


def test_card_drops_bad_locations_and_quotes(project, scripted):
    project.project_md.write_text("# T\n\n## Open questions\n- Is it flexible?\n")
    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    source = store.source("writer2024")
    messages: list[str] = []
    path = cards.build_card(project, store, source, say=messages.append)
    text = path.read_text()
    assert "Platform work is less flexible" in text
    assert "this sentence is not in the source at all" not in text
    assert "impossible location in the combine step" not in text
    assert "hallucinated in the combine step" not in text
    assert "Bogus part" not in text
    assert any("[1/1] writer2024: card built" in message for message in messages)
    assert any(
        "[1/1] writer2024: project note built" in message for message in messages
    )
    unit = store.conn.execute("SELECT output_json FROM units").fetchone()[0]
    assert "Bogus" not in unit and "not in the source at all" not in unit
    assert "made up" not in unit
    note = cards.project_note_path(project, "writer2024").read_text()
    assert "central" in note
    CommitmentsStore(project).set_reading_status("writer2024", "read", "chapter 2 only")
    shown = cards.read_card(project, "writer2024")
    assert "Writer's reading status: read (chapter 2 only)" in shown
    assert "Generated card: a model's summary" in shown
    assert "Project note: generated by rai" in shown
    assert [s for s, _ in cards.stale_card_details(project, store)] == []
    assert search_card_hit(store)

    corpus_map.build_map(project, say=lambda _: None)
    assert "Flexibility" in (project.corpus_dir / "map.md").read_text()

    assert STAGES[0] == "reading"
    assert "summarising" in STAGES
    assert set(STAGES) == {"reading", "summarising"}

    # A stage-model change makes the card stale even when the source is unchanged.
    project.models.summarising = "opencode-go/other-summary-model"
    assert [s["cite_key"] for s, _ in cards.stale_card_details(project, store)] == [
        "writer2024"
    ]
    assert "card model changed" in compute(project).stale_reasons["card:writer2024"]
    # ...but deferral partitions it out: nothing rebuilds, and the deferred
    # lists are exactly the model-only entries.
    _rebuild, deferred = cards.partition_model_only(
        cards.stale_card_details(project, store), cards.CARD_MODEL_CHANGED_REASON
    )
    assert _rebuild == []
    assert [s["cite_key"] for s, _ in deferred] == ["writer2024"]
    _r, _d = cards.partition_model_only(
        cards.stale_project_note_details(project, store),
        cards.PROJECT_NOTE_MODEL_CHANGED_REASON,
    )
    assert _r == []

    meta = cards.read_card_data(project, "writer2024")
    assert int(meta["checks"].split()[0]) > 0
    assert "1 structure row dropped" in meta["checks"]

    # The corpus map is also built from the open questions, not just cards.
    project.project_md.write_text(
        "# T\n\n## Open questions\n- Is it flexible?\n- What changed later?\n"
    )
    assert compute(project).corpus_map_stale

    results = check_quotes(project)
    assert results and all(r.status == "exact" for r in results)
    store.close()


def _three_unit_source(project):
    project.project_md.write_text("# T\n\n## Open questions\n- Is it flexible?\n")
    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    return store, store.source("writer2024")


def _three_units(blocks, *_limits):
    size = max(1, len(blocks) // 3)
    parts = [blocks[:size], blocks[size : 2 * size], blocks[2 * size :]]
    return [
        {
            "first_block": part[0]["seq"],
            "last_block": part[-1]["seq"],
            "title": f"U{n}",
            "loc_label": f"part {n}",
            "blocks": list(part),
        }
        for n, part in enumerate(parts, start=1)
    ]


def _one_unit(blocks, *_limits):
    return [
        {
            "first_block": blocks[0]["seq"],
            "last_block": blocks[-1]["seq"],
            "title": "Only",
            "loc_label": "part 1",
            "blocks": list(blocks),
        }
    ]


def _unit_output(number):
    return {
        "summary": f"unit {number}",
        "claims": [],
        "concepts": [],
        "passages": [],
        "interlocutors": [],
        "limits": [],
    }


def _combined_card():
    return {
        "thesis": "t",
        "structure": [],
        "concepts": [],
        "claims": [],
        "passages": [],
        "interlocutors": [],
        "limits": [],
    }


def test_read_card_returns_the_full_unclipped_text(project):
    cards.card_json_path(project, "big2024").parent.mkdir(parents=True, exist_ok=True)
    cards.card_json_path(project, "big2024").write_text(
        json.dumps({"role": "primary"}), encoding="utf-8"
    )
    cards.card_path(project, "big2024").write_text(
        "# Big\n\n" + "x" * 80_000, encoding="utf-8"
    )
    text = cards.read_card(project, "big2024")
    # The domain no longer clips; the MCP server pages at the agent budget.
    assert len(text.encode("utf-8")) > MAX_TOOL_OUTPUT_BYTES
    assert "x" * 1_000 in text
    assert "search_passages(kind=card)" not in text
    assert "verify_quote" in text


def test_unit_reads_run_concurrently_but_the_card_keeps_unit_order(
    project, scripted, monkeypatch
):
    store, source = _three_unit_source(project)
    project.limits.unit_read_workers = 3

    monkeypatch.setattr(cards, "make_units", _three_units)
    checked_units: list[str] = []
    stored = {name: threading.Event() for name in ("U1", "U2", "U3")}

    def check(store, source_id, unit, output):
        checked_units.append(unit["title"])
        stored[unit["title"]].set()
        return output, 1, 0

    monkeypatch.setattr(cards, "check_unit", check)
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)
    monkeypatch.setattr(cards, "build_project_note", lambda *args, **kwargs: None)

    barrier = threading.Barrier(3, timeout=5)
    threads: list[str] = []

    def read_unit(project, system, user, schema, retries=1, *, stage=""):
        match = re.search(r"Unit (\d+) of 3", user)
        assert match is not None
        number = int(match.group(1))
        threads.append(threading.current_thread().name)
        barrier.wait()
        # Force 3, then 2, then 1 to finish. Successes are stored as they
        # complete, while the combined card is rebuilt in unit order.
        if number == 1:
            assert stored["U2"].wait(5)
        elif number == 2:
            assert stored["U3"].wait(5)
        return _unit_output(number)

    monkeypatch.setattr(cards, "chat_json", read_unit)
    summaries: list[str] = []

    def combine(project, source, outputs, say=print):
        summaries.extend(output["summary"] for output in outputs)
        return _combined_card()

    monkeypatch.setattr(cards, "_combine_units", combine)
    messages: list[str] = []
    cards.build_card(project, store, source, say=messages.append)

    assert summaries == ["unit 1", "unit 2", "unit 3"]
    assert len(set(threads)) == 3
    assert checked_units == ["U3", "U2", "U1"]
    assert not any("reading unit" in m for m in messages)
    assert "Rebuilding 1 card" in messages[0]
    assert any("[1/1] writer2024: card built" in m for m in messages)
    rows = store.conn.execute(
        "SELECT output_json FROM units WHERE source_id=? ORDER BY unit_no",
        (source["id"],),
    ).fetchall()
    assert [json.loads(row["output_json"])["summary"] for row in rows] == summaries
    store.close()


def test_a_cached_unit_is_not_read_again_and_order_is_kept(
    project, scripted, monkeypatch
):
    store, source = _three_unit_source(project)
    project.limits.unit_read_workers = 2
    monkeypatch.setattr(cards, "make_units", _three_units)
    monkeypatch.setattr(
        cards, "check_unit", lambda store, source_id, unit, output: (output, 1, 0)
    )
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)
    monkeypatch.setattr(cards, "build_project_note", lambda *args, **kwargs: None)

    calls: list[int] = []

    def read_unit(project, system, user, schema, retries=1, *, stage=""):
        match = re.search(r"Unit (\d+) of 3", user)
        assert match is not None
        number = int(match.group(1))
        calls.append(number)
        return _unit_output(number)

    monkeypatch.setattr(cards, "chat_json", read_unit)
    summaries: list[str] = []

    def combine(project, source, outputs, say=print):
        summaries.extend(output["summary"] for output in outputs)
        return _combined_card()

    monkeypatch.setattr(cards, "_combine_units", combine)
    cards.build_card(project, store, source, say=lambda _: None)
    assert sorted(calls) == [1, 2, 3]

    store.conn.execute(
        "DELETE FROM units WHERE source_id=? AND unit_no=1", (source["id"],)
    )
    store.conn.commit()
    calls.clear()
    summaries.clear()
    cards.build_card(project, store, source, say=lambda _: None)

    assert calls == [2]
    assert summaries == ["unit 1", "unit 2", "unit 3"]
    store.close()


def test_unit_read_worker_limit_bounds_concurrency(project, scripted, monkeypatch):
    store, source = _three_unit_source(project)
    project.limits.unit_read_workers = 2
    monkeypatch.setattr(cards, "make_units", _three_units)
    monkeypatch.setattr(
        cards, "check_unit", lambda store, source_id, unit, output: (output, 1, 0)
    )
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)
    monkeypatch.setattr(cards, "build_project_note", lambda *args, **kwargs: None)

    started = threading.Barrier(3, timeout=0.5)
    active = peak = 0
    lock = threading.Lock()
    real_map = cards.map_model_calls
    cancel_flags: list[bool] = []

    def map_spy(project, func, items, **kwargs):
        cancel_flags.append(kwargs.get("cancel_pending_on_error"))
        return real_map(project, func, items, **kwargs)

    def read_unit(project, system, user, schema, retries=1, *, stage=""):
        nonlocal active, peak
        match = re.search(r"Unit (\d+) of 3", user)
        assert match is not None
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            started.wait()
        except threading.BrokenBarrierError:
            pass
        with lock:
            active -= 1
        return _unit_output(int(match.group(1)))

    monkeypatch.setattr(cards, "chat_json", read_unit)
    monkeypatch.setattr(cards, "map_model_calls", map_spy)
    monkeypatch.setattr(
        cards, "_combine_units", lambda *args, **kwargs: _combined_card()
    )
    cards.build_card(project, store, source, say=lambda _: None)

    assert peak == 2
    assert cancel_flags == [True]
    store.close()


def test_a_failed_unit_read_reports_which_unit_failed(project, scripted, monkeypatch):
    store, source = _three_unit_source(project)
    project.limits.unit_read_workers = 1
    monkeypatch.setattr(cards, "make_units", _three_units)
    monkeypatch.setattr(
        cards, "check_unit", lambda store, source_id, unit, output: (output, 1, 0)
    )
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)
    monkeypatch.setattr(cards, "build_project_note", lambda *args, **kwargs: None)

    def read_unit(project, system, user, schema, retries=1, *, stage=""):
        match = re.search(r"Unit (\d+) of 3", user)
        assert match is not None
        number = int(match.group(1))
        if number == 1:
            raise RuntimeError("model failed")
        return _unit_output(number)

    monkeypatch.setattr(cards, "chat_json", read_unit)
    with pytest.raises(RuntimeError, match="model failed") as err:
        cards.build_card(project, store, source, say=lambda _: None)

    notes = getattr(err.value, "__notes__", [])
    assert any("while reading unit 1/3 (U1)" in note for note in notes)
    store.close()


def test_a_single_unit_failure_is_reported(project, fake_ollama, monkeypatch):
    store, source = _three_unit_source(project)
    project.limits.unit_read_workers = 1
    monkeypatch.setattr(cards, "make_units", _one_unit)
    monkeypatch.setattr(
        cards, "check_unit", lambda store, source_id, unit, output: (output, 1, 0)
    )
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)
    monkeypatch.setattr(cards, "build_project_note", lambda *args, **kwargs: None)

    def read_unit(project, system, user, schema, retries=1, *, stage=""):
        raise RuntimeError("model failed")

    monkeypatch.setattr(cards, "chat_json", read_unit)
    with pytest.raises(RuntimeError, match="model failed") as err:
        cards.build_card(project, store, source, say=lambda _: None)

    notes = getattr(err.value, "__notes__", [])
    assert any("while reading unit 1/1 (Only)" in note for note in notes)
    store.close()


def test_finished_unit_reads_are_cached_when_another_unit_fails(
    project, scripted, monkeypatch
):
    store, source = _three_unit_source(project)
    project.limits.unit_read_workers = 3
    monkeypatch.setattr(cards, "make_units", _three_units)
    monkeypatch.setattr(
        cards, "check_unit", lambda store, source_id, unit, output: (output, 1, 0)
    )
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)
    monkeypatch.setattr(cards, "build_project_note", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cards, "_combine_units", lambda *args, **kwargs: _combined_card()
    )

    calls: list[int] = []
    started = threading.Barrier(3, timeout=5)

    def failing(project, system, user, schema, retries=1, *, stage=""):
        match = re.search(r"Unit (\d+) of 3", user)
        assert match is not None
        number = int(match.group(1))
        calls.append(number)
        started.wait()
        if number == 2:
            raise RuntimeError("model failed")
        return _unit_output(number)

    monkeypatch.setattr(cards, "chat_json", failing)
    with pytest.raises(RuntimeError, match="model failed") as err:
        cards.build_card(project, store, source, say=lambda _: None)

    assert any("while reading unit 2/3 (U2)" in n for n in err.value.__notes__)
    rows = store.conn.execute(
        "SELECT unit_no FROM units WHERE source_id=? ORDER BY unit_no",
        (source["id"],),
    ).fetchall()
    assert [row["unit_no"] for row in rows] == [0, 2]

    calls.clear()

    def working(project, system, user, schema, retries=1, *, stage=""):
        match = re.search(r"Unit (\d+) of 3", user)
        assert match is not None
        calls.append(int(match.group(1)))
        return _unit_output(int(match.group(1)))

    monkeypatch.setattr(cards, "chat_json", working)
    cards.build_card(project, store, source, say=lambda _: None)
    assert calls == [2]
    store.close()


def _ingest_named_sources(project, *keys):
    project.project_md.write_text("# T\n\n## Open questions\n- Is it flexible?\n")
    for key in keys:
        title = key.removesuffix("2024").capitalize()
        (project.sources_local_dir / f"{key}.md").write_text(SAMPLE)
        (project.sources_local_dir / f"{key}.md.yaml").write_text(
            f"cite_key: {key}\ntitle: {title}\n"
        )
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    return store, [store.source(key) for key in keys]


def _batch_chat(
    *,
    unit_chat=None,
    combine_chat=None,
):
    def chat(project, system, user, schema, retries=1, *, stage=""):
        props = schema["properties"]
        if "summary" in props and "claims" in props:
            if unit_chat is not None:
                return unit_chat(project, system, user)
            return _unit_output(1)
        if "thesis" in props:
            if combine_chat is not None:
                return combine_chat(project, system, user)
            return _combined_card()
        raise AssertionError(f"unexpected schema {list(props)}")

    return chat


def test_build_cards_reads_units_across_cards_concurrently(
    project, fake_ollama, monkeypatch
):
    store, sources = _ingest_named_sources(project, "alpha2024", "beta2024")
    project.limits.unit_read_workers = 2
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)
    barrier = threading.Barrier(2, timeout=5)
    active = peak = 0
    lock = threading.Lock()

    def unit_chat(_project, _system, _user):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait()
        finally:
            with lock:
                active -= 1
        return _unit_output(1)

    monkeypatch.setattr(cards, "chat_json", _batch_chat(unit_chat=unit_chat))
    paths = cards.build_cards(project, store, sources, say=lambda _: None)
    assert len(paths) == 2
    assert all(path.exists() for path in paths)
    assert peak == 2
    store.close()


def test_build_cards_combines_cards_concurrently(project, fake_ollama, monkeypatch):
    store, sources = _ingest_named_sources(project, "alpha2024", "beta2024")
    project.limits.unit_read_workers = 2
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)
    barrier = threading.Barrier(2, timeout=5)
    active = peak = 0
    lock = threading.Lock()
    status_threads: list[threading.Thread] = []

    class TrackingSay:
        def __call__(self, _message: str) -> None:
            pass

        def section(self, _message: str) -> None:
            pass

        def item(self, _message: str) -> None:
            pass

        def status(self, _message: str) -> None:
            status_threads.append(threading.current_thread())

    def combine_chat(_project, _system, _user):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait()
        finally:
            with lock:
                active -= 1
        return _combined_card()

    monkeypatch.setattr(cards, "chat_json", _batch_chat(combine_chat=combine_chat))
    paths = cards.build_cards(project, store, sources, say=TrackingSay())
    assert len(paths) == 2
    assert peak == 2
    assert status_threads
    assert all(thread is threading.main_thread() for thread in status_threads)
    store.close()


def test_batch_unit_failure_keeps_completed_units_and_drops_cards(
    project, fake_ollama, monkeypatch
):
    store, sources = _ingest_named_sources(project, "alpha2024", "beta2024")
    project.limits.unit_read_workers = 2
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)

    def failing(_project, _system, user):
        if "Beta" in user:
            raise RuntimeError("model failed")
        return _unit_output(1)

    monkeypatch.setattr(cards, "chat_json", _batch_chat(unit_chat=failing))
    with pytest.raises(RuntimeError, match="model failed") as err:
        cards.build_cards(project, store, sources, say=lambda _: None)
    notes = getattr(err.value, "__notes__", [])
    assert any("while reading beta2024 unit 1/1" in note for note in notes)
    rows = store.conn.execute("SELECT source_id FROM units").fetchall()
    assert [int(row[0]) for row in rows] == [int(sources[0]["id"])]
    assert not cards.card_path(project, "alpha2024").exists()
    assert not cards.card_path(project, "beta2024").exists()

    # A rerun reuses Alpha's completed unit and only reads Beta.
    unit_calls: list[str] = []

    def working(_project, _system, user):
        unit_calls.append("Beta" if "Beta" in user else "Alpha")
        return _unit_output(1)

    monkeypatch.setattr(cards, "chat_json", _batch_chat(unit_chat=working))
    cards.build_cards(project, store, sources, say=lambda _: None)
    assert unit_calls == ["Beta"]
    assert cards.card_path(project, "alpha2024").exists()
    assert cards.card_path(project, "beta2024").exists()
    store.close()


def test_batch_combine_failure_keeps_completed_card(project, fake_ollama, monkeypatch):
    store, sources = _ingest_named_sources(project, "alpha2024", "beta2024")
    project.limits.unit_read_workers = 2
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)
    barrier = threading.Barrier(2, timeout=5)

    def failing(_project, _system, user):
        barrier.wait()
        if "Beta" in user:
            raise RuntimeError("combine failed")
        return _combined_card()

    monkeypatch.setattr(cards, "chat_json", _batch_chat(combine_chat=failing))
    with pytest.raises(RuntimeError, match="combine failed") as err:
        cards.build_cards(project, store, sources, say=lambda _: None)
    assert any("while combining beta2024" in note for note in err.value.__notes__)
    assert cards.card_path(project, "alpha2024").exists()
    assert not cards.card_path(project, "beta2024").exists()
    store.close()


def test_build_cards_deduplicates_sources(project, fake_ollama, monkeypatch):
    store, sources = _ingest_named_sources(project, "alpha2024")
    calls = {"unit": 0, "combine": 0}

    def unit_chat(_project, _system, _user):
        calls["unit"] += 1
        return _unit_output(1)

    def combine_chat(_project, _system, _user):
        calls["combine"] += 1
        return _combined_card()

    monkeypatch.setattr(
        cards,
        "chat_json",
        _batch_chat(unit_chat=unit_chat, combine_chat=combine_chat),
    )
    paths = cards.build_cards(
        project, store, [sources[0], sources[0]], say=lambda _: None
    )
    assert len(paths) == 1
    assert calls == {"unit": 1, "combine": 1}
    assert len(store.conn.execute("SELECT * FROM units").fetchall()) == 1
    store.close()


def test_build_cards_validates_before_embedding_check(
    project, fake_ollama, monkeypatch
):
    store, sources = _ingest_named_sources(project, "alpha2024")
    store.set_source_role(sources[0]["key"], "writer_notes")
    store.conn.commit()
    source = store.source("alpha2024")
    called = False

    def boom(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("embedding check should not run")

    monkeypatch.setattr(store, "check_embedding_model", boom)
    with pytest.raises(ValueError, match="writer's own writing"):
        cards.build_cards(project, store, [source], say=lambda _: None)
    assert called is False
    store.close()


def test_batch_store_failure_closes_stage_map(project, fake_ollama, monkeypatch):
    store, sources = _ingest_named_sources(
        project, "alpha2024", "beta2024", "gamma2024", "delta2024"
    )
    project.limits.unit_read_workers = 1
    yielded = 0
    closed = [False]

    def fake_map(_project, _func, items, **kwargs):
        nonlocal yielded
        try:
            for index, _item in enumerate(items):
                yielded += 1
                yield index, _unit_output(1)
        finally:
            closed[0] = True

    def fail_store(*args, **kwargs):
        raise RuntimeError("store failed")

    monkeypatch.setattr(cards, "map_model_calls", fake_map)
    monkeypatch.setattr(cards, "_store_unit", fail_store)
    with pytest.raises(RuntimeError, match="store failed") as err:
        cards.build_cards(project, store, sources, say=lambda _: None)
    assert any("while reading alpha2024 unit 1/1" in n for n in err.value.__notes__)
    assert yielded == 1
    assert closed == [True]
    store.close()


def _build_cards_for_notes(project, monkeypatch, *keys):
    store, sources = _ingest_named_sources(project, *keys)
    monkeypatch.setattr(cards, "_index_card", lambda *args, **kwargs: None)

    def chat(_project, _system, _user, schema, retries=1, *, stage=""):
        props = schema["properties"]
        if "summary" in props and "claims" in props:
            return _unit_output(1)
        if "thesis" in props:
            return _combined_card()
        raise AssertionError(f"unexpected schema {list(props)}")

    monkeypatch.setattr(cards, "chat_json", chat)
    cards.build_cards(project, store, sources, say=lambda _: None)
    return store, sources


def test_build_project_notes_relates_cards_concurrently(
    project, fake_ollama, monkeypatch
):
    store, sources = _build_cards_for_notes(
        project, monkeypatch, "alpha2024", "beta2024"
    )
    project.limits.unit_read_workers = 2
    barrier = threading.Barrier(2, timeout=5)
    active = peak = 0
    lock = threading.Lock()

    def chat(_project, _system, _user, schema, retries=1, *, stage=""):
        nonlocal active, peak
        assert "relevance" in schema["properties"]
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait()
        finally:
            with lock:
                active -= 1
        return {
            "relevance": [
                {"question": "Q1", "role": "central", "note": "n", "read": "para 3"}
            ],
            "overall": "Useful.",
        }

    monkeypatch.setattr(cards, "chat_json", chat)
    paths = cards.build_project_notes(project, store, sources, say=lambda _: None)
    assert len(paths) == 2
    assert all(path.exists() for path in paths)
    assert peak == 2
    store.close()


def test_build_project_notes_skips_llm_for_reuse_and_no_questions(
    project, fake_ollama, monkeypatch
):
    store, sources = _build_cards_for_notes(project, monkeypatch, "alpha2024")
    project.project_md.write_text("# T\n")
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("project note should not call a model")

    monkeypatch.setattr(cards, "chat_json", fail)
    messages: list[str] = []
    cards.build_project_notes(project, store, sources, say=messages.append)
    text = cards.project_note_path(project, "alpha2024").read_text()
    assert "Open questions" in text
    assert calls == 0
    assert any("alpha2024: project note updated" in m for m in messages)
    store.close()

    # A current note with open questions is reused without another model call.
    project.project_md.write_text("# T\n\n## Open questions\n- Is it flexible?\n")
    store2, sources2 = _build_cards_for_notes(project, monkeypatch, "gamma2024")
    monkeypatch.setattr(
        cards,
        "chat_json",
        lambda *args, **kwargs: {
            "relevance": [
                {"question": "Q1", "role": "central", "note": "n", "read": "para 3"}
            ],
            "overall": "Useful.",
        },
    )
    cards.build_project_notes(project, store2, sources2, say=lambda _: None)
    calls = 0
    monkeypatch.setattr(cards, "chat_json", fail)
    messages.clear()
    cards.build_project_notes(project, store2, sources2, say=messages.append)
    assert calls == 0
    assert any("gamma2024: project note reused" in m for m in messages)
    store2.close()


def test_build_project_notes_failure_keeps_completed_note(
    project, fake_ollama, monkeypatch
):
    store, sources = _build_cards_for_notes(
        project, monkeypatch, "alpha2024", "beta2024"
    )
    project.limits.unit_read_workers = 2
    barrier = threading.Barrier(2, timeout=5)

    def chat(_project, _system, user, schema, retries=1, *, stage=""):
        assert "relevance" in schema["properties"]
        barrier.wait()
        if "beta2024" in user:
            raise RuntimeError("relevance failed")
        return {
            "relevance": [
                {"question": "Q1", "role": "central", "note": "n", "read": "para 3"}
            ],
            "overall": "Useful.",
        }

    monkeypatch.setattr(cards, "chat_json", chat)
    with pytest.raises(RuntimeError, match="relevance failed") as err:
        cards.build_project_notes(project, store, sources, say=lambda _: None)
    assert any("while relating beta2024" in note for note in err.value.__notes__)
    assert cards.project_note_path(project, "alpha2024").exists()
    assert not cards.project_note_path(project, "beta2024").exists()
    store.close()


def test_build_project_notes_deduplicates_sources(project, fake_ollama, monkeypatch):
    store, sources = _build_cards_for_notes(project, monkeypatch, "alpha2024")
    calls = 0

    def chat(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {
            "relevance": [
                {"question": "Q1", "role": "central", "note": "n", "read": "para 3"}
            ],
            "overall": "Useful.",
        }

    monkeypatch.setattr(cards, "chat_json", chat)
    paths = cards.build_project_notes(
        project, store, [sources[0], sources[0]], say=lambda _: None
    )
    assert len(paths) == 1
    assert calls == 1
    store.close()


def test_citations_snapshot_preserves_malformed_entry_fallback(
    project, fake_ollama, monkeypatch
):
    store, sources = _build_cards_for_notes(project, monkeypatch, "alpha2024")
    project.project_md.write_text("# T\n")
    citations = project.state_dir / "citations.json"
    citations.write_text(json.dumps({"alpha2024": ["malformed"]}))
    cited, digest = cards._citations_snapshot(project, "alpha2024")
    assert cited == {}
    assert digest == cards.text_hash(json.dumps(["malformed"], sort_keys=True))
    cards.build_project_notes(project, store, sources, say=lambda _: None)
    note = json.loads(cards.project_note_json_path(project, "alpha2024").read_text())
    assert note["cited_in_drafts"] == {}
    assert note["citations_hash"] == digest
    assert "Not cited yet" in cards.project_note_path(project, "alpha2024").read_text()
    store.close()


def test_render_card_marks_an_empty_structure():
    card = {
        "thesis": "t",
        "structure": [],
        "concepts": [],
        "claims": [],
        "passages": [],
        "interlocutors": [],
        "limits": [],
    }
    text = cards.render_card({"title": "T"}, card)
    assert "| (none recorded) | | |" in text


def test_render_card_escapes_pipes_in_table_cells():
    card = {
        "thesis": "t",
        "structure": [{"part": "A | B", "locations": "p. 1", "argument": "x | y"}],
        "concepts": [],
        "claims": [],
        "passages": [],
        "interlocutors": [],
        "limits": [],
    }
    text = cards.render_card({"title": "T"}, card)
    assert "| A / B | p. 1 | x / y |" in text


def test_combine_batches_long_books(project, monkeypatch):
    calls: list[tuple[str, str]] = []

    def fake(project, system, user, schema, retries=1, *, stage=""):
        calls.append((system, user))
        return {
            "thesis": "t",
            "structure": [],
            "concepts": [],
            "claims": [],
            "passages": [],
            "interlocutors": [],
            "limits": [],
        }

    monkeypatch.setattr(cards, "chat_json", fake)
    monkeypatch.setattr(cards, "load_prompt", lambda name: name)
    outputs = [
        {
            "summary": f"unit {n}",
            "claims": [],
            "concepts": [],
            "passages": [],
            "interlocutors": [],
            "limits": [],
        }
        for n in range(cards.COMBINE_BATCH_UNITS + 1)
    ]
    result = cards._combine_units(
        project,
        {"title": "T", "year": "2024", "authors": "[]"},
        outputs,
        say=lambda _: None,
    )
    assert result["thesis"] == "t"
    assert [system for system, _ in calls] == ["card_combine", "card_merge"]
    assert "Further unit readings" in calls[1][1]


def test_render_map_escapes_pipes_and_avoids_an_empty_gap(project):
    m = {
        "overview": "o",
        "themes": [],
        "debates": [],
        "coverage": [
            {
                "question": "A | B",
                "rating": "thin",
                "sources": ["writer2024"],
                "note": "n | m",
            }
        ],
        "lineage": [],
        "gaps": [],
    }
    text = corpus_map.render_map(m, 1, "1 source: 1 book.")
    assert text.startswith("# Corpus map")
    assert CORPUS_MAP_PROVENANCE in text
    assert "Generated by rai's corpus-map builder" in text
    assert "not a record of what the writer has read" in text
    assert "## What is in the library\n1 source: 1 book." in text
    assert "## Coverage assessment" in text
    assert "Model's estimate of the library's contents" in text
    assert text.index("### Coverage by question") < text.index("## Themes")
    assert "| A / B | thin | writer2024 | n / m |" in text
    assert "## Gaps\n- (none noted)" in text


def test_read_notes_returns_corpus_map_header_exactly_once(project):
    project.corpus_dir.mkdir(parents=True, exist_ok=True)
    corpus = {
        "overview": "o",
        "themes": [],
        "debates": [],
        "coverage": [],
        "lineage": [],
        "gaps": [],
    }
    (project.corpus_dir / "map.md").write_text(
        corpus_map.render_map(corpus, 1, "1 source: 1 book."), encoding="utf-8"
    )
    assert read_notes(project, "corpus_map").count(CORPUS_MAP_PROVENANCE) == 1


def test_brief_marks_provenance_and_writer_reading(project):
    store = Store(project)
    store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:x', 'X', 'x')"
    )
    store.conn.commit()
    store.close()
    CommitmentsStore(project).set_reading_status("x", "read")
    text = build_brief(project)
    assert "<how_to_read " in text
    assert '<library_inventory origin="harness">' in text
    assert 'epistemic_status="orientation_only"' not in text
    assert "<writer_reading_log " in text
    assert "Writer only: 1 of 1 read or studied" in text


def test_reading_list_explains_its_four_sections(project):
    text = candidates.render_reading_list(project).read_text()
    assert "Works recommended to you, wherever they are" in text
    assert "A work moves to Read when you have read what was recommended" in text
    assert "Now in your library" not in text


def test_inventory_counts_kinds_and_years(project):
    store = Store(project)
    store.conn.executemany(
        "INSERT INTO sources(key, title, cite_key, kind, year) VALUES(?,?,?,?,?)",
        [
            ("a", "A", "a", "book", "2020"),
            ("b", "B", "b", "journalArticle", "2024"),
            ("c", "C", "c", "book", "2010"),
        ],
    )
    store.conn.commit()
    assert corpus_map._inventory(store) == (
        "3 sources: 2 books, 1 journal article, published 2010–2024."
    )
    store.close()


def test_brief_reads_corpus_map_overview_from_json(project):
    project.corpus_dir.mkdir(parents=True, exist_ok=True)
    cards.write_json(
        project.corpus_dir / "map.json",
        {"overview": "Canonical JSON assessment.", "themes": []},
    )
    assert "Canonical JSON assessment." in build_brief(project)


def test_interlocutors_extracted_from_card_json_for_large_libraries():
    card_entry = {
        "cite_key": "wright2010",
        "source_key": "zotero:W1",
        "source_id": 1,
        "card_data": {
            "card": {
                "thesis": "Real utopias.",
                "claims": [{"claim": "A claim", "evidence": "ev", "location": "p. 1"}],
                "interlocutors": [
                    {"who": "Hahnel", "relation": "debates markets", "location": "p. 4"}
                ],
            }
        },
        "note_data": {},
    }
    extracted = corpus_map._claims_and_interlocutors(card_entry)
    assert extracted["cite_key"] == "wright2010"
    assert extracted["interlocutors"][0]["who"] == "Hahnel"


def test_check_card_quotes_reads_canonical_json_directly(project, fake_ollama):
    from rai.check import NOTE_QUOTE, check_card_quotes

    (project.sources_local_dir / "r.md").write_text(
        SAMPLE.replace("largely illusory", 'largely "real utopias": illusory')
    )
    (project.sources_local_dir / "r.md.yaml").write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    cards.write_json(
        cards.card_json_path(project, "writer2024"),
        {
            "cite_key": "writer2024",
            "card": {
                "passages": [
                    {
                        "location": "para 3",
                        "quote": 'flexibility is largely "real utopias": illusory',
                    }
                ]
            },
        },
    )
    store = Store(project)
    checks = check_card_quotes(project, store)
    store.close()
    assert len(checks) == 1 and checks[0].status == "exact"

    note = '"a quoted passage that is long enough" [@one, p. 4; @two, p. 8]'
    note_match = NOTE_QUOTE.search(note)
    assert note_match
    assert note_match.group(2) == "one" and note_match.group(3) == "p. 4"
    punctuated = '"a quoted passage that is long enough". [@one, p. 4]'
    punctuated_match = NOTE_QUOTE.search(punctuated)
    assert punctuated_match
    assert punctuated_match.group(2) == "one"
    assert punctuated_match.group(3) == "p. 4"


def test_project_note_staleness_tracks_draft_citations(project, scripted):
    project.project_md.write_text("# T\n\n## Open questions\n- Is it flexible?\n")
    cards.write_json(
        cards.card_json_path(project, "writer2024"),
        {"cite_key": "writer2024", "card": {"thesis": "T"}},
    )
    store = Store(project)
    store.conn.execute(
        "INSERT INTO sources(key, title, cite_key) VALUES('local:x', 'X', 'writer2024')"
    )
    store.conn.commit()
    source = store.source("writer2024")
    cards.build_project_note(project, store, source, say=lambda _: None)
    assert cards.stale_project_notes(project, store) == []

    citations = project.state_dir / "citations.json"
    citations.write_text(json.dumps({"writer2024": {"drafts/a.md": 2}}))
    assert [s["cite_key"] for s in cards.stale_project_notes(project, store)] == [
        "writer2024"
    ]
    assert compute(project).stale_reasons["project note:writer2024"] == [
        "draft citations changed"
    ]
    STAGES.clear()
    cards.build_project_note(project, store, source, say=lambda _: None)
    assert STAGES == []  # citation-only change reuses the existing relevance
    note = cards.project_note_path(project, "writer2024").read_text()
    assert "drafts/a.md: 2 time(s)" in note
    assert cards.stale_project_notes(project, store) == []

    citations.write_text(json.dumps({"writer2024": {"drafts/a.md": 3}}))
    assert [s["cite_key"] for s in cards.stale_project_notes(project, store)] == [
        "writer2024"
    ]
    store.close()


def test_staleness_names_a_missing_build_record(project):
    store = Store(project)
    store.conn.execute(
        "INSERT INTO sources(key, title, cite_key, file_sha256) "
        "VALUES('local:x', 'X', 'x', 'hash')"
    )
    store.conn.commit()
    card = cards.card_json_path(project, "x")
    cards.write_json(card, {"cite_key": "x"})
    assert cards.stale_card_details(project, store)[0][1] == ["no card build record"]
    note = cards.project_note_json_path(project, "x")
    cards.write_json(note, {"cite_key": "x"})
    assert cards.stale_project_note_details(project, store)[0][1] == [
        "no project-note build record"
    ]
    corpus_path = project.corpus_dir / "map.json"
    cards.write_json(corpus_path, {"overview": "x"})
    assert corpus_map.corpus_map_stale_reasons(project, store) == [
        "no corpus map build record"
    ]
    store.close()


def test_stale_summary_keeps_items_whole_and_counts_the_rest():
    assert _stale_summary(Status()) == "All card, note and map summaries are current."
    status = Status(
        stale_cards=[f"k{i}" for i in range(20)],
        stale_reasons={f"card:k{i}": ["source file changed"] for i in range(20)},
    )
    line = _stale_summary(status)
    assert line.startswith("STALE CARD, NOTE OR MAP SUMMARIES")
    assert "run `rai refresh` for changed content" in line
    assert "`rai refresh --all-stale`" in line
    assert "card:k0 (source file changed)" in line
    assert "card:k19" not in line
    assert "more; see `rai status`" in line
    huge = Status(
        stale_cards=["k"],
        stale_reasons={"card:k": ["x" * 700]},
    )
    assert _stale_summary(huge).endswith("...")


@pytest.fixture
def built(project, scripted, tmp_path, monkeypatch):
    """A project with every kind of generated note, and an editable prompt copy."""
    from rai import llm
    from rai.config import PROMPT_DIR

    project.project_md.write_text("# T\n\n## Open questions\n- Is it flexible?\n")
    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    draft = project.drafts_dir / "intro.md"
    draft.write_text("Riders depend on one platform [@writer2024].\n")
    manuscript.build_manuscript(project, say=lambda _: None)
    store = Store(project)
    source = store.source("writer2024")
    cards.build_card(project, store, source, say=lambda _: None)
    corpus_map.build_map(project, say=lambda _: None)

    prompts = tmp_path / "prompts"
    shutil.copytree(PROMPT_DIR, prompts)
    monkeypatch.setattr(llm, "PROMPT_DIR", prompts)

    class Built:
        pass

    b = Built()
    b.project, b.store, b.source, b.prompts = project, store, source, prompts
    return b


def _stale_everything(b):
    status = compute(b.project)
    return {
        "cards": [
            s["cite_key"] for s, _ in cards.stale_card_details(b.project, b.store)
        ],
        "project_notes": [
            s["cite_key"] for s in cards.stale_project_notes(b.project, b.store)
        ],
        "corpus_map": status.corpus_map_stale,
    }


def _edit(b, name):
    with (b.prompts / f"{name}.md").open("a", encoding="utf-8") as fh:
        fh.write("\nA tuning edit.\n")


def test_editing_prompts_no_artefact_uses_invalidates_nothing(built):
    assert not any(_stale_everything(built).values())
    _edit(built, "deep_read")
    assert not any(_stale_everything(built).values())
    assert compute(built.project).stale_reasons == {}


def test_editing_card_unit_stales_cards_and_misses_the_unit_cache(built):
    _edit(built, "card_unit")
    stale = _stale_everything(built)
    assert stale["cards"] == ["writer2024"]
    assert not stale["project_notes"]
    assert not stale["corpus_map"]
    assert compute(built.project).stale_reasons["card:writer2024"] == [
        "prompt version changed"
    ]
    STAGES.clear()
    cards.build_card(built.project, built.store, built.source, say=lambda _: None)
    assert "reading" in STAGES
    assert _stale_everything(built)["cards"] == []


def test_editing_a_combine_prompt_keeps_the_unit_readings(built):
    _edit(built, "card_combine")
    assert _stale_everything(built)["cards"] == ["writer2024"]
    STAGES.clear()
    cards.build_card(built.project, built.store, built.source, say=lambda _: None)
    assert "reading" not in STAGES
    assert _stale_everything(built)["cards"] == []


def test_editing_the_relevance_prompt_stales_only_project_notes(built):
    _edit(built, "card_relevance")
    stale = _stale_everything(built)
    assert stale["project_notes"] == ["writer2024"]
    assert stale["cards"] == []
    assert not stale["corpus_map"]


def test_corpus_theme_prompt_stales_only_the_corpus_map(built):
    _edit(built, "corpus_theme")
    assert _stale_everything(built)["corpus_map"]


def test_prompt_version_invalidates_every_generated_note(project, scripted):
    project.project_md.write_text("# T\n\n## Open questions\n- Is it flexible?\n")
    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    draft = project.drafts_dir / "intro.md"
    draft.write_text("Riders depend on one platform [@writer2024].\n")
    # Map the draft first so the project note sees the citation index.
    manuscript.build_manuscript(project, say=lambda _: None)
    store = Store(project)
    source = store.source("writer2024")
    cards.build_card(project, store, source, say=lambda _: None)
    corpus_map.build_map(project, say=lambda _: None)

    assert cards.stale_project_notes(project, store) == []
    assert not compute(project).corpus_map_stale

    # Notes built by an older prompt set must all be invalidated, not just cards.
    store.conn.execute("UPDATE notes SET prompt_version='old'")
    store.conn.commit()

    assert [s["cite_key"] for s in cards.stale_project_notes(project, store)] == [
        "writer2024"
    ]
    status = compute(project)
    assert status.corpus_map_stale
    assert status.stale_reasons["card:writer2024"] == ["prompt version changed"]
    assert status.stale_reasons["project note:writer2024"] == ["prompt version changed"]
    assert "prompt version changed" in status.stale_reasons["corpus map"]
    assert set(status.stale_reasons) == set(status.stale_summaries)
    assert all(status.stale_reasons[label] for label in status.stale_summaries)

    # Rebuilding must actually call the model, not reuse the cached relevance.
    STAGES.clear()
    cards.build_project_note(project, store, source, say=lambda _: None)
    assert "summarising" in STAGES
    assert cards.stale_project_notes(project, store) == []
    store.close()


def test_project_md_is_passed_whole_and_invalidates_project_notes(
    project, scripted, monkeypatch
):
    project.project_md.write_text(
        "# T\n\n"
        "## Thesis\nFlexibility is contested.\n\n"
        "## Reader\nGeneral readers.\n\n"
        "## Open questions\n- Is it flexible?\n"
    )
    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    draft = project.drafts_dir / "intro.md"
    draft.write_text("Riders depend on one platform [@writer2024].\n")
    manuscript.build_manuscript(project, say=lambda _: None)
    store = Store(project)
    source = store.source("writer2024")
    cards.build_card(project, store, source, say=lambda _: None)
    corpus_map.build_map(project, say=lambda _: None)

    assert cards.stale_project_notes(project, store) == []
    assert not compute(project).corpus_map_stale

    # A change outside the open questions still invalidates every project-aware
    # note, because the whole file is now part of their input.
    project.project_md.write_text(
        project.project_md.read_text() + "\n## Scope notes\nRide-hailing only.\n"
    )
    assert [s["cite_key"] for s in cards.stale_project_notes(project, store)] == [
        "writer2024"
    ]
    assert compute(project).corpus_map_stale

    seen: list[str] = []

    def capture(module):
        original = module.chat_json

        def wrapper(*args, **kwargs):
            seen.append(args[2])
            return original(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(cards, "chat_json", capture(cards))
    monkeypatch.setattr(corpus_map, "chat_json", capture(corpus_map))

    cards.build_project_note(project, store, source, say=lambda _: None)
    corpus_map.build_map(project, say=lambda _: None)

    assert len(seen) == 2
    assert all("Ride-hailing only." in user for user in seen)
    store.close()


def test_open_questions_heading_is_case_insensitive(project):
    project.project_md.write_text("# T\n\n## Open Questions\n- Why?\n")
    assert [t for _, t in cards.open_questions(project)] == ["Why?"]


def test_open_questions_keeps_sub_bullets_and_stops_at_prose(project):
    project.project_md.write_text(
        "# T\n\n"
        "## Open questions\n"
        "1. What is the central claim?\n"
        "2. How does it relate to the debate?\n"
        "- For each utopia:\n"
        "  - What political tradition is it from?\n"
        "  - What does it assume about human nature?\n"
        "  - What does it offer as a model?\n"
        "- What changed after 1990?\n\n"
        "A paragraph that introduces a taxonomy, not more questions.\n\n"
        "- The explicit utopias\n"
        "- The utopia of fiction\n\n"
        "## Next section\n"
        "- Not a question\n"
    )
    assert [t for _, t in cards.open_questions(project)] == [
        "What is the central claim?",
        "How does it relate to the debate?",
        "For each utopia: What political tradition is it from? "
        "What does it assume about human nature? What does it offer as a model?",
        "What changed after 1990?",
    ]


def search_card_hit(store):
    from rai.search import search

    return search(store, "less flexible than claimed", kind="card", limit=1)


@pytest.mark.skipif(not shutil.which("pandoc"), reason="pandoc missing")
def test_draft_index_and_brief(project):
    (project.drafts_dir / "intro.md").write_text(
        "# Intro\n\nMost riders depend on one platform "
        "[@writer2024, para 2].\n\nMore.\n"
    )
    done = manuscript.build_manuscript(project, say=lambda _: None)
    assert len(done) == 1
    # Unchanged file: nothing re-indexed.
    assert manuscript.build_manuscript(project, say=lambda _: None) == []
    text = build_brief(project)
    assert "drafts/intro.md" in text and "lines 1-" in text
    assert json.loads(
        (project.state_dir / "citations.json").read_text(encoding="utf-8")
    )["writer2024"] == {"drafts/intro.md": 1}

    # Deleting the only draft removes its index files.
    (project.drafts_dir / "intro.md").unlink()
    manuscript.build_manuscript(project, say=lambda _: None)
    assert list(project.manuscript_dir.glob("*")) == []


def test_partition_model_only_keeps_mixed_reasons_and_order():
    details = [
        ("a", [cards.CARD_MODEL_CHANGED_REASON]),
        ("b", [cards.CARD_MODEL_CHANGED_REASON, "source file changed"]),
        ("c", ["prompt version changed"]),
        ("d", [cards.CARD_MODEL_CHANGED_REASON]),
    ]
    rebuild, deferred = cards.partition_model_only(
        details, cards.CARD_MODEL_CHANGED_REASON
    )
    assert [item for item, _ in rebuild] == ["b", "c"]
    assert [item for item, _ in deferred] == ["a", "d"]


# Stable open-question ids -------------------------------------------------------
TAGGED = (
    "# T\n\n## Open questions\n"
    "- [q-autonomy] How free are riders?\n"
    "- Who is deactivated?\n"
    "- [q-pay] How is pay set?\n"
)


def test_tagged_questions_keep_their_ids_when_reordered(project):
    project.project_md.write_text(TAGGED)
    assert cards.open_questions(project) == [
        ("q-autonomy", "How free are riders?"),
        ("Q2", "Who is deactivated?"),
        ("q-pay", "How is pay set?"),
    ]
    project.project_md.write_text(
        "# T\n\n## Open questions\n"
        "- A new first question\n"
        "- [q-pay] How is pay set?\n"
        "- Who is deactivated?\n"
        "- [q-autonomy] How free are riders?\n"
    )
    ids = dict((text, qid) for qid, text in cards.open_questions(project))
    assert ids["How is pay set?"] == "q-pay"
    assert ids["How free are riders?"] == "q-autonomy"
    assert ids["Who is deactivated?"] == "Q3"  # positions shift; tags do not
    assert [t for _, t in cards.open_questions(project)][0] == "A new first question"


def test_models_are_shown_the_question_ids(project, fake_ollama, monkeypatch):
    project.project_md.write_text(TAGGED)
    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    source = store.source("writer2024")
    seen: list[str] = []

    def capture(project, system, user, schema, retries=1, *, stage=""):
        seen.append(user)
        return {"relevance": [], "overall": "o"}

    monkeypatch.setattr(cards, "chat_json", capture)
    cards.build_project_note(
        project,
        store,
        source,
        card_record={"card": {"thesis": "t"}},
        say=lambda _: None,
    )
    assert "q-autonomy: How free are riders?" in seen[0]
    assert "Q2: Who is deactivated?" in seen[0]
    assert "q-pay: How is pay set?" in seen[0]


def test_retagging_a_question_makes_project_notes_stale(built):
    assert not _stale_everything(built)["project_notes"]
    built.project.project_md.write_text(
        "# T\n\n## Open questions\n- [q-flex] Is it flexible?\n"
    )
    stale = _stale_everything(built)
    assert stale["project_notes"] == ["writer2024"] and stale["corpus_map"]


def test_new_project_template_shows_a_tagged_question(project):
    assert cards.open_questions(project)[0][0] == "q-example"


# Cheaper project.md edits and a refresh cost preview ----------------------------
FULL_PROJECT = (
    "# T\n\n## Thesis\nPlatforms are less free than claimed.\n\n"
    "## Reader\nGeneral readers.\n\n## Outline\n1. Intro\n2. Evidence\n\n"
    "## Open questions\n- [q-flex] Is it flexible?\n\n## Scope notes\nGig work only.\n"
)


def _build_with(built, text):
    built.project.project_md.write_text(text)
    manuscript.build_manuscript(built.project, say=lambda _: None)
    store = built.store
    cards.build_project_note(built.project, store, built.source, say=lambda _: None)
    corpus_map.build_map(built.project, say=lambda _: None)


def test_editing_the_outline_does_not_stale_relevance_but_the_thesis_does(built):
    _build_with(built, FULL_PROJECT)
    assert not _stale_everything(built)["project_notes"]
    assert not _stale_everything(built)["corpus_map"]

    built.project.project_md.write_text(
        FULL_PROJECT.replace("2. Evidence", "2. Evidence, and a typo fixed")
    )
    stale = _stale_everything(built)
    assert not stale["project_notes"] and not stale["corpus_map"]

    for old, new in (
        ("less free than claimed", "no freer than claimed"),
        ("General readers.", "Policy readers."),
        ("Gig work only.", "Gig work and care work."),
        ("Is it flexible?", "Is it really flexible?"),
    ):
        built.project.project_md.write_text(FULL_PROJECT.replace(old, new))
        stale = _stale_everything(built)
        assert stale["project_notes"] == ["writer2024"], old
        assert stale["corpus_map"], old
    built.project.project_md.write_text(FULL_PROJECT)
    assert not _stale_everything(built)["project_notes"]


def test_whitespace_in_the_relevance_sections_does_not_matter(built):
    _build_with(built, FULL_PROJECT)
    built.project.project_md.write_text(
        FULL_PROJECT.replace("Gig work only.", "Gig   work\nonly.\n\n")
    )
    assert not _stale_everything(built)["project_notes"]


def test_refresh_submits_stale_cards_through_batch_builders(
    project, scripted, monkeypatch
):
    from typer.testing import CliRunner

    from rai.cli import app

    store, _sources = _ingest_named_sources(project, "alpha2024", "beta2024")
    store.close()
    calls: list[tuple[str, list[str]]] = []
    real_cards = cards.build_cards
    real_notes = cards.build_project_notes

    def spy_cards(project, store, sources, **kwargs):
        sources = list(sources)
        calls.append(("cards", [s["cite_key"] for s in sources]))
        return real_cards(project, store, sources, **kwargs)

    def spy_notes(project, store, sources, **kwargs):
        sources = list(sources)
        calls.append(("notes", [s["cite_key"] for s in sources]))
        return real_notes(project, store, sources, **kwargs)

    monkeypatch.setattr(cards, "build_cards", spy_cards)
    monkeypatch.setattr(cards, "build_project_notes", spy_notes)
    out = CliRunner().invoke(
        app, ["--project", str(project.root), "refresh", "--no-ingest"]
    )
    assert out.exit_code == 0, out.output
    assert calls == [
        ("cards", ["alpha2024", "beta2024"]),
        ("notes", ["alpha2024", "beta2024"]),
    ]
    assert "Rebuilding 2 cards" in out.output
    assert "Combining and writing 2 cards..." in out.output
    assert re.search(r"\[[12]/2\] alpha2024: card built", out.output)
    assert re.search(r"\[[12]/2\] beta2024: card built", out.output)
    assert "Updating 2 project notes" in out.output
    assert re.search(r"\[[12]/2\] alpha2024: project note built", out.output)
    assert re.search(r"\[[12]/2\] beta2024: project note built", out.output)
    assert "Importing recent conversation history..." in out.output
    assert "Updating history index and embeddings..." in out.output
    assert "[2/2] briefing rebuilt" in out.output


def test_cards_command_deduplicates_repeated_cite_keys(project, scripted, monkeypatch):
    from typer.testing import CliRunner

    from rai.cli import app

    store, _sources = _ingest_named_sources(project, "alpha2024")
    store.close()
    seen: list[list[str]] = []
    real_cards = cards.build_cards

    def spy(project, store, sources, **kwargs):
        sources = list(sources)
        seen.append([s["cite_key"] for s in sources])
        return real_cards(project, store, sources, **kwargs)

    monkeypatch.setattr(cards, "build_cards", spy)
    out = CliRunner().invoke(
        app,
        ["--project", str(project.root), "cards", "alpha2024", "alpha2024"],
    )
    assert out.exit_code == 0, out.output
    assert seen == [["alpha2024"]]
    assert "Rebuilding 1 card" in out.output
    assert "[1/1] alpha2024: card built" in out.output
    assert "1 card(s) built." in out.output


def test_refresh_dry_run_prices_the_rebuild_without_calling_a_model(built):
    from typer.testing import CliRunner

    from rai.cli import app

    runner = CliRunner()
    args = ["--project", str(built.project.root), "refresh", "--dry-run"]
    out = runner.invoke(app, args)
    assert out.exit_code == 0 and "Nothing is stale" in out.output

    _edit(built, "card_combine")
    STAGES.clear()
    out = runner.invoke(app, args)
    assert out.exit_code == 0 and STAGES == []
    assert "Cards: 1" in out.output
    assert "writer2024: 1 unit(s), 1 already read" in out.output
    assert "(prompt version changed)" in out.output
    assert "Corpus map: yes" in out.output
    assert "about 0 on the reading model" in out.output
    # combine + relevance for the card, plus the corpus map
    assert "3 on the summarising model" in out.output

    _edit(built, "card_unit")
    out = runner.invoke(app, args)
    assert "1 unit(s), 0 already read" in out.output
    assert "about 1 on the reading model" in out.output
    assert STAGES == []
    assert cards.stale_card_details(
        built.project, built.store
    )  # and nothing was rebuilt


def test_refresh_defers_model_only_stale_until_all_stale(built):
    from typer.testing import CliRunner

    from rai.cli import app

    project = built.project
    runner = CliRunner()
    root = str(project.root)

    # Switch both stages: everything generated is now model-only stale.
    # (In rai.toml too: the CLI loads the project from disk.)
    project.models.reading = "opencode-go/other-read-model"
    project.models.summarising = "opencode-go/other-summary-model"
    toml_path = project.root / "rai.toml"
    toml_path.write_text(
        toml_path.read_text() + '\n[models]\nreading = "opencode-go/other-read-model"\n'
        'summarising = "opencode-go/other-summary-model"\n',
        encoding="utf-8",
    )
    STAGES.clear()
    out = runner.invoke(app, ["--project", root, "refresh", "--no-ingest"])
    assert out.exit_code == 0, out.output
    assert STAGES == []
    assert "Deferred (stale only because the model changed)" in out.output
    assert "rai refresh --all-stale" in out.output
    assert [
        s["cite_key"] for s, _ in cards.stale_card_details(project, built.store)
    ] == ["writer2024"]

    # Dry-run mirrors the default: deferred, not rebuilt; --all-stale prices it.
    out = runner.invoke(app, ["--project", root, "refresh", "--dry-run"])
    assert "deferred (stale only because the model changed)" in out.output
    assert "Cards: 1" not in out.output
    out = runner.invoke(app, ["--project", root, "refresh", "--all-stale", "--dry-run"])
    assert "Cards: 1" in out.output and "Deferred (" not in out.output

    # New material still ingests and builds under the new models.
    config_path = project.root / "rai.toml"
    config_path.write_text(
        re.sub(r"^tags = .*$", "tags = []", config_path.read_text(), flags=re.M),
        encoding="utf-8",
    )
    (project.sources_local_dir / "new.md").write_text(SAMPLE)
    (project.sources_local_dir / "new.md.yaml").write_text("cite_key: new2024\n")
    STAGES.clear()
    out = runner.invoke(app, ["--project", root, "refresh"])
    assert out.exit_code == 0, out.output
    assert "reading" in STAGES and "summarising" in STAGES
    _r, _d = cards.partition_model_only(
        cards.stale_card_details(project, built.store),
        cards.CARD_MODEL_CHANGED_REASON,
    )
    assert _r == []
    assert [
        s["cite_key"] for s, _ in cards.stale_card_details(project, built.store)
    ] == ["writer2024"]

    # --all-stale rebuilds the deferred remainder.
    STAGES.clear()
    out = runner.invoke(
        app, ["--project", root, "refresh", "--all-stale", "--no-ingest"]
    )
    assert out.exit_code == 0, out.output
    assert STAGES != []
    assert compute(project).stale_summaries == []

    # Absent maps rebuild even under deferral, even with surviving build
    # records that make their reasons exactly [map model changed].
    project.models.summarising = "opencode-go/third-summary-model"
    toml_path.write_text(
        toml_path.read_text().replace(
            "opencode-go/other-summary-model", "opencode-go/third-summary-model"
        ),
        encoding="utf-8",
    )
    (project.corpus_dir / "map.json").unlink()
    out = runner.invoke(app, ["--project", root, "refresh", "--dry-run"])
    assert "Corpus map: yes (no corpus map yet)" in out.output
    STAGES.clear()
    out = runner.invoke(app, ["--project", root, "refresh", "--no-ingest"])
    assert out.exit_code == 0, out.output
    assert STAGES == ["summarising"]  # the corpus map only
    assert (project.corpus_dir / "map.json").exists()


def test_cards_notes_only_defers_model_only_notes(built):
    from typer.testing import CliRunner

    from rai.cli import app

    project = built.project
    project.models.summarising = "opencode-go/other-summary-model"
    toml_path = project.root / "rai.toml"
    toml_path.write_text(
        toml_path.read_text()
        + '\n[models]\nsummarising = "opencode-go/other-summary-model"\n',
        encoding="utf-8",
    )
    STAGES.clear()
    out = CliRunner().invoke(
        app,
        ["--project", str(project.root), "cards", "--notes-only"],
    )
    assert out.exit_code == 0, out.output
    assert STAGES == []
    assert "deferred" in out.output and "--notes-only --all" in out.output

    out = CliRunner().invoke(
        app,
        ["--project", str(project.root), "cards", "--notes-only", "--all"],
    )
    assert out.exit_code == 0, out.output
    assert STAGES == ["summarising"]
    _r, _d = cards.partition_model_only(
        cards.stale_project_note_details(project, built.store),
        cards.PROJECT_NOTE_MODEL_CHANGED_REASON,
    )
    assert _r == []

    # Changed-content notes still build under the plain (deferring) mode.
    project.project_md.write_text(
        "# T\n\n## Open questions\n- Is it flexible?\n- Another question?\n"
    )
    STAGES.clear()
    out = CliRunner().invoke(
        app,
        ["--project", str(project.root), "cards", "--notes-only"],
    )
    assert out.exit_code == 0, out.output
    assert STAGES == ["summarising"]


def test_cards_plain_defers_and_all_clears(built):
    from typer.testing import CliRunner

    from rai.cli import app

    project = built.project
    # A second carded source, so trailing-note deferral is observable.
    (project.sources_local_dir / "second.md").write_text(SAMPLE)
    (project.sources_local_dir / "second.md.yaml").write_text("cite_key: second2024\n")
    ingest_local(project, say=lambda _: None)
    cards.build_card(
        project, built.store, built.store.source("second2024"), say=lambda _: None
    )
    project.models.reading = "opencode-go/other-read-model"
    project.models.summarising = "opencode-go/other-summary-model"
    toml_path = project.root / "rai.toml"
    toml_path.write_text(
        toml_path.read_text() + '\n[models]\nreading = "opencode-go/other-read-model"\n'
        'summarising = "opencode-go/other-summary-model"\n',
        encoding="utf-8",
    )
    STAGES.clear()
    out = CliRunner().invoke(app, ["--project", str(project.root), "cards"])
    assert out.exit_code == 0, out.output
    assert STAGES == []
    assert "Deferred (stale only because the model changed)" in out.output
    assert "2 card(s)" in out.output and "rai cards --all" in out.output

    # An explicit key builds only that card and note; unrelated sources stay untouched.
    STAGES.clear()
    out = CliRunner().invoke(
        app, ["--project", str(project.root), "cards", "writer2024"]
    )
    assert out.exit_code == 0, out.output
    assert "reading" in STAGES
    assert "second2024" not in out.output
    assert "Deferred" not in out.output
    _r, deferred_notes = cards.partition_model_only(
        cards.stale_project_note_details(project, built.store),
        cards.PROJECT_NOTE_MODEL_CHANGED_REASON,
    )
    assert [s["cite_key"] for s, _ in deferred_notes] == ["second2024"]

    notes_out = CliRunner().invoke(
        app, ["--project", str(project.root), "cards", "--notes-only"]
    )
    assert notes_out.exit_code == 0, notes_out.output
    assert "1 project note(s)" in notes_out.output
    assert "--notes-only --all" in notes_out.output

    out = CliRunner().invoke(app, ["--project", str(project.root), "cards", "--all"])
    assert out.exit_code == 0, out.output
    assert "reading" in STAGES
    assert cards.stale_card_details(project, built.store) == []


def test_refresh_rebuilds_notes_and_corpus_when_questions_change_while_cards_deferred(
    built,
):
    from typer.testing import CliRunner

    from rai.cli import app

    project = built.project
    project.models.summarising = "opencode-go/other-summary-model"
    toml_path = project.root / "rai.toml"
    toml_path.write_text(
        toml_path.read_text()
        + '\n[models]\nsummarising = "opencode-go/other-summary-model"\n',
        encoding="utf-8",
    )
    project.project_md.write_text(
        "# T\n\n## Open questions\n- Is it flexible?\n- New question?\n"
    )
    STAGES.clear()
    out = CliRunner().invoke(
        app, ["--project", str(project.root), "refresh", "--no-ingest"]
    )
    assert out.exit_code == 0, out.output
    # Note + corpus map rebuild (summarising only); the card itself defers.
    assert STAGES and set(STAGES) == {"summarising"}
    _r, _d = cards.partition_model_only(
        cards.stale_project_note_details(project, built.store),
        cards.PROJECT_NOTE_MODEL_CHANGED_REASON,
    )
    assert _r == []
    _r, _d = cards.partition_model_only(
        cards.stale_card_details(project, built.store),
        cards.CARD_MODEL_CHANGED_REASON,
    )
    assert [s["cite_key"] for s, _ in _d] == ["writer2024"]
    store = Store(project)
    try:
        assert store.note(project.rel(project.corpus_dir / "map.json"))["model"] == (
            "opencode-go/other-summary-model"
        )
    finally:
        store.close()


def test_refresh_gate_builds_corpus_map_when_inputs_rebuilt(built):
    from typer.testing import CliRunner

    from rai.cli import app

    project = built.project
    project.models.summarising = "opencode-go/other-summary-model"
    toml_path = project.root / "rai.toml"
    toml_path.write_text(
        toml_path.read_text()
        + '\n[models]\nsummarising = "opencode-go/other-summary-model"\n',
        encoding="utf-8",
    )
    # Prompt-stale card (non-model) whose rebuild is combine-only; the
    # corpus map's own reason is model-only before the pass.
    _edit(built, "card_combine")
    out = CliRunner().invoke(
        app, ["--project", str(project.root), "refresh", "--dry-run"]
    )
    assert out.exit_code == 0, out.output
    assert "Corpus map: yes" in out.output

    STAGES.clear()
    out = CliRunner().invoke(
        app, ["--project", str(project.root), "refresh", "--no-ingest"]
    )
    assert out.exit_code == 0, out.output
    assert "reading" not in STAGES
    store = Store(project)
    try:
        assert store.note(project.rel(project.corpus_dir / "map.json"))["model"] == (
            "opencode-go/other-summary-model"
        )
    finally:
        store.close()


def test_refresh_dry_run_counts_digests(built, monkeypatch):
    from typer.testing import CliRunner

    import rai.history_digest
    from rai.cli import app

    monkeypatch.setattr(
        rai.history_digest,
        "digest_candidates",
        lambda project, quiet=None: [
            {"session": "S1", "model_stale": False},
            {"session": "S2", "model_stale": True},
        ],
    )
    out = CliRunner().invoke(
        app, ["--project", str(built.project.root), "refresh", "--dry-run"]
    )
    assert out.exit_code == 0, out.output
    assert "Digests waiting: 2 (1 stale only because the model changed" in out.output


def test_format_refresh_plan_truth_table():
    from rai.refresh_plan import CardCost, RefreshPlan, format_refresh_plan

    assert format_refresh_plan(RefreshPlan()).startswith("Nothing is stale")
    deferred_only = format_refresh_plan(
        RefreshPlan(deferred_cards=2, deferred_corpus_map=True), changed_only=True
    )
    assert deferred_only.startswith("Nothing to rebuild now;")
    assert "2 cards" in deferred_only and "the corpus map" in deferred_only
    assert "rai refresh --all-stale" in deferred_only
    assert "estimate below" not in deferred_only
    digest_only = format_refresh_plan(
        RefreshPlan(digest_waiting=3, digest_deferred=0), changed_only=True
    )
    assert "Nothing is stale" not in digest_only
    assert "Nothing to rebuild now; deferred" not in digest_only
    assert "Digests waiting: 3" in digest_only
    assert "estimate below" not in digest_only
    digest_deferred_only = format_refresh_plan(
        RefreshPlan(digest_waiting=3, digest_deferred=3), changed_only=True
    )
    assert digest_deferred_only.startswith(
        "Nothing to rebuild now; deferred (stale only because the model changed)"
    )
    assert "3 digests (at most 20 written per run" in digest_deferred_only
    assert "rai refresh --all-stale" in digest_deferred_only
    assert "estimate below" not in digest_deferred_only
    assert "Digests waiting" not in digest_deferred_only
    mixed_deferred = format_refresh_plan(
        RefreshPlan(deferred_cards=2, digest_waiting=2, digest_deferred=2),
        changed_only=True,
    )
    assert mixed_deferred.startswith("Nothing to rebuild now; deferred")
    assert "2 cards" in mixed_deferred and "2 digests (at most 20" in mixed_deferred
    assert "Digests waiting" not in mixed_deferred
    full = format_refresh_plan(
        RefreshPlan(cards=[CardCost("k", ["card model changed"], 1, 0)])
    )
    assert "Cards: 1" in full and "Deferred (" not in full


# Source roles ---------------------------------------------------------------------
def test_source_role_follows_the_writers_word_before_the_item_type():
    from rai.ingest import source_role

    assert source_role("book", [], {}) == "secondary"
    assert source_role("letter", [], {}) == "primary"
    assert source_role("newspaperArticle", [], {}) == "primary"
    # A tag overrides the type...
    assert source_role("newspaperArticle", ["role:secondary"], {}) == "secondary"
    assert source_role("book", ["Role:Theory", "x"], {}) == "theory"
    assert source_role("book", ["role:nonsense"], {}) == "secondary"
    # ...and a sidecar overrides both.
    assert source_role("letter", ["role:theory"], {"role": "writer_notes"}) == (
        "writer_notes"
    )
    assert source_role("interview", [], {"role": "bogus"}) == "primary"


def _set_role(built, role):
    built.store.set_source_role(built.source["key"], role)
    built.store.conn.commit()
    return built.store.source("writer2024")


def test_a_primary_source_is_read_with_the_primary_prompt(built, monkeypatch):
    seen: list[str] = []

    def spy(project, system, user, schema, retries=1, *, stage=""):
        if stage == "reading":
            seen.append(system)
        return fake_chat(project, system, user, schema, retries, stage=stage)

    source = _set_role(built, "primary")
    # A role change alone makes the card stale: it was built as secondary.
    assert _stale_everything(built)["cards"] == ["writer2024"]
    assert compute(built.project).stale_reasons["card:writer2024"] == [
        "prompt version changed",
        "source role changed",
    ]
    monkeypatch.setattr(cards, "chat_json", spy)
    cards.build_card(built.project, built.store, source, say=lambda _: None)
    assert seen and "primary source" in seen[0]
    card = json.loads(cards.card_json_path(built.project, "writer2024").read_text())
    assert card["role"] == "primary"
    assert not _stale_everything(built)["cards"]
    assert "Source role: primary." in cards.read_card(built.project, "writer2024")


def test_only_the_primary_prompt_stales_primary_cards(built):
    _set_role(built, "primary")
    cards.build_card(
        built.project,
        built.store,
        built.store.source("writer2024"),
        say=lambda _: None,
    )
    assert not _stale_everything(built)["cards"]
    _edit(built, "card_unit_primary")
    assert _stale_everything(built)["cards"] == ["writer2024"]
    # Editing the secondary unit prompt does not touch a primary-source card.
    built.prompts.joinpath("card_unit_primary.md").write_text(
        (built.prompts / "card_unit_primary.md").read_text()
    )
    cards.build_card(
        built.project,
        built.store,
        built.store.source("writer2024"),
        say=lambda _: None,
    )
    assert not _stale_everything(built)["cards"]
    _edit(built, "card_unit")
    assert not _stale_everything(built)["cards"]


def test_theory_sources_get_the_concept_instruction(built, monkeypatch):
    users: list[str] = []

    def spy(project, system, user, schema, retries=1, *, stage=""):
        if stage == "reading":
            users.append(user)
        return fake_chat(project, system, user, schema, retries, stage=stage)

    source = _set_role(built, "theory")
    assert _stale_everything(built)["cards"] == ["writer2024"]  # role changed
    monkeypatch.setattr(cards, "chat_json", spy)
    cards.build_card(built.project, built.store, source, say=lambda _: None)
    assert "Weight concepts over claims; record definitions precisely." in users[0]
    assert not _stale_everything(built)["cards"]


def test_the_writers_own_notes_get_no_card_and_no_relevance_note(built):
    from typer.testing import CliRunner

    from rai.cli import app
    from rai.server import make_server

    _set_role(built, "writer_notes")
    # Not stale, and not listed as needing a card, even though one was built
    # when it was an ordinary source.
    assert _stale_everything(built)["cards"] == []
    assert cards.stale_project_notes(built.project, built.store) == []
    assert cards.stale_card_details(built.project, built.store) == []
    out = CliRunner().invoke(
        app, ["--project", str(built.project.root), "cards", "writer2024"]
    )
    assert "is the writer's own writing, so it gets no card" in out.output
    assert "0 card(s) built" in out.output
    import anyio

    reply = anyio.run(
        lambda: make_server(built.project).call_tool(
            "refresh_card", {"cite_key": "writer2024"}
        )
    )
    assert "gets no card" in reply.content[0].text
    # And it is not part of what the corpus map is built from.
    assert corpus_map.map_hashes(built.project, built.store) == {}


def test_hits_in_the_writers_own_notes_do_not_count_as_coverage(project, fake_ollama):
    from rai.corpus_map import _coverage_hits

    for name, role in (("book", ""), ("mine", "role: writer_notes\n")):
        (project.sources_local_dir / f"{name}.md").write_text(SAMPLE)
        (project.sources_local_dir / f"{name}.md.yaml").write_text(
            f"cite_key: {name}2024\n{role}"
        )
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    text = _coverage_hits(store, [("Q1", "flexibility riders platform")])
    assert "book2024" in text and "mine2024" not in text
    # They are still found by an ordinary passage search, in the writer's voice.
    from rai.search import search

    keys = {h["cite_key"] for h in search(store, "flexibility", kind="text", limit=10)}
    assert "mine2024" in keys


def test_optional_card_fields_are_checked_and_rendered(built):
    source = built.source
    card = {
        "thesis": "T.",
        "structure": [],
        "concepts": [],
        "claims": [],
        "passages": [],
        "interlocutors": [],
        "limits": [],
        "method": "Close reading of platform terms of service.",
        "framework": "Foucauldian governmentality",
        "original_terms": [
            {"term": "Arbeit", "gloss": "labour", "location": "para 2"},
            {"term": "Ghost", "gloss": "nowhere", "location": "p. 999"},
        ],
    }
    checked, ok, dropped, _ = cards.check_combined_card(
        built.store, built.source["id"], card
    )
    assert [t["term"] for t in checked["original_terms"]] == ["Arbeit"]
    assert dropped >= 1
    text = cards.render_card(source, checked)
    assert "## Approach" in text and "Method: Close reading" in text
    assert "Framework: Foucauldian governmentality" in text
    assert "**Arbeit**: labour (para 2)" in text and "Ghost" not in text
    plain = cards.render_card(
        source, {**checked, "method": "", "framework": "", "original_terms": []}
    )
    assert "Approach" not in plain and "original language" not in plain


def test_the_sources_view_shows_each_sources_role(built):
    from rai.notes import read_notes

    _set_role(built, "primary")
    text = read_notes(built.project, "sources")
    assert "| Role |" in text and "| primary |" in text


def test_duplicate_open_question_ids_are_warned_about(project):
    project.project_md.write_text(
        "# T\n\n## Open questions\n"
        "- [q-pay] How is pay set?\n- [q-pay] How is pay set again?\n"
    )
    warnings = compute(project).question_warnings
    assert any("used more than once: q-pay" in warning for warning in warnings)


def test_a_tag_that_looks_like_a_position_is_not_a_tag(project):
    project.project_md.write_text(
        "# T\n\n## Open questions\n"
        "- [q-pay] How is pay set?\n"
        "- [q1] Who is deactivated?\n"
        "- [Q9] Left as written.\n"
    )
    questions = cards.open_questions(project)
    assert questions[0] == ("q-pay", "How is pay set?")
    # [q1] is not an id: the question keeps its position, Q2, and the tag goes.
    assert questions[1] == ("Q2", "Who is deactivated?")
    assert questions[2][0] == "Q3"
    assert cards.ignored_question_tags(project) == ["q1"]
    warnings = compute(project).question_warnings
    assert any("[q1] looks like a position" in w for w in warnings)
    # A real name is untouched, and no warning appears for it.
    project.project_md.write_text("# T\n\n## Open questions\n- [q-one] Fine?\n")
    assert cards.open_questions(project) == [("q-one", "Fine?")]
    after = compute(project).question_warnings
    assert not any("looks like a position" in w for w in after)


def test_bumping_the_global_prompt_version_forces_a_rebuild_of_everything(
    built, monkeypatch
):
    from rai import llm

    assert _stale_everything(built)["cards"] == []
    monkeypatch.setattr(llm, "PROMPT_VERSION", "6")
    stale = _stale_everything(built)
    assert stale["cards"] == ["writer2024"]
    STAGES.clear()
    cards.build_card(built.project, built.store, built.source, say=lambda _: None)
    assert "reading" in STAGES  # the unit readings were redone, not reused
    assert _stale_everything(built)["cards"] == []


def test_a_card_built_before_a_source_became_the_writers_own_notes_is_removed(
    project, scripted
):
    import anyio
    from typer.testing import CliRunner

    from rai.cli import app
    from rai.search import search
    from rai.server import make_server

    project.project_md.write_text("# T\n\n## Open questions\n- Is it flexible?\n")
    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    sidecar = project.sources_local_dir / "r.md.yaml"
    sidecar.write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    cards.build_card(project, store, store.source("writer2024"), say=lambda _: None)
    card_files = [
        cards.card_json_path(project, "writer2024"),
        cards.card_path(project, "writer2024"),
        cards.project_note_json_path(project, "writer2024"),
        cards.project_note_path(project, "writer2024"),
    ]
    assert all(p.exists() for p in card_files)
    assert any(
        h["cite_key"] == "writer2024"
        for h in search(store, "less flexible than claimed", kind="card", limit=5)
    )
    assert store.note(project.rel(card_files[0])) is not None
    store.close()

    # The file does not change: only what it is to the project does.
    sidecar.write_text("cite_key: writer2024\nrole: writer_notes\n")
    # Keep this test hermetic: refresh must not read the developer's real Zotero.
    config_path = project.root / "rai.toml"
    config_path.write_text(
        re.sub(r"^tags = .*$", "tags = []", config_path.read_text(), flags=re.M),
        encoding="utf-8",
    )
    out = CliRunner().invoke(app, ["--project", str(project.root), "refresh"])
    assert out.exit_code == 0, out.output
    assert "writer2024: removed the card" in out.output

    assert not any(p.exists() for p in card_files)
    assert not list(project.cards_dir.glob("writer2024*"))
    store = Store(project)
    assert not [
        h
        for h in search(store, "less flexible than claimed", kind="card", limit=5)
        if h["cite_key"] == "writer2024"
    ]
    assert store.note(project.rel(card_files[0])) is None
    assert store.note(project.rel(card_files[2])) is None
    # The writer's own text is still there to search, in their voice.
    assert any(
        h["cite_key"] == "writer2024"
        for h in search(store, "flexibility illusory", kind="text", limit=5)
    )
    store.close()

    server = make_server(project)
    reply = anyio.run(lambda: server.call_tool("read_card", {"cite_key": "writer2024"}))
    assert "the writer's own writing, so it gets no card" in reply.content[0].text
    hits = anyio.run(
        lambda: server.call_tool(
            "search_passages", {"query": "less flexible", "kind": "card"}
        )
    )
    assert "writer2024" not in hits.content[0].text

    # Nothing further to remove, and a second refresh is quiet about it.
    again = CliRunner().invoke(app, ["--project", str(project.root), "refresh"])
    assert "removed the card" not in again.output


def test_removing_a_card_leaves_other_sources_alone(project, scripted):
    (project.sources_local_dir / "a.md").write_text(SAMPLE)
    (project.sources_local_dir / "a.md.yaml").write_text("cite_key: keep2024\n")
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    cards.build_card(project, store, store.source("keep2024"), say=lambda _: None)
    assert cards.remove_cards_without_a_card(project, store) == []
    assert cards.card_json_path(project, "keep2024").exists()
    assert search_card_hit(store)


def test_write_combined_card_does_not_record_note_if_indexing_fails(built, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("embedding down")

    json_file = cards.card_json_path(built.project, "writer2024")
    md_file = cards.card_path(built.project, "writer2024")
    orig_json = json_file.read_text(encoding="utf-8")
    orig_md = md_file.read_text(encoding="utf-8")
    source = _set_role(built, "theory")
    monkeypatch.setattr(cards, "_index_card", boom)
    with pytest.raises(RuntimeError, match="embedding down"):
        cards.build_card(built.project, built.store, source, say=lambda _: None)
    assert json_file.read_text(encoding="utf-8") == orig_json
    assert md_file.read_text(encoding="utf-8") == orig_md
    assert "writer2024" in _stale_everything(built)["cards"]


def test_corpus_map_theme_cache_invalidates_when_project_note_changes(
    project, fake_ollama, monkeypatch
):
    from rai import corpus_map

    project.limits.corpus_single_pass_cards = 0
    store = Store(project)
    for i in range(2):
        key = f"k{i}"
        store.conn.execute(
            "INSERT INTO sources(key, title, cite_key, status) VALUES(?, ?, ?, 'ok')",
            (f"local:{key}", f"Title {i}", key),
        )
        cards.write_json(
            cards.card_json_path(project, key),
            {"cite_key": key, "source_key": f"local:{key}", "card": {"thesis": "T"}},
        )
        cards.write_json(
            cards.project_note_json_path(project, key),
            {"overall": "initial relevance", "relevance": []},
        )
    store.conn.commit()
    store.close()

    theme_calls = 0

    def fake_chat(proj, system, user, schema, retries=1, *, stage=""):
        nonlocal theme_calls
        if "members" in schema.get("properties", {}):
            theme_calls += 1
            return {
                "name": "Theme",
                "description": "d",
                "members": [
                    {"cite_key": "k0", "stance": "supports"},
                    {"cite_key": "k1", "stance": "supports"},
                ],
                "tensions": "",
            }
        return {
            "overview": "o",
            "themes": [
                {
                    "name": "Theme",
                    "description": "d",
                    "members": [
                        {"cite_key": "k0", "stance": "supports"},
                        {"cite_key": "k1", "stance": "supports"},
                    ],
                }
            ],
            "disagreements": [],
            "gaps": [],
        }

    monkeypatch.setattr(corpus_map, "chat_json", fake_chat)
    monkeypatch.setattr(
        corpus_map,
        "_groups",
        lambda proj, store, items: [{"cards": items}],
    )
    corpus_map.build_map(project, say=lambda _: None)
    assert theme_calls == 1

    # Unchanged inputs reuse the cache even when group ordering differs.
    monkeypatch.setattr(
        corpus_map,
        "_groups",
        lambda proj, store, items: [{"cards": list(reversed(items))}],
    )
    corpus_map.build_map(project, say=lambda _: None)
    assert theme_calls == 1

    # Changing a project note invalidates the theme cache.
    cards.write_json(
        cards.project_note_json_path(project, "k0"),
        {"overall": "updated relevance", "relevance": [{"q": "q1", "fit": "strong"}]},
    )
    corpus_map.build_map(project, say=lambda _: None)
    assert theme_calls == 2


def test_missing_card_and_corpus_map_files_are_reported_even_with_notes_rows(built):
    from rai import corpus_map

    card_json = cards.card_json_path(built.project, "writer2024")
    map_json = built.project.corpus_dir / "map.json"
    map_json.unlink()
    assert corpus_map.corpus_map_stale_reasons(built.project, built.store) == [
        "no corpus map yet"
    ]
    card_json.unlink()
    assert cards.stale_card_details(built.project, built.store) == [
        (built.store.source("writer2024"), ["no card yet"])
    ]


def test_renaming_cite_key_keeps_card_and_project_note_current(project, scripted):
    project.project_md.write_text("# T\n\n## Open questions\n- Is it flexible?\n")
    (project.sources_local_dir / "r.md").write_text(SAMPLE)
    (project.sources_local_dir / "r.md.yaml").write_text("cite_key: writer2024\n")
    ingest_local(project, say=lambda _: None)
    store = Store(project)
    try:
        cards.build_card(project, store, store.source("writer2024"), say=lambda _: None)
    finally:
        store.close()

    (project.sources_local_dir / "r.md.yaml").write_text(
        "cite_key: writer2024renamed\n"
    )
    report = ingest_local(project, say=lambda _: None)
    assert report.renamed == [("writer2024", "writer2024renamed")]
    store = Store(project)
    try:
        assert cards.stale_card_details(project, store) == []
        assert cards.stale_project_note_details(project, store) == []
        note_meta = cards.read_json(
            cards.project_note_json_path(project, "writer2024renamed")
        )
        card_data = cards.read_card_data(project, "writer2024renamed")
        assert note_meta["card_hash"] == cards.card_content_hash(card_data)
    finally:
        store.close()


def test_check_unit_and_combined_card_rescue_verbatim_elsewhere_quotes(project):
    store = Store(project)
    try:
        sid = store.conn.execute(
            "INSERT INTO sources(key, title, cite_key) "
            "VALUES('local:rescue', 'Rescue', 'rescue')"
        ).lastrowid
        store.conn.executemany(
            "INSERT INTO blocks(source_id, seq, kind, text, page_index, page_label) "
            "VALUES(?, ?, 'paragraph', ?, ?, ?)",
            [
                (sid, 0, "Intro remark at the start.", 1, "1"),
                (sid, 1, "Filler page two.", 2, "2"),
                (sid, 2, "Filler page three.", 3, "3"),
                (sid, 3, "Filler page four.", 4, "4"),
                (sid, 4, "Target verbatim insight appears here.", 5, "5"),
                (sid, 5, "Outside unit final page.", 310, "310"),
            ],
        )
        store.conn.commit()
        unit = {"first_block": 0, "last_block": 4}
        unit_out = {
            "passages": [
                {
                    "location": "pp. 1, 310",
                    "what": "shifted inside unit",
                    "why": "core",
                    "quote": "Target verbatim insight appears here.",
                },
                {
                    "location": "pp. 1, 310",
                    "what": "actually outside unit",
                    "why": "bad",
                    "quote": "Outside unit final page.",
                },
            ]
        }
        checked, ok, dropped = cards.check_unit(store, sid, unit, unit_out)
        assert ok == 2 and dropped == 1
        assert len(checked["passages"]) == 1
        assert checked["passages"][0]["location"] == "p. 5"

        combined = {
            "structure": [],
            "passages": [
                {
                    "location": "p. 1",
                    "what": "rescued across whole book",
                    "why": "core",
                    "quote": "Outside unit final page.",
                }
            ],
        }
        combined_out, c_ok, c_dropped, s_dropped = cards.check_combined_card(
            store, sid, combined
        )
        assert c_ok == 1 and c_dropped == 0 and s_dropped == 0
        assert combined_out["passages"][0]["location"] == "p. 310"
    finally:
        store.close()


def test_cli_cards_rejects_unknown_cite_keys_and_scopes_project_notes(
    project, fake_ollama, monkeypatch
):
    from typer.testing import CliRunner

    from rai.cli import app

    for key in ("keyA", "keyB"):
        md = project.sources_local_dir / f"{key}.md"
        md.write_text(SAMPLE, encoding="utf-8")
        (project.sources_local_dir / f"{key}.md.yaml").write_text(
            f"title: {key}\nauthors: [A. Writer]\nyear: 2024\ncite_key: {key}\n",
            encoding="utf-8",
        )
    ingest_local(project, say=lambda _: None)

    runner = CliRunner()
    unknown = runner.invoke(
        app, ["--project", str(project.root), "cards", "unknown_key"]
    )
    assert unknown.exit_code == 1
    assert "Unknown source(s): unknown_key" in unknown.output

    # Build keyB's card first so keyB has a stale (missing) project note.
    monkeypatch.setattr(cards, "chat_json", fake_chat)
    store = Store(project)
    try:
        key_b = store.source("keyB")
        cards.build_cards(project, store, [key_b], say=lambda _: None)
    finally:
        store.close()

    note_targets: list[str] = []
    real_build_notes = cards.build_project_notes

    def spy_build_notes(proj, st, targets, say=print):
        note_targets.extend(str(t["cite_key"]) for t in targets)
        return real_build_notes(proj, st, targets, say=say)

    monkeypatch.setattr(cards, "build_project_notes", spy_build_notes)
    res = runner.invoke(app, ["--project", str(project.root), "cards", "keyA"])
    assert res.exit_code == 0, res.output
    assert note_targets == ["keyA"]

    note_targets.clear()
    notes_only = runner.invoke(
        app, ["--project", str(project.root), "cards", "--notes-only", "keyA"]
    )
    assert notes_only.exit_code == 0, notes_only.output
    assert note_targets == ["keyA"]


def test_parse_project_sections_and_relevance_spec_handles_h1_and_custom_sections(
    project,
):
    project.project_md.write_text(
        "# Project Title\n\n"
        "## Thesis\nMain claim.\n\n"
        "## Active focus (current phase)\nChapter 2.\n\n"
        "## Outline\n1. Draft outline.\n",
        encoding="utf-8",
    )
    assert cards.parse_project_sections(project.project_text) == [
        ("Thesis", "Main claim."),
        ("Active focus (current phase)", "Chapter 2."),
        ("Outline", "1. Draft outline."),
    ]
    spec = cards.relevance_spec(project)
    assert "## Active focus (current phase)\nChapter 2." in spec
    assert "Draft outline." not in spec

    # H1-only project.md skips empty top-level title and keeps non-empty sections.
    h1_only = "# Project Title\n\n# Thesis\nH1 thesis.\n\n# Outline\n1. Skip.\n"
    assert cards.parse_project_sections(h1_only) == [
        ("Thesis", "H1 thesis."),
        ("Outline", "1. Skip."),
    ]


def test_corpus_map_parallelizes_uncached_themes_deterministically(
    project, fake_ollama, monkeypatch
):
    import json
    import time

    from rai import corpus_map

    project.limits.corpus_single_pass_cards = 2
    project.limits.unit_read_workers = 3

    store = Store(project)
    for i in range(4):
        key = f"k{i}"
        store.conn.execute(
            "INSERT INTO sources(key, title, cite_key, status) VALUES(?, ?, ?, 'ok')",
            (f"local:{key}", f"Title {i}", key),
        )
        cards.write_json(
            cards.card_json_path(project, key),
            {"cite_key": key, "source_key": f"local:{key}", "card": {"thesis": "T"}},
        )
        cards.write_json(
            cards.project_note_json_path(project, key),
            {"overall": f"note {i}", "relevance": []},
        )
    store.conn.commit()
    store.close()

    def make_groups(proj, st, items):
        by_key = {c["cite_key"]: c for c in items}
        return [
            {"cards": [by_key["k0"], by_key["k1"]]},
            {"cards": [by_key["k2"]]},
            {"cards": [by_key["k3"]]},
        ]

    monkeypatch.setattr(corpus_map, "_groups", make_groups)

    theme_calls: list[str] = []

    def fake_chat(proj, system, user, schema, retries=1, *, stage=""):
        if "members" in schema.get("properties", {}):
            if '"k0"' in user:
                # Delay cluster 0 so later clusters finish first out of order.
                time.sleep(0.05)
                name = "Theme 0"
                keys = ["k0", "k1"]
            elif '"k2"' in user:
                name = "Theme 1 (updated)" if "updated" in user else "Theme 1"
                keys = ["k2"]
            else:
                name = "Theme 2"
                keys = ["k3"]
            theme_calls.append(name)
            return {
                "name": name,
                "description": f"desc {name}",
                "members": [{"cite_key": k, "stance": "supports"} for k in keys],
                "tensions": "",
            }
        return {
            "overview": "o",
            "themes": [],
            "disagreements": [],
            "gaps": [],
        }

    monkeypatch.setattr(corpus_map, "chat_json", fake_chat)

    map_calls: list[tuple[int, int | None]] = []
    real_map = corpus_map.map_model_calls

    def spy_map(proj, func, items, *, workers=None, cancel_pending_on_error=False):
        item_list = list(items)
        map_calls.append((len(item_list), workers))
        return real_map(
            proj,
            func,
            item_list,
            workers=workers,
            cancel_pending_on_error=cancel_pending_on_error,
        )

    monkeypatch.setattr(corpus_map, "map_model_calls", spy_map)

    corpus_map.build_map(project, say=lambda _: None)
    assert map_calls == [(3, 3)]
    data = json.loads((project.corpus_dir / "map.json").read_text(encoding="utf-8"))
    assert [t["name"] for t in data["themes"]] == ["Theme 0", "Theme 1", "Theme 2"]

    # Re-run with no edits: all 3 clusters hit cache, map_model_calls is skipped.
    map_calls.clear()
    theme_calls.clear()
    corpus_map.build_map(project, say=lambda _: None)
    assert map_calls == []
    assert theme_calls == []

    # Invalidate only cluster 1 (k2): only 1 uncached theme runs via map_model_calls.
    cards.write_json(
        cards.project_note_json_path(project, "k2"),
        {"overall": "updated note 2", "relevance": []},
    )
    corpus_map.build_map(project, say=lambda _: None)
    assert map_calls == [(1, 3)]
    assert theme_calls == ["Theme 1 (updated)"]
    data2 = json.loads((project.corpus_dir / "map.json").read_text(encoding="utf-8"))
    assert [t["name"] for t in data2["themes"]] == [
        "Theme 0",
        "Theme 1 (updated)",
        "Theme 2",
    ]
