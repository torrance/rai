"""A dead embedding service is waited on once, not once per call."""

from __future__ import annotations

import pytest

import rai.embed as embed
from rai.providers import ProviderError


@pytest.fixture
def service(project, monkeypatch):
    """A fake Ollama endpoint whose requests are counted and can be made to fail."""
    state = {"calls": 0, "up": False, "now": 1000.0}
    dims = project.models.embedding_dims

    def request(self, project, ref, texts, *, interactive=False):
        state["calls"] += 1
        state.setdefault("interactive", []).append(interactive)
        if not state["up"]:
            raise ProviderError("ReadTimeout")
        return [[1.0] * dims for _ in texts]

    class FakeTime:
        monotonic = staticmethod(lambda: state["now"])

    monkeypatch.setattr("rai.providers.OllamaProvider.embed", request)
    monkeypatch.setattr(embed, "time", FakeTime)
    return state


def test_a_second_query_within_a_minute_makes_no_request(project, service):
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        embed.embed_query(project, "first")
    assert service["calls"] == 1
    service["now"] += 20
    with pytest.raises(RuntimeError, match="failed 20 s ago; not retried yet"):
        embed.embed_query(project, "second")
    assert service["calls"] == 1  # nothing was sent, so nothing was waited on


def test_after_a_minute_it_tries_again(project, service):
    with pytest.raises(RuntimeError):
        embed.embed_query(project, "first")
    service["now"] += 61
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        embed.embed_query(project, "third")
    assert service["calls"] == 2


def test_a_bulk_call_always_tries_even_inside_the_window(project, service):
    with pytest.raises(RuntimeError):
        embed.embed_query(project, "first")
    service["now"] += 5
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        embed.embed_texts(project, ["a passage"])  # interactive=False
    assert service["calls"] == 2
    assert service["interactive"] == [True, False]
    # A successful bulk call (an ingest) lifts the pause for interactive ones.
    service["up"] = True
    embed.embed_texts(project, ["a passage"])
    dims = project.models.embedding_dims
    assert embed.embed_query(project, "now fine").shape == (dims,)
    assert service["calls"] == 4


def test_a_success_clears_the_pause(project, service):
    with pytest.raises(RuntimeError):
        embed.embed_query(project, "first")
    service["up"] = True
    service["now"] += 61
    embed.embed_query(project, "recovered")
    assert embed._FAILED_AT == {}
    service["up"] = False
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        embed.embed_query(project, "fails again")  # a fresh failure, tried at once
    assert service["calls"] == 3


def test_the_pause_is_per_endpoint(project, service, monkeypatch):
    with pytest.raises(RuntimeError):
        embed.embed_query(project, "first")
    monkeypatch.setattr(
        "rai.providers.ollama_host", lambda p: "http://other-host:11434"
    )
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        embed.embed_query(project, "a different host is tried")
    assert service["calls"] == 2
    assert len(embed._FAILED_AT) == 2


def test_a_dimension_mistake_is_not_an_outage(project, service, monkeypatch):
    dims = project.models.embedding_dims
    # The service answers, but with the wrong size: a configuration error that must
    # not start a pause.
    monkeypatch.setattr(
        "rai.providers.OllamaProvider.embed",
        lambda self, p, ref, batch, *, interactive=False: [
            [1.0] * (dims + 1) for _ in batch
        ],
    )
    with pytest.raises(RuntimeError, match="dimensions"):
        embed.embed_query(project, "x")
    assert embed._FAILED_AT == {}
