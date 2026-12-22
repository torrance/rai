"""Stage routing and the OpenCode Go chat / Ollama embedding backends."""

from __future__ import annotations

import json
import logging
import threading
import time

import httpx
import pytest

from rai import embed, llm
from rai.config import parse_ref
from rai.providers import (
    COMMANDCODE_BASE_URL,
    OPENCODE_BASE_URL,
    OPENCODE_GO_BASE_URL,
    CommandCodeProvider,
    ProviderError,
    provider_for,
)


class Response:
    def __init__(self, status: int, body: dict, headers: dict | None = None):
        self.status_code = status
        self._body = body
        self.text = json.dumps(body)
        self.headers = headers or {}

    def json(self):
        return self._body


def opencode_reply(text: str) -> Response:
    return Response(200, {"choices": [{"message": {"content": text}}]})


def test_payload_uses_response_format_and_temperature():
    messages = [{"role": "user", "content": "hi"}]
    schema = {"type": "object"}
    payload = llm._payload(parse_ref("opencode-go/remote"), messages, schema, 0.2)
    assert payload["response_format"]["json_schema"]["schema"] == schema
    assert payload["temperature"] == 0.2
    assert "format" not in payload and "think" not in payload
    assert payload["stream"] is False


def test_usage_reads_the_opencode_shape():
    assert llm._usage({"usage": {"prompt_tokens": 5, "completion_tokens": 7}}) == {
        "prompt_tokens": 5,
        "completion_tokens": 7,
    }
    assert llm._usage({"usage": None}) == {}
    assert llm._usage({}) == {}


def test_post_logs_status_and_transport_failure(project, monkeypatch, caplog):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            return Response(200, {})

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        llm._post(project, {"messages": []}, "reading")
    assert "HTTP 200 in" in caplog.text

    caplog.clear()

    class BadRequest(Client):
        def post(self, url, json, headers):
            if "response_format" in json:
                return Response(400, {"error": "unsupported response_format"})
            return Response(400, {})

    monkeypatch.setattr("rai.llm.httpx.Client", BadRequest)
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        llm._post(project, {"messages": []}, "reading")
    assert any(
        record.levelno == logging.WARNING and "HTTP 400" in record.getMessage()
        for record in caplog.records
    )

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        llm._post(project, {"messages": [], "response_format": {}}, "reading")
    assert any(
        record.levelno == logging.INFO
        and "rejected response_format" in record.getMessage()
        for record in caplog.records
    )

    caplog.clear()

    attempts: list[int] = []

    class Failing(Client):
        def post(self, url, json, headers):
            attempts.append(1)
            raise httpx.ConnectError("down")

    monkeypatch.setattr("rai.llm.httpx.Client", Failing)
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        with pytest.raises(llm.LLMError, match="Could not reach"):
            llm._post(project, {"messages": []}, "reading")
    assert len(attempts) == llm.MAX_ATTEMPTS
    assert "request failed after" in caplog.text


def test_a_read_timeout_is_not_retried(project, monkeypatch, caplog):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls: list[int] = []
    sleeps: list[float] = []

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            calls.append(1)
            raise httpx.ReadTimeout("slow")

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        with pytest.raises(llm.LLMError, match="took longer than 600 s to reply"):
            llm.chat(project, "s", "u", stage="reading")
    assert len(calls) == 1
    assert sleeps == []
    assert "not retried" in caplog.text


def test_chat_stops_when_the_next_retry_would_pass_the_deadline(
    project, monkeypatch, caplog
):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls: list[int] = []
    sleeps: list[float] = []
    clock = {"now": 0.0}

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            calls.append(1)
            return Response(429, {"error": "slow down"})

    def delay(response, attempt):
        clock["now"] = 700.0
        return 10.0

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(llm, "_retry_delay", delay)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        with pytest.raises(llm.LLMError, match="429"):
            llm.chat(project, "s", "u", stage="reading")
    assert len(calls) == 1
    assert sleeps == []
    assert "not retried, the next attempt would pass" in caplog.text


def test_chat_stops_a_network_retry_at_the_deadline(project, monkeypatch, caplog):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls: list[int] = []
    sleeps: list[float] = []
    clock = {"now": 0.0}

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            calls.append(1)
            raise httpx.ConnectError("down")

    def delay(response, attempt):
        clock["now"] = 700.0
        return 10.0

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(llm, "_retry_delay", delay)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        with pytest.raises(llm.LLMError, match="Could not reach"):
            llm.chat(project, "s", "u", stage="reading")
    assert len(calls) == 1
    assert sleeps == []
    assert "not retried, the next attempt would pass" in caplog.text


def _sequence_client(monkeypatch, responses):
    calls: list[dict] = []
    sleeps: list[float] = []

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            calls.append({"url": url, "json": json, "headers": headers})
            return responses.pop(0)

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    return calls, sleeps


def test_chat_retries_a_rate_limited_request(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls, sleeps = _sequence_client(
        monkeypatch,
        [
            Response(429, {"error": "slow down"}, {"retry-after": "0"}),
            Response(429, {"error": "slow down"}, {"retry-after": "0"}),
            opencode_reply("ok"),
        ],
    )
    assert llm.chat(project, "s", "u", stage="reading") == "ok"
    assert len(calls) == 3
    assert sleeps == [0.0, 0.0]


def test_chat_retries_a_server_error(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls, sleeps = _sequence_client(
        monkeypatch, [Response(500, {"error": "boom"}), opencode_reply("ok")]
    )
    assert llm.chat(project, "s", "u", stage="reading") == "ok"
    assert len(calls) == 2 and len(sleeps) == 1


def test_chat_gives_up_after_the_maximum_attempts(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls, sleeps = _sequence_client(
        monkeypatch,
        [Response(503, {"error": "down"}) for _ in range(llm.MAX_ATTEMPTS)],
    )
    with pytest.raises(llm.LLMError, match="503"):
        llm.chat(project, "s", "u", stage="reading")
    assert len(calls) == llm.MAX_ATTEMPTS
    assert len(sleeps) == llm.MAX_ATTEMPTS - 1


def test_chat_does_not_retry_a_non_transient_status(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls, sleeps = _sequence_client(monkeypatch, [Response(400, {"error": "bad"})])
    with pytest.raises(llm.LLMError, match="400"):
        llm.chat(project, "s", "u", stage="reading")
    assert len(calls) == 1
    assert sleeps == []


def test_map_model_calls_yields_exceptions_instead_of_raising(project):
    def work(index):
        if index == 1:
            raise RuntimeError("bad item")
        return index * 2

    outcomes = dict(llm.map_model_calls(project, work, [0, 1, 2]))
    assert outcomes[0] == 0
    assert isinstance(outcomes[1], RuntimeError)
    assert outcomes[2] == 4


def test_map_model_calls_bounds_concurrency(project):
    project.limits.unit_read_workers = 2
    started = threading.Barrier(3, timeout=0.5)
    lock = threading.Lock()
    active = peak = 0

    def work(index):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            started.wait()
        except threading.BrokenBarrierError:
            pass
        with lock:
            active -= 1
        return index

    outcomes = dict(llm.map_model_calls(project, work, range(5)))
    assert sorted(outcomes) == list(range(5))
    assert peak == 2


def test_map_model_calls_cancels_queued_work_when_stopped(project):
    project.limits.unit_read_workers = 1
    calls: list[int] = []

    def work(index):
        calls.append(index)
        time.sleep(0.05)
        return index

    results = llm.map_model_calls(project, work, range(5))
    first = next(results)
    results.close()
    assert first == (0, 0)
    assert len(calls) <= 2


def test_map_model_calls_can_cancel_pending_on_error(project, monkeypatch):
    class FakeFuture:
        def __init__(self, value=None, error=None):
            self.value = value
            self.error = error
            self.cancelled_state = False

        def result(self):
            if self.error is not None:
                raise self.error
            return self.value

        def cancel(self):
            self.cancelled_state = True
            return True

        def cancelled(self):
            return self.cancelled_state

    pools = []

    class FakePool:
        def __init__(self, max_workers):
            self.futures = []
            pools.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, func, item):
            future = (
                FakeFuture(error=RuntimeError("bad")) if item == 0 else FakeFuture(item)
            )
            self.futures.append(future)
            return future

    def fake_as_completed(futures):
        yield from futures

    monkeypatch.setattr(llm, "ThreadPoolExecutor", FakePool)
    monkeypatch.setattr(llm, "as_completed", fake_as_completed)
    outcomes = list(
        llm.map_model_calls(
            project,
            lambda item: item,
            [0, 1, 2],
            workers=2,
            cancel_pending_on_error=True,
        )
    )
    assert len(outcomes) == 1
    assert isinstance(outcomes[0][1], RuntimeError)
    assert all(future.cancelled() for future in pools[0].futures[1:])


def test_provider_key_accepts_either_environment_name(monkeypatch):
    provider = provider_for(parse_ref("opencode-go/model"))
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "fallback-key")
    assert provider.api_key() == "fallback-key"
    monkeypatch.setenv("OPENCODE_API_KEY", "primary-key")
    assert provider.api_key() == "primary-key"
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENCODE_API_KEY or OPENCODE_GO_API_KEY"):
        provider.api_key()
    # A provider with no key envs needs no key.
    assert provider_for(parse_ref("ollama/model")).api_key() == ""


def test_stage_without_a_key_fails_clearly(project, monkeypatch):
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    project.models.reading = "opencode-go/model"
    with pytest.raises(llm.LLMError, match="OPENCODE_API_KEY"):
        llm.chat(project, "s", "u", stage="reading")


def test_chat_posts_to_the_opencode_endpoint_with_its_headers(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    captured: dict = {}

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            captured.update(url=url, json=json, headers=headers)
            return opencode_reply("ok")

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    assert llm.chat(project, "s", "u", stage="reading") == "ok"
    assert captured["url"] == f"{OPENCODE_GO_BASE_URL}/openai/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["headers"]["User-Agent"] == "rai/0.1"
    assert captured["headers"]["x-opencode-session"].startswith("ses_rai_")


def test_chat_posts_to_the_console_endpoint_with_the_same_key(project, monkeypatch):
    project.models.reading = "opencode/console-model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    captured: dict = {}

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            captured.update(url=url, json=json, headers=headers)
            return opencode_reply("ok")

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    assert llm.chat(project, "s", "u", stage="reading") == "ok"
    assert captured["url"] == f"{OPENCODE_BASE_URL}/openai/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["headers"]["x-opencode-session"].startswith("ses_rai_")


def test_chat_posts_to_the_commandcode_endpoint_with_zdr(project, monkeypatch):
    project.models.reading = "commandcode/deepseek/deepseek-v4.1-flash"
    monkeypatch.setenv("COMMANDCODE_API_KEY", "test-key")
    captured: dict = {}

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            captured.update(url=url, json=json, headers=headers)
            return opencode_reply("ok")

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    assert llm.chat(project, "s", "u", stage="reading") == "ok"
    assert captured["url"] == f"{COMMANDCODE_BASE_URL}/chat/completions"
    assert captured["json"]["model"] == "deepseek/deepseek-v4.1-flash"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["headers"]["x-cmd-zdr"] == "1"
    assert "x-opencode-session" not in captured["headers"]


def test_commandcode_key_accepts_the_cmd_alias(monkeypatch):
    provider = provider_for(parse_ref("commandcode/deepseek/deepseek-v4.1-flash"))
    monkeypatch.delenv("COMMANDCODE_API_KEY", raising=False)
    monkeypatch.setenv("CMD_API_KEY", "alias-key")
    assert provider.api_key() == "alias-key"
    monkeypatch.delenv("CMD_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="COMMANDCODE_API_KEY or CMD_API_KEY"):
        provider.api_key()


def test_commandcode_key_never_uses_the_opencode_key(monkeypatch):
    # The old _OpenCodeProvider.api_key read only OPENCODE_* vars; a
    # Command Code provider must never fall back to them.
    provider = provider_for(parse_ref("commandcode/deepseek/deepseek-v4.1-flash"))
    monkeypatch.setenv("OPENCODE_API_KEY", "opencode-key")
    monkeypatch.delenv("COMMANDCODE_API_KEY", raising=False)
    monkeypatch.delenv("CMD_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="COMMANDCODE_API_KEY or CMD_API_KEY"):
        provider.api_key()


def test_commandcode_model_list_keeps_only_chat_completions_models():
    provider = CommandCodeProvider()
    data = {
        "data": [
            {
                "id": "deepseek/deepseek-v4.1-flash",
                "supported_endpoints": ["/chat/completions", "/messages"],
            },
            {"id": "claude-sonnet-4-6", "supported_endpoints": ["/messages"]},
            {"id": "no-endpoints-listed"},
            {"id": "empty-endpoints", "supported_endpoints": []},
            {"no_id": True},
        ]
    }
    assert provider._parse_models(data, "https://example.invalid/models") == {
        "deepseek/deepseek-v4.1-flash",
        "no-endpoints-listed",
    }


def test_list_models_reports_the_http_status_and_body(project, monkeypatch):
    monkeypatch.setenv("COMMANDCODE_API_KEY", "test-key")
    request = httpx.Request("GET", "https://api.commandcode.ai/provider/v1/models")
    response = httpx.Response(
        403, text='{"error": {"code": "upgrade_required"}}', request=request
    )

    captured: dict = {}

    def get(url, **kwargs):
        captured.update(url=url, headers=kwargs.get("headers"))
        response.raise_for_status()
        return response  # pragma: no cover - raise_for_status always raises

    monkeypatch.setattr("rai.providers.httpx.get", get)
    provider = provider_for(parse_ref("commandcode/some-model"))
    with pytest.raises(ProviderError, match="HTTP 403.*upgrade_required"):
        provider.list_models(project)
    assert captured["url"] == f"{COMMANDCODE_BASE_URL}/models"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["headers"]["x-cmd-zdr"] == "1"


def test_chat_posts_to_ollama_without_authorization(project, monkeypatch):
    project.models.reading = "ollama/local"
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    captured: dict = {}

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            captured.update(url=url, json=json, headers=headers)
            return opencode_reply("ok")

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    assert llm.chat(project, "s", "u", stage="reading") == "ok"
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert "Authorization" not in captured["headers"]


def test_an_unknown_internal_provider_is_a_clear_llm_error(project):
    project.models.reading = "made-up/model"
    with pytest.raises(llm.LLMError, match="unknown provider 'made-up'"):
        llm.chat(project, "s", "u", stage="reading")


def test_a_403_from_the_console_explains_free_tier_models(project, monkeypatch):
    project.models.reading = "opencode/some-free-model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            return httpx.Response(403, text="forbidden")

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    with pytest.raises(llm.LLMError, match="free-tier models only work inside"):
        llm.chat(project, "s", "u", stage="reading")


def test_zdr_predicate_needs_a_422_with_the_code():
    assert llm._is_zdr_no_providers(
        Response(422, {"error": {"code": "cmd_zdr_no_providers"}})
    )
    assert not llm._is_zdr_no_providers(Response(422, {"error": {"code": "other"}}))
    assert not llm._is_zdr_no_providers(
        Response(400, {"error": {"code": "cmd_zdr_no_providers"}})
    )


def test_a_zdr_422_is_not_treated_as_schema_rejection(project, monkeypatch, caplog):
    project.models.reading = "commandcode/deepseek/deepseek-v4.1-flash"
    monkeypatch.setenv("COMMANDCODE_API_KEY", "test-key")
    calls, _sleeps = _sequence_client(
        monkeypatch,
        [
            Response(422, {"error": {"code": "cmd_zdr_no_providers"}}),
            opencode_reply('{"ok": true}'),
        ],
    )
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        with pytest.raises(llm.LLMError, match="zero-retention \\(ZDR\\) upstream"):
            llm.chat_json(project, "s", "u", {"type": "object"}, stage="reading")
    assert "rejected response_format" not in caplog.text
    assert len(calls) == 1  # no retry without the schema
    # Behaviourally: the model has not been memoised as schema-rejecting,
    # so the next call still sends response_format.
    assert llm.chat_json(project, "s", "u", {"type": "object"}, stage="reading") == {
        "ok": True
    }
    assert "response_format" in calls[1]["json"]


@pytest.mark.parametrize(
    "code,explains_go_plan",
    [("upgrade_required", True), ("model_region_unavailable", False)],
)
def test_commandcode_403_hint_only_for_upgrade_required(
    project, monkeypatch, code, explains_go_plan
):
    project.models.reading = "commandcode/deepseek/deepseek-v4.1-flash"
    monkeypatch.setenv("COMMANDCODE_API_KEY", "test-key")
    _sequence_client(monkeypatch, [Response(403, {"error": {"code": code}})])
    with pytest.raises(llm.LLMError) as excinfo:
        llm.chat(project, "s", "u", stage="reading")
    assert ("Go plan has no Provider API access" in str(excinfo.value)) == (
        explains_go_plan
    )


def test_schema_rejection_falls_back_to_prompted_json(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    calls: list[dict] = []

    def fake_post(p, payload, stage):
        calls.append(payload)
        if "response_format" in payload:
            return Response(400, {"error": "unsupported response_format"})
        return opencode_reply('{"ok": true}')

    monkeypatch.setattr(llm, "_post", fake_post)
    result = llm.chat_json(project, "s", "u", {"type": "object"}, stage="reading")
    assert result == {"ok": True}
    assert len(calls) == 2
    assert "response_format" not in calls[1]
    assert "JSON only" in calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize("status", [400, 404, 422])
def test_a_model_that_rejects_response_format_is_remembered(
    project, monkeypatch, status
):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls: list[dict] = []

    def fake_post(p, payload, stage):
        calls.append(payload)
        if "response_format" in payload:
            return Response(status, {"error": "unsupported response_format"})
        return opencode_reply('{"ok": true}')

    monkeypatch.setattr(llm, "_post", fake_post)
    assert llm.chat(project, "s", "u", {"type": "object"}, stage="reading") == (
        '{"ok": true}'
    )
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]
    assert "JSON only" in calls[1]["messages"][-1]["content"]

    calls.clear()
    assert llm.chat(project, "s", "u", {"type": "object"}, stage="reading") == (
        '{"ok": true}'
    )
    assert len(calls) == 1
    assert "response_format" not in calls[0]
    assert "JSON only" in calls[0]["messages"][-1]["content"]


def test_unrelated_400_or_failed_retry_does_not_poison_no_schema(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    calls: list[dict] = []

    def context_err(p, payload, stage):
        calls.append(payload)
        return Response(400, {"error": "context length exceeded"})

    monkeypatch.setattr(llm, "_post", context_err)
    with pytest.raises(llm.LLMError):
        llm.chat(project, "s", "u", {"type": "object"}, stage="reading")
    assert len(calls) == 1
    assert "response_format" in calls[0]
    assert "opencode-go/model" not in llm._NO_SCHEMA

    # Even when the response mentions response_format, a failed retry must not
    # permanently disable response_format for the model.
    calls.clear()

    def failing_retry(p, payload, stage):
        calls.append(payload)
        return Response(400, {"error": "unsupported response_format"})

    monkeypatch.setattr(llm, "_post", failing_retry)
    with pytest.raises(llm.LLMError):
        llm.chat(project, "s", "u", {"type": "object"}, stage="reading")
    assert len(calls) == 2
    assert "opencode-go/model" not in llm._NO_SCHEMA


def test_chat_json_logs_retries_and_token_usage(project, monkeypatch, caplog):
    project.models.reading = "opencode-go/model"
    replies = [
        opencode_reply("not JSON"),
        Response(
            200,
            {
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "total_tokens": 150,
                },
            },
        ),
    ]
    monkeypatch.setattr(llm, "_post", lambda p, payload, stage: replies.pop(0))
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        assert llm.chat_json(
            project, "s", "u", {"type": "object"}, stage="reading"
        ) == {"ok": True}
    logged = caplog.text
    assert "attempt 1/2 returned invalid JSON" in logged
    assert "ok in" in logged and "2 attempt(s)" in logged
    assert "prompt_tokens" in logged and "total_tokens" in logged


def test_chat_json_logs_terminal_failure(project, monkeypatch, caplog):
    project.models.reading = "opencode-go/model"
    monkeypatch.setattr(
        llm, "_post", lambda p, payload, stage: opencode_reply("not JSON")
    )
    with caplog.at_level(logging.INFO, logger="rai.llm"):
        with pytest.raises(llm.LLMError, match="did not return a JSON object"):
            llm.chat_json(
                project, "s", "u", {"type": "object"}, retries=0, stage="reading"
            )
    assert "failed after" in caplog.text


def test_chat_json_retries_a_non_object_reply(project, monkeypatch):
    replies = ["[1, 2]", '{"a": 1}']
    users: list[str] = []

    def fake_chat(project, system, user, schema=None, temperature=None, *, stage=""):
        users.append(user)
        return replies.pop(0)

    monkeypatch.setattr(llm, "chat", fake_chat)
    assert llm.chat_json(project, "s", "u", {"type": "object"}, stage="reading") == {
        "a": 1
    }
    assert len(users) == 2
    assert "Reply with a single JSON object only." in users[1]


def test_chat_json_rejects_a_non_object_without_retrying(project, monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: "42")
    with pytest.raises(
        llm.LLMError, match="did not return a JSON object: expected a JSON object"
    ):
        llm.chat_json(project, "s", "u", {"type": "object"}, retries=0, stage="reading")


def test_chat_json_accepts_a_fenced_reply(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    monkeypatch.setattr(
        llm,
        "_post",
        lambda p, payload, stage: opencode_reply('```json\n{"a": 1}\n```'),
    )
    assert llm.chat_json(project, "s", "u", {"type": "object"}, stage="reading") == {
        "a": 1
    }


def test_chat_json_strips_think_tags_and_prose_around_json(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    messy = (
        "<think>Let me analyze this carefully.\n"
        '{"not": "this"}\n'
        "</think>\n"
        "Here is the structured output:\n"
        '```json\n{"a": 2, "items": ["x"]}\n```\n'
        "Hope that helps."
    )
    monkeypatch.setattr(llm, "_post", lambda p, payload, stage: opencode_reply(messy))
    assert llm.chat_json(project, "s", "u", {"type": "object"}, stage="reading") == {
        "a": 2,
        "items": ["x"],
    }

    prose_only = 'Analysis done. Result: {"ok": true, "n": 3} — finished.'
    monkeypatch.setattr(
        llm, "_post", lambda p, payload, stage: opencode_reply(prose_only)
    )
    assert llm.chat_json(project, "s", "u", {"type": "object"}, stage="reading") == {
        "ok": True,
        "n": 3,
    }


# Embedding calls have timeouts, and interactive ones are short ----------------------
def _recording_client(monkeypatch, vectors):
    timeouts: list[httpx.Timeout] = []

    class Client:
        def __init__(self, timeout=None, **kwargs):
            timeouts.append(timeout)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, headers=None):
            request = httpx.Request("POST", url)
            body = {
                "embeddings": vectors,
                "data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)],
            }
            return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr("rai.providers.httpx.Client", Client)
    return timeouts


def test_a_query_embedding_has_a_short_finite_timeout(project, monkeypatch):
    dims = project.models.embedding_dims
    timeouts = _recording_client(monkeypatch, [[1.0] * dims])
    embed.embed_query(project, "a question")
    (timeout,) = timeouts
    assert isinstance(timeout, httpx.Timeout)
    limits = (timeout.connect, timeout.read, timeout.write, timeout.pool)
    assert limits == (5, 90, 30, 5)


def test_bulk_embedding_is_patient_but_not_unlimited(project, monkeypatch):
    dims = project.models.embedding_dims
    timeouts = _recording_client(monkeypatch, [[1.0] * dims])
    embed.embed_texts(project, ["a passage"])
    embed.embed_texts(project, ["a note"], interactive=True)
    bulk, interactive = timeouts
    limits = (bulk.connect, bulk.read, bulk.write, bulk.pool)
    assert limits == (10, 600, 60, 10)
    assert (interactive.connect, interactive.read) == (5, 90)
    assert None not in (bulk.read, bulk.connect, interactive.read)


def test_a_stalled_embedding_service_fails_with_a_reason_not_silence(
    project, monkeypatch
):
    class Stalled:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            raise httpx.ReadTimeout("")

    monkeypatch.setattr("rai.providers.httpx.Client", Stalled)
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        embed.embed_query(project, "a question")


def test_quota_429_does_not_retry_sets_fatal_batch_and_hints_opencode(
    project, monkeypatch
):
    project.models.reading = "opencode/big-pickle"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls, sleeps = _sequence_client(
        monkeypatch,
        [
            Response(
                429,
                {"error": {"type": "FreeUsageLimitError", "message": "limit hit"}},
            )
        ],
    )
    with pytest.raises(llm.LLMError) as exc_info:
        llm.chat(project, "s", "u", stage="reading")
    assert len(calls) == 1
    assert sleeps == []
    assert exc_info.value.fatal_batch is True
    assert "free-tier models only work inside OpenCode" in str(exc_info.value)


def test_transient_429_still_retries_and_is_not_fatal_batch(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    calls, sleeps = _sequence_client(
        monkeypatch,
        [
            Response(429, {"error": "rate limit"}, {"retry-after": "0"})
            for _ in range(llm.MAX_ATTEMPTS)
        ],
    )
    with pytest.raises(llm.LLMError) as exc_info:
        llm.chat(project, "s", "u", stage="reading")
    assert len(calls) == llm.MAX_ATTEMPTS
    assert len(sleeps) == llm.MAX_ATTEMPTS - 1
    assert exc_info.value.fatal_batch is False


@pytest.mark.parametrize("empty_content", [None, ""])
def test_finish_reason_length_with_empty_content_raises_token_limit_error(
    project, monkeypatch, empty_content
):
    project.models.reading = "opencode-go/model"
    monkeypatch.setattr(
        llm,
        "_post",
        lambda p, payload, stage: Response(
            200,
            {
                "choices": [
                    {
                        "message": {"content": empty_content},
                        "finish_reason": "length",
                    }
                ]
            },
        ),
    )
    with pytest.raises(llm.LLMError) as exc_info:
        llm.chat(project, "s", "u", stage="reading")
    msg = str(exc_info.value)
    assert "output token limit" in msg
    assert "finish_reason='length'" in msg


def test_chat_json_surfaces_finish_reason_length_truncation(
    project, monkeypatch, caplog
):
    project.models.reading = "opencode-go/model"
    monkeypatch.setattr(
        llm,
        "_post",
        lambda p, payload, stage: Response(
            200,
            {
                "choices": [
                    {
                        "message": {"content": '{"thesis": "cut'},
                        "finish_reason": "length",
                    }
                ]
            },
        ),
    )
    with caplog.at_level(logging.WARNING, logger="rai.llm"):
        with pytest.raises(llm.LLMError) as exc_info:
            llm.chat_json(
                project, "s", "u", {"type": "object"}, retries=0, stage="reading"
            )
    assert "finish_reason='length'" in caplog.text
    assert "output token limit" in caplog.text
    msg = str(exc_info.value)
    assert "finish_reason='length'" in msg
    assert "output token limit" in msg


def test_llm_post_reuses_chat_client_instance(project, monkeypatch):
    project.models.reading = "opencode-go/model"
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    inits: list[httpx.Timeout | None] = []
    posts = 0

    class Client:
        def __init__(self, timeout=None, **kwargs):
            inits.append(timeout)

        def post(self, url, json=None, headers=None):
            nonlocal posts
            posts += 1
            return Response(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr("rai.llm.httpx.Client", Client)
    r1 = llm._post(project, {"messages": []}, "reading")
    r2 = llm._post(project, {"messages": []}, "reading")
    assert r1.status_code == 200 and r2.status_code == 200
    assert posts == 2
    assert len(inits) == 1
    assert inits[0] == llm.CHAT_TIMEOUT


def test_embed_texts_reuses_bulk_and_interactive_clients(project, monkeypatch):
    from rai.providers import EMBED_BULK_TIMEOUT, EMBED_INTERACTIVE_TIMEOUT

    dims = project.models.embedding_dims
    vectors = [[1.0] * dims]
    created: list[tuple[object, httpx.Timeout | None]] = []

    class Client:
        def __init__(self, timeout=None, **kwargs):
            created.append((self, timeout))

        def post(self, url, json=None, headers=None):
            request = httpx.Request("POST", url)
            body = {"embeddings": vectors}
            return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr("rai.providers.httpx.Client", Client)
    embed.embed_texts(project, ["bulk one"])
    embed.embed_texts(project, ["bulk two"])
    embed.embed_texts(project, ["interactive one"], interactive=True)
    embed.embed_texts(project, ["interactive two"], interactive=True)

    assert len(created) == 2
    bulk_client, bulk_timeout = created[0]
    interactive_client, interactive_timeout = created[1]
    assert bulk_client is not interactive_client
    assert bulk_timeout == EMBED_BULK_TIMEOUT
    assert interactive_timeout == EMBED_INTERACTIVE_TIMEOUT
