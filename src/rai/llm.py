"""Chat calls to rai's configured stage models, with structured JSON output.

Callers name the stage, never a model directly. Providers supply the endpoint
and credentials; this module keeps the OpenAI-compatible chat payload, retries,
deadlines and JSON handling. Embeddings are handled separately by ``embed.py``.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import random
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import httpx

from .config import (
    CHAT_STAGES,
    PROMPT_DIR,
    PROMPT_VERSION,
    ModelRef,
    Project,
    parse_ref,
)
from .providers import ProviderError, provider_for

log = logging.getLogger("rai.llm")

RETRY_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 4  # 1 try + 3 retries
BACKOFF_BASE = 2.0  # seconds: 2, 4, 8 (plus jitter)
CHAT_READ_TIMEOUT = 600.0
CHAT_TIMEOUT = httpx.Timeout(CHAT_READ_TIMEOUT, connect=10)
CHAT_DEADLINE = 900.0  # seconds for one _post, all attempts included
_NO_SCHEMA: set[str] = set()
_NO_SCHEMA_LOCK = threading.Lock()
_REAL_HTTPX_CLIENT = httpx.Client
_CLIENT_LOCK = threading.Lock()
_CHAT_CLIENT_STATE: tuple[Any, Any] | None = None


def _chat_client() -> httpx.Client:
    global _CHAT_CLIENT_STATE
    with _CLIENT_LOCK:
        cls = httpx.Client
        if _CHAT_CLIENT_STATE is None or _CHAT_CLIENT_STATE[0] is not cls:
            if _CHAT_CLIENT_STATE is not None:
                old_cls, old_instance = _CHAT_CLIENT_STATE
                if old_cls is _REAL_HTTPX_CLIENT and isinstance(
                    old_instance, _REAL_HTTPX_CLIENT
                ):
                    old_instance.close()
            instance = cls(timeout=CHAT_TIMEOUT)
            _CHAT_CLIENT_STATE = (cls, instance)
            if cls is _REAL_HTTPX_CLIENT and isinstance(instance, _REAL_HTTPX_CLIENT):
                atexit.register(instance.close)
        return _CHAT_CLIENT_STATE[1]


class LLMError(RuntimeError):
    def __init__(self, message: str, *, fatal_batch: bool = False) -> None:
        super().__init__(message)
        self.fatal_batch = fatal_batch


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


# Which prompts each generated artefact is built from. Keys are the ``kind``
# the store records for notes, plus "unit" for the per-unit reading cache.
# Editing a prompt invalidates only the artefacts listed against it, so tuning
# (say) deep_read.md never forces the library to be re-read.
ARTEFACT_PROMPTS: dict[str, tuple[str, ...]] = {
    "unit": ("card_unit",),
    "card": ("card_unit", "card_combine", "card_merge"),
    # Primary sources (letters, archives, interviews, ...) are read with their
    # own unit prompt, so their cards depend on that one instead.
    "unit_primary": ("card_unit_primary",),
    "card_primary": ("card_unit_primary", "card_combine", "card_merge"),
    "project_note": ("card_relevance",),
    "corpus_map": ("corpus_map", "corpus_theme"),
    "history_digest": ("history_digest",),
}


def prompt_version(*names: str) -> str:
    """Version string for the prompts an artefact was built with.

    Combines the global PROMPT_VERSION (bump it to force everything to
    rebuild) with a hash of each named prompt file's text.
    """
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode())
        digest.update(load_prompt(name).encode("utf-8"))
    return f"{PROMPT_VERSION}:{digest.hexdigest()[:10]}"


def artefact_prompt_version(kind: str) -> str:
    """Current prompt version for a kind of generated artefact."""
    return prompt_version(*ARTEFACT_PROMPTS[kind])


def prompt_current(stored: str | None, kind: str) -> bool:
    """Whether an artefact stored with version ``stored`` is up to date.

    Bumping the global PROMPT_VERSION, or editing any prompt the artefact is built
    from, makes everything built before it stale.
    """
    return stored is not None and stored == artefact_prompt_version(kind)


def stage_ref(project: Project, stage: str) -> ModelRef:
    if stage not in CHAT_STAGES:
        raise LLMError(
            f"Unknown model stage {stage!r}; choose one of {', '.join(CHAT_STAGES)}."
        )
    return parse_ref(getattr(project.models, stage), field=f"[models] {stage}")


_SCHEMA_REJECTION_TERMS = (
    "response_format",
    "json_schema",
    "json schema",
    "structured_output",
    "structured output",
)


def _is_schema_rejection(response: httpx.Response) -> bool:
    """Whether a 400/404/422 response specifically rejected ``response_format``."""
    if response.status_code not in {400, 404, 422}:
        return False
    if _is_zdr_no_providers(response):
        return False
    body = response.text.lower()
    return any(term in body for term in _SCHEMA_REJECTION_TERMS)


def _is_zdr_no_providers(response: httpx.Response) -> bool:
    """A Command Code 422: no zero-retention upstream is available.

    Not a schema rejection, whatever the payload carried: such a response
    must not burn a model's ``response_format`` support for the process.
    """
    return response.status_code == 422 and "cmd_zdr_no_providers" in response.text


_QUOTA_OR_PLAN_LIMIT_MARKERS = (
    "freeusagelimiterror",
    "free usage limit",
    "insufficient_quota",
    "billing_hard_limit",
    "upgrade_required",
)


def _is_quota_or_plan_limit(response: httpx.Response) -> bool:
    """Whether a 429 response signals a non-retryable quota or plan limit."""
    if response.status_code != 429:
        return False
    body = response.text.lower()
    return any(marker in body for marker in _QUOTA_OR_PLAN_LIMIT_MARKERS)


def _usage(data: dict[str, Any]) -> dict[str, Any]:
    """Token counts a backend reports, if it reports any."""
    usage = data.get("usage")
    return usage if isinstance(usage, dict) else {}


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    if response is not None:
        header = response.headers.get("retry-after", "").strip()
        if header.isdigit():
            return min(float(header), 60.0)
    return BACKOFF_BASE * (2**attempt) + random.uniform(0, 1)


def _post(project: Project, payload: dict[str, Any], stage: str) -> httpx.Response:
    ref = stage_ref(project, stage)
    try:
        provider = provider_for(ref, field=f"[models] {stage}")
        url = provider.chat_url(project)
        headers = provider.headers(project, stage)
    except ProviderError as exc:
        raise LLMError(str(exc), fatal_batch=True) from exc
    deadline = time.monotonic() + CHAT_DEADLINE
    for attempt in range(MAX_ATTEMPTS):
        started = time.monotonic()
        try:
            response = _chat_client().post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            retryable = not isinstance(exc, httpx.ReadTimeout)
            if retryable:
                if attempt + 1 < MAX_ATTEMPTS:
                    delay = _retry_delay(None, attempt)
                    if time.monotonic() + delay + CHAT_READ_TIMEOUT < deadline:
                        log.warning(
                            "chat %s %s: %s; retrying in %.1fs (%d/%d)",
                            stage,
                            ref,
                            exc,
                            delay,
                            attempt + 1,
                            MAX_ATTEMPTS - 1,
                        )
                        time.sleep(delay)
                        continue
                    log.warning(
                        "chat %s %s: %s; not retried, the next attempt would pass "
                        "the %.0fs deadline for this call",
                        stage,
                        ref,
                        exc,
                        CHAT_DEADLINE,
                    )
            else:
                message = (
                    f"the {stage} model took longer than "
                    f"{CHAT_READ_TIMEOUT:.0f} s to reply; not retried"
                )
                log.warning("chat %s %s: %s", stage, ref, message)
                raise LLMError(message) from exc
            log.warning(
                "chat %s %s: request failed after %.1fs: %s",
                stage,
                ref,
                time.monotonic() - started,
                exc,
            )
            raise LLMError(
                f"Could not reach the {stage} model {ref} ({ref.provider}): {exc}"
            ) from exc
        if (
            response.status_code in RETRY_STATUSES
            and not _is_quota_or_plan_limit(response)
            and attempt + 1 < MAX_ATTEMPTS
        ):
            delay = _retry_delay(response, attempt)
            if time.monotonic() + delay + CHAT_READ_TIMEOUT < deadline:
                log.warning(
                    "chat %s %s: HTTP %s; retrying in %.1fs (%d/%d)",
                    stage,
                    ref,
                    response.status_code,
                    delay,
                    attempt + 1,
                    MAX_ATTEMPTS - 1,
                )
                time.sleep(delay)
                continue
            log.warning(
                "chat %s %s: HTTP %s; not retried, the next attempt would pass "
                "the %.0fs deadline for this call",
                stage,
                ref,
                response.status_code,
                CHAT_DEADLINE,
            )
        elapsed = time.monotonic() - started
        schema_rejected = "response_format" in payload and _is_schema_rejection(
            response
        )
        if response.status_code == 200:
            log.info("chat %s %s: HTTP 200 in %.1fs", stage, ref, elapsed)
        elif schema_rejected:
            log.info(
                "chat %s %s: HTTP %s rejected response_format in %.1fs; "
                "retrying without it",
                stage,
                ref,
                response.status_code,
                elapsed,
            )
        else:
            log.warning(
                "chat %s %s: HTTP %s in %.1fs",
                stage,
                ref,
                response.status_code,
                elapsed,
            )
        return response
    raise AssertionError("unreachable")  # pragma: no cover


def _payload(
    ref: ModelRef,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None,
    temperature: float | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": ref.model,
        "messages": messages,
        "stream": False,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "rai_reply", "schema": schema},
        }
    return payload


def _without_schema(payload: dict[str, Any]) -> dict[str, Any]:
    fallback = {k: v for k, v in payload.items() if k != "response_format"}
    messages = [dict(message) for message in fallback["messages"]]
    if "Reply with JSON only." not in messages[-1]["content"]:
        messages[-1]["content"] += "\n\nReply with JSON only."
    fallback["messages"] = messages
    return fallback


def _content(
    response: httpx.Response, ref: ModelRef, stage: str
) -> tuple[str, str | None]:
    if response.status_code != 200:
        hint = ""
        quota_limit = _is_quota_or_plan_limit(response)
        if (response.status_code == 403 or quota_limit) and ref.provider == "opencode":
            hint = (
                " OpenCode's free-tier models only work inside OpenCode; "
                "use a paid model, OpenCode Go or Ollama for rai's own stages."
            )
        elif (
            response.status_code == 403
            and ref.provider == "commandcode"
            and "upgrade_required" in response.text
        ):
            hint = (
                " Command Code's Go plan has no Provider API access; "
                "use a GOAT/Pro/Max/Team or Provider plan, or pay-as-you-go credits."
            )
        elif _is_zdr_no_providers(response):
            hint = (
                " No zero-retention (ZDR) upstream is available for this "
                "model right now; retry later or pick another "
                "commandcode/... model."
            )
        fatal = response.status_code in {400, 401, 403} or quota_limit
        raise LLMError(
            f"The {stage} model {ref} ({ref.provider}) returned "
            f"{response.status_code}: {response.text[:500]}{hint}",
            fatal_batch=fatal,
        )
    try:
        data = response.json()
    except ValueError as exc:
        raise LLMError(
            f"The {stage} model {ref} ({ref.provider}) returned invalid JSON."
        ) from exc
    if not isinstance(data, dict):
        raise LLMError(
            f"The {stage} model {ref} ({ref.provider}) returned an unexpected "
            "response shape."
        )
    usage = _usage(data)
    if usage:
        log.info("chat %s %s: usage %s", stage, ref, usage)
    choices = data.get("choices")
    choice = (
        choices[0]
        if isinstance(choices, list) and choices and isinstance(choices[0], dict)
        else {}
    )
    raw_reason = choice.get("finish_reason")
    finish_reason = raw_reason if isinstance(raw_reason, str) else None
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):  # some OpenAI-compatible servers return parts
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if finish_reason == "length" and (not isinstance(content, str) or content == ""):
        raise LLMError(
            f"The {stage} model {ref} ({ref.provider}) hit its output token limit "
            "(finish_reason='length') before completing a reply."
        )
    if not isinstance(content, str):
        raise LLMError(
            f"The {stage} model {ref} ({ref.provider}) returned no text content."
        )
    return content, finish_reason


def _chat_reply(
    project: Project,
    system: str,
    user: str,
    schema: dict[str, Any] | None = None,
    temperature: float | None = None,
    *,
    stage: str,
) -> tuple[str, str | None]:
    ref = stage_ref(project, stage)
    key = ref.base
    with _NO_SCHEMA_LOCK:
        use_schema = schema is not None and key not in _NO_SCHEMA
    payload = _payload(
        ref,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        schema if use_schema else None,
        temperature,
    )
    if schema is not None and not use_schema:
        payload = _without_schema(payload)
    response = _post(project, payload, stage)
    # Some models, including ones behind the OpenCode providers, reject
    # response_format. If one does, retry asking for JSON in the prompt, and
    # remember the model only once that retry succeeds so unrelated 4xx errors
    # never poison schema support.
    if use_schema and _is_schema_rejection(response):
        response = _post(project, _without_schema(payload), stage)
        if response.status_code == 200:
            with _NO_SCHEMA_LOCK:
                _NO_SCHEMA.add(key)
            log.info(
                "chat %s %s: model rejects response_format; asking for JSON in the "
                "prompt from now on",
                stage,
                ref,
            )
    return _content(response, ref, stage)


def chat(
    project: Project,
    system: str,
    user: str,
    schema: dict[str, Any] | None = None,
    temperature: float | None = None,
    *,
    stage: str,
) -> str:
    return _chat_reply(
        project,
        system,
        user,
        schema=schema,
        temperature=temperature,
        stage=stage,
    )[0]


_DEFAULT_CHAT = chat


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _loads(text: str) -> Any:
    cleaned = _THINK_RE.sub("", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for match in _FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch not in "{[":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned, idx)
            return value
        except json.JSONDecodeError:
            continue

    return json.loads(cleaned)


def chat_json(
    project: Project,
    system: str,
    user: str,
    schema: dict[str, Any],
    retries: int = 1,
    temperature: float | None = None,
    *,
    stage: str,
) -> dict[str, Any]:
    """Structured call; retries if the reply isn't valid JSON or isn't an object."""
    last_error: Exception | None = None
    last_finish_reason: str | None = None
    started = time.monotonic()
    for attempt in range(retries + 1):
        if chat is _DEFAULT_CHAT:
            text, finish_reason = _chat_reply(
                project,
                system,
                user,
                schema=schema,
                temperature=temperature,
                stage=stage,
            )
        else:
            # Allow tests monkeypatching llm.chat to intercept chat_json calls.
            text = chat(
                project,
                system,
                user,
                schema=schema,
                temperature=temperature,
                stage=stage,
            )
            finish_reason = None
        last_finish_reason = finish_reason
        try:
            result = _loads(text)
        except json.JSONDecodeError as exc:
            last_error = exc
            if finish_reason == "length":
                log.warning(
                    "chat_json %s: attempt %d/%d JSON reply was truncated at the "
                    "output token limit (finish_reason='length') after %.1fs",
                    stage,
                    attempt + 1,
                    retries + 1,
                    time.monotonic() - started,
                )
            else:
                log.warning(
                    "chat_json %s: attempt %d/%d returned invalid JSON after %.1fs",
                    stage,
                    attempt + 1,
                    retries + 1,
                    time.monotonic() - started,
                )
            user = (
                user
                + "\n\nYour previous reply was not valid JSON. Reply with JSON only."
            )
        else:
            if not isinstance(result, dict):
                last_error = ValueError(
                    f"expected a JSON object, got {type(result).__name__}"
                )
                log.warning(
                    "chat_json %s: attempt %d/%d returned %s, not an object "
                    "after %.1fs",
                    stage,
                    attempt + 1,
                    retries + 1,
                    type(result).__name__,
                    time.monotonic() - started,
                )
                user = user + "\n\nReply with a single JSON object only."
                continue
            log.log(
                logging.INFO if attempt else logging.DEBUG,
                "chat_json %s: ok in %.1fs after %d attempt(s)",
                stage,
                time.monotonic() - started,
                attempt + 1,
            )
            return result
    truncation_note = (
        " (output token limit truncation: finish_reason='length')"
        if last_finish_reason == "length"
        and isinstance(last_error, json.JSONDecodeError)
        else ""
    )
    log.warning(
        "chat_json %s: failed after %.1fs and %d attempt(s)%s: %s",
        stage,
        time.monotonic() - started,
        retries + 1,
        truncation_note,
        last_error,
    )
    raise LLMError(
        f"The {stage} model did not return a JSON object{truncation_note}: {last_error}"
    )


def map_model_calls(
    project: Project,
    func: Callable[[Any], Any],
    items: Iterable[Any],
    *,
    workers: int | None = None,
    cancel_pending_on_error: bool = False,
) -> Iterator[tuple[int, Any]]:
    """Run ``func(item)`` with at most ``workers`` calls at once.

    ``workers`` defaults to ``[limits] unit_read_workers``. Yields
    ``(index, result)`` or ``(index, exception)`` as each finishes. Exceptions
    from ``func`` are yielded rather than raised. With
    ``cancel_pending_on_error``, queued futures are cancelled after the first
    exception. Closing the iterator cancels queued calls; calls already running
    still finish.
    """
    items = list(items)
    if not items:
        return
    limit = workers if workers is not None else project.limits.unit_read_workers
    cancelled = False
    with ThreadPoolExecutor(max_workers=max(1, limit)) as pool:
        futures = {pool.submit(func, item): index for index, item in enumerate(items)}
        try:
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                index = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    if cancel_pending_on_error and not cancelled:
                        cancelled = True
                        for other in futures:
                            other.cancel()
                    yield index, exc
                else:
                    yield index, result
        finally:
            # A caller that stops early must not pay for queued calls.
            for future in futures:
                future.cancel()
