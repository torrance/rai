"""Chat calls to the stage models, with JSON-schema structured output.

Each stage has its own model reference. Ollama uses its native ``/api/chat``
(which supports ``format`` and ``think``); OpenCode Go uses its
OpenAI-compatible endpoint. Callers name the stage, never a model directly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from typing import Any

import httpx

from .config import (
    CHAT_STAGES,
    OPENCODE_GO_API_KEY_ENVS,
    OPENCODE_GO_CHAT_URL,
    PROMPT_DIR,
    PROMPT_VERSION,
    ModelRef,
    Project,
    ollama_host,
    opencode_go_key,
    parse_ref,
)

log = logging.getLogger("rai.llm")

_OLLAMA_TOKEN_FIELDS = ("prompt_eval_count", "eval_count")
_OLLAMA_DURATION_FIELDS = (
    "total_duration",
    "load_duration",
    "prompt_eval_duration",
    "eval_duration",
)


class LLMError(RuntimeError):
    pass


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


# Which prompts each generated artefact is built from. Keys are the ``kind``
# the store records for notes, plus "unit" for the per-unit reading cache.
# Editing a prompt invalidates only the artefacts listed against it, so tuning
# (say) tend_plan.md or deep_read.md never forces the library to be re-read.
ARTEFACT_PROMPTS: dict[str, tuple[str, ...]] = {
    "unit": ("card_unit",),
    "card": ("card_unit", "card_combine", "card_merge"),
    # Primary sources (letters, archives, interviews, ...) are read with their
    # own unit prompt, so their cards depend on that one instead.
    "unit_primary": ("card_unit_primary",),
    "card_primary": ("card_unit_primary", "card_combine", "card_merge"),
    "project_note": ("card_relevance",),
    "chapter": ("chapter_note",),
    "book_map": ("manuscript_map",),
    "corpus_map": ("corpus_map", "corpus_theme"),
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


def _session_id(project: Project, stage: str) -> str:
    digest = hashlib.sha1(f"{project.root}:{stage}".encode()).hexdigest()[:16]
    return f"ses_rai_{digest}"


def _headers(project: Project, stage: str) -> dict[str, str]:
    key = opencode_go_key()
    if not key:
        raise LLMError(
            f"{' or '.join(OPENCODE_GO_API_KEY_ENVS)} is not set, but the {stage} "
            "stage uses OpenCode Go. Add it to the harness .env."
        )
    return {
        "Authorization": f"Bearer {key}",
        "User-Agent": "rai/0.1",
        "x-opencode-session": _session_id(project, stage),
    }


def _usage(data: dict[str, Any], ref: ModelRef) -> dict[str, Any]:
    """Token counts and timings a backend reports, if it reports any."""
    if ref.provider == "ollama":
        usage = {
            key: data[key] for key in _OLLAMA_TOKEN_FIELDS if data.get(key) is not None
        }
        for key in _OLLAMA_DURATION_FIELDS:
            value = data.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                usage[f"{key}_s"] = round(value / 1_000_000_000, 2)
            elif value is not None:
                usage[key] = value
        return usage
    usage = data.get("usage")
    return usage if isinstance(usage, dict) else {}


def _post(project: Project, payload: dict[str, Any], stage: str) -> httpx.Response:
    ref = stage_ref(project, stage)
    if ref.provider not in {"ollama", "opencode-go"}:
        raise LLMError(f"No chat backend for provider {ref.provider!r}.")
    started = time.monotonic()
    try:
        if ref.provider == "ollama":
            with httpx.Client(timeout=None) as client:
                response = client.post(f"{ollama_host(project)}/api/chat", json=payload)
        else:
            with httpx.Client(timeout=300) as client:
                response = client.post(
                    OPENCODE_GO_CHAT_URL,
                    json=payload,
                    headers=_headers(project, stage),
                )
    except httpx.HTTPError as exc:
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
    elapsed = time.monotonic() - started
    schema_rejected = (
        response.status_code in {400, 404, 422}
        and ref.provider == "opencode-go"
        and "response_format" in payload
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


def _payload(
    project: Project,
    ref: ModelRef,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None,
    think: bool | str,
    temperature: float | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": ref.model,
        "messages": messages,
        "stream": False,
    }
    if ref.provider == "ollama":
        payload["think"] = think
        payload["options"] = {}
        if project.models.num_ctx > 0:  # 0 = leave it to the server's own default
            payload["options"]["num_ctx"] = project.models.num_ctx
        if temperature is not None:
            payload["options"]["temperature"] = temperature
        if schema is not None:
            payload["format"] = schema
    else:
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


def _content(response: httpx.Response, ref: ModelRef, stage: str) -> str:
    if response.status_code != 200:
        raise LLMError(
            f"The {stage} model {ref} ({ref.provider}) returned "
            f"{response.status_code}: {response.text[:500]}"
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
    usage = _usage(data, ref)
    if usage:
        log.info("chat %s %s: usage %s", stage, ref, usage)
    if ref.provider == "ollama":
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
    else:
        choices = data.get("choices")
        choice = (
            choices[0]
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else {}
        )
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):  # some OpenAI-compatible servers return parts
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
    if not isinstance(content, str):
        raise LLMError(
            f"The {stage} model {ref} ({ref.provider}) returned no text content."
        )
    return content


def chat(
    project: Project,
    system: str,
    user: str,
    schema: dict[str, Any] | None = None,
    think: bool | str = True,
    temperature: float | None = None,
    *,
    stage: str,
) -> str:
    ref = stage_ref(project, stage)
    payload = _payload(
        project,
        ref,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        schema,
        think,
        temperature,
    )
    response = _post(project, payload, stage)
    # OpenCode Go's models don't all accept response_format. If one rejects it,
    # ask for JSON in the prompt instead; chat_json still validates the reply.
    if (
        response.status_code in {400, 404, 422}
        and ref.provider == "opencode-go"
        and "response_format" in payload
    ):
        response = _post(project, _without_schema(payload), stage)
    return _content(response, ref, stage)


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
    think: bool | str = True,
    retries: int = 1,
    temperature: float | None = None,
    *,
    stage: str,
) -> dict[str, Any]:
    """Structured call; retries once if the reply isn't valid JSON."""
    last_error: Exception | None = None
    started = time.monotonic()
    for attempt in range(retries + 1):
        text = chat(
            project,
            system,
            user,
            schema=schema,
            think=think,
            temperature=temperature,
            stage=stage,
        )
        try:
            result = _loads(text)
        except json.JSONDecodeError as exc:
            last_error = exc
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
            log.log(
                logging.INFO if attempt else logging.DEBUG,
                "chat_json %s: ok in %.1fs after %d attempt(s)",
                stage,
                time.monotonic() - started,
                attempt + 1,
            )
            return result
    log.warning(
        "chat_json %s: failed after %.1fs and %d attempt(s): %s",
        stage,
        time.monotonic() - started,
        retries + 1,
        last_error,
    )
    raise LLMError(f"The {stage} model did not return valid JSON: {last_error}")
