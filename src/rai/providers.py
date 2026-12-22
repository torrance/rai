"""Providers for the models rai calls itself.

Rai's pipeline stages name a ``provider/model`` reference. A provider adapter
owns only the transport: where the endpoint is, which credentials and headers
it needs, how to list its models, and how to embed text. OpenAI-compatible chat
payloads, retries and JSON handling stay in ``llm.py``; batching and normalising
embeddings stay in ``embed.py``.

OpenCode's chat agents are not resolved here. Their model references belong to
OpenCode and may name any provider OpenCode can reach.
"""

from __future__ import annotations

import atexit
import difflib
import hashlib
import os
import threading
from collections.abc import Sequence
from typing import Any

import httpx

from .config import (
    ModelRef,
    Project,
    env_hint,
    ollama_host,
)

OPENCODE_API_KEY_ENVS = ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY")
OPENCODE_BASE_URL = "https://opencode.ai/inference"
OPENCODE_GO_BASE_URL = f"{OPENCODE_BASE_URL}/go"
COMMANDCODE_BASE_URL = "https://api.commandcode.ai/provider/v1"
COMMANDCODE_API_KEY_ENVS = ("COMMANDCODE_API_KEY", "CMD_API_KEY")

MODEL_LIST_TIMEOUT = httpx.Timeout(connect=10, read=15, write=10, pool=10)

# Bulk work (ingest, re-embedding) is slow and the writer is waiting at a terminal, so
# it is allowed to be. Interactive calls (a search, a note index) sit inside an
# agent's tool call, so they are not: a stalled connection, for example an SSH
# tunnel whose far end has gone quiet, must fail in a minute or two rather than hold
# the call until OpenCode's execution limit. 90 s of read allows for Ollama loading a
# cold model.
EMBED_BULK_TIMEOUT = httpx.Timeout(connect=10, read=600, write=60, pool=10)
EMBED_INTERACTIVE_TIMEOUT = httpx.Timeout(connect=5, read=90, write=30, pool=5)

_REAL_HTTPX_CLIENT = httpx.Client
_EMBED_CLIENT_LOCK = threading.Lock()
_EMBED_CLIENT_CLS: Any = None
_EMBED_CLIENTS: dict[bool, Any] = {}


def _embed_client(interactive: bool) -> httpx.Client:
    global _EMBED_CLIENT_CLS
    with _EMBED_CLIENT_LOCK:
        cls = httpx.Client
        if _EMBED_CLIENT_CLS is not cls:
            if _EMBED_CLIENT_CLS is _REAL_HTTPX_CLIENT:
                for old_client in _EMBED_CLIENTS.values():
                    if isinstance(old_client, _REAL_HTTPX_CLIENT):
                        old_client.close()
            _EMBED_CLIENTS.clear()
            _EMBED_CLIENT_CLS = cls
        if interactive not in _EMBED_CLIENTS:
            timeout = EMBED_INTERACTIVE_TIMEOUT if interactive else EMBED_BULK_TIMEOUT
            client = cls(timeout=timeout)
            _EMBED_CLIENTS[interactive] = client
            if cls is _REAL_HTTPX_CLIENT and isinstance(client, _REAL_HTTPX_CLIENT):
                atexit.register(client.close)
        return _EMBED_CLIENTS[interactive]


class ProviderError(RuntimeError):
    """A provider is unknown, unconfigured, unreachable or unusable."""


def _model_items(data: Any, label: str) -> list[Any]:
    """The item list of an OpenAI-shaped model-list body."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        items = data.get("data") or data.get("models") or []
        if isinstance(items, list):
            return items
    raise ProviderError(f"{label} returned an unexpected model list.")


class Provider:
    """One way of reaching a model provider.

    A chat provider sets ``name``, ``label``, ``supports_chat``, ``chat_url``,
    ``models_url`` and ``headers`` (plus ``key_envs`` when it needs a key), and
    implements ``_parse_models``. An embedding provider also sets
    ``supports_embed`` and implements ``embed``. The base implementations of
    unused operations raise ``ProviderError``.
    """

    name: str = ""
    label: str = ""
    supports_chat: bool = False
    # Whether rai's adapter implements embeddings. OpenCode's HTTP API exposes
    # embeddings, but that adapter is deliberately not implemented yet.
    supports_embed: bool = False
    key_envs: tuple[str, ...] = ()

    def api_key(self, project: Project | None = None) -> str:
        """The first set key in ``key_envs``; ``""`` if this provider needs none."""
        for name in self.key_envs:
            value = os.environ.get(name, "").strip()
            if value:
                return value
        if self.key_envs:
            names = " or ".join(self.key_envs)
            raise ProviderError(
                f"{names} is not set, but {self.label} is configured. "
                f"Add it to {env_hint(project)}."
            )
        return ""

    def endpoint_id(self, project: Project) -> str:
        """A stable name for outage tracking; equal hosts are one endpoint."""
        return self.name

    def chat_url(self, project: Project) -> str:
        raise ProviderError(f"{self.label} cannot be used for chat.")

    def models_url(self, project: Project) -> str:
        raise ProviderError(f"{self.label} cannot list models.")

    def headers(self, project: Project, stage: str) -> dict[str, str]:
        return {"User-Agent": "rai/0.1"}

    def list_models(self, project: Project) -> set[str]:
        url = self.models_url(project)
        # The stage string only seeds the OpenCode session header; "models" is
        # not a real stage.
        headers = self.headers(project, "models")
        try:
            response = httpx.get(url, headers=headers, timeout=MODEL_LIST_TIMEOUT)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            detail = exc.response.text[:200].strip() if exc.response is not None else ""
            suffix = f": {detail}" if detail else ""
            raise ProviderError(f"could not read {url}: HTTP {status}{suffix}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"could not read {url}: {exc}") from exc
        return self._parse_models(data, url)

    def _parse_models(self, data: Any, url: str) -> set[str]:
        raise ProviderError(f"{self.label} returned an unexpected model list.")

    def unreachable_hint(self, exc: ProviderError) -> str:
        """What `rai doctor` says when the model list cannot be read."""
        return str(exc)

    def missing_model_hint(self, stage: str, ref: ModelRef, available: set[str]) -> str:
        """What `rai doctor` says when a configured model is not in the list."""
        return (
            "check the model ID; the provider's /v1/models list shows what this "
            "key can call (`opencode models` shows what OpenCode can reach)"
        )

    def embed(
        self,
        project: Project,
        ref: ModelRef,
        texts: Sequence[str],
        *,
        interactive: bool = False,
    ) -> list[list[float]]:
        raise ProviderError(f"{self.label} cannot be used for embeddings.")


class _OpenCodeProvider(Provider):
    """Shared behaviour of OpenCode Go and OpenCode Console."""

    base_url: str = ""
    supports_chat = True
    key_envs = OPENCODE_API_KEY_ENVS

    def chat_url(self, project: Project) -> str:
        return f"{self.base_url}/openai/v1/chat/completions"

    def models_url(self, project: Project) -> str:
        return f"{self.base_url}/v1/models"

    def headers(self, project: Project, stage: str) -> dict[str, str]:
        digest = hashlib.sha1(f"{project.root}:{stage}".encode()).hexdigest()[:16]
        return {
            "Authorization": f"Bearer {self.api_key(project)}",
            "User-Agent": "rai/0.1",
            "x-opencode-session": f"ses_rai_{digest}",
        }

    def _parse_models(self, data: Any, url: str) -> set[str]:
        return {
            str(item["id"])
            for item in _model_items(data, self.label)
            if isinstance(item, dict) and item.get("id")
        }


class OpenCodeGoProvider(_OpenCodeProvider):
    name = "opencode-go"
    label = "OpenCode Go"
    base_url = OPENCODE_GO_BASE_URL


class OpenCodeConsoleProvider(_OpenCodeProvider):
    name = "opencode"
    label = "OpenCode Console"
    base_url = OPENCODE_BASE_URL


class CommandCodeProvider(Provider):
    """Command Code's subscription Provider API (chat models only).

    Only the OpenAI-compatible subset is supported: models whose catalog
    entry serves ``/chat/completions``. Claude models serve Anthropic's
    ``/messages`` only and are filtered out of the model list, so
    ``rai doctor`` flags them instead of false-greening them. Every
    request carries ``x-cmd-zdr: 1``: Command Code routes it only to
    zero-retention upstreams, and fails the request (422) rather than
    falling back when none has capacity.
    """

    name = "commandcode"
    label = "Command Code"
    supports_chat = True
    key_envs = COMMANDCODE_API_KEY_ENVS
    base_url = COMMANDCODE_BASE_URL

    def chat_url(self, project: Project) -> str:
        return f"{self.base_url}/chat/completions"

    def models_url(self, project: Project) -> str:
        return f"{self.base_url}/models"

    def headers(self, project: Project, stage: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key(project)}",
            "User-Agent": "rai/0.1",
            "x-cmd-zdr": "1",
        }

    def _parse_models(self, data: Any, url: str) -> set[str]:
        models = set()
        for item in _model_items(data, self.label):
            if not isinstance(item, dict) or not item.get("id"):
                continue
            endpoints = item.get("supported_endpoints")
            if isinstance(endpoints, list) and not any(
                str(endpoint).endswith("/chat/completions") for endpoint in endpoints
            ):
                continue
            models.add(str(item["id"]))
        return models

    def missing_model_hint(self, stage: str, ref: ModelRef, available: set[str]) -> str:
        return (
            "check the model ID and your plan's allowance; rai lists only "
            "models serving /chat/completions (Claude models serve "
            "/messages only and are not supported for rai's own stages), "
            "and the list cannot show which models your plan includes"
        )


class OllamaProvider(Provider):
    name = "ollama"
    label = "Ollama"
    supports_chat = True
    supports_embed = True

    def endpoint_id(self, project: Project) -> str:
        return f"ollama:{ollama_host(project)}"

    def chat_url(self, project: Project) -> str:
        return f"{ollama_host(project)}/v1/chat/completions"

    def models_url(self, project: Project) -> str:
        return f"{ollama_host(project)}/api/tags"

    def _parse_models(self, data: Any, url: str) -> set[str]:
        if not isinstance(data, dict):
            raise ProviderError("Ollama returned an unexpected model list.")
        rows = data.get("models")
        if not isinstance(rows, list):
            raise ProviderError("Ollama returned no model list.")
        names = {
            str(row["name"])
            for row in rows
            if isinstance(row, dict) and row.get("name")
        }
        # `ollama list` shows `llama3:latest`; `llama3` means the same model.
        return names | {
            name.removesuffix(":latest") for name in names if name.endswith(":latest")
        }

    def unreachable_hint(self, exc: ProviderError) -> str:
        return (
            "Start it, or check your port forward and [ollama] host in rai.toml"
            f"\n     {exc}"
        )

    def missing_model_hint(self, stage: str, ref: ModelRef, available: set[str]) -> str:
        fix = f"ollama pull {ref.model}"
        if available:
            fix += "\n     the server has: " + ", ".join(sorted(available))
            close = difflib.get_close_matches(ref.model, sorted(available), n=1)
            if close:
                fix += f"\n     closest: {close[0]}"
        return fix + f"\n     or fix [models] {stage} in rai.toml"

    def embed(
        self,
        project: Project,
        ref: ModelRef,
        texts: Sequence[str],
        *,
        interactive: bool = False,
    ) -> list[list[float]]:
        host = ollama_host(project)
        try:
            response = _embed_client(interactive).post(
                f"{host}/api/embed",
                json={"model": ref.model, "input": list(texts)},
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise ProviderError(str(exc) or type(exc).__name__) from exc
        except ValueError as exc:
            raise ProviderError("Ollama embeddings returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise ProviderError(
                "Ollama embeddings returned an unexpected response shape."
            )
        rows = data.get("embeddings")
        if not isinstance(rows, list):
            raise ProviderError("Ollama embeddings returned no vector list.")
        return rows


PROVIDERS: dict[str, Provider] = {
    provider.name: provider
    for provider in (
        OpenCodeGoProvider(),
        OpenCodeConsoleProvider(),
        CommandCodeProvider(),
        OllamaProvider(),
    )
}


def provider_for(ref: ModelRef, *, field: str = "model") -> Provider:
    """The adapter for ``ref.provider``, or a clear configuration error."""
    provider = PROVIDERS.get(ref.provider)
    if provider is None:
        known = ", ".join(sorted(PROVIDERS))
        raise ProviderError(
            f"{field}: unknown provider {ref.provider!r} in {ref}; "
            f"known providers: {known}"
        )
    return provider


def embedding_provider(ref: ModelRef, *, field: str = "[models] embedding") -> Provider:
    """The provider for ``ref``, which must be able to embed in rai.

    This is the one place that decides which providers may serve embeddings.
    OpenCode's inference API has an embeddings endpoint too, but rai has no
    adapter for it yet; adding one means setting ``supports_embed`` and
    implementing ``embed`` on that provider.
    """
    provider = provider_for(ref, field=field)
    if not provider.supports_embed:
        capable = ", ".join(
            sorted(p.name for p in PROVIDERS.values() if p.supports_embed)
        )
        raise ProviderError(
            f"{field} must use {capable}; rai cannot get embeddings from "
            f"{provider.label} yet."
        )
    return provider
