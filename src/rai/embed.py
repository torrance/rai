"""Embeddings through Ollama.

Ollama adds no prompt template to embedding requests, and many embedding models
expect one (Qwen's want an instruction before queries, never before documents).
The wrapping is configured as [models] query_template and document_template.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import httpx
import numpy as np

from .config import (
    EMBED_PROVIDERS,
    ConfigError,
    Project,
    ollama_host,
    parse_ref,
)

BATCH = 32


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def _fill(template: str, **values: str) -> str:
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


# Bulk work (ingest, re-embedding) is slow and the writer is waiting at a terminal, so
# it is allowed to be. Interactive calls (a search, a note index) sit inside an
# agent's tool call, so they are not: a stalled connection, for example an SSH
# tunnel whose far end has gone quiet, must fail in a minute or two rather than hold
# the call until OpenCode's execution limit. 90 s of read allows for Ollama loading a
# cold model.
BULK_TIMEOUT = httpx.Timeout(connect=10, read=600, write=60, pool=10)
INTERACTIVE_TIMEOUT = httpx.Timeout(connect=5, read=90, write=30, pool=5)


# When each embedding endpoint last failed (monotonic seconds). A dead service is
# waited on once, not once per call: for RETRY_SECONDS after a failure, interactive
# calls (a search, a note index sync inside an agent's tool call) fail at once instead
# of each waiting out its timeout. Bulk calls always try, and a success clears it.
RETRY_SECONDS = 60
_FAILED_AT: dict[str, float] = {}


def _endpoint(project: Project) -> str:
    return f"ollama:{ollama_host(project)}"


def _why(exc: Exception) -> str:
    return str(exc) or type(exc).__name__


def _ollama_request(
    project: Project, batch: list[str], interactive: bool = False
) -> list[list[float]]:
    timeout = INTERACTIVE_TIMEOUT if interactive else BULK_TIMEOUT
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                f"{ollama_host(project)}/api/embed",
                json={
                    "model": parse_ref(project.models.embedding).model,
                    "input": batch,
                },
            )
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Ollama embeddings failed: {_why(exc)}") from exc
    except ValueError as exc:
        raise RuntimeError("Ollama embeddings returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise RuntimeError("Ollama embeddings returned an unexpected response shape.")
    rows = data.get("embeddings")
    if not isinstance(rows, list):
        raise RuntimeError("Ollama embeddings returned no vector list.")
    return rows


def _embed(
    project: Project, texts: Sequence[str], interactive: bool = False
) -> np.ndarray:
    dims = project.models.embedding_dims
    ref = parse_ref(project.models.embedding, field="[models] embedding")
    if ref.provider not in EMBED_PROVIDERS:
        raise ConfigError(
            f"[models] embedding must use {' or '.join(EMBED_PROVIDERS)}; got {ref}."
        )
    if not texts:
        return np.zeros((0, dims), dtype=np.float32)
    endpoint = _endpoint(project)
    if interactive and endpoint in _FAILED_AT:
        ago = time.monotonic() - _FAILED_AT[endpoint]
        if ago < RETRY_SECONDS:
            raise RuntimeError(
                f"the embedding service failed {ago:.0f} s ago; not retried yet"
            )
    out: list[list[float]] = []
    try:
        for start in range(0, len(texts), BATCH):
            out.extend(
                _ollama_request(
                    project, list(texts[start : start + BATCH]), interactive
                )
            )
    except RuntimeError:
        _FAILED_AT[endpoint] = time.monotonic()
        raise
    _FAILED_AT.pop(endpoint, None)
    vectors = np.asarray(out, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != dims:
        got = vectors.shape[1] if vectors.ndim == 2 else "no"
        raise RuntimeError(
            f"{project.models.embedding} returned {got} dimensions; "
            f"[models] embedding_dims says {dims}. Fix embedding_dims."
        )
    return _normalise(vectors)


def embed_texts(
    project: Project, texts: Sequence[str], *, interactive: bool = False
) -> np.ndarray:
    """Embed documents (chunks, card sections). Returns unit-length rows.

    ``interactive`` is for calls made inside an agent's tool call: short timeouts.
    """
    template = project.models.document_template
    return _embed(project, [_fill(template, text=t) for t in texts], interactive)


def embed_query(project: Project, query: str) -> np.ndarray:
    m = project.models
    text = _fill(m.query_template, instruction=m.query_instruction, query=query)
    return _embed(project, [text], interactive=True)[0]
