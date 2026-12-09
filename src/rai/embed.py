"""Embeddings through the configured provider.

Ollama adds no prompt template to embedding requests, and many embedding models
expect one (Qwen's want an instruction before queries, never before documents).
The wrapping is configured as [models] query_template and document_template.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from .config import Project, parse_ref
from .providers import (
    EMBEDDING_PROVIDERS,
    ProviderError,
    provider_for,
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
#
# When each embedding endpoint last failed (monotonic seconds). A dead service is
# waited on once, not once per call: for RETRY_SECONDS after a failure, interactive
# calls (a search, a note index sync inside an agent's tool call) fail at once instead
# of each waiting out its timeout. Bulk calls always try, and a success clears it.
RETRY_SECONDS = 60
_FAILED_AT: dict[str, float] = {}


def _why(exc: Exception) -> str:
    return str(exc) or type(exc).__name__


def _embedding_provider(project: Project):
    try:
        ref = parse_ref(project.models.embedding, field="[models] embedding")
        provider = provider_for(ref, field="[models] embedding")
    except ProviderError as exc:
        raise RuntimeError(f"[models] embedding: {exc}") from exc
    if ref.provider not in EMBEDDING_PROVIDERS or not provider.supports_embed:
        raise RuntimeError(
            f"[models] embedding must use {' or '.join(EMBEDDING_PROVIDERS)}; "
            f"{provider.label} is not an embedding provider in rai."
        )
    return ref, provider


def _embed(
    project: Project, texts: Sequence[str], interactive: bool = False
) -> np.ndarray:
    dims = project.models.embedding_dims
    if not texts:
        return np.zeros((0, dims), dtype=np.float32)
    ref, provider = _embedding_provider(project)
    endpoint = provider.endpoint_id(project)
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
                provider.embed(
                    project,
                    ref,
                    list(texts[start : start + BATCH]),
                    interactive=interactive,
                )
            )
    except ProviderError as exc:
        _FAILED_AT[endpoint] = time.monotonic()
        raise RuntimeError(f"{provider.label} embeddings failed: {_why(exc)}") from exc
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
