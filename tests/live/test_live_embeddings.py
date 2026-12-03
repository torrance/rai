"""Ollama serves the embedding model the way the harness uses it."""

from __future__ import annotations

import numpy as np
import pytest

from rai.config import EMBED_STAGE, parse_ref
from rai.embed import embed_query, embed_texts

pytestmark = pytest.mark.live


def test_the_embedding_model_is_pulled(ollama, project):
    ref = parse_ref(getattr(project.models, EMBED_STAGE))
    names = {m["name"] for m in ollama.get("/api/tags").json().get("models", [])}
    assert ref.model in names, f"ollama pull {ref.model}"


def test_embeddings_have_the_right_shape_and_sense(project, ollama):
    docs = embed_texts(
        project,
        [
            "A puppy is a young dog.",
            "Corporate tax rates fell across the OECD.",
        ],
    )
    assert docs.shape == (2, project.models.embedding_dims), (
        "fix embedding_dims in config.toml"
    )
    assert np.allclose(np.linalg.norm(docs, axis=1), 1, atol=1e-3)
    query = embed_query(project, "What do we call a baby dog?")
    assert float(docs[0] @ query) > float(docs[1] @ query)
