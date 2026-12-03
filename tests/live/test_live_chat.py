"""The configured OpenCode Go chat model answers structured requests."""

from __future__ import annotations

import pytest

from rai.llm import chat_json

from .conftest import need_model_key

pytestmark = pytest.mark.live


def test_structured_output_follows_the_schema(project):
    need_model_key(project, "summarising")
    schema = {
        "type": "object",
        "properties": {
            "capital": {"type": "string"},
            "population_millions": {"type": "number"},
            "rivers": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["capital", "population_millions", "rivers"],
    }
    out = chat_json(
        project,
        "Answer with JSON matching the schema.",
        "Give the capital of France, its population in millions, and two rivers.",
        schema,
        stage="summarising",
    )
    assert set(schema["required"]) <= set(out)
    assert "paris" in out["capital"].lower()
    assert isinstance(out["rivers"], list)
