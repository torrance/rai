"""Recompute every vector made with the embedding model, from stored text.

Nothing is re-read from Zotero, files or OpenCode: chunks, history turns and
digests keep their text in library.db and only their vectors are replaced.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .config import Project


def reembed(project: Project, say: Callable[[str], None] = print) -> dict[str, Any]:
    from .history_index import reembed_history
    from .ingest import reembed_library

    chunks = reembed_library(project, say=say)
    history = reembed_history(project)
    say(
        f"Re-embedded {history['history_turns']} history turn parts and "
        f"{history['history_digests']} digests."
    )
    say("The corpus map was built from the old vectors; `rai refresh` rebuilds it.")
    return {"chunks": chunks, **history}
