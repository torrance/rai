"""Recompute every vector made with the embedding model, from stored text.

Nothing is re-read from Zotero, files or OpenCode: chunks, history turns and
digests keep their text in library.db and only their vectors are replaced.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .config import Project
from .progress import (
    plural,
)
from .progress import (
    section as progress_section,
)
from .progress import (
    status as progress_status,
)
from .progress import (
    step as progress_step,
)


def reembed(project: Project, say: Callable[[str], None] = print) -> dict[str, Any]:
    from .history_index import reembed_history
    from .ingest import reembed_library

    chunks = reembed_library(project, say=say)
    progress_section(say, "Re-embedding conversation history...")
    progress_status(say, "embedding history turns and digests")
    history = reembed_history(project)
    if history["warnings"]:
        progress_step(
            say,
            1,
            1,
            f"history embeddings failed: {'; '.join(history['warnings'])}",
        )
    else:
        progress_step(
            say,
            1,
            1,
            f"history: {plural(history['history_turns'], 'turn part')} and "
            f"{plural(history['history_digests'], 'digest')} embedded",
        )
    say(
        f"Re-embedded {history['history_turns']} history turn parts and "
        f"{history['history_digests']} digests."
    )
    say("The corpus map was built from the old vectors; `rai refresh` rebuilds it.")
    return {"chunks": chunks, **history}
