"""Project log files: rotate them and keep HTTP client chatter out."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import Project

MAX_BYTES = 5_000_000
BACKUPS = 3


def setup_logging(project: Project, name: str) -> None:
    override = os.environ.get("RAI_LOG_NAME", "").strip()
    safe = Path(override).name if override else ""
    if safe and safe != "..":
        name = safe
    project.logs_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        project.logs_dir / name,
        maxBytes=MAX_BYTES,
        backupCount=BACKUPS,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    )
    root = logging.getLogger()
    for old in root.handlers[:]:
        root.removeHandler(old)
        if isinstance(old, RotatingFileHandler):
            old.close()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
