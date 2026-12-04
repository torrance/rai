"""Project log setup: rotation and quiet HTTP libraries."""

import logging
from logging.handlers import RotatingFileHandler

from rai.logs import BACKUPS, MAX_BYTES, setup_logging


def test_setup_logging_rotates_and_quiets_http(project):
    root = logging.getLogger()
    old_handlers = root.handlers[:]
    old_level = root.level
    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    old_httpx = httpx_logger.level
    old_httpcore = httpcore_logger.level
    stale = logging.NullHandler()
    root.addHandler(stale)
    try:
        setup_logging(project, "test.log")
        assert len(root.handlers) == 1
        assert stale not in root.handlers
        handler = root.handlers[0]
        assert isinstance(handler, RotatingFileHandler)
        assert handler.maxBytes == MAX_BYTES
        assert handler.backupCount == BACKUPS
        assert root.level == logging.INFO
        assert httpx_logger.level == logging.WARNING
        assert httpcore_logger.level == logging.WARNING
        logging.getLogger("rai.test").info("visible")
        httpx_logger.info("hidden")
        handler.flush()
        text = (project.logs_dir / "test.log").read_text(encoding="utf-8")
        assert "visible" in text and "hidden" not in text
    finally:
        for handler in root.handlers:
            if handler not in old_handlers:
                handler.close()
        root.handlers[:] = old_handlers
        root.setLevel(old_level)
        httpx_logger.setLevel(old_httpx)
        httpcore_logger.setLevel(old_httpcore)
