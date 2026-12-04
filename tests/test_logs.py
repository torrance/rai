"""Project log setup: rotation and quiet HTTP libraries."""

import logging
from logging.handlers import RotatingFileHandler

import pytest

from rai.logs import BACKUPS, MAX_BYTES, setup_logging


@pytest.fixture
def logging_state():
    root = logging.getLogger()
    old_handlers = root.handlers[:]
    old_level = root.level
    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    old_httpx = httpx_logger.level
    old_httpcore = httpcore_logger.level
    try:
        yield
    finally:
        for handler in root.handlers:
            if handler not in old_handlers:
                handler.close()
        root.handlers[:] = old_handlers
        root.setLevel(old_level)
        httpx_logger.setLevel(old_httpx)
        httpcore_logger.setLevel(old_httpcore)


def test_setup_logging_rotates_and_quiets_http(project, logging_state):
    root = logging.getLogger()
    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    stale = logging.NullHandler()
    root.addHandler(stale)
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


def test_log_name_can_be_overridden(project, monkeypatch, logging_state):
    monkeypatch.setenv("RAI_LOG_NAME", "hook.log")
    setup_logging(project, "rai.log")
    handler = logging.getLogger().handlers[0]
    logging.getLogger("rai.test").info("to hook")
    handler.flush()
    assert "to hook" in (project.logs_dir / "hook.log").read_text(encoding="utf-8")
    assert not (project.logs_dir / "rai.log").exists()


def test_log_name_override_ignores_empty_and_unscoped_values(
    project, monkeypatch, logging_state
):
    monkeypatch.setenv("RAI_LOG_NAME", "  ")
    setup_logging(project, "rai.log")
    assert (project.logs_dir / "rai.log").exists()

    monkeypatch.setenv("RAI_LOG_NAME", "../hook.log")
    setup_logging(project, "rai.log")
    assert (project.logs_dir / "hook.log").exists()
    assert not (project.state_dir / "hook.log").exists()

    monkeypatch.setenv("RAI_LOG_NAME", "..")
    setup_logging(project, "rai.log")
    assert (project.logs_dir / "rai.log").exists()
