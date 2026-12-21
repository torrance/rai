"""Progress sections, indentation and quiet-period heartbeats."""

from __future__ import annotations

import threading
import time

import pytest

from rai.progress import Output, Progress, item, section, status, step


def test_progress_sections_and_items_are_indented():
    lines: list[str] = []
    progress = Progress(lines.append, heartbeat_seconds=0)
    try:
        progress.section("Rebuilding 2 cards...")
        progress.status("[1/2] reading units")
        progress.item("detail line")
        progress("plain output")
    finally:
        progress.close()
    assert lines == [
        "Rebuilding 2 cards...",
        "  detail line",
        "plain output",
    ]


def test_progress_step_puts_the_counter_first():
    lines: list[str] = []
    step(lines.append, 1, 4, "alpha: card built")
    assert lines == ["  [1/4] alpha: card built"]


def test_progress_heartbeat_reports_status_and_elapsed_time():
    written = threading.Event()
    lines: list[str] = []

    def write(message: str) -> None:
        lines.append(message)
        if "still working:" in message:
            written.set()

    progress = Progress(write, heartbeat_seconds=0.01)
    try:
        progress.section("Rebuilding cards...")
        progress.status("[1/5] reading units")
        assert written.wait(2.0), lines
    finally:
        progress.close()
    assert any("  still working: [1/5] reading units" in line for line in lines)
    assert any("elapsed" in line for line in lines)


def test_progress_helpers_work_with_a_plain_say_callback():
    lines: list[str] = []
    section(lines.append, "Ingesting 1 source...")
    item(lines.append, "source: indexed")
    status(lines.append, "never printed")
    assert lines == [
        "Ingesting 1 source...",
        "  source: indexed",
    ]


def test_output_progress_lifecycle_and_nested_rejection():
    lines: list[str] = []
    output = Output(lines.append)
    output("before")
    with output.progress():
        output.section("Doing work...")
        step(output, 1, 3, "work done")
        output.status("ignored status")
        with pytest.raises(RuntimeError, match="already active"):
            with output.progress():
                pass
    output("after")
    assert lines == [
        "before",
        "Doing work...",
        "  [1/3] work done",
        "after",
    ]


def test_progress_close_stops_heartbeat_thread():
    lines: list[str] = []
    progress = Progress(lines.append, heartbeat_seconds=0.01)
    progress.section("Doing work...")
    progress.close()
    count = len(lines)
    # No writes after close returns.
    time.sleep(0.03)
    assert len(lines) == count
    assert not any(
        thread.name == "rai-progress" and thread.is_alive()
        for thread in threading.enumerate()
    )
