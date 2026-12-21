"""Consistent terminal progress for multi-step pipeline commands.

``Progress`` prints a section heading before work starts, indents per-item
completion lines, and emits a heartbeat when a long operation is quiet. The
helper functions accept any ``say`` callback, so plain callbacks in tests and
library callers keep working without a progress reporter.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

HEARTBEAT_SECONDS = 30.0


def plural(count: int, singular: str, plural_form: str | None = None) -> str:
    word = singular if count == 1 else (plural_form or singular + "s")
    return f"{count} {word}"


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class Progress:
    """Callable progress writer with section headings and quiet heartbeats."""

    def __init__(
        self,
        write: Callable[[str], None],
        *,
        heartbeat_seconds: float = HEARTBEAT_SECONDS,
    ) -> None:
        self._write = write
        self._heartbeat_seconds = float(heartbeat_seconds)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._status = "working"
        self._stage_started = time.monotonic()
        self._last_output = time.monotonic()
        self._thread: threading.Thread | None = None
        if self._heartbeat_seconds > 0:
            self._thread = threading.Thread(
                target=self._heartbeat, name="rai-progress", daemon=True
            )
            self._thread.start()

    def __call__(self, message: str) -> None:
        with self._lock:
            self._emit(message)

    def _emit(self, message: str) -> None:
        self._write(message)
        self._last_output = time.monotonic()

    def section(self, heading: str) -> None:
        with self._lock:
            self._emit(heading)
            self._status = heading
            self._stage_started = time.monotonic()

    def item(self, message: str) -> None:
        with self._lock:
            self._emit(f"  {message}")

    def status(self, message: str) -> None:
        with self._lock:
            self._status = message

    def _heartbeat(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                now = time.monotonic()
                remaining = self._heartbeat_seconds - (now - self._last_output)
                if remaining <= 0:
                    if self._stop.is_set():
                        return
                    elapsed = format_duration(now - self._stage_started)
                    self._emit(f"  still working: {self._status} ({elapsed} elapsed)")
                    continue
            if self._stop.wait(remaining):
                return

    def close(self) -> None:
        with self._lock:
            self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def __enter__(self) -> Progress:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class Output:
    """CLI output facade that activates a heartbeat reporter around a command."""

    def __init__(self, write: Callable[[str], None]) -> None:
        self._write = write
        self._active: Progress | None = None

    @contextmanager
    def progress(self) -> Iterator[Progress]:
        if self._active is not None:
            raise RuntimeError("a progress reporter is already active")
        progress = Progress(self._write)
        self._active = progress
        try:
            yield progress
        finally:
            progress.close()
            self._active = None

    def __call__(self, message: str) -> None:
        if self._active is not None:
            self._active(message)
        else:
            self._write(message)

    def section(self, heading: str) -> None:
        if self._active is not None:
            self._active.section(heading)
        else:
            self._write(heading)

    def item(self, message: str) -> None:
        if self._active is not None:
            self._active.item(message)
        else:
            self._write(f"  {message}")

    def status(self, message: str) -> None:
        if self._active is not None:
            self._active.status(message)


def section(say: Callable[[str], None], heading: str) -> None:
    method = getattr(say, "section", None)
    if method is not None:
        method(heading)
    else:
        say(heading)


def item(say: Callable[[str], None], message: str) -> None:
    method = getattr(say, "item", None)
    if method is not None:
        method(message)
    else:
        say(f"  {message}")


def status(say: Callable[[str], None], message: str) -> None:
    method = getattr(say, "status", None)
    if method is not None:
        method(message)


def step(say: Callable[[str], None], current: int, total: int, message: str) -> None:
    item(say, f"[{current}/{total}] {message}")
