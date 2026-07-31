"""Jupyter-friendly progress reporting for long-running public operations."""

from __future__ import annotations

import builtins
import sys
import threading
import time
from types import TracebackType
from typing import Callable, Literal, Protocol, TypeAlias

ProgressSetting: TypeAlias = Literal["auto"] | bool
ProgressOperation: TypeAlias = Literal["prepare", "factorize", "transform", "project"]


def _validate_progress(value: object) -> ProgressSetting:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        if value == "auto":
            return value
        raise ValueError("progress must be 'auto', True, or False")
    raise TypeError("progress must be 'auto' or a Boolean")


def _in_jupyter_kernel() -> bool:
    get_ipython = getattr(builtins, "get_ipython", None)
    if get_ipython is None:
        return False
    try:
        shell = get_ipython()
    except Exception:
        return False
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


def _progress_enabled(
    setting: ProgressSetting,
    *,
    stream: object | None = None,
) -> bool:
    if type(setting) is bool:
        return setting
    resolved_stream = sys.stderr if stream is None else stream
    try:
        interactive = bool(resolved_stream.isatty())
    except (AttributeError, OSError):
        interactive = False
    return _in_jupyter_kernel() or interactive


# ── Renderer abstraction ───────────────────────────────────────────────────


class _Renderer(Protocol):
    def render(self, text: str) -> None: ...

    def close(self) -> None: ...


def _format_duration(duration: float) -> str:
    whole_seconds = max(0, int(duration))
    minutes, seconds = divmod(whole_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


class _TextStream(Protocol):
    def write(self, text: str) -> object: ...

    def flush(self) -> object: ...


class _TextRenderer:
    def __init__(self, *, stream: _TextStream | None = None) -> None:
        self._stream = sys.stderr if stream is None else stream
        self._previous_width = 0
        self._rendered = False
        self._closed = False

    def render(self, text: str) -> None:
        padding = " " * max(0, self._previous_width - len(text))
        self._stream.write(f"\r{text}{padding}")
        self._stream.flush()
        self._previous_width = len(text)
        self._rendered = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._rendered:
            return
        self._stream.write("\n")
        self._stream.flush()


# ── Reporter lifecycle ─────────────────────────────────────────────────────


class _ProgressReporter:
    def __init__(
        self,
        operation: ProgressOperation,
        *,
        total: int | None,
        renderer: _Renderer,
        clock: Callable[[], float] = time.monotonic,
        interval: float = 1.0,
    ) -> None:
        self._operation = operation
        self._total = total
        self._renderer = renderer
        self._clock = clock
        self._interval = interval
        self._completed = 0
        self._started_at: float | None = None
        self._estimated_finished_at: float | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rendering_enabled = True

    def __enter__(self) -> _ProgressReporter:
        self._started_at = self._clock()
        self._safe_render(self._running_text(self._started_at))
        self._thread = threading.Thread(
            target=self._monitor,
            name=f"pypbasex-{self._operation}-progress",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if exc_type is None:
            if self._total is not None:
                with self._lock:
                    self._completed = self._total
            self._safe_render(self._completed_text(self._clock()))
        try:
            self._renderer.close()
        except Exception:
            pass
        return False

    def advance(self, completed: int) -> None:
        if type(completed) is not int or completed <= 0:
            raise ValueError("completed progress increment must be a positive integer")
        with self._lock:
            updated = self._completed + completed
            if self._total is not None and updated > self._total:
                raise ValueError("completed progress exceeds total")
            self._completed = updated
            if self._total is not None and self._started_at is not None:
                now = self._clock()
                elapsed = max(0.0, now - self._started_at)
                self._estimated_finished_at = now + elapsed / updated * (
                    self._total - updated
                )

    def _monitor(self) -> None:
        while not self._stop.wait(self._interval):
            self._refresh()

    def _refresh(self) -> None:
        self._safe_render(self._running_text(self._clock()))

    def _elapsed(self, now: float) -> float:
        if self._started_at is None:
            raise RuntimeError("progress reporter has not started")
        return max(0.0, now - self._started_at)

    def _running_text(self, now: float) -> str:
        elapsed = self._elapsed(now)
        if self._total is None:
            return (
                f"{self._operation}: elapsed {_format_duration(elapsed)}; "
                "remaining time cannot be estimated"
            )
        with self._lock:
            completed = self._completed
            estimated_finished_at = self._estimated_finished_at
        percentage = round(100.0 * completed / self._total)
        if estimated_finished_at is None:
            remaining_text = "unknown"
        else:
            remaining = max(0.0, estimated_finished_at - now)
            remaining_text = _format_duration(remaining)
        return (
            f"{self._operation}: {completed}/{self._total} {percentage}% "
            f"[elapsed {_format_duration(elapsed)}, remaining {remaining_text}]"
        )

    def _completed_text(self, now: float) -> str:
        elapsed = self._elapsed(now)
        if self._total is None:
            return f"{self._operation}: completed in {_format_duration(elapsed)}"
        return (
            f"{self._operation}: {self._total}/{self._total} 100% "
            f"[elapsed {_format_duration(elapsed)}, remaining 00:00]"
        )

    def _safe_render(self, text: str) -> None:
        if not self._rendering_enabled:
            return
        try:
            self._renderer.render(text)
        except Exception:
            self._rendering_enabled = False


class _NullProgressReporter:
    def __enter__(self) -> _NullProgressReporter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        return False

    def advance(self, completed: int) -> None:
        return None


def _make_progress_reporter(
    operation: ProgressOperation,
    setting: ProgressSetting,
    *,
    total: int | None,
) -> _ProgressReporter | _NullProgressReporter:
    if not _progress_enabled(setting):
        return _NullProgressReporter()
    return _ProgressReporter(
        operation,
        total=total,
        renderer=_TextRenderer(),
    )
