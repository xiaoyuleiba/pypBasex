"""Jupyter-friendly progress reporting for long-running public operations."""

from __future__ import annotations

import builtins
import sys
import threading
import time
from types import TracebackType
from typing import Callable, Literal, Protocol, TypeAlias

ProgressSetting: TypeAlias = Literal["auto"] | bool
ProgressOperation: TypeAlias = Literal[
    "prepare", "factorize", "transform", "uncertainty", "project"
]


def _validate_progress(value: object) -> ProgressSetting:
    """Normalize the public progress setting.

    Return the literal ``"auto"`` or a Boolean. Raise ValueError for an unrecognized
    string and TypeError for any other input type.
    """
    if type(value) is bool:
        return value
    if isinstance(value, str):
        if value == "auto":
            return value
        raise ValueError("progress must be 'auto', True, or False")
    raise TypeError("progress must be 'auto' or a Boolean")


def _in_jupyter_kernel() -> bool:
    """Detect an active Jupyter kernel from the current IPython shell.

    Return True for a ZMQInteractiveShell. Missing or failing IPython hooks are
    treated as an inactive kernel.
    """
    get_ipython = getattr(builtins, "get_ipython", None)
    if get_ipython is None:
        return False
    try:
        shell = get_ipython()
    except Exception:
        return False
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


class _Terminal(Protocol):
    def isatty(self) -> bool: ...


def _progress_enabled(
    setting: ProgressSetting,
    *,
    stream: _Terminal | None = None,
) -> bool:
    """Resolve whether the caller requested live progress output.

    A Boolean setting is used directly. In automatic mode, enable output for
    a Jupyter kernel or when the supplied stream (stderr by default) is a terminal.
    """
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
    """Define the display interface used by the progress reporter.

    A renderer replaces its current display with each status string and finalizes
    that display when the operation exits.
    """

    def render(self, text: str) -> None:
        """Display the latest status string, replacing any previous status."""
        ...

    def close(self) -> None:
        """Finalize the display and release any resources it owns."""
        ...


def _format_duration(duration: float) -> str:
    """Format a duration in seconds as a progress estimate.

    Truncate fractional seconds and clamp negative durations to zero. Return
    MM:SS for durations under an hour and H:MM:SS otherwise.
    """
    whole_seconds = max(0, int(duration))
    minutes, seconds = divmod(whole_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


class _TextStream(Protocol):
    """Describe the writable text stream required for terminal progress.

    The renderer writes status or newline strings and flushes the stream so
    buffering does not delay updates.
    """

    def write(self, text: str) -> object:
        """Write a status string or control character to the stream."""
        ...

    def flush(self) -> object:
        """Flush buffered progress output so the latest update is visible."""
        ...


class _TextRenderer:
    """Render one replaceable progress line on a writable text stream.

    By default the stream is stderr. Shorter updates clear any text left from the
    previous update, and closing moves output to the next line.
    """

    def __init__(self, *, stream: _TextStream | None = None) -> None:
        """Initialize an empty display on the supplied stream or stderr by default."""
        self._stream = sys.stderr if stream is None else stream
        self._previous_width = 0
        self._rendered = False
        self._closed = False

    def render(self, text: str) -> None:
        """Replace the current line with ``text`` and flush the stream.

        Use a carriage return and pad to the previous line width when text shrinks.
        """
        padding = " " * max(0, self._previous_width - len(text))
        self._stream.write(f"\r{text}{padding}")
        self._stream.flush()
        self._previous_width = len(text)
        self._rendered = True

    def close(self) -> None:
        """End a displayed status line and flush the trailing newline once.

        An unused renderer emits no newline. The underlying stream stays open.
        """
        if self._closed:
            return
        self._closed = True
        if not self._rendered:
            return
        self._stream.write("\n")
        self._stream.flush()


# ── Reporter lifecycle ─────────────────────────────────────────────────────


class _ProgressReporter:
    """Track elapsed time and optional completed work for one operation.

    Use as a context manager. Call ``advance()`` with increments when the work
    total is known. A background thread refreshes the display until context exit.
    """

    def __init__(
        self,
        operation: ProgressOperation,
        *,
        total: int | None,
        renderer: _Renderer,
        clock: Callable[[], float] = time.monotonic,
        interval: float = 1.0,
    ) -> None:
        """Configure progress for ``operation`` and start with zero completed work.

        Pass ``total=None`` for elapsed-time reporting. The ``clock`` supplies
        monotonic seconds and ``interval`` sets the refresh period in seconds.
        """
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
        """Start the clock, render the initial status and launch the refresh thread.

        Return this reporter so the caller can record work from the context body.
        """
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
    ) -> Literal[False]:
        """Stop and join the refresh thread, then close the renderer.

        Report completion on normal exit. On exceptional exit, return False so the
        original exception propagates to the caller.
        """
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
        """Add a positive integer number of completed work units under the lock.

        If a total is known, update the finish estimate from the average rate so far.
        Raise ValueError for an invalid increment or cumulative count above the total.
        """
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
        """Refresh the running status at the configured interval until stopped.

        Runs on the reporter's daemon thread. The stop event interrupts the wait.
        """
        while not self._stop.wait(self._interval):
            self._refresh()

    def _refresh(self) -> None:
        """Render a running status using the current reading of the reporter clock."""
        self._safe_render(self._running_text(self._clock()))

    def _elapsed(self, now: float) -> float:
        """Return nonnegative elapsed seconds at clock reading ``now``.

        Raise RuntimeError if the reporter has not entered its context.
        """
        if self._started_at is None:
            raise RuntimeError("progress reporter has not started")
        return max(0.0, now - self._started_at)

    def _running_text(self, now: float) -> str:
        """Build a running status at clock reading ``now``.

        With a known total, include the completed count, percent and remaining-time
        estimate when available. With an unknown total, report elapsed time only.
        """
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
        """Build the final success status at clock reading ``now``.

        Include total elapsed time and, for determinate work, 100 percent completion.
        """
        elapsed = self._elapsed(now)
        if self._total is None:
            return f"{self._operation}: completed in {_format_duration(elapsed)}"
        return (
            f"{self._operation}: {self._total}/{self._total} 100% "
            f"[elapsed {_format_duration(elapsed)}, remaining 00:00]"
        )

    def _safe_render(self, text: str) -> None:
        """Send ``text`` to the renderer if output is still enabled.

        A renderer exception disables subsequent updates while computation continues.
        """
        if not self._rendering_enabled:
            return
        try:
            self._renderer.render(text)
        except Exception:
            self._rendering_enabled = False


class _NullProgressReporter:
    """Provide the progress context interface when display is disabled.

    Accept work increments without retaining counts and propagate exceptions
    from the operation.
    """

    def __enter__(self) -> _NullProgressReporter:
        """Return this reporter without starting a clock or refresh thread."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        """Return False so any exception from the enclosing operation propagates."""
        return False

    def advance(self, completed: int) -> None:
        """Accept a completed-work increment without recording or displaying it."""
        return None


def _make_progress_reporter(
    operation: ProgressOperation,
    setting: ProgressSetting,
    *,
    total: int | None,
) -> _ProgressReporter | _NullProgressReporter:
    """Create a context manager for the operation's progress setting.

    Use ``total=None`` for elapsed-time-only reporting. Enabled progress writes
    to stderr. A disabled setting returns a reporter with no output.
    """
    if not _progress_enabled(setting):
        return _NullProgressReporter()
    return _ProgressReporter(
        operation,
        total=total,
        renderer=_TextRenderer(),
    )
