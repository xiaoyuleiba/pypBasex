"""Unit tests for progress mode validation and environment selection."""

import builtins
import io

import pytest

from pypbasex._progress import (
    _make_progress_reporter,
    _progress_enabled,
    _ProgressReporter,
    _TextRenderer,
    _validate_progress,
)


@pytest.mark.parametrize("value", ["auto", True, False])
def test_validate_progress_accepts_supported_values(value: object) -> None:
    """Accept the automatic setting and both Boolean values without coercion."""
    assert _validate_progress(value) == value


@pytest.mark.parametrize("value", ["always", "never", "AUTO"])
def test_validate_progress_rejects_other_strings(value: str) -> None:
    """Reject string settings other than the automatic literal with ValueError."""
    with pytest.raises(ValueError, match="progress"):
        _validate_progress(value)


@pytest.mark.parametrize("value", [None, 1, 0, object()])
def test_validate_progress_rejects_other_types(value: object) -> None:
    """Reject non-string, non-Boolean settings with TypeError."""
    with pytest.raises(TypeError, match="progress"):
        _validate_progress(value)


class _Stream:
    """Provide a stream stub with configurable terminal
    detection for automatic progress.
    """

    def __init__(self, interactive: bool) -> None:
        """Store the terminal flag used by the stream's isatty method."""
        self.interactive = interactive

    def isatty(self) -> bool:
        """Report whether this test stream should be treated as a terminal."""
        return self.interactive


def test_auto_progress_uses_terminal_interactivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that automatic progress follows the supplied stream's
    isatty result outside Jupyter.
    """
    monkeypatch.delattr(builtins, "get_ipython", raising=False)
    assert _progress_enabled("auto", stream=_Stream(True))
    assert not _progress_enabled("auto", stream=_Stream(False))


def test_auto_progress_detects_jupyter_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enable automatic progress for a simulated
    ZMQInteractiveShell on a nonterminal stream.
    """
    shell_type = type("ZMQInteractiveShell", (), {})
    monkeypatch.setattr(
        builtins,
        "get_ipython",
        lambda: shell_type(),
        raising=False,
    )
    assert _progress_enabled("auto", stream=_Stream(False))


def test_boolean_progress_overrides_interactivity() -> None:
    """Check that explicit True and False override automatic terminal detection."""
    assert _progress_enabled(True, stream=_Stream(False))
    assert not _progress_enabled(False, stream=_Stream(True))


def test_enabled_reporter_does_not_import_tqdm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the enabled reporter with all tqdm imports blocked."""
    original_import = builtins.__import__

    def guarded_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        """Fail on imports from tqdm and delegate all other
        imports to the real importer.
        """
        if name == "tqdm" or name.startswith("tqdm."):
            raise AssertionError("progress reporting imported tqdm")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    reporter = _make_progress_reporter("prepare", True, total=1)

    assert isinstance(reporter, _ProgressReporter)


class _TextStream(io.StringIO):
    """Capture progress text in memory and count flush requests."""

    def __init__(self) -> None:
        """Create an empty text buffer and initialize the flush counter."""
        super().__init__()
        self.flush_count = 0

    def flush(self) -> None:
        """Count this flush and flush the underlying in-memory stream."""
        self.flush_count += 1
        super().flush()


def test_text_renderer_replaces_line_and_flushes() -> None:
    """Check carriage-return replacement, space padding and
    flushing for successive render calls.
    """
    stream = _TextStream()
    renderer = _TextRenderer(stream=stream)

    renderer.render("long status")
    renderer.render("short")

    assert stream.getvalue() == "\rlong status\rshort      "
    assert stream.flush_count == 2


def test_text_renderer_closes_with_exactly_one_newline() -> None:
    """Verify that repeated closure appends exactly one
    trailing newline after rendering.
    """
    stream = _TextStream()
    renderer = _TextRenderer(stream=stream)
    renderer.render("status")

    renderer.close()
    renderer.close()

    assert stream.getvalue() == "\rstatus\n"
    assert stream.flush_count == 2


def test_empty_text_renderer_closes_without_output() -> None:
    """Verify that closure before rendering leaves the underlying stream empty."""
    stream = _TextStream()
    renderer = _TextRenderer(stream=stream)

    renderer.close()

    assert stream.getvalue() == ""
    assert stream.flush_count == 0


class _Clock:
    """Provide a callable clock whose reading is controlled by the test."""

    def __init__(self) -> None:
        """Initialize the fake monotonic clock to zero seconds."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current controlled time in seconds."""
        return self.now


class _Renderer:
    """Capture rendered strings and closure state for progress assertions."""

    def __init__(self) -> None:
        """Create an empty list of rendered lines and mark the renderer open."""
        self.lines: list[str] = []
        self.closed = False

    def render(self, text: str) -> None:
        """Append the supplied status text to the ordered history."""
        self.lines.append(text)

    def close(self) -> None:
        """Record that the progress context closed its output."""
        self.closed = True


def test_prepare_reporter_formats_counts_percentage_and_average_eta() -> None:
    """Compare completed-column counts, percent, elapsed time and
    average-rate ETA with expected text.
    """
    clock = _Clock()
    renderer = _Renderer()
    reporter = _ProgressReporter(
        "prepare",
        total=12,
        renderer=renderer,
        clock=clock,
        interval=3600.0,
    )

    with reporter:
        clock.now = 10.0
        reporter.advance(3)
        reporter._refresh()

    assert "prepare: 3/12 25%" in renderer.lines[-2]
    assert "elapsed 00:10" in renderer.lines[-2]
    assert "remaining 00:30" in renderer.lines[-2]
    assert renderer.lines[-1] == (
        "prepare: 12/12 100% [elapsed 00:10, remaining 00:00]"
    )
    assert renderer.closed


def test_prepare_reporter_uses_unknown_eta_before_completion() -> None:
    """Check that a fresh determinate status reports an unknown
    remaining time before any completed work.
    """
    clock = _Clock()
    renderer = _Renderer()
    reporter = _ProgressReporter(
        "prepare",
        total=4,
        renderer=renderer,
        clock=clock,
        interval=3600.0,
    )

    with reporter:
        clock.now = 2.0
        reporter._refresh()

    assert "remaining unknown" in renderer.lines[-2]


def test_prepare_reporter_rounds_percentage_to_an_integer() -> None:
    """Verify that a fractional completion ratio renders as a
    rounded integer percentage.
    """
    clock = _Clock()
    renderer = _Renderer()
    reporter = _ProgressReporter(
        "prepare",
        total=3,
        renderer=renderer,
        clock=clock,
        interval=3600.0,
    )

    with reporter:
        reporter.advance(2)
        reporter._refresh()

    assert "prepare: 2/3 67%" in renderer.lines[-2]


def test_factorize_reporter_formats_running_and_completed_text() -> None:
    """Check that an indeterminate factorization reports elapsed
    time during work and at success.
    """
    clock = _Clock()
    renderer = _Renderer()
    reporter = _ProgressReporter(
        "factorize",
        total=None,
        renderer=renderer,
        clock=clock,
        interval=3600.0,
    )

    with reporter:
        clock.now = 42.0
        reporter._refresh()

    assert renderer.lines[-2] == (
        "factorize: elapsed 00:42; remaining time cannot be estimated"
    )
    assert renderer.lines[-1] == "factorize: completed in 00:42"


def test_reporter_closes_without_completion_text_on_failure() -> None:
    """Raise inside the reporter context and check that it
    closes without a success message.
    """
    renderer = _Renderer()
    with pytest.raises(RuntimeError, match="failure"):
        with _ProgressReporter(
            "factorize",
            total=None,
            renderer=renderer,
            interval=3600.0,
        ):
            raise RuntimeError("failure")
    assert renderer.closed
    assert not any("completed in" in line for line in renderer.lines)


def test_reporter_closes_on_keyboard_interrupt() -> None:
    """Check that KeyboardInterrupt propagates after the reporter closes."""
    renderer = _Renderer()
    with pytest.raises(KeyboardInterrupt):
        with _ProgressReporter(
            "prepare",
            total=1,
            renderer=renderer,
            interval=3600.0,
        ):
            raise KeyboardInterrupt
    assert renderer.closed


def test_rendering_failure_does_not_escape_reporter() -> None:
    """Verify that failures from both render and close leave the
    numerical operation unaffected.
    """

    class _FailingRenderer:
        """Provide a renderer that raises at either lifecycle
        callback to exercise recovery.
        """

        def render(self, text: str) -> None:
            """Inject an output failure on every render attempt."""
            raise RuntimeError("render failed")

        def close(self) -> None:
            """Inject an output failure during cleanup."""
            raise RuntimeError("close failed")

    with _ProgressReporter(
        "factorize",
        total=None,
        renderer=_FailingRenderer(),
        interval=3600.0,
    ):
        pass


def test_reporter_monitor_waits_one_second() -> None:
    """Check that the background monitor passes the default
    one-second interval to the wait event.
    """

    class _StopAfterOneWait:
        """Record the monitor's timeout and simulate a stop on its first wait."""

        def __init__(self) -> None:
            """Create the list that records all requested wait intervals."""
            self.intervals: list[float] = []

        def wait(self, timeout: float) -> bool:
            """Record the timeout and return True so the monitor exits immediately."""
            self.intervals.append(timeout)
            return True

    reporter = _ProgressReporter(
        "factorize",
        total=None,
        renderer=_Renderer(),
    )
    stop = _StopAfterOneWait()
    reporter._stop = stop

    reporter._monitor()

    assert stop.intervals == [1.0]


def test_prepare_eta_counts_down_between_completion_events() -> None:
    """Advance the fake clock between progress events and verify
    that the remaining time decreases.
    """
    clock = _Clock()
    renderer = _Renderer()
    reporter = _ProgressReporter(
        "prepare",
        total=10,
        renderer=renderer,
        clock=clock,
        interval=3600.0,
    )

    with reporter:
        clock.now = 10.0
        reporter.advance(2)
        reporter._refresh()
        clock.now = 15.0
        reporter._refresh()

    assert "remaining 00:40" in renderer.lines[-3]
    assert "remaining 00:35" in renderer.lines[-2]


def test_prepare_eta_recalibrates_only_on_completion_event() -> None:
    """Verify that periodic refreshes preserve the estimated
    finish time until work advances.
    """
    clock = _Clock()
    renderer = _Renderer()
    reporter = _ProgressReporter(
        "prepare",
        total=10,
        renderer=renderer,
        clock=clock,
        interval=3600.0,
    )

    with reporter:
        clock.now = 10.0
        reporter.advance(2)
        clock.now = 30.0
        reporter.advance(2)
        reporter._refresh()

    assert "prepare: 4/10 40%" in renderer.lines[-2]
    assert "remaining 00:45" in renderer.lines[-2]


def test_transform_reporter_formats_determinate_progress() -> None:
    """Compare determinate transform progress text with expected
    count and completion fields.
    """
    clock = _Clock()
    renderer = _Renderer()
    reporter = _ProgressReporter(
        "transform",
        total=10,
        renderer=renderer,
        clock=clock,
        interval=3600.0,
    )
    with reporter:
        clock.now = 2.0
        reporter.advance(4)
        reporter._refresh()
    assert "transform: 4/10 40%" in renderer.lines[-2]
    assert renderer.lines[-1] == (
        "transform: 10/10 100% [elapsed 00:02, remaining 00:00]"
    )


def test_prepare_eta_clamps_expired_estimate_to_zero() -> None:
    """Advance beyond a projected finish time and verify that
    displayed remaining time is zero.
    """
    clock = _Clock()
    renderer = _Renderer()
    reporter = _ProgressReporter(
        "prepare",
        total=10,
        renderer=renderer,
        clock=clock,
        interval=3600.0,
    )

    with reporter:
        clock.now = 10.0
        reporter.advance(5)
        clock.now = 25.0
        reporter._refresh()

    assert "remaining 00:00" in renderer.lines[-2]
