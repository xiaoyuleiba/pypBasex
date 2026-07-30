# Progress Reporting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add default, Jupyter-friendly progress reporting to basis preparation and factorization while preserving numerical, persistence, and concurrency behavior.

**Architecture:** A focused private `_progress.py` module validates the public progress mode, selects interactive output, owns the one-second monitor thread, computes exact display text, and adapts `tqdm.auto`. `PBasexBasis.prepare()` reports completed projected columns from serial chunks or completed joblib tasks; `factorize()` wraps its expensive matrix assembly and SVD region with an elapsed-time reporter.

**Tech Stack:** Python 3.14, NumPy, SciPy, joblib, tqdm, pytest, Ruff, uv

---

## File Map

* Create `src/pypbasex/_progress.py` for progress-mode validation, environment
  selection, duration formatting, renderer adaptation, reporter lifecycle, and
  the disabled reporter.
* Create `tests/test_progress.py` for deterministic unit tests using fake clocks
  and renderers.
* Modify `src/pypbasex/basis_model.py` to add the two public `progress` keywords,
  report completed serial and parallel columns, and time factorization.
* Modify `tests/test_basis_model.py` for serial, parallel, factorization, mode
  validation, READY fast-path, failure, and numerical-equivalence integration
  tests.
* Modify `tests/test_concurrency.py` to verify one reporter for a shared
  preparation and to keep monkeypatched internal signatures compatible.
* Modify `pyproject.toml` and `uv.lock` to add the core `tqdm` dependency.
* Modify `README.md` to document default, forced, and disabled reporting and the
  silent `transform()` behavior.

### Task 1: Progress Mode Validation and Dependency

**Files:**

* Create: `src/pypbasex/_progress.py`
* Create: `tests/test_progress.py`
* Modify: `pyproject.toml`
* Modify: `uv.lock`

- [ ] **Step 1: Write failing progress-mode tests**

Create `tests/test_progress.py` with:

```python
import builtins

import pytest

from pypbasex._progress import _progress_enabled, _validate_progress


@pytest.mark.parametrize("value", ["auto", True, False])
def test_validate_progress_accepts_supported_values(value: object) -> None:
    assert _validate_progress(value) == value


@pytest.mark.parametrize("value", ["always", "never", "AUTO"])
def test_validate_progress_rejects_other_strings(value: str) -> None:
    with pytest.raises(ValueError, match="progress"):
        _validate_progress(value)


@pytest.mark.parametrize("value", [None, 1, 0, object()])
def test_validate_progress_rejects_other_types(value: object) -> None:
    with pytest.raises(TypeError, match="progress"):
        _validate_progress(value)


class _Stream:
    def __init__(self, interactive: bool) -> None:
        self.interactive = interactive

    def isatty(self) -> bool:
        return self.interactive


def test_auto_progress_uses_terminal_interactivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(builtins, "get_ipython", raising=False)
    assert _progress_enabled("auto", stream=_Stream(True))
    assert not _progress_enabled("auto", stream=_Stream(False))


def test_auto_progress_detects_jupyter_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell_type = type("ZMQInteractiveShell", (), {})
    monkeypatch.setattr(
        builtins,
        "get_ipython",
        lambda: shell_type(),
        raising=False,
    )
    assert _progress_enabled("auto", stream=_Stream(False))


def test_boolean_progress_overrides_interactivity() -> None:
    assert _progress_enabled(True, stream=_Stream(False))
    assert not _progress_enabled(False, stream=_Stream(True))
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
uv run pytest tests/test_progress.py -v
```

Expected: collection fails with `ModuleNotFoundError: No module named
'pypbasex._progress'`.

- [ ] **Step 3: Add the dependency and minimal mode implementation**

Add `"tqdm>=4.67"` to the core dependency list in `pyproject.toml`, then run:

```bash
uv lock
```

Create `src/pypbasex/_progress.py` with:

```python
"""Jupyter-friendly progress reporting for long-running public operations."""

from __future__ import annotations

import builtins
import sys
from typing import Literal, TypeAlias

ProgressSetting: TypeAlias = Literal["auto"] | bool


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
```

- [ ] **Step 4: Run focused tests and quality checks**

Run:

```bash
uv run pytest tests/test_progress.py -v
uv run ruff check src/pypbasex/_progress.py tests/test_progress.py
uv run ruff format --check src/pypbasex/_progress.py tests/test_progress.py
```

Expected: all progress-mode tests pass and both Ruff commands exit zero.

- [ ] **Step 5: Commit the mode-selection slice**

Run:

```bash
git add pyproject.toml uv.lock src/pypbasex/_progress.py tests/test_progress.py
git commit -m "feat: add progress mode selection"
```

### Task 2: Deterministic Reporter and tqdm Renderer

**Files:**

* Modify: `src/pypbasex/_progress.py`
* Modify: `tests/test_progress.py`

- [ ] **Step 1: Write failing reporter-format tests**

Append to `tests/test_progress.py`:

```python
from pypbasex._progress import _ProgressReporter


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _Renderer:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.closed = False

    def render(self, text: str) -> None:
        self.lines.append(text)

    def close(self) -> None:
        self.closed = True


def test_prepare_reporter_formats_counts_percentage_and_average_eta() -> None:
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
    class _FailingRenderer:
        def render(self, text: str) -> None:
            raise RuntimeError("render failed")

        def close(self) -> None:
            raise RuntimeError("close failed")

    with _ProgressReporter(
        "factorize",
        total=None,
        renderer=_FailingRenderer(),
        interval=3600.0,
    ):
        pass
```

- [ ] **Step 2: Run the new tests and verify RED**

Run:

```bash
uv run pytest tests/test_progress.py -v
```

Expected: import fails because `_ProgressReporter` is not defined.

- [ ] **Step 3: Implement reporter lifecycle and renderer abstraction**

Extend `src/pypbasex/_progress.py` with these imports and definitions:

```python
import threading
import time
from types import TracebackType
from typing import Callable, Protocol


class _Renderer(Protocol):
    def render(self, text: str) -> None:
        pass

    def close(self) -> None:
        pass


def _format_duration(duration: float) -> str:
    whole_seconds = max(0, int(duration))
    minutes, seconds = divmod(whole_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


class _TqdmRenderer:
    def __init__(self) -> None:
        from tqdm.auto import tqdm

        self._bar = tqdm(
            total=1,
            bar_format="{desc}",
            dynamic_ncols=True,
            leave=True,
            disable=False,
        )

    def render(self, text: str) -> None:
        self._bar.set_description_str(text, refresh=False)
        self._bar.refresh()

    def close(self) -> None:
        self._bar.close()


class _ProgressReporter:
    def __init__(
        self,
        operation: Literal["prepare", "factorize"],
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
        percentage = round(100.0 * completed / self._total)
        if completed:
            remaining = elapsed / completed * (self._total - completed)
            remaining_text = _format_duration(remaining)
        else:
            remaining_text = "unknown"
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
    operation: Literal["prepare", "factorize"],
    setting: ProgressSetting,
    *,
    total: int | None,
) -> _ProgressReporter | _NullProgressReporter:
    if not _progress_enabled(setting):
        return _NullProgressReporter()
    try:
        renderer = _TqdmRenderer()
    except Exception:
        return _NullProgressReporter()
    return _ProgressReporter(operation, total=total, renderer=renderer)
```

- [ ] **Step 4: Add a one-second monitor assertion**

Append to `tests/test_progress.py`:

```python
def test_reporter_monitor_waits_one_second() -> None:
    class _StopAfterOneWait:
        def __init__(self) -> None:
            self.intervals: list[float] = []

        def wait(self, timeout: float) -> bool:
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
```

- [ ] **Step 5: Run reporter tests and quality checks**

Run:

```bash
uv run pytest tests/test_progress.py -v
uv run ruff check src/pypbasex/_progress.py tests/test_progress.py
uv run ruff format --check src/pypbasex/_progress.py tests/test_progress.py
```

Expected: all tests pass and both Ruff commands exit zero.

- [ ] **Step 6: Commit the reporter**

Run:

```bash
git add src/pypbasex/_progress.py tests/test_progress.py
git commit -m "feat: add timed progress reporter"
```

### Task 3: Serial Preparation Progress

**Files:**

* Modify: `src/pypbasex/basis_model.py:526-731`
* Modify: `tests/test_basis_model.py:107-260`
* Modify: `tests/test_concurrency.py:1-250`

- [ ] **Step 1: Write failing serial integration tests**

Add a recording reporter and these tests to `tests/test_basis_model.py`:

```python
class _RecordingReporter:
    def __init__(self, total: int | None) -> None:
        self.total = total
        self.increments: list[int] = []
        self.entered = False
        self.exited = False

    def __enter__(self) -> _RecordingReporter:
        self.entered = True
        return self

    def __exit__(self, *args: object) -> bool:
        self.exited = True
        return False

    def advance(self, completed: int) -> None:
        self.increments.append(completed)


def test_serial_prepare_reports_every_completed_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.basis_model as basis_module

    created: list[_RecordingReporter] = []

    def recording_factory(
        operation: str,
        setting: object,
        *,
        total: int | None,
    ) -> _RecordingReporter:
        assert operation == "prepare"
        assert setting is True
        reporter = _RecordingReporter(total)
        created.append(reporter)
        return reporter

    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        recording_factory,
    )
    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0, 2],
        rmax=3,
        n_theta=4,
        radial_step=1,
    )

    basis.prepare(progress=True)

    assert len(created) == 1
    assert created[0].total == 8
    assert sum(created[0].increments) == 8
    assert created[0].entered
    assert created[0].exited


@pytest.mark.parametrize(
    ("progress", "error"),
    [
        ("always", ValueError),
        (None, TypeError),
        (1, TypeError),
    ],
)
def test_prepare_rejects_invalid_progress_before_state_change(
    progress: object,
    error: type[Exception],
) -> None:
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4)
    with pytest.raises(error, match="progress"):
        basis.prepare(progress=progress)
    assert basis._state is _BasisState.CONFIGURED


def test_ready_prepare_does_not_create_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis((10, 10), rmax=3, n_theta=4)
    basis.prepare(progress=False)
    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        lambda *args, **kwargs: pytest.fail("reporter must not be created"),
    )
    assert basis.prepare(progress=True) is basis


def test_serial_prepare_progress_preserves_projected_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.basis_model as basis_module

    config = {
        "image_shape": (10, 10),
        "legendre_orders": [0, 2],
        "rmax": 3,
        "n_theta": 4,
        "radial_step": 1,
    }
    disabled = PBasexBasis(**config).prepare(progress=False)
    with monkeypatch.context() as context:
        context.setattr(
            basis_module,
            "_make_progress_reporter",
            lambda operation, setting, *, total: _RecordingReporter(total),
        )
        enabled = PBasexBasis(**config).prepare(progress=True)

    assert disabled._projected is not None
    assert enabled._projected is not None
    for order in disabled._projected:
        np.testing.assert_array_equal(
            disabled._projected[order].toarray(),
            enabled._projected[order].toarray(),
        )


def test_prepare_failure_closes_reporter_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.basis_model as basis_module

    reporter = _RecordingReporter(8)
    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        lambda operation, setting, *, total: reporter,
    )

    def failing_projection(*args: object, **kwargs: object) -> object:
        raise RuntimeError("projection failure")

    monkeypatch.setattr(
        basis_module,
        "project_polar_block",
        failing_projection,
    )
    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0, 2],
        rmax=3,
        n_theta=4,
        radial_step=1,
    )

    with pytest.raises(RuntimeError, match="projection failure"):
        basis.prepare(progress=True)

    assert reporter.exited
    assert basis._state is _BasisState.CONFIGURED
    assert basis._projected is None
    assert basis._grid is None
```

- [ ] **Step 2: Run the serial tests and verify RED**

Run:

```bash
uv run pytest \
  tests/test_basis_model.py::test_serial_prepare_reports_every_completed_column \
  tests/test_basis_model.py::test_prepare_rejects_invalid_progress_before_state_change \
  tests/test_basis_model.py::test_ready_prepare_does_not_create_reporter -v
```

Expected: calls fail because `prepare()` does not accept `progress`.

- [ ] **Step 3: Implement public validation, leader ownership, and serial chunks**

Import the private progress helpers and setting type in
`src/pypbasex/basis_model.py`:

```python
from pypbasex._progress import (
    ProgressSetting,
    _make_progress_reporter,
    _validate_progress,
)
```

Change the serial helper signature to:

```python
def _prepare_serial(
    self,
    *,
    on_columns_completed: Callable[[int], None],
) -> tuple[dict[int, csr_array], PolarSamplingGrid | CartesianSamplingGrid]:
```

Import `Callable` from `collections.abc`. For both sampling backends, allocate
the full two-dimensional dense block, project radial centers in slices of 64,
copy each returned chunk into `dense_2d[:, start:stop]`, and call
`on_columns_completed(stop - start)` after the copy:

```python
n_centers = self.radial_centers.size
dense_2d = np.empty((n_rows, n_centers), dtype=resolved_dtype)
for start in range(0, n_centers, 64):
    stop = min(start + 64, n_centers)
    dense_chunk = project_polar_block(
        grid.radii,
        np.cos(grid.theta),
        self.radial_centers[start:stop],
        order_int,
        fwhm=self.fwhm,
        projection_step=self.projection_step,
        projection_cutoff=self.projection_cutoff,
        dtype=resolved_dtype,
    )
    dense_2d[:, start:stop] = dense_chunk.reshape(n_rows, stop - start)
    on_columns_completed(stop - start)
projected[order_int] = csr_array(dense_2d)
```

Use the same pattern with `project_cartesian_block()` and the Cartesian
`n_rows`.

Change the public signature and leader computation:

```python
def prepare(self, *, progress: ProgressSetting = "auto") -> PBasexBasis:
    resolved_progress = _validate_progress(progress)
```

Keep validation before the READY fast path. After leader election, create the
reporter only on the leader:

```python
reporter = _make_progress_reporter(
    "prepare",
    resolved_progress,
    total=self.legendre_orders.size * self.radial_centers.size,
)
try:
    with reporter:
        if self.n_jobs == 1:
            projected, grid = self._prepare_serial(
                on_columns_completed=reporter.advance,
            )
        else:
            projected, grid = self._prepare_parallel(
                on_columns_completed=reporter.advance,
            )
except BaseException as exc:
    with self._prepare_lock:
        self._state = _BasisState.CONFIGURED
        self._projected = None
        self._grid = None
        self._prepare_inflight = None
        fut.set_exception(exc)
    raise
```

Change `_prepare_parallel()` to accept the same keyword now, while leaving its
body unchanged until Task 4. This keeps the production call type-consistent:

```python
def _prepare_parallel(
    self,
    *,
    on_columns_completed: Callable[[int], None],
) -> tuple[dict[int, csr_array], PolarSamplingGrid | CartesianSamplingGrid]:
```

- [ ] **Step 4: Update existing monkeypatch signatures**

In `tests/test_basis_model.py`, change the existing failure replacement to accept
the new keyword:

```python
def failing_parallel(self_obj: object, **keywords: object) -> object:
    raise RuntimeError("simulated worker failure")
```

Any direct internal helper call must pass
`on_columns_completed=lambda completed: None`.

- [ ] **Step 5: Run focused and regression tests**

Run:

```bash
uv run pytest tests/test_progress.py tests/test_basis_model.py -v
uv run pytest tests/test_concurrency.py -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit serial preparation progress**

Run:

```bash
git add src/pypbasex/basis_model.py tests/test_basis_model.py tests/test_concurrency.py
git commit -m "feat: report serial preparation progress"
```

### Task 4: Parallel Preparation Progress

**Files:**

* Modify: `src/pypbasex/basis_model.py:297-356,575-664`
* Modify: `tests/test_basis_model.py:1728-2050`

- [ ] **Step 1: Write failing parallel completion tests**

Add to the joblib test class in `tests/test_basis_model.py`:

```python
def test_parallel_prepare_reports_completed_columns(
    self,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.basis_model as basis_module

    created: list[_RecordingReporter] = []

    def recording_factory(
        operation: str,
        setting: object,
        *,
        total: int | None,
    ) -> _RecordingReporter:
        reporter = _RecordingReporter(total)
        created.append(reporter)
        return reporter

    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        recording_factory,
    )
    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0, 2],
        rmax=3,
        n_theta=4,
        radial_step=1,
        n_jobs=2,
    )

    basis.prepare(progress=True)

    assert len(created) == 1
    assert created[0].total == 8
    assert sum(created[0].increments) == 8
    assert all(increment > 0 for increment in created[0].increments)
```

Add a direct worker assertion:

```python
def test_parallel_worker_returns_flushed_column_count(self, tmp_path) -> None:
    from pypbasex.basis_model import _parallel_worker
    from pypbasex.geometry import DetectorGeometry, polar_sampling_grid

    grid = polar_sampling_grid(DetectorGeometry.create((10, 10), rmax=3), n_theta=4)
    path = tmp_path / "columns.npy"
    target = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float64,
        shape=(16, 2),
    )
    target.flush()
    del target

    completed = _parallel_worker(
        task_order=0,
        col_start=0,
        col_stop=2,
        fpath=str(path),
        sampling="polar",
        grid=grid,
        centers=np.array([0.0, 1.0]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
        dtype=np.float64,
    )

    assert completed == 2
```

- [ ] **Step 2: Run parallel tests and verify RED**

Run:

```bash
uv run pytest \
  tests/test_basis_model.py::TestJoblibParallel::test_parallel_prepare_reports_completed_columns \
  tests/test_basis_model.py::TestJoblibParallel::test_parallel_worker_returns_flushed_column_count \
  -v
```

Expected: the reporter receives no increments and the worker returns `None`.

- [ ] **Step 3: Stream unordered worker completions**

Change `_parallel_worker()` to return `int` and add this statement after
`arr.flush()`:

```python
return col_stop - col_start
```

Construct joblib with streamed unordered results:

```python
with Parallel(
    n_jobs=self.n_jobs,
    return_as="generator_unordered",
) as parallel:
```

For each order, consume every result before loading the memmap:

```python
completed_chunks = parallel(
    delayed(_parallel_worker)(
        task_order=task_order,
        col_start=start,
        col_stop=stop,
        fpath=fpath,
        sampling=self.sampling,
        grid=grid,
        centers=self.radial_centers,
        fwhm=self.fwhm,
        projection_step=self.projection_step,
        projection_cutoff=self.projection_cutoff,
        dtype=resolved_dtype,
    )
    for task_order, start, stop in tasks
)
for completed in completed_chunks:
    on_columns_completed(completed)
```

Do not change `_build_parallel_tasks()`, canonical memmap coordinates, per-order
lifetime, or cleanup.

- [ ] **Step 4: Run parallel, equivalence, and failure tests**

Run:

```bash
uv run pytest tests/test_basis_model.py::TestJoblibParallel -v
uv run pytest \
  tests/test_basis_model.py::TestPBasexBasisPrepare::test_csr_vs_dense_numerical_equivalence \
  tests/test_concurrency.py::test_concurrent_prepare_shares_failure -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit parallel reporting**

Run:

```bash
git add src/pypbasex/basis_model.py tests/test_basis_model.py
git commit -m "feat: report parallel preparation progress"
```

### Task 5: Factorization Timer and Concurrent Reporter Ownership

**Files:**

* Modify: `src/pypbasex/basis_model.py:733-930`
* Modify: `tests/test_basis_model.py`
* Modify: `tests/test_concurrency.py`

- [ ] **Step 1: Write failing factorization integration tests**

Add to `tests/test_basis_model.py`:

```python
def test_factorize_owns_elapsed_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0],
        rmax=3,
        n_theta=4,
    ).prepare(progress=False)
    created: list[_RecordingReporter] = []

    def recording_factory(
        operation: str,
        setting: object,
        *,
        total: int | None,
    ) -> _RecordingReporter:
        assert operation == "factorize"
        assert setting is True
        assert total is None
        reporter = _RecordingReporter(total)
        created.append(reporter)
        return reporter

    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        recording_factory,
    )

    basis.factorize(progress=True)

    assert len(created) == 1
    assert created[0].entered
    assert created[0].exited
    assert created[0].increments == []


@pytest.mark.parametrize(
    ("progress", "error"),
    [
        ("always", ValueError),
        (None, TypeError),
        (1, TypeError),
    ],
)
def test_factorize_rejects_invalid_progress(
    progress: object,
    error: type[Exception],
) -> None:
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4).prepare(progress=False)
    with pytest.raises(error, match="progress"):
        basis.factorize(progress=progress)


def test_factorize_progress_preserves_model_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0],
        rmax=3,
        n_theta=4,
    ).prepare(progress=False)
    disabled = basis.factorize(progress=False)
    with monkeypatch.context() as context:
        context.setattr(
            basis_module,
            "_make_progress_reporter",
            lambda operation, setting, *, total: _RecordingReporter(total),
        )
        enabled = basis.factorize(progress=True)

    np.testing.assert_array_equal(disabled.factors.u, enabled.factors.u)
    np.testing.assert_array_equal(disabled.factors.s, enabled.factors.s)
    np.testing.assert_array_equal(disabled.factors.vh, enabled.factors.vh)


def test_factorize_failure_closes_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0],
        rmax=3,
        n_theta=4,
    ).prepare(progress=False)
    reporter = _RecordingReporter(None)
    monkeypatch.setattr(
        basis_module,
        "_make_progress_reporter",
        lambda operation, setting, *, total: reporter,
    )

    def failing_factorization(*args: object, **kwargs: object) -> object:
        raise RuntimeError("SVD failure")

    monkeypatch.setattr(
        basis_module,
        "factorize_weighted",
        failing_factorization,
    )

    with pytest.raises(RuntimeError, match="SVD failure"):
        basis.factorize(progress=True)

    assert reporter.exited
```

Add to `tests/test_concurrency.py`:

```python
def test_concurrent_prepare_creates_only_leader_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.basis_model as basis_module

    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=1)
    created: list[object] = []
    created_lock = threading.Lock()

    class Reporter:
        def __enter__(self) -> Reporter:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def advance(self, completed: int) -> None:
            return None

    def factory(*args: object, **kwargs: object) -> Reporter:
        reporter = Reporter()
        with created_lock:
            created.append(reporter)
        return reporter

    monkeypatch.setattr(basis_module, "_make_progress_reporter", factory)
    threads = [
        threading.Thread(target=basis.prepare, kwargs={"progress": True})
        for _ in range(5)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(created) == 1
```

- [ ] **Step 2: Run the integration tests and verify RED**

Run:

```bash
uv run pytest \
  tests/test_basis_model.py::test_factorize_owns_elapsed_reporter \
  tests/test_basis_model.py::test_factorize_rejects_invalid_progress \
  tests/test_concurrency.py::test_concurrent_prepare_creates_only_leader_reporter \
  -v
```

Expected: `factorize()` rejects the new keyword and concurrent preparation does
not use the reporter factory.

- [ ] **Step 3: Separate validated row selection from expensive assembly**

Change `factorize()` to accept and validate:

```python
def factorize(
    self,
    legendre_orders: Sequence[int] | None = None,
    radial_center_range: tuple[float, float] | None = None,
    fit_radius: tuple[float, float] | None = None,
    weights: NDArray[np.floating] | None = None,
    *,
    progress: ProgressSetting = "auto",
) -> PBasex:
    resolved_progress = _validate_progress(progress)
```

Keep state, interval, order, center, grid, mask, and weight validation before
reporter construction. Refactor the sampling branches so they each calculate a
one-dimensional `row_selector`, `solver_weights`, and `flat_row_mask`, but do
not load CSR orders or create dense design blocks.

For polar sampling:

```python
row_selector = row_mask_2d.ravel()
flat_row_mask = None if fit_radius is None else row_selector
```

For Cartesian sampling:

```python
valid_flat = cart_grid.valid.ravel()
row_selector = row_mask.ravel()[valid_flat]
flat_row_mask = None if fit_radius is None else row_selector
```

- [ ] **Step 4: Wrap expensive factorization work**

After validation and selector construction, create the timer:

```python
reporter = _make_progress_reporter(
    "factorize",
    resolved_progress,
    total=None,
)
with reporter:
    design_blocks = []
    for order in selected_orders:
        if self._loaded_from is not None and order not in (
            self._projected or {}
        ):
            csr = self._load_order(order)
        else:
            csr = projected_source[order]
        sub = csr[row_selector, :][:, center_mask]
        design_blocks.append(
            sub.toarray().astype(resolved_dtype, copy=False)
        )
    design = np.concatenate(design_blocks, axis=1)
    if design.shape[0] == 0 or design.shape[1] == 0:
        raise ValueError(
            "selection must retain at least one solver row and one basis column"
        )
    factors = factorize_weighted(
        design,
        solver_weights,
        dtype=resolved_dtype,
    )
    selected_order_array = np.array(selected_orders, dtype=np.int64)
    selected_order_array.setflags(write=False)
    selected_centers.setflags(write=False)
    return PBasex._create_validated(
        geometry=self.geometry,
        legendre_orders=selected_order_array,
        radial_centers=selected_centers,
        fwhm=self.fwhm,
        sampling=self.sampling,
        dtype=resolved_dtype,
        grid=grid,
        factors=factors,
        weights=solver_weights,
        row_mask=flat_row_mask,
    )
```

- [ ] **Step 5: Run factorization, concurrency, and numerical tests**

Run:

```bash
uv run pytest tests/test_basis_model.py tests/test_concurrency.py -v
uv run pytest tests/test_model.py tests/test_solver.py -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit factorization timing**

Run:

```bash
git add src/pypbasex/basis_model.py tests/test_basis_model.py tests/test_concurrency.py
git commit -m "feat: time basis factorization"
```

### Task 6: Documentation and Full Verification

**Files:**

* Modify: `README.md:33-90`
* Test: complete repository

- [ ] **Step 1: Document progress behavior**

Add a `Progress Reporting` subsection after `Optional Dependencies`:

````markdown
## Progress Reporting

`prepare()` and `factorize()` default to `progress="auto"`. They display through
`tqdm.auto` in Jupyter and interactive terminals and remain silent when output
is redirected. Pass `progress=True` to force output or `progress=False` to
disable it.

```python
basis.prepare(progress="auto")
model = basis.factorize(progress="auto")
```

Preparation reports completed projected columns, total columns, an integer
percentage, elapsed time, and an estimate based on the mean duration of completed
columns. Factorization reports elapsed time and
`remaining time cannot be estimated` because SciPy exposes SVD as one blocking
operation. `PBasex.transform()` remains silent.
````

Update the Quick Start calls to show `progress="auto"` explicitly.

- [ ] **Step 2: Run focused progress tests**

Run:

```bash
uv run pytest tests/test_progress.py tests/test_basis_model.py tests/test_concurrency.py -v
```

Expected: all tests pass.

- [ ] **Step 3: Run the complete suite**

Run:

```bash
uv run pytest
```

Expected: all tests pass with no unexpected warnings.

- [ ] **Step 4: Run lint and format checks**

Run:

```bash
uv run ruff check .
uv run ruff format --check .
```

Expected: both commands exit zero.

- [ ] **Step 5: Build distributions**

Run:

```bash
uv build
```

Expected: source and wheel distributions are created under `dist/`.

- [ ] **Step 6: Inspect the final diff**

Run:

```bash
git status --short
git diff --check
git diff --stat HEAD
```

Expected: only the planned source, test, dependency, lock, and README changes
remain; `git diff --check` emits no output.

- [ ] **Step 7: Commit documentation and final verification changes**

Run:

```bash
git add README.md
git commit -m "docs: explain progress reporting"
```
