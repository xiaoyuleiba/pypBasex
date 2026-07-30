# Plain-Text Progress Reporting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace tqdm with an in-place standard-library text renderer and make preparation ETA count down between completed joblib tasks instead of increasing.

**Architecture:** Keep the existing `_ProgressReporter` lifecycle, monitor thread, completed-column lock, and public `progress` API. Replace `_TqdmRenderer` with a small renderer that writes carriage-returned text to a captured stream. Recompute an absolute estimated completion time only inside `advance()`, then derive a non-increasing remaining duration from that fixed timestamp during periodic refreshes.

**Tech Stack:** Python 3.14, `threading`, `sys.stderr`, pytest, uv, Ruff

---

## File Structure

* Modify `src/pypbasex/_progress.py`: own plain-text rendering, reporter timing,
  and ETA state.
* Modify `tests/test_progress.py`: verify renderer output, absence of tqdm
  imports, and event-driven ETA recalibration.
* Modify `tests/test_package.py`: guard the reduced core dependency surface.
* Modify `pyproject.toml`: remove the core tqdm dependency.
* Modify `uv.lock`: regenerate the lock after removing tqdm.
* Modify `README.md`: document plain-text progress without notebook widget
  dependencies.

The historical design in
`docs/superpowers/specs/2026-07-30-progress-reporting-design.md` remains unchanged.
The approved superseding design is
`docs/superpowers/specs/2026-07-30-plain-text-progress-design.md`.

### Task 1: Replace tqdm with an in-place text renderer

**Files:**

* Modify: `tests/test_progress.py`
* Modify: `src/pypbasex/_progress.py`

- [ ] **Step 1: Replace the tqdm-warning regression test with a failing no-import test**

Remove the `subprocess` and `sys` imports and
`test_tqdm_renderer_silences_missing_iprogress_warning`. Import
`_make_progress_reporter` beside the existing private helpers, then add:

```python
def test_enabled_reporter_does_not_import_tqdm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def guarded_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "tqdm" or name.startswith("tqdm."):
            raise AssertionError("progress reporting imported tqdm")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    reporter = _make_progress_reporter("prepare", True, total=1)

    assert isinstance(reporter, _ProgressReporter)
```

- [ ] **Step 2: Run the no-import test and verify RED**

Run:

```text
uv run pytest tests/test_progress.py::test_enabled_reporter_does_not_import_tqdm -v
```

Expected: FAIL because `_TqdmRenderer` attempts to import `tqdm.std`; the factory
catches the resulting assertion and returns `_NullProgressReporter`.

- [ ] **Step 3: Implement the minimal text renderer**

In `src/pypbasex/_progress.py`, remove `import warnings`. Add this stream protocol
beside `_Renderer`:

```python
class _TextStream(Protocol):
    def write(self, text: str) -> object: ...

    def flush(self) -> object: ...
```

Replace `_TqdmRenderer` with:

```python
class _TextRenderer:
    def __init__(self, *, stream: _TextStream | None = None) -> None:
        self._stream = sys.stderr if stream is None else stream

    def render(self, text: str) -> None:
        self._stream.write(f"\r{text}")
        self._stream.flush()

    def close(self) -> None:
        self._stream.write("\n")
        self._stream.flush()
```

Change `_make_progress_reporter()` to construct `_TextRenderer()` directly:

```python
    if not _progress_enabled(setting):
        return _NullProgressReporter()
    return _ProgressReporter(
        operation,
        total=total,
        renderer=_TextRenderer(),
    )
```

- [ ] **Step 4: Run the no-import test and verify GREEN**

Run:

```text
uv run pytest tests/test_progress.py::test_enabled_reporter_does_not_import_tqdm -v
```

Expected: PASS.

- [ ] **Step 5: Add failing renderer behavior tests**

Import `io` and `_TextRenderer`, then add:

```python
class _TextStream(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.flush_count = 0

    def flush(self) -> None:
        self.flush_count += 1
        super().flush()


def test_text_renderer_replaces_line_and_flushes() -> None:
    stream = _TextStream()
    renderer = _TextRenderer(stream=stream)

    renderer.render("long status")
    renderer.render("short")

    assert stream.getvalue() == "\rlong status\rshort      "
    assert stream.flush_count == 2


def test_text_renderer_closes_with_exactly_one_newline() -> None:
    stream = _TextStream()
    renderer = _TextRenderer(stream=stream)
    renderer.render("status")

    renderer.close()
    renderer.close()

    assert stream.getvalue() == "\rstatus\n"
    assert stream.flush_count == 2


def test_empty_text_renderer_closes_without_output() -> None:
    stream = _TextStream()
    renderer = _TextRenderer(stream=stream)

    renderer.close()

    assert stream.getvalue() == ""
    assert stream.flush_count == 0
```

- [ ] **Step 6: Verify renderer tests fail for the intended missing behavior**

Run:

```text
uv run pytest \
  tests/test_progress.py::test_text_renderer_replaces_line_and_flushes \
  tests/test_progress.py::test_text_renderer_closes_with_exactly_one_newline \
  tests/test_progress.py::test_empty_text_renderer_closes_without_output -v
```

Expected: all three fail for the intended missing behavior. The replacement test
lacks right padding, repeated `close()` writes two newlines, and closing an empty
renderer writes a newline.

- [ ] **Step 7: Complete the renderer and verify GREEN**

Replace the minimal renderer with:

```python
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
```

Run:

```text
uv run pytest tests/test_progress.py -v
```

Expected: all progress tests pass.

- [ ] **Step 8: Commit the renderer change**

```text
git add src/pypbasex/_progress.py tests/test_progress.py
git commit -m "refactor: replace tqdm progress renderer"
```

### Task 2: Make ETA event-driven and monotonic between completions

**Files:**

* Modify: `tests/test_progress.py`
* Modify: `src/pypbasex/_progress.py`

- [ ] **Step 1: Add failing ETA countdown tests**

Add:

```python
def test_prepare_eta_counts_down_between_completion_events() -> None:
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


def test_prepare_eta_clamps_expired_estimate_to_zero() -> None:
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
```

- [ ] **Step 2: Run the ETA tests and verify RED**

Run:

```text
uv run pytest \
  tests/test_progress.py::test_prepare_eta_counts_down_between_completion_events \
  tests/test_progress.py::test_prepare_eta_recalibrates_only_on_completion_event \
  tests/test_progress.py::test_prepare_eta_clamps_expired_estimate_to_zero -v
```

Expected: the countdown test reports `remaining 01:00` at 15 seconds under the
old refresh-driven formula, and the expired estimate test reports a positive,
increasing duration.

- [ ] **Step 3: Store and update an absolute estimated completion timestamp**

In `_ProgressReporter.__init__()`, add:

```python
        self._estimated_finished_at: float | None = None
```

Replace `advance()` with:

```python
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
                self._estimated_finished_at = (
                    now + elapsed / updated * (self._total - updated)
                )
```

In `_running_text()`, take one consistent snapshot:

```python
        with self._lock:
            completed = self._completed
            estimated_finished_at = self._estimated_finished_at
```

Replace the existing remaining-duration formula with:

```python
        if estimated_finished_at is None:
            remaining_text = "unknown"
        else:
            remaining = max(0.0, estimated_finished_at - now)
            remaining_text = _format_duration(remaining)
```

- [ ] **Step 4: Run ETA tests and verify GREEN**

Run:

```text
uv run pytest \
  tests/test_progress.py::test_prepare_eta_counts_down_between_completion_events \
  tests/test_progress.py::test_prepare_eta_recalibrates_only_on_completion_event \
  tests/test_progress.py::test_prepare_eta_clamps_expired_estimate_to_zero -v
```

Expected: all three tests pass.

- [ ] **Step 5: Run all focused progress and integration tests**

Run:

```text
uv run pytest tests/test_progress.py tests/test_basis_model.py tests/test_concurrency.py -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit the ETA change**

```text
git add src/pypbasex/_progress.py tests/test_progress.py
git commit -m "fix: make preparation ETA event-driven"
```

### Task 3: Remove tqdm from packaging and documentation

**Files:**

* Modify: `tests/test_package.py`
* Modify: `pyproject.toml`
* Modify: `uv.lock`
* Modify: `README.md`

- [ ] **Step 1: Add a failing package dependency assertion**

Add to `tests/test_package.py`:

```python
def test_core_dependencies_do_not_include_tqdm() -> None:
    pyproject = Path("pyproject.toml").read_text()

    assert '"tqdm' not in pyproject
```

If `Path` is not already imported, add:

```python
from pathlib import Path
```

- [ ] **Step 2: Run the dependency assertion and verify RED**

Run:

```text
uv run pytest tests/test_package.py::test_core_dependencies_do_not_include_tqdm -v
```

Expected: FAIL because `pyproject.toml` contains `"tqdm>=4.67"`.

- [ ] **Step 3: Remove tqdm and regenerate the lock**

Delete the tqdm dependency line from `pyproject.toml`, then run:

```text
uv lock
```

Verify:

```text
rg -n "tqdm" pyproject.toml uv.lock
```

Expected: `rg` exits with status 1 and prints no matches.

- [ ] **Step 4: Update the README progress description**

Replace the first paragraph under `## Progress Reporting` with:

```markdown
`prepare()` and `factorize()` default to `progress="auto"`. They update one
plain-text status line in Jupyter and interactive terminals and remain silent
when output is redirected. Pass `progress=True` to force output or
`progress=False` to disable it. Progress reporting uses the Python standard
library and does not require a notebook widget package.
```

- [ ] **Step 5: Run dependency and package tests**

Run:

```text
uv run pytest tests/test_package.py tests/test_progress.py -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit packaging and documentation**

```text
git add pyproject.toml uv.lock README.md tests/test_package.py
git commit -m "chore: remove tqdm dependency"
```

### Task 4: Complete verification

**Files:**

* Verify all modified files

- [ ] **Step 1: Check for stale runtime and documentation references**

Run:

```text
rg -n "tqdm|ipywidgets|IProgress" \
  src tests README.md pyproject.toml uv.lock
```

Expected: no matches. Historical design and plan records are excluded
intentionally.

- [ ] **Step 2: Run the complete test suite**

Run:

```text
uv run pytest
```

Expected: all tests pass.

- [ ] **Step 3: Run lint and format checks**

Run:

```text
uv run ruff check .
uv run ruff format --check .
```

Expected: both commands exit zero.

- [ ] **Step 4: Build both distributions**

Run:

```text
uv build
```

Expected: source and wheel distributions build successfully under `dist/`.

- [ ] **Step 5: Check the final diff**

Run:

```text
git diff --check
git status --short
```

Expected: no whitespace errors. Status contains only intentional task files, or
is clean if every task commit has been created.
