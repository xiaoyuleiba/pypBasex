# Plain-Text Progress Reporting Design

**Date:** 2026-07-30

**Status:** Approved

## Purpose

Progress reporting currently delegates rendering to `tqdm.auto`. This introduces
a core dependency whose notebook widget selection is unnecessary for pypBasex's
single-line status text. Replace tqdm with a private standard-library text
renderer while preserving the existing public progress API, one-second refresh
cadence, numerical behavior, and concurrency semantics.

The remaining-time estimate must also stop increasing between completed units of
work. Joblib reports a parallel preparation task only after that task finishes,
so the completed-column count can remain unchanged for longer than one second.
Recomputing throughput from the growing wall-clock duration at every display
refresh incorrectly makes the remaining duration grow during that interval.

## Public Behavior

`PBasexBasis.prepare()` and `PBasexBasis.factorize()` retain their keyword-only
`progress` parameter:

```python
basis.prepare(progress="auto")
basis.factorize(..., progress="auto")
```

The accepted values remain:

* `"auto"` displays progress in a Jupyter kernel or interactive terminal and
  remains silent for redirected output;
* `True` forces text progress output;
* `False` disables progress reporting.

All enabled progress output is plain text. Native Jupyter widgets are no longer
selected. `transform()` remains silent.

## Text Renderer

A private renderer writes to the `sys.stderr` object captured when the renderer
is constructed. Each refresh writes:

```text
\r<status text><right padding>
```

and immediately calls `flush()`. Right padding erases characters left by a
previous, longer status line. The renderer tracks the previous text length for
that purpose.

Closing the renderer writes exactly one newline and flushes the stream. Repeated
`close()` calls do not write additional newlines. An empty renderer that has
never displayed text does not need a closing newline.

The reporter continues to isolate renderer exceptions from numerical work. A
write or flush failure disables later rendering, while reporter shutdown and
the numerical exception path retain their existing behavior.

## Reporter Concurrency

The reporter retains its dedicated monitoring thread. Its monitor already uses
the required loop:

```python
while not stop_event.wait(interval):
    refresh()
```

The caller thread cannot replace this with a display loop because preparation
and factorization contain blocking numerical calls. In particular, SciPy SVD
does not expose an internal progress callback. The monitor thread is therefore
required to refresh elapsed time while the caller is blocked.

The stop event is set before the monitor is joined. The final successful status
is rendered only after the monitor has stopped, preventing a periodic refresh
from overwriting the final line.

## Preparation Progress Data

Serial preparation advances the reporter after each projected column chunk is
fully stored.

Parallel preparation continues to use:

```python
Parallel(..., return_as="generator_unordered")
```

Each yielded result identifies a completed joblib task and its completed-column
count. The coordinator advances the reporter immediately after consuming that
result. Output order cannot affect numerical array order because workers retain
their fixed destination slices.

No polling of joblib internals is added. A task that takes multiple seconds
causes the completed count to remain fixed until the result is yielded.

## Remaining-Time Estimate

Let:

* \(t_0\) be the monotonic reporter start time;
* \(t_i\) be the monotonic time of the latest `advance()` call;
* \(C_i\) be the cumulative number of completed columns at \(t_i\);
* \(T\) be the total number of columns;
* \(\hat t_f\) be the estimated absolute completion time.

Before the first completed column, remaining time is `unknown`.

Only `advance()` recalibrates the estimate. After updating the completed count,
it computes:

\[
\hat t_f =
t_i + \frac{t_i-t_0}{C_i}(T-C_i)
\]

Each one-second display refresh at time \(t\) computes:

\[
t_{\mathrm{remaining}} = \max(0,\hat t_f-t)
\]

Between completion events, \(\hat t_f\) is constant and the displayed remaining
duration is monotonically non-increasing. A new completion event may move
\(\hat t_f\) earlier or later because it supplies new throughput evidence.

When the estimated completion time has passed but no new task has completed,
remaining time is clamped to `00:00`. Successful completion still displays the
existing exact final text with `T/T 100%` and `remaining 00:00`.

The completion timestamp is sampled with the reporter's injected monotonic
clock while holding the completed-count lock. This keeps the completed count and
its estimate as one consistent snapshot.

## Factorization

Factorization has no total work count and therefore does not calculate a
remaining-time estimate. Its existing elapsed-time text and one-second refresh
behavior are unchanged:

```text
factorize: elapsed 00:42; remaining time cannot be estimated
```

## Dependencies and Documentation

Remove `tqdm` from:

* core dependencies in `pyproject.toml`;
* the pypBasex dependency list and package records in `uv.lock`;
* runtime imports and tests;
* README descriptions of progress rendering.

No new dependency replaces tqdm. Progress rendering uses `sys`, `threading`, and
the existing monotonic clock.

The historical progress design remains an implementation record of the original
tqdm-based decision. This document supersedes its rendering and remaining-time
sections.

## Testing

Focused tests cover:

* carriage-return replacement of the current line;
* right padding after a shorter status replaces a longer status;
* immediate stream flushing;
* exactly one closing newline;
* construction and reporting without importing tqdm;
* `unknown` before the first completed column;
* monotonically decreasing remaining time between completion events;
* recalibration after a later completion event;
* clamping an expired estimate to `00:00`;
* unchanged final preparation and factorization text;
* renderer failure isolation and thread cleanup.

Integration tests continue to verify serial and parallel completed-column
counts, failure cleanup, concurrent preparation leadership, and numerical
equivalence with progress enabled and disabled.

Final verification runs:

```text
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```
