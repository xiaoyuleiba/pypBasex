# Progress Reporting Design

**Date:** 2026-07-30

**Status:** Approved for implementation planning

## Purpose

Long-running basis preparation and factorization need progress feedback that
works in both Jupyter and interactive terminals. Progress reporting must preserve
the existing numerical results, preparation state machine, concurrent-call
semantics, and deterministic parallel output.

This feature covers:

* `PBasexBasis.prepare()`, with completed work, total work, integer percentage,
  elapsed time, and estimated remaining time;
* `PBasexBasis.factorize()`, with elapsed time and an explicit message that its
  remaining time cannot be estimated.

`PBasex.transform()` remains silent, including when Cartesian reconstruction is
requested.

Superseded on 2026-07-30 by
`2026-07-30-transform-fitted-outputs-design.md`: transform now reports
determinate progress while producing direct fitted outputs.

## Public API

Both long-running methods gain a keyword-only `progress` parameter:

```python
basis.prepare(progress="auto")
basis.factorize(..., progress="auto")
```

The accepted values and behavior are:

* `"auto"` is the default. Display progress in a Jupyter kernel or an interactive
  terminal and remain silent for redirected output and other non-interactive
  execution.
* `True` forces progress output through the environment-appropriate renderer.
* `False` disables progress reporting and does not start a monitoring thread.

Other strings raise `ValueError`. Values that are neither strings nor exact
Booleans raise `TypeError`. Validation occurs before preparation state changes
or expensive factorization work.

Calling `prepare()` on an already-ready basis returns immediately without
creating progress output.

## Display

### Preparation

Preparation displays one global progress record:

```text
prepare: 734/2004 37% [elapsed 00:42, remaining 01:13]
```

The current Legendre order is deliberately omitted. The completed and total
values refer to the complete basis build and therefore have one unambiguous
meaning across serial and parallel execution.

Let:

* \(n_L\) be the number of configured Legendre orders;
* \(n_R\) be the number of radial centers;
* \(T = n_L n_R\) be the total number of projected columns;
* \(C\) be the number of fully projected columns;
* \(t_0\) be the monotonic start time;
* \(t\) be the current monotonic time.

Each refresh computes:

\[
p = \operatorname{round}\left(100\frac{C}{T}\right)
\]

\[
t_{\mathrm{elapsed}} = t - t_0
\]

\[
t_{\mathrm{remaining}} =
\frac{t_{\mathrm{elapsed}}}{C}(T-C), \qquad C > 0
\]

The percentage is displayed as an integer. The remaining-time formula uses the
arithmetic mean duration of every completed projected column. Before the first
column completes, the display uses `remaining unknown`.

The display refreshes once per second even if no additional columns have
completed. Completion triggers an immediate final refresh with `T/T 100%`.

### Factorization

Factorization displays elapsed time only:

```text
factorize: elapsed 00:42; remaining time cannot be estimated
```

It refreshes once per second while the design matrix is assembled, weighted,
and factorized by SVD. Success triggers an immediate final display:

```text
factorize: completed in 01:18
```

SciPy exposes the SVD as one blocking operation without an internal progress
callback. A percentage or remaining-time estimate for that phase would therefore
be unsupported and potentially misleading.

## Rendering Architecture

Add `tqdm` as a core dependency. An internal reporter uses `tqdm.auto` so the
same numerical API selects a native Jupyter widget when available and terminal
output otherwise. If a native widget is unavailable, reporting falls back to
text output.

The reporter remains private and does not add a public callback protocol in this
version.

A private progress reporter owns:

* a monotonic start time;
* a lock-protected completed-column count;
* an optional total-column count;
* a stop event;
* a monitoring thread;
* one `tqdm.auto` rendering instance.

The monitoring thread waits on the stop event with a one-second timeout. On each
timeout it takes a counter snapshot, computes the display fields, and forces a
render refresh. Starting, advancing, completing, and closing the reporter are
explicit operations.

If rendering itself fails, the reporter disables subsequent output and allows
the numerical operation to continue. The reporter thread is stopped and joined
on success, ordinary exceptions, and `KeyboardInterrupt`.

## Preparation Data Flow

### Serial path

For each Legendre order, radial centers are processed in bounded chunks of at
most 64 columns. A completed chunk is copied into its fixed column coordinates
in the order's full dense block. Only after the chunk is fully projected and
stored does the leader add the chunk width to the global completed count.

The existing projection kernel still vectorizes up to 64 centers at a time. The
global dense block has the same axis order and dtype as before. Conversion to
CSR and publication into the ready basis retain their existing behavior.

### Parallel path

Parallel preparation continues to process one Legendre order at a time and uses
a preallocated memmap. Joblib workers write disjoint column ranges. Each worker
returns its completed column count only after its memmap slice has been written
and flushed.

The coordinator consumes worker results as they complete and advances the global
counter. Since every worker writes to fixed coordinates, completion order cannot
change array order or numerical values. Memmap conversion, cleanup, CSR freezing,
and state publication remain deterministic.

### Concurrent calls

The existing `Future` identifies one active preparation leader. Only the leader
creates and updates a reporter. Calls that find an in-flight preparation wait on
the shared `Future` and do not create duplicate progress displays.

The leader's `progress` value controls reporting for that shared build. A
waiter's value cannot change an already-running reporter. All callers continue
to receive the same successful object or the same propagated failure.

## Factorization Data Flow

After argument validation, each `factorize()` invocation creates its own
elapsed-time reporter when reporting is enabled. The reporter spans projected
order loading, dense design assembly, weighting, SVD, and immutable model
construction.

Concurrent factorization calls remain independent and may each display a
separate reporter. No progress state is stored on `PBasexBasis`, so reporting
does not change object immutability or factorization concurrency.

## Failure and Cleanup Semantics

Progress reporting must not alter numerical failure behavior:

* failed preparation returns the basis to `CONFIGURED`;
* no partial projected basis or grid is published;
* all preparation waiters observe the shared exception;
* parallel temporary files are removed;
* factorization exceptions retain their existing types and messages;
* reporter threads are stopped and joined before control returns to the caller.

`progress=False` bypasses renderer construction and monitoring entirely.

## Testing

Reporter unit tests use injectable monotonic clocks and renderers so the
one-second sampling behavior and formatted output can be verified without
wall-clock sleeps. They cover:

* exact completed and total values;
* integer percentage rounding;
* elapsed-time formatting;
* arithmetic-mean remaining-time calculation;
* `remaining unknown` before the first completion;
* immediate success completion;
* rendering failure isolation;
* ordinary-exception and `KeyboardInterrupt` cleanup.

Preparation integration tests cover:

* serial column counting and final `100%`;
* joblib parallel column counting and final `100%`;
* `progress=False`;
* `"auto"` interactive and non-interactive selection;
* READY fast return without a reporter;
* one reporter for concurrent calls;
* failure rollback with reporter cleanup;
* exact numerical equivalence with reporting enabled and disabled.

Factorization integration tests cover:

* one-second elapsed-time refresh;
* the exact English running message;
* the final completion message;
* `progress=False`;
* failure cleanup;
* exact model-factor equivalence with reporting enabled and disabled.

README documentation will include terminal and Jupyter examples and state that
`transform()` also reports determinate progress.

Final verification runs:

```text
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```

