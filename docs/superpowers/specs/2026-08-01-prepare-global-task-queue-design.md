# Global One-Dimensional Queue for Parallel Basis Preparation

## Goal

Replace the per-Legendre-order joblib submission barrier in
`PBasexBasis.prepare()` with one global one-dimensional task queue. The new
queue keeps loky workers supplied across all requested Legendre orders and
reduces the utilization tail caused by assigning one large contiguous radial
block to each worker.

The change preserves the public `PBasexBasis` API, numerical projection
conventions, progress API, artifact schemas, serial preparation path, and
single-flight state transition.

## Problem

The current parallel path computes the effective worker count \(W\), divides
the \(N\) radial centers into approximately \(W\) contiguous blocks, and calls
joblib separately for each Legendre order. A worker that finishes its block has
no work left in that order. The coordinator waits for the most expensive block,
converts that order to CSR, and only then submits the next order.

Projection cost increases with radial center because the line-of-sight endpoint
increases with the cutoff radius. Equal center counts therefore do not imply
equal task costs. The observed runtime behavior is a repeated sequence of full
utilization, a stepwise decrease in active workers, a per-order synchronization
interval, and renewed full utilization.

## Scope

This design changes only parallel basis preparation in
`src/pypbasex/basis_model.py` and the tests and benchmark coverage that describe
that behavior.

The following items remain unchanged:

1. `PBasexBasis.prepare(n_jobs=..., progress=...)` and its return value.
2. `n_jobs=None` and `n_jobs=1` selecting the serial path.
3. Joblib negative worker-count semantics.
4. The loky backend and `inner_max_num_threads=1` configuration.
5. Polar and Cartesian projection kernels.
6. Fixed output coordinates, dtype, order canonicalization, and CSR artifact
   layout.
7. The READY, PREPARING, and CONFIGURED state transitions.
8. Basis artifact schema version 2 and per-order `projected/order_N.npz` files.

This design does not add a disk-first preparation API, a public task-granularity
setting, concurrent CSR conversion, or cross-order numerical aggregation.

## Task Model

Let

\[
L = \text{number of Legendre orders}, \qquad
N = \text{number of radial centers}, \qquad
W = \text{effective joblib worker count}.
\]

The internal overdecomposition factor is fixed at

\[
q = 4.
\]

The preferred task count per order is \(qW\). A task must contain at most 64
radial centers, matching the projection kernel's bounded center-vectorization
scale. The preferred number of tasks per order is

\[
Q = \min\left(
    N,
    \max\left(qW, \left\lceil\frac{N}{64}\right\rceil\right)
\right).
\]

Equal-width ranges have unacceptable first-completion latency at large radii.
The projection work for center index \(i\) is approximated by

\[
w_i = (i + 1)^2,
\qquad
S(k) = \sum_{i=0}^{k-1} w_i
     = \frac{k(k+1)(2k+1)}{6}.
\]

For each internal boundary \(j \in [1,Q)\), the scheduler selects the valid
integer boundary nearest to

\[
S(c_j) = \frac{jS(N)}{Q},
\]

while reserving at least one center for every remaining preferred range. Any
resulting range wider than 64 centers is split into consecutive ranges of at
most 64 centers. Therefore the actual task count \(Q'\) can exceed \(Q\), but
all ranges remain nonempty, disjoint, bounded, and cover every center exactly
once.

The pure scheduling descriptor is

\[
T = (\ell, c_{\mathrm{start}}, c_{\mathrm{stop}}).
\]

The task builder returns these descriptors without filesystem state. During
dispatch, the coordinator resolves \(f_\ell\), the path to order \(\ell\)'s
preallocated dense memmap, from an order-to-path mapping and passes it to the
worker with the descriptor.

The task builder returns one flat list containing all \(LQ'\) tasks. It no
longer serves as a per-order helper.

## Deterministic Scheduling Order

The queue prioritizes estimated work. Tasks are sorted by

\[
(-(S(c_{\mathrm{stop}})-S(c_{\mathrm{start}})),
  \ell,
  c_{\mathrm{start}}).
\]

For a fixed radial block, canonical Legendre order breaks ties. This interleaves
orders at the same estimated cost and preserves longest-processing-time-first
dispatch without making the first outer-radius blocks disproportionately large.
The heuristic intentionally excludes measured runtime history, device-specific
calibration, and Legendre-order cost weights.

Scheduling order does not affect numerical output. Every task writes to fixed,
disjoint coordinates, and final assembly follows canonical Legendre order.

## Memmap Lifecycle

The coordinator creates one private temporary directory for the complete
parallel preparation. Before dispatch, it creates one `.npy` memmap per
Legendre order with shape

```text
(n_rows, n_centers)
```

and the resolved basis dtype.

The coordinator does not fill these arrays with zeros. Exact task coverage
guarantees that every element is overwritten by one successful worker task. A
failed preparation never reads or publishes partially written files.

For each task, the worker opens the order memmap in `r+` mode, computes the
projection block, writes

```text
array[:, col_start:col_stop]
```

flushes the mapping, and returns `col_stop - col_start`. No two tasks write an
overlapping coordinate range.

The temporary dense-file size is

\[
M_{\mathrm{dense}} = L n_{\mathrm{rows}} N \; \mathrm{itemsize}.
\]

This is an accepted tradeoff of the global queue. The files are memory-mapped,
so their complete logical size is not a mandatory process-resident allocation.
The operating system may retain recently written pages in its file cache and
may reclaim those pages under pressure.

## Joblib Execution

Parallel preparation uses one `Parallel` invocation for the entire flat task
list:

```python
with parallel_config(backend="loky", inner_max_num_threads=1):
    completed_chunks = Parallel(
        n_jobs=n_jobs,
        return_as="generator_unordered",
        batch_size=1,
    )(...)
```

`batch_size=1` keeps each pypBasex task independently schedulable and prevents
joblib from binding several radial blocks into one worker batch. The default
`pre_dispatch="2*n_jobs"` remains unchanged. Joblib completion callbacks
continue dispatching work as workers finish queued tasks.

The coordinator consumes the unordered generator and advances preparation
progress by each returned column count. Completion order is intentionally
nondeterministic; output coordinates and the final projected dictionary remain
deterministic.

## Final Assembly

Only after the global joblib result generator is exhausted does the coordinator
assemble final projected arrays. For each canonical Legendre order, it performs

\[
\mathrm{memmap}_\ell
\rightarrow
\mathrm{csr\_array}_\ell
\rightarrow
\text{unlink } f_\ell.
\]

The coordinator processes one order at a time. It does not build a dense matrix
that concatenates different Legendre orders. The final value remains

```python
dict[int, csr_array]
```

with one CSR array per order.

Dense-to-CSR conversion may temporarily retain the current order's mapped pages
and SciPy conversion arrays while CSR arrays for earlier orders remain resident.
The design does not attempt to change SciPy's conversion algorithm. Artifact
writing remains a later explicit `save()` operation and continues writing each
CSR order to its own compressed `.npz` file.

## State and Error Handling

The existing single-flight leader owns the entire operation. Concurrent callers
wait on the same future, and the leader's `n_jobs` value controls the queue.

Failure behavior is transactional:

1. Failure while creating any memmap aborts preparation.
2. Failure in any worker aborts result consumption and assembly.
3. Failure during dense-to-CSR conversion aborts publication.
4. `KeyboardInterrupt` follows the same cleanup path.
5. The private temporary directory and all contained memmaps are removed in a
   `finally` block.
6. The outer `prepare()` handler restores CONFIGURED state, clears projected and
   grid references, clears the in-flight future, and propagates the exception.
7. READY state is published only after every order has been converted to CSR and
   all CSR storage arrays and grid arrays have been frozen.

No partial dense or sparse result becomes observable through the basis object.

## Test Design

### Task decomposition

Tests establish the following invariants for positive and negative `n_jobs`
values and for center counts below, near, and above the worker count:

1. The task list contains every requested Legendre order.
2. Each `(order, center)` pair is covered exactly once.
3. No task has an empty center range.
4. No task contains more than 64 centers.
5. Each order has exactly

   \[
   \min\left(N,\max\left(4W,\left\lceil N/64\right\rceil\right)\right)
   \]

   tasks.
6. Task ordering follows `(-col_stop, order, col_start)`.

### Dispatch

Instrumentation tests establish that parallel preparation:

1. Builds tasks once with all Legendre orders.
2. Calls `Parallel` once for the complete preparation.
3. Passes `batch_size=1` and `return_as="generator_unordered"`.
4. Retains `backend="loky"` and `inner_max_num_threads=1`.
5. Preallocates one memmap per order before the first worker task begins.
6. Does not zero-fill preallocated memmaps.

The existing test that requires one submission per Legendre order is replaced.
The existing test that equates worker count with task count is replaced by the
overdecomposition invariant.

### Results and lifecycle

Tests retain serial-versus-parallel numerical equivalence for polar and
Cartesian sampling and add multi-order coverage for the global queue. Progress
increments must remain positive and sum to

\[
LN.
\]

Failure tests inject errors during memmap creation, worker execution, and CSR
conversion. Each verifies temporary-directory cleanup and restoration of the
CONFIGURED state.

### Performance evidence

A targeted benchmark under `benchmarks/` records preparation wall time and
completed-task timing for a multi-order, large-radius polar basis. It compares
`n_jobs=1`, `n_jobs=2`, and a negative worker count. Benchmark-only
instrumentation may wrap the worker to capture PID, task coordinates, start
time, and stop time; the production worker result remains the completed column
count. The benchmark is evidence for the scheduling change and is not a timing
assertion in the pytest suite.

The performance report records configuration, Python version, NumPy version,
SciPy version, joblib version, machine architecture, effective worker count,
task count, wall time, and worker-tail duration.

## Documentation

README parallel-execution text continues to describe `prepare(n_jobs=...)` and
does not expose the internal overdecomposition factor. A short implementation
record will state that parallel basis preparation uses one global queue of
disjoint center-column tasks across all Legendre orders.

Historical design records remain unchanged.

## Primary References

1. Joblib 1.5.3 `Parallel` documents `generator_unordered`, `pre_dispatch`,
   and `batch_size` semantics:
   <https://joblib.readthedocs.io/en/stable/generated/joblib.Parallel.html>.
2. The joblib parallel guide documents direct writes to exclusive memmap
   segments and warns against overlapping writes:
   <https://joblib.readthedocs.io/en/stable/parallel.html>.

## Acceptance Criteria

The design is complete when all of the following conditions hold:

1. Parallel preparation submits exactly one global joblib queue.
2. The queue contains all requested Legendre orders and approximately four
   independently schedulable tasks per worker per order, subject to the exact
   formula above.
3. No task writes overlapping memmap coordinates.
4. Every output coordinate is written exactly once.
5. Final projected CSR arrays are numerically equivalent to the serial path.
6. Progress totals and READY-state publication semantics remain unchanged.
7. Worker, conversion, and interruption failures remove all temporary files and
   restore CONFIGURED state.
8. The complete pytest suite and Ruff checks pass.
9. The targeted benchmark and report contain enough information to compare
   utilization tails before and after the change without imposing a
   machine-specific pass threshold.
