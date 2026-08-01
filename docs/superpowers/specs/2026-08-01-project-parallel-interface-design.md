# Production Process Parallelism for `PBasex.project()`

**Date:** 2026-08-01

**Status:** Approved

## Context

`PBasex.project()` currently evaluates the direct full-detector projection in
one process. A committed feasibility benchmark established that coordinate-block
process parallelism through Joblib's `loky` backend is numerically equivalent to
the serial implementation and provides useful speedup. The production method
does not yet expose that capability.

Joblib is currently an optional `parallel` extra even though projected-basis
preparation already uses it and full-detector projection will use it. The package
now targets Python 3.10 and newer, with Python 3.10.x through 3.14.x as the tested
compatibility range. Joblib 1.4 or newer supports that range.

## Goals

1. Add an explicit per-call `n_jobs` interface to `PBasex.project()`.
2. Preserve serial execution as the default.
3. Promote Joblib to a required runtime dependency alongside NumPy and SciPy.
4. Reuse the benchmarked coordinate-block `loky` design in production.
5. Preserve numerical conventions, bounded per-task memory, progress reporting,
   output ownership, read-only output, and failure cleanup.
6. Keep the implementation compatible with Python 3.10 through Python 3.14.

## Non-Goals

1. Persist `n_jobs` in model or basis artifacts.
2. Add thread-based projection parallelism.
3. Parallelize the Cartesian integer-reflection fast path.
4. Change numerical integration, sampling, coefficient solving, or artifact
   schemas.
5. Change the default from serial execution.

## Public Interface

`PBasex.project()` gains one keyword-only parameter:

```python
def project(
    self,
    result: PBasexResult,
    *,
    n_jobs: int | None = None,
    progress: ProgressSetting = "auto",
) -> NDArray[np.floating]:
```

Typical calls are:

```python
serial_projection = model.project(result)
four_process_projection = model.project(result, n_jobs=4)
all_cpu_projection = model.project(result, n_jobs=-1)
```

`None` and `1` select the serial path. Other nonzero built-in integers request
Joblib execution. Negative values follow Joblib worker-count semantics. Boolean
values and non-built-in integers raise `TypeError`; zero raises `ValueError`.
This matches `PBasexBasis.prepare(n_jobs=...)`.

Worker allocation remains a call-level execution choice. It is not stored on an
immutable `PBasex` instance, passed through `factorize()`, or written to model
metadata.

## Validation Order

`PBasex.project()` performs validation in this order:

1. Validate `progress`.
2. Validate and normalize `n_jobs`.
3. Validate that `result` is a compatible `PBasexResult`.
4. Select the Cartesian fast path, serial direct path, or parallel direct path.

A shared private worker-count validator in `_validation.py` is used by both
`project()` and `PBasexBasis.prepare()` so their accepted values and exception
types cannot diverge.

## Execution Paths

### Cartesian integer-reflection fast path

When every reflected Cartesian column is an in-bounds integer, `project()`
continues to construct the full image through indexed assignment from
`result.fitted_input`. A valid `n_jobs` value greater than one is accepted but no
worker pool is started. This path is linear indexed copying and process startup
would add overhead.

### Serial direct path

When normalized `n_jobs` is one, `project()` calls the existing serial
`build_calc_projection()` computation. The loop order, block size, progress
increments, and floating-point accumulation order remain unchanged.

### Parallel direct path

When normalized `n_jobs` is not one, full-detector coordinates satisfying

\[
r \le r_{\max}
\]

are represented by a canonical one-dimensional inside-pixel index array. The
corresponding radii and detector cosines are partitioned into contiguous blocks.
Each task receives one interval `[start, stop)` in that canonical coordinate
array.

For each block, a top-level picklable worker function:

1. Evaluates every selected Legendre order in canonical order.
2. Multiplies each projected block by the corresponding coefficient vector.
3. Accumulates values locally in model dtype.
4. Returns only `(start, stop, values)`.

The coordinator writes each returned value block into the same disjoint interval
of a one-dimensional inside-pixel output array, then scatters that array to the
canonical full-detector indices. Unordered task completion cannot change
floating-point accumulation order because all order accumulation for one pixel
occurs within one worker and in canonical order.

## Task Size and Memory Bound

Let `B` be the number of detector coordinates in one task and `K` the number of
radial centers. Every task satisfies

\[
B K \le 2^{20}.
\]

The existing `_FORWARD_BASIS_ELEMENTS` constant remains the bound used to choose
`B`:

```python
block_size = max(1, _FORWARD_BASIS_ELEMENTS // max(n_centers, 1))
```

Therefore one projected basis block in one worker contains no more than
`_FORWARD_BASIS_ELEMENTS` floating-point elements. Workers return only the
coefficient-weighted one-dimensional values, never a projected basis matrix.

## Joblib Configuration

The parallel path uses process workers:

```python
with parallel_config(
    backend="loky",
    inner_max_num_threads=1,
):
    completed_blocks = Parallel(
        n_jobs=resolved_n_jobs,
        return_as="generator_unordered",
    )(...)
    for start, stop, values in completed_blocks:
        inside_values[start:stop] = values
        advance((stop - start) * orders.size)
```

`inner_max_num_threads=1` prevents each worker from creating an additional
OpenBLAS, MKL, Accelerate, or OpenMP thread pool. Streaming unordered results
allows progress to advance as blocks finish and avoids retaining every returned
block until the slowest task completes.

## Progress

The direct projection progress total remains

\[
N_{\mathrm{orders}} N_{\mathrm{inside\ pixels}}.
\]

The serial path advances once per completed order-coordinate block. The parallel
coordinator advances by

\[
N_{\mathrm{orders}} N_{\mathrm{points\ in\ completed\ block}}
\]

when each result arrives. The Cartesian integer-reflection path retains its
existing total of `N_inside pixels`.

Progress updates occur only in the coordinator process. Workers never write to
the terminal or mutate the progress reporter.

## Failures and Concurrency

Any worker exception, serialization failure, or `KeyboardInterrupt` propagates
to the caller. The method returns no partial array. The progress reporter and
Joblib executor are both owned by context managers and are closed during stack
unwinding.

Separate concurrent `project()` calls own independent output arrays and Joblib
executors. Workers receive read-only model inputs and return disjoint value
blocks. No process-wide projection cache or shared writable output is added.

## Output Contract

All three execution paths return an array with these properties:

1. Shape equals `model.geometry.image_shape`.
2. Dtype equals `model.dtype`.
3. The array owns its memory.
4. The array is read-only before publication to the caller.
5. Pixels outside `rmax` are zero.

Parallel results must match serial results within the established dtype-specific
tolerances. Canonical per-pixel accumulation order is retained so equivalent
inputs do not depend on worker completion order.

## Dependency Migration

`pyproject.toml` changes from an optional Joblib extra to a normal dependency:

```toml
[project]
requires-python = ">=3.10"
dependencies = [
    "numpy>=2.0",
    "scipy>=1.11",
    "joblib>=1.4",
]

[dependency-groups]
dev = ["pytest", "ruff"]
```

The `[project.optional-dependencies].parallel` table is removed. Joblib is no
longer duplicated in the development group. `uv.lock` is regenerated for the
Python 3.10-or-newer requirement.

The basis preparation path no longer reports that Joblib can be installed with
`pypbasex[parallel]`. A supported installation always contains Joblib. Serial
execution may still avoid constructing a Joblib executor.

## Python Compatibility

All new syntax and standard-library use must run on Python 3.10. The production
parallel worker must be a module-level function so `loky` can serialize it on all
supported operating systems and Python versions. Verification covers Python
3.10 and Python 3.14 when both runtimes are available, with the complete suite at
the lowest supported version.

## Tests

Tests are added test-first and cover:

1. `PBasex.project(result, n_jobs=...)` accepts `None`, one, positive integers,
   and negative integers.
2. Invalid worker counts raise the specified exception before numerical work.
3. The default and `n_jobs=1` do not construct a Joblib executor.
4. Serial and parallel results are equivalent for `float32` and `float64`.
5. Equivalence covers even and odd Legendre orders and a subpixel detector
   origin, which forces direct numerical projection.
6. The `loky` backend and `inner_max_num_threads=1` are selected.
7. At least two distinct worker PIDs are observed when the test environment
   exposes at least two effective CPUs. Single-CPU environments verify dispatch
   configuration and numerical equivalence without requiring multiple PIDs.
8. Parallel progress increments sum exactly to the documented total.
9. The Cartesian integer-reflection path does not construct an executor even
   when `n_jobs` is greater than one.
10. Worker failure and `KeyboardInterrupt` return no partial result and close the
    progress reporter.
11. Parallel output owns its memory, is read-only, has the configured dtype and
    shape, and remains zero outside `rmax`.
12. Concurrent parallel projections do not share writable output buffers.

## Benchmark and Documentation Updates

`benchmarks/benchmark_calc_projection_parallel.py` is changed to time the
production call:

```python
model.project(result, n_jobs=workers, progress=False)
```

The duplicated experimental coordinate worker and coordinator are removed from
the benchmark. Smoke mode continues to exercise worker counts one, two, and four.

README installation and quick-start examples show Joblib as a normal dependency
and use `prepare(n_jobs=...)` or `project(n_jobs=...)` at execution time. The
copyright dependency audit is updated from optional to required Joblib. The
earlier projection-separation design and feasibility report receive a dated
production-status update while their recorded benchmark measurements remain
unchanged.

## Validation

The implementation is accepted after these commands succeed:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```

When Python 3.10 and Python 3.14 interpreters are available, the complete test
suite is also run under both versions.
