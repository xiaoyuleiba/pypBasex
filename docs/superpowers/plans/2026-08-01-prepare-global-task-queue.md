# Global Prepare Task Queue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the per-Legendre-order preparation barriers with one global,
overdecomposed Joblib queue while preserving numerical output, progress totals,
failure rollback, and artifact formats.

**Architecture:** Build pure `(order, col_start, col_stop)` descriptors for all
orders in one call, sort expected expensive outer-radius blocks first, create
one dense memmap per order, and consume one unordered Joblib result generator.
Workers retain exclusive column ownership. After all tasks finish, the
coordinator converts memmaps to CSR in canonical Legendre order and deletes
temporary storage.

**Tech Stack:** Python 3.10 through 3.14, NumPy, SciPy sparse arrays, Joblib
`loky`, pytest, Ruff, uv

**Design:**
`docs/superpowers/specs/2026-08-01-prepare-global-task-queue-design.md`

---

## File Map

| File | Responsibility |
|---|---|
| `src/pypbasex/basis_model.py` | Pure task decomposition, global Joblib dispatch, memmap lifecycle, CSR assembly |
| `tests/test_basis_model.py` | Scheduling, dispatch, progress, numerical equivalence, cleanup, and state regression coverage |
| `benchmarks/benchmark_prepare_global_queue.py` | Isolated prepare timings and per-worker final-task timing records |
| `docs/superpowers/reports/2026-08-01-prepare-global-task-queue.md` | Reproducible before-and-after scheduling evidence |
| `README.md` | User-facing description of cross-order preparation parallelism |

Historical plans and specifications remain unchanged.

## Invariants Used by Every Task

Let `N` be the radial-center count and `W = _effective_n_jobs(n_jobs)`. The
number of tasks per Legendre order is exactly:

```python
min(N, max(4 * W, (N + 63) // 64))
```

For task index `j` in `range(task_count)`, the half-open boundaries are:

```python
start = j * N // task_count
stop = (j + 1) * N // task_count
```

The final global ordering key is:

```python
lambda task: (-task[2], task[0], task[1])
```

No production code may derive task paths inside `_build_parallel_tasks()`,
write overlapping memmap columns, publish CSR results before all worker tasks
finish, or add the scheduling constants to the public API.

## Task 1: Add a Reproducible Legacy Scheduling Baseline

**Files:**

* Create: `benchmarks/benchmark_prepare_global_queue.py`

- [ ] **Step 1: Implement the isolated benchmark harness before changing production scheduling**

Create `benchmarks/benchmark_prepare_global_queue.py` with these configurations:

```python
SMOKE = {
    "image_shape": (48, 48),
    "legendre_orders": [0, 2, 4, 6],
    "sampling": "polar",
    "rmax": 23,
    "radial_step": 1,
    "n_theta": 24,
    "projection_step": 0.1,
    "dtype": "float64",
}

EVALUATION = {
    "image_shape": (256, 256),
    "legendre_orders": [0, 2, 4, 6],
    "sampling": "polar",
    "rmax": 127,
    "radial_step": 1,
    "n_theta": 60,
    "projection_step": 0.1,
    "dtype": "float64",
}
```

The CLI must accept exactly one mode, `--smoke` or `--run-evaluation`, plus:

```text
--workers <one or more integers>, default: 1 2 -2
--repeats <positive integer>, default: 1
--phase <text>, required
--json <path>, required
```

Follow the subprocess-isolation structure in
`benchmarks/benchmark_calc_projection_parallel.py`. Each worker-count repeat
must run in a fresh Python subprocess with `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` set to `1`.

In each parallel subprocess, monkeypatch
`pypbasex.basis_model._parallel_worker` with a module-local wrapper that:

1. records `time.perf_counter()` immediately before and after the original
   worker call;
2. preserves the original integer return value;
3. writes one unique JSON file per task under a private trace directory using
   `pid`, `task_order`, `col_start`, `col_stop`, and `time.time_ns()` in the
   filename;
4. stores `pid`, `task_order`, `col_start`, `col_stop`, `started`, `stopped`,
   and `completed_columns` in that file.

The parent must collect the trace files after the subprocess exits and report:

```python
{
    "phase": phase,
    "configuration": config,
    "system": {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
        "logical_cpu_count": os.cpu_count(),
    },
    "runs": {
        str(n_jobs): {
            "effective_n_jobs": effective_n_jobs(n_jobs),
            "wall_seconds": [...],
            "task_count": int,
            "worker_count_observed": int,
            "worker_finish_spread_seconds": float | None,
        }
    },
}
```

For a parallel run, define `worker_finish_spread_seconds` as the maximum final
task stop time by PID minus the minimum final task stop time by PID. Use `None`
for the serial path. Reject a parallel run when the sum of traced
`completed_columns` differs from
`len(legendre_orders) * (rmax // radial_step + 1)`.

- [ ] **Step 2: Smoke-test the benchmark harness**

Run:

```bash
uv run python benchmarks/benchmark_prepare_global_queue.py \
  --smoke --workers 1 2 -2 --repeats 1 --phase legacy-smoke \
  --json /tmp/pypbasex-prepare-global-queue-legacy-smoke.json
```

Expected: exit zero; the JSON contains three runs; parallel task traces cover
all `4 * 24 = 96` columns.

- [ ] **Step 3: Capture the legacy evaluation before modifying `basis_model.py`**

Run:

```bash
uv run python benchmarks/benchmark_prepare_global_queue.py \
  --run-evaluation --workers 1 2 -2 --repeats 1 --phase legacy \
  --json /tmp/pypbasex-prepare-global-queue-before.json
```

Expected: exit zero. Preserve the JSON outside the repository until Task 5.
Do not impose a timing threshold.

- [ ] **Step 4: Lint and commit the benchmark harness**

Run:

```bash
uv run ruff check benchmarks/benchmark_prepare_global_queue.py
uv run ruff format --check benchmarks/benchmark_prepare_global_queue.py
git add benchmarks/benchmark_prepare_global_queue.py
git commit -m "bench: measure prepare worker tails"
```

Expected: both Ruff commands pass and the commit contains only the benchmark.

## Task 2: Overdecompose and Prioritize Pure Task Descriptors

**Files:**

* Modify: `tests/test_basis_model.py:2095-2150`
* Modify: `tests/test_basis_model.py:2330-2362`
* Modify: `src/pypbasex/basis_model.py:268-302`

- [ ] **Step 1: Replace the old task-count tests with exact invariant tests**

Keep `test_effective_n_jobs_positive()` and
`test_effective_n_jobs_one_no_import()` unchanged. Replace
`test_task_decomposition_covers_all_centers_exactly_once()`,
`test_negative_n_jobs_chunking()`, and
`test_chunking_depends_on_effective_workers()` with:

```python
@pytest.mark.parametrize(
    ("n_centers", "effective_workers"),
    [(1, 8), (7, 2), (10, 3), (100, 8), (1000, 2)],
)
def test_task_decomposition_obeys_exact_partition_formula(
    self,
    monkeypatch: pytest.MonkeyPatch,
    n_centers: int,
    effective_workers: int,
) -> None:
    from pypbasex.basis_model import _build_parallel_tasks

    monkeypatch.setattr(
        "joblib.effective_n_jobs",
        lambda n_jobs: effective_workers,
    )
    orders = [0, 2]
    tasks = _build_parallel_tasks(orders, n_centers, -2)
    expected_per_order = min(
        n_centers,
        max(4 * effective_workers, (n_centers + 63) // 64),
    )

    assert len(tasks) == len(orders) * expected_per_order
    for order in orders:
        ranges = [
            (start, stop)
            for task_order, start, stop in tasks
            if task_order == order
        ]
        assert len(ranges) == expected_per_order
        assert all(0 <= start < stop <= n_centers for start, stop in ranges)
        assert all(stop - start <= 64 for start, stop in ranges)
        covered = [
            center
            for start, stop in ranges
            for center in range(start, stop)
        ]
        assert sorted(covered) == list(range(n_centers))


def test_task_decomposition_prioritizes_outer_centers_and_interleaves_orders(
    self,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pypbasex.basis_model import _build_parallel_tasks

    monkeypatch.setattr("joblib.effective_n_jobs", lambda n_jobs: 2)
    tasks = _build_parallel_tasks([2, 0], n_centers=10, n_jobs=-2)

    assert tasks == sorted(
        tasks,
        key=lambda task: (-task[2], task[0], task[1]),
    )
    assert tasks[:2] == [(0, 8, 10), (2, 8, 10)]
```

- [ ] **Step 2: Run the new task tests and verify the old builder is red**

Run:

```bash
uv run pytest tests/test_basis_model.py::TestJoblibParallel \
  -k 'task_decomposition' -q
```

Expected: failures show the old approximately-one-task-per-worker count and
canonical tuple ordering.

- [ ] **Step 3: Implement the exact pure task builder**

Add module-private constants immediately above `_effective_n_jobs()`:

```python
_PARALLEL_TASKS_PER_WORKER = 4
_PARALLEL_MAX_CENTERS_PER_TASK = 64
```

Replace `_build_parallel_tasks()` with:

```python
def _build_parallel_tasks(
    legendre_orders: NDArray[np.integer] | Sequence[int],
    n_centers: int,
    n_jobs: int,
) -> list[tuple[int, int, int]]:
    """Build one deterministic global list of disjoint center tasks."""
    n_workers = _effective_n_jobs(n_jobs)
    task_count = min(
        n_centers,
        max(
            _PARALLEL_TASKS_PER_WORKER * n_workers,
            (
                n_centers
                + _PARALLEL_MAX_CENTERS_PER_TASK
                - 1
            )
            // _PARALLEL_MAX_CENTERS_PER_TASK,
        ),
    )
    tasks = [
        (
            int(order),
            task_index * n_centers // task_count,
            (task_index + 1) * n_centers // task_count,
        )
        for order in legendre_orders
        for task_index in range(task_count)
    ]
    return sorted(tasks, key=lambda task: (-task[2], task[0], task[1]))
```

Use the existing `Sequence` import. Retain `_effective_n_jobs()` and Joblib
negative-count semantics.

- [ ] **Step 4: Verify task decomposition and formatting**

Run:

```bash
uv run pytest tests/test_basis_model.py::TestJoblibParallel \
  -k 'task_decomposition or effective_n_jobs' -q
uv run ruff check src/pypbasex/basis_model.py tests/test_basis_model.py
uv run ruff format --check src/pypbasex/basis_model.py tests/test_basis_model.py
```

Expected: focused tests and both Ruff checks pass.

- [ ] **Step 5: Commit the pure scheduling policy**

```bash
git add src/pypbasex/basis_model.py tests/test_basis_model.py
git commit -m "perf: overdecompose prepare tasks"
```

## Task 3: Dispatch One Global Queue Into Per-Order Memmaps

**Files:**

* Modify: `tests/test_basis_model.py:2095-2125`
* Modify: `tests/test_basis_model.py:2240-2400`
* Modify: `src/pypbasex/basis_model.py:578-665`

- [ ] **Step 1: Replace the per-order submission test with a global-call test**

Rename `test_parallel_prepare_generates_one_order_at_a_time()` to
`test_parallel_prepare_builds_and_dispatches_one_global_queue()`. Preserve its
builder spy, add a `joblib.Parallel` wrapper around the real class, and assert:

```python
assert submitted_orders == [(0, 2)]
assert parallel_constructor_calls == [
    {
        "n_jobs": 2,
        "return_as": "generator_unordered",
        "batch_size": 1,
    }
]
assert parallel_invocation_count == 1
```

The wrapper must delegate `__enter__`, `__exit__`, and `__call__` to the real
`Parallel` instance so this remains an integration test of `loky` execution.

- [ ] **Step 2: Add a coordinator-lifecycle instrumentation test**

Add `test_parallel_prepare_preallocates_all_orders_without_zero_fill()`.
Monkeypatch `joblib.Parallel` with an immediate context-manager executor that
materializes the delayed `(function, args, kwargs)` tuples and executes them in
the coordinator process. At entry to its single `__call__`, assert:

```python
submitted = list(tasks)
paths = {Path(keywords["fpath"]) for _, _, keywords in submitted}
assert len(paths) == 2
assert all(path.exists() for path in paths)
assert all(
    np.load(path, mmap_mode="r", allow_pickle=False).shape == (16, 2)
    for path in paths
)
```

Wrap `np.lib.format.open_memmap` only for coordinator calls with `mode="w+"`.
The wrapper object must delegate `flush()` and raise `AssertionError` if its
`__setitem__` receives the full-array key `slice(None)`. Delegate every other
operation to the real memmap. This test must execute the actual delayed worker
tuples after checking that both files exist.

- [ ] **Step 3: Run the dispatch tests and verify they are red**

Run:

```bash
uv run pytest \
  tests/test_basis_model.py::TestJoblibParallel::test_parallel_prepare_builds_and_dispatches_one_global_queue \
  tests/test_basis_model.py::TestJoblibParallel::test_parallel_prepare_preallocates_all_orders_without_zero_fill \
  -v
```

Expected: the builder spy records two calls, `Parallel` is invoked twice, and
the open-memmap guard detects `arr[:] = 0.0`.

- [ ] **Step 4: Refactor `_prepare_parallel()` to create all storage first**

After grid construction and temporary-directory creation, build one mapping:

```python
order_paths: dict[int, str] = {}
for order in self.legendre_orders:
    order_int = int(order)
    fpath = os.path.join(tmp_dir, f"block_order_{order_int}.npy")
    arr = np.lib.format.open_memmap(
        fpath,
        mode="w+",
        dtype=resolved_dtype,
        shape=(n_rows, n_centers),
    )
    arr.flush()
    del arr
    order_paths[order_int] = fpath
```

Do not assign to any element of the newly created array in the coordinator.
Then build tasks exactly once:

```python
tasks = _build_parallel_tasks(
    self.legendre_orders,
    n_centers,
    n_jobs,
)
```

- [ ] **Step 5: Submit and exhaust one Joblib generator**

Use one context and one call:

```python
with parallel_config(backend="loky", inner_max_num_threads=1):
    with Parallel(
        n_jobs=n_jobs,
        return_as="generator_unordered",
        batch_size=1,
    ) as parallel:
        completed_chunks = parallel(
            delayed(_parallel_worker)(
                task_order=task_order,
                col_start=start,
                col_stop=stop,
                fpath=order_paths[task_order],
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

Do not set `pre_dispatch`; retain Joblib's default.

- [ ] **Step 6: Assemble only after global task completion**

After leaving the `Parallel` context, construct `projected` in canonical order:

```python
projected: dict[int, csr_array] = {}
for order in self.legendre_orders:
    order_int = int(order)
    fpath = order_paths[order_int]
    dense = np.load(fpath, mmap_mode="r", allow_pickle=False)
    projected[order_int] = csr_array(np.asarray(dense))
    del dense
    os.unlink(fpath)
```

Keep the existing outer `finally` block and private-directory removal. Return
`projected, grid` only after every order is converted.

- [ ] **Step 7: Verify dispatch, progress, and numerical results**

Run:

```bash
uv run pytest tests/test_basis_model.py::TestJoblibParallel -q
uv run pytest \
  tests/test_basis_model.py::TestJoblibParallel::test_parallel_prepare_reports_completed_columns \
  tests/test_concurrency.py -q
uv run ruff check src/pypbasex/basis_model.py tests/test_basis_model.py
uv run ruff format --check src/pypbasex/basis_model.py tests/test_basis_model.py
```

Expected: the Joblib suite passes; serial and parallel polar and Cartesian CSR
arrays remain within their existing tolerances; progress increments are
positive and total `L * N`; concurrency tests pass.

- [ ] **Step 8: Commit global dispatch**

```bash
git add src/pypbasex/basis_model.py tests/test_basis_model.py
git commit -m "perf: dispatch global prepare task queue"
```

## Task 4: Prove Transactional Cleanup at Each Failure Boundary

**Files:**

* Modify: `tests/test_basis_model.py:2210-2240`

- [ ] **Step 1: Replace the broad method-stub failure test with boundary tests**

Retain a small helper inside `TestJoblibParallel` that monkeypatches
`tempfile.mkdtemp` to create and return `tmp_path / "parallel-temp"`. Each test
must assert after the raised exception:

```python
assert not temp_dir.exists()
assert basis._state is _BasisState.CONFIGURED
assert basis._projected is None
assert basis._grid is None
assert basis._prepare_inflight is None
```

Add four tests:

1. `test_parallel_memmap_creation_failure_cleans_temp_and_resets_state` wraps
   `np.lib.format.open_memmap`, raises `OSError("memmap creation failed")` on
   the second `mode="w+"` call, and prepares orders `[0, 2]`.
2. `test_parallel_worker_failure_cleans_temp_and_resets_state` monkeypatches
   the module-level `_parallel_worker` with a cloudpickle-compatible function
   that raises `RuntimeError("worker failed")` and calls `prepare(n_jobs=2)`.
3. `test_parallel_csr_conversion_failure_cleans_temp_and_resets_state`
   monkeypatches `pypbasex.basis_model.csr_array` to raise
   `ValueError("CSR conversion failed")` after workers complete.
4. `test_parallel_keyboard_interrupt_cleans_temp_and_resets_state`
   monkeypatches `joblib.Parallel` with an immediate context manager whose
   `__call__` raises `KeyboardInterrupt`.

Use `pytest.raises()` with the exact injected message for the first three and
`pytest.raises(KeyboardInterrupt)` for the fourth. Do not catch the injected
exception inside production code beyond its existing cleanup and rollback
paths.

- [ ] **Step 2: Run failure tests**

Run:

```bash
uv run pytest tests/test_basis_model.py::TestJoblibParallel \
  -k 'failure or keyboard_interrupt' -q
```

Expected: all four boundary tests pass. If the cloudpickled worker injection is
unreliable on a supported interpreter, use the immediate `Parallel` test
double from Task 3 for that test while still invoking the delayed worker tuple.

- [ ] **Step 3: Run focused lifecycle regression tests**

Run:

```bash
uv run pytest \
  tests/test_basis_model.py::TestPBasexBasisPrepare \
  tests/test_basis_model.py::TestJoblibParallel \
  tests/test_concurrency.py -q
```

Expected: state transitions, single-flight behavior, progress closure, and all
parallel tests pass.

- [ ] **Step 4: Commit cleanup coverage**

```bash
git add tests/test_basis_model.py
git commit -m "test: cover global prepare queue cleanup"
```

## Task 5: Measure the New Queue and Publish the Implementation Record

**Files:**

* Modify: `README.md:26-36`
* Create: `docs/superpowers/reports/2026-08-01-prepare-global-task-queue.md`

- [ ] **Step 1: Run the same smoke benchmark against the global queue**

```bash
uv run python benchmarks/benchmark_prepare_global_queue.py \
  --smoke --workers 1 2 -2 --repeats 1 --phase global-smoke \
  --json /tmp/pypbasex-prepare-global-queue-global-smoke.json
```

Expected: exit zero. For `n_jobs=2` and `n_jobs=-2`, task count must equal
`L * min(N, max(4 * W, ceil(N / 64)))` using each recorded effective `W`.

- [ ] **Step 2: Run the post-change evaluation**

```bash
uv run python benchmarks/benchmark_prepare_global_queue.py \
  --run-evaluation --workers 1 2 -2 --repeats 1 --phase global \
  --json /tmp/pypbasex-prepare-global-queue-after.json
```

Expected: exit zero. Do not reject the implementation based on wall time or
worker-finish spread because this benchmark has no machine-independent timing
threshold.

- [ ] **Step 3: Write the performance and implementation report**

Create `docs/superpowers/reports/2026-08-01-prepare-global-task-queue.md` from
the two evaluation JSON files. Include:

1. the exact configuration and benchmark commands;
2. platform, architecture, Python, NumPy, SciPy, Joblib, logical CPU count,
   and effective worker counts;
3. one table with phase, requested `n_jobs`, effective workers, task count,
   observed worker processes, wall seconds, and worker-finish spread seconds;
4. the exact task-count formula and the definition of worker-finish spread;
5. an explicit statement that the run is observational evidence and has no
   timing pass threshold;
6. any deviation, variance limitation, or missing baseline data stated
   literally rather than inferred;
7. confirmation that production `_parallel_worker` still returns only the
   completed column count and that tracing exists only in the benchmark.

Do not commit the `/tmp` JSON files.

- [ ] **Step 4: Update user-facing parallel preparation text**

In `README.md`, replace:

```text
generation over disjoint center-column tasks within one Legendre order at a time.
```

with:

```text
generation through one global queue of disjoint center-column tasks spanning all
requested Legendre orders.
```

Do not expose the factor `4`, maximum block width `64`, temporary memmap count,
or scheduling sort key as public API commitments.

- [ ] **Step 5: Validate documentation and commit**

Run:

```bash
rg -n "one Legendre order at a time|global queue" README.md \
  docs/superpowers/reports/2026-08-01-prepare-global-task-queue.md
git diff --check
git add README.md \
  docs/superpowers/reports/2026-08-01-prepare-global-task-queue.md
git commit -m "docs: record global prepare queue results"
```

Expected: the obsolete description is absent, the global-queue description is
present, and whitespace validation passes.

## Task 6: Complete Repository Verification

**Files:**

* Verify all modified files

- [ ] **Step 1: Run the complete test suite**

```bash
uv run pytest
```

Expected: every test passes with no unexpected skip or warning introduced by
this change.

- [ ] **Step 2: Run repository lint and format checks**

```bash
uv run ruff check .
uv run ruff format --check .
git diff --check
```

Expected: all commands exit zero.

- [ ] **Step 3: Audit the implementation against the design**

Run:

```bash
rg -n "arr\[:\] = 0|Parallel\(|_build_parallel_tasks\(|batch_size|pre_dispatch" \
  src/pypbasex/basis_model.py tests/test_basis_model.py
git status --short
git log --oneline -8
```

Manually confirm:

1. `_build_parallel_tasks()` is called once per parallel preparation;
2. production uses one `Parallel` call with `batch_size=1`;
3. all memmaps exist before task dispatch;
4. no coordinator zero-fill remains;
5. CSR assembly starts only after the unordered generator is exhausted;
6. task descriptors contain no paths;
7. serial preparation, public signatures, schema versions, and saved file
   names are unchanged;
8. the worktree is clean after the final documentation commit.

- [ ] **Step 4: Record any verification-only repair separately**

If complete-suite verification exposes a defect, add a focused regression test,
make the smallest repair, rerun Steps 1 through 3, and commit with a message that
names the repaired behavior. Do not amend earlier commits.
