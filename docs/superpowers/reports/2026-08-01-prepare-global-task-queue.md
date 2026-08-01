# Global Prepare Task Queue: Implementation Report

**Date:** 2026-08-01

## Configuration

Two benchmark configurations were measured:

| Parameter | Smoke | Evaluation |
|---|---|---|
| image_shape | (48, 48) | (256, 256) |
| legendre_orders | [0, 2, 4, 6] | [0, 2, 4, 6] |
| sampling | polar | polar |
| rmax | 23 | 127 |
| radial_step | 1 | 1 |
| n_theta | 24 | 60 |
| projection_step | 0.1 | 0.1 |
| dtype | float64 | float64 |
| radial centers (N) | 24 | 128 |
| total projected cells (L × N) | 4 × 24 = 96 | 4 × 128 = 512 |

## Benchmark Commands

**Legacy (before scheduling change):**
```bash
uv run python benchmarks/benchmark_prepare_global_queue.py \
  --run-evaluation --workers 1 2 -2 --repeats 1 --phase legacy \
  --json /tmp/pypbasex-prepare-global-queue-before.json
```

**Global queue (after scheduling change):**
```bash
uv run python benchmarks/benchmark_prepare_global_queue.py \
  --run-evaluation --workers 1 2 -2 --repeats 1 --phase global \
  --json /tmp/pypbasex-prepare-global-queue-after.json
```

## System

| Field | Value |
|---|---|
| Platform | macOS-26.5.2-arm64-arm-64bit-Mach-O |
| Machine | arm64 |
| Python | 3.14.4 (main, Apr 18 2026, 15:27:23) [Clang 22.1.3] |
| NumPy | 2.5.1 |
| SciPy | 1.18.0 |
| joblib | 1.5.3 |
| Logical CPUs | 8 |

## Results

### Legacy (per-order dispatch)

| Phase | n_jobs | Effective W | Task Count | Observed PIDs | Wall (s) | Finish Spread (s) |
|---|---|---|---|---|---|---|
| legacy | 1 | 1 | 0 | 0 | 14.02 | not applicable |
| legacy | 2 | 2 | 8 | 2 | 12.31 | 2.17 |
| legacy | -2 | 7 | 28 | 7 | 5.60 | 1.12 |

Legacy task count = L × ceil(N / max(1, (N + W − 1) // W)). Each order is
dispatched as a separate `Parallel` call; no tasks span orders.

### Global Queue (cross-order dispatch)

| Phase | n_jobs | Effective W | Task Count | Observed PIDs | Wall (s) | Finish Spread (s) |
|---|---|---|---|---|---|---|
| global | 1 | 1 | 0 | 0 | 66.24 | not applicable |
| global | 2 | 2 | 32 | 2 | 46.75 | 0.21 |
| global | -2 | 7 | 112 | 7 | 42.54 | 0.22 |

Global task count = L × min(N, max(4W, ⌈N / 64⌉)). One `Parallel` call
dispatches all orders through a single generator; tasks are interleaved.

### Smoke (verification only)

| Phase | n_jobs | Effective W | Task Count | Wall (s) | Finish Spread (s) |
|---|---|---|---|---|---|
| legacy-smoke | 1 | 1 | 0 | 0.15 | not applicable |
| legacy-smoke | 2 | 2 | 8 | 0.53 | 0.02 |
| legacy-smoke | -2 | 7 | 24 | 0.80 | 0.27 |
| global-smoke | 1 | 1 | 0 | 0.68 | not applicable |
| global-smoke | 2 | 2 | 32 | 2.64 | 0.005 |
| global-smoke | -2 | 7 | 96 | 3.43 | 0.03 |

## Task Partition Used for the Recorded Benchmark

For effective worker count W and center count N, the number of tasks
per Legendre order is:

```
Q = min(N, max(4W, ⌈N / 64⌉))
```

The recorded benchmark used a total queue length of L × Q for L Legendre
orders. Every task was
a 3-tuple `(order, col_start, col_stop)` with half-open boundaries:

```
col_start = ⌊jN / Q⌋
col_stop  = ⌊(j + 1)N / Q⌋
```

The recorded queue was sorted by `(-col_stop, order, col_start)`, placing
larger-radius blocks first.

## Cost-Balanced Refinement

The subsequent 1024 by 1024 notebook reproduction exposed excessive
first-completion latency in those equal-width blocks. The current scheduler
retains Q as the preferred task count, but selects boundaries by equal shares
of the cumulative radial work estimate

```
S(k) = k(k + 1)(2k + 1) / 6
```

which corresponds to per-center weight `(center_index + 1) ** 2`. Ranges wider
than 64 centers are split, so the actual per-order task count can exceed Q.
Tasks are sorted by decreasing `S(col_stop) - S(col_start)`.

For the notebook configuration with N = 512 and W = 7, this produces 30 tasks
per order instead of the preferred 28. The maximum estimated task cost changed
from 3.000 times the preferred mean to 1.105 times the preferred mean. A direct
seven-worker reproduction produced its first completed 10-column block after
30.08 seconds. The earlier notebook run still displayed 0 completed columns
after 61 seconds. These measurements were not interleaved and do not establish
an absolute speedup.

## Worker-Finish Spread

Worker-finish spread is defined as the maximum final task stop time by
PID minus the minimum final task stop time by PID. Times are seconds from
`time.perf_counter()` within one subprocess run. With multiple repetitions,
the benchmark reports the median of the independently computed spreads.

## Observations

1. **Task count**: At the time of the recorded benchmark, task count matched
   the equal-width formula exactly for both smoke (N = 24) and evaluation
   (N = 128) configurations.

2. **Worker-finish spread**: The single recorded runs changed from 2.17 s
   to 0.21 s for 2 workers and from 1.12 s to 0.22 s for 7 workers. Relative
   to parallel wall time, the recorded spreads changed from 17.60% to 0.45%
   for 2 workers and from 20.10% to 0.51% for 7 workers. These are observed
   values from non-interleaved, single-repetition runs. They do not establish
   that scheduling alone caused the difference.

3. **Serial path timing discrepancy**: The evaluation serial wall time
   differs substantially between the legacy run (14.02 s) and the global
   run (66.24 s). The serial preparation code path is structurally
   identical in both runs and was not modified. The benchmark did not record
   device temperature, frequency, power mode, or background workload, so the
   cause of the discrepancy is unknown. This state drift prevents a causal
   comparison of absolute wall times and weakens the finish-spread comparison.
   The benchmark has no machine-independent timing threshold.

## Production Tracing

Production `_parallel_worker` returns only the completed column count
(`col_stop − col_start`). The per-task PID and timing tracing exists
only in the benchmark's monkeypatched wrapper. No production artifact
or public API exposes task timestamps or worker PIDs.

## Acceptance Criteria Confirmation

1. Pass: Parallel preparation submits exactly one global joblib queue.
2. Pass: The queue contains all requested Legendre orders with approximately
   4W independently schedulable tasks per order.
3. Pass: No task writes overlapping memmap coordinates (each task owns
   disjoint `[:, col_start:col_stop]`).
4. Pass: Every output coordinate is written exactly once (full center
   coverage verified by task decomposition tests).
5. Pass: Final projected CSR arrays are numerically equivalent to the
   serial path (convergence tests pass with rtol=1e-14, atol=1e-14).
6. Pass: Progress totals and READY-state publication semantics unchanged.
7. Pass: Worker, conversion, and interruption failures remove all temporary
   files and restore CONFIGURED state.
8. Pass: Complete pytest suite and Ruff checks pass.
9. Pass: The targeted benchmark and report contain enough information to
   compare utilization tails before and after the change.
