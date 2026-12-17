"""PBasexBasis.prepare() parallel scheduling benchmark.

Each (config, worker-count) tuple runs in its own subprocess so basis state and
task traces are isolated. The subprocess monkeypatches the production
``_parallel_worker`` to record per-task start and stop times in seconds from
``time.perf_counter()``. The parent assembles results and writes JSON.

Usage:
    python benchmarks/benchmark_prepare_global_queue.py --smoke \\
        --workers 1 2 -2 --repeats 1 --phase legacy-smoke \\
        --json /tmp/pypbasex-prepare-global-queue-legacy-smoke.json

    python benchmarks/benchmark_prepare_global_queue.py --run-evaluation \\
        --workers 1 2 -2 --repeats 1 --phase legacy \\
        --json /tmp/pypbasex-prepare-global-queue-before.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform as _platform
import statistics
import subprocess
import sys
import time
from typing import Any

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


def _positive_int(value: str) -> int:
    """Parse a positive repeat count for the benchmark's argument parser.

    Return the integer value. Raise argparse.ArgumentTypeError for zero or a
    negative count.
    """
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("repeats must be positive")
    return parsed


def _run_one_prepare(
    *,
    configuration_json: str,
    worker_count: int,
    trace_dir: str,
) -> dict[str, Any]:
    """Run one basis.prepare() timing for *worker_count* inside a subprocess.

    Monkeypatches ``_parallel_worker`` to record per-task ``pid``, Legendre
    order, half-open center-column range, performance-counter seconds, and
    completed column count into a JSON file under *trace_dir*.

    Returns timing and trace metadata that the parent merges.
    """
    import numpy as np

    configuration: dict[str, Any] = json.loads(configuration_json)
    dtype = np.dtype(configuration.get("dtype", "float64"))

    import pypbasex
    import pypbasex.basis_model as basis_module

    # --- monkeypatch _parallel_worker with tracing wrapper ---
    original_worker = basis_module._parallel_worker

    def _traced_worker(
        *,
        task_order: int,
        col_start: int,
        col_stop: int,
        fpath: str,
        sampling: str,
        grid: object,
        centers: "np.ndarray",
        fwhm: float,
        projection_step: float,
        projection_cutoff: float,
        dtype: object,
    ) -> int:
        """Time a projected-column task and return its completed column count.

        Forward the supplied basis and slice inputs to the real worker. Record
        start and finish times and the task identity in the benchmark trace.
        A failed task records -1 completed columns before propagating the error.
        """
        started_seconds = time.perf_counter()
        pid = os.getpid()

        def write_trace(completed_columns: int) -> None:
            """Write this task's timing and completed column count as a JSON file.

            Use the process ID, order, half-open column range and a nanosecond timestamp
            to construct the filename under the trace directory.
            """
            stopped_seconds = time.perf_counter()
            record = {
                "pid": pid,
                "task_order": task_order,
                "col_start": col_start,
                "col_stop": col_stop,
                "started_seconds": started_seconds,
                "stopped_seconds": stopped_seconds,
                "completed_columns": completed_columns,
            }
            filename = (
                f"pid_{pid}_order_{task_order}_"
                f"c{col_start}_{col_stop}_"
                f"ns_{time.time_ns()}.json"
            )
            trace_path = os.path.join(trace_dir, filename)
            with open(trace_path, "w") as trace_file:
                json.dump(record, trace_file)

        try:
            completed = original_worker(
                task_order=task_order,
                col_start=col_start,
                col_stop=col_stop,
                fpath=fpath,
                sampling=sampling,
                grid=grid,
                centers=centers,
                fwhm=fwhm,
                projection_step=projection_step,
                projection_cutoff=projection_cutoff,
                dtype=dtype,
            )
            write_trace(completed)
            return completed
        except Exception:
            write_trace(-1)
            raise

    basis_module._parallel_worker = _traced_worker  # type: ignore[assignment]

    try:
        basis_kw: dict[str, Any] = {
            "image_shape": tuple(configuration["image_shape"]),
            "legendre_orders": configuration["legendre_orders"],
            "sampling": configuration.get("sampling", "polar"),
            "rmax": configuration["rmax"],
            "radial_step": configuration["radial_step"],
            "n_theta": configuration["n_theta"],
            "projection_step": configuration["projection_step"],
            "dtype": dtype,
        }

        basis = pypbasex.PBasexBasis(**basis_kw)

        t0 = time.perf_counter()
        basis.prepare(n_jobs=worker_count, progress=False)
        wall = time.perf_counter() - t0

        # Collect trace files
        trace_files = sorted(f for f in os.listdir(trace_dir) if f.endswith(".json"))
        traces = []
        for trace_filename in trace_files:
            with open(os.path.join(trace_dir, trace_filename)) as trace_file:
                traces.append(json.load(trace_file))

        return {
            "wall_seconds": wall,
            "task_count": len(traces),
            "traces": traces,
        }
    finally:
        basis_module._parallel_worker = original_worker  # type: ignore[assignment]


def _run_subprocess(
    configuration: dict[str, Any],
    workers: int,
    trace_parent_dir: str,
) -> dict[str, Any]:
    """Launch an isolated subprocess for one (config, workers) tuple.

    The subprocess monkeypatches the production worker for tracing,
    builds the basis fresh, runs prepare() with the given worker count,
    and reports wall time plus per-task traces.
    """
    import tempfile

    # Create a private trace directory for this subprocess
    trace_dir = tempfile.mkdtemp(
        prefix=f".pbasex_trace_w{workers}_", dir=trace_parent_dir
    )

    configuration_json = json.dumps(configuration)
    script = f"""
import json, os, sys
sys.path.insert(0, {json.dumps(os.getcwd())})
os.makedirs({json.dumps(trace_dir)}, exist_ok=True)
from benchmarks.benchmark_prepare_global_queue import _run_one_prepare
result = _run_one_prepare(
    configuration_json={json.dumps(configuration_json)},
    worker_count={workers},
    trace_dir={json.dumps(trace_dir)},
)
json.dump(result, sys.stdout)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=600,
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
    )
    if completed.returncode != 0:
        raise RuntimeError(f"subprocess failed (workers={workers}): {completed.stderr}")
    return json.loads(completed.stdout)


def _compute_worker_finish_spread(traces: list[dict[str, Any]]) -> float | None:
    """Return the worker finish-time spread in performance-counter seconds.

    The value is the latest minus earliest final task stop time by PID within
    one subprocess run. Returns ``None`` when fewer than two PIDs exist.
    """
    if not traces:
        return None
    by_pid: dict[int, float] = {}
    for trace in traces:
        pid = trace["pid"]
        stopped_seconds = trace["stopped_seconds"]
        if pid not in by_pid or stopped_seconds > by_pid[pid]:
            by_pid[pid] = stopped_seconds
    if len(by_pid) < 2:
        return None
    stops = list(by_pid.values())
    return max(stops) - min(stops)


def _system_info() -> dict[str, Any]:
    """Return platform, machine, dependency versions and logical CPU count.

    Record Joblib as unavailable if it cannot be imported.
    """
    import numpy as np
    import scipy

    try:
        import joblib

        joblib_version = joblib.__version__
    except ImportError:
        joblib_version = "not installed"

    return {
        "platform": _platform.platform(),
        "machine": _platform.machine(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib_version,
        "logical_cpu_count": os.cpu_count(),
    }


def main() -> None:
    """Run the prepare scheduling benchmark and write the requested JSON report.

    Select the smoke or evaluation configuration. Execute repeated subprocess
    runs for each requested worker count and collect their task traces and timings.
    """
    from joblib import effective_n_jobs

    parser = argparse.ArgumentParser(description="prepare() scheduling benchmark")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--run-evaluation", action="store_true")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, -2])
    parser.add_argument("--repeats", type=_positive_int, default=1)
    parser.add_argument("--phase", type=str, required=True)
    parser.add_argument("--json", type=str, required=True)
    args = parser.parse_args()

    if args.smoke:
        configuration = SMOKE
        config_label = "smoke"
    else:
        configuration = EVALUATION
        config_label = "evaluation"

    import tempfile

    trace_parent = tempfile.mkdtemp(prefix=".pbasex_bench_")

    runs: dict[str, dict[str, Any]] = {}
    for worker_request in args.workers:
        worker_runs: list[dict[str, Any]] = []
        for _ in range(args.repeats):
            repeat_run = _run_subprocess(
                configuration,
                workers=worker_request,
                trace_parent_dir=trace_parent,
            )
            worker_runs.append(repeat_run)
        # Validate and aggregate independent repeats.
        wall_times = [repeat_run["wall_seconds"] for repeat_run in worker_runs]
        expected_columns = len(configuration["legendre_orders"]) * (
            configuration["rmax"] // configuration["radial_step"] + 1
        )
        task_counts = [repeat_run["task_count"] for repeat_run in worker_runs]
        worker_counts: list[int] = []
        finish_spreads: list[float] = []
        for repeat_index, repeat_run in enumerate(worker_runs):
            traces = repeat_run.get("traces", [])
            worker_counts.append(len({trace["pid"] for trace in traces}))
            spread = _compute_worker_finish_spread(traces)
            if spread is not None:
                finish_spreads.append(spread)
            total_columns = sum(
                trace["completed_columns"]
                for trace in traces
                if trace["completed_columns"] > 0
            )
            if worker_request != 1 and total_columns != expected_columns:
                raise RuntimeError(
                    f"workers={worker_request}, repeat={repeat_index}: traced columns "
                    f"{total_columns} != expected {expected_columns}"
                )
        if len(set(task_counts)) != 1:
            raise RuntimeError(
                f"workers={worker_request}: task counts differ across repeats: "
                f"{task_counts}"
            )

        runs[str(worker_request)] = {
            "effective_n_jobs": effective_n_jobs(worker_request),
            "wall_seconds": wall_times,
            "task_count": task_counts[0],
            "worker_count_observed": max(worker_counts),
            "worker_finish_spread_seconds": (
                statistics.median(finish_spreads) if finish_spreads else None
            ),
        }

    payload: dict[str, Any] = {
        "phase": args.phase,
        "configuration": {
            "label": config_label,
            **{key: value for key, value in configuration.items()},
        },
        "system": _system_info(),
        "runs": runs,
    }
    with open(args.json, "w") as f:
        json.dump(payload, f, indent=2)

    # Clean up trace directories
    import shutil

    shutil.rmtree(trace_parent, ignore_errors=True)


if __name__ == "__main__":
    main()
