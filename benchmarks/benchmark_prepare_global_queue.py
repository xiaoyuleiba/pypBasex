"""PBasexBasis.prepare() parallel scheduling benchmark.

Each (config, worker-count) tuple runs in its own subprocess so peak RSS
and task timings are uncontaminated. The subprocess monkeypatches the
production ``_parallel_worker`` to record per-task start/stop timestamps.
The parent assembles results and writes JSON.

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


def _effective_n_jobs(n_jobs: int) -> int:
    """Return the effective number of workers using joblib."""
    if n_jobs == 1:
        return 1
    from joblib import effective_n_jobs

    return effective_n_jobs(n_jobs)


def _run_one_prepare(
    *,
    cfg_json: str,
    worker_count: int,
    trace_dir: str,
) -> dict[str, Any]:
    """Run one basis.prepare() timing for *worker_count* inside a subprocess.

    Monkeypatches ``_parallel_worker`` to record per-task ``(pid, task_order,
    col_start, col_stop, started, stopped, completed_columns)`` into a JSON
    file under *trace_dir*.

    Returns timing and trace metadata that the parent merges.
    """
    import numpy as np

    cfg: dict[str, Any] = json.loads(cfg_json)
    dtype = np.dtype(cfg.get("dtype", "float64"))

    import pypbasex
    import pypbasex.basis_model as _bm

    # --- monkeypatch _parallel_worker with tracing wrapper ---
    original_worker = _bm._parallel_worker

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
        started = time.perf_counter()
        pid = os.getpid()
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
            stopped = time.perf_counter()
            record = {
                "pid": pid,
                "task_order": task_order,
                "col_start": col_start,
                "col_stop": col_stop,
                "started": started,
                "stopped": stopped,
                "completed_columns": completed,
            }
            fname = (
                f"pid_{pid}_order_{task_order}_"
                f"c{col_start}_{col_stop}_"
                f"ns_{time.time_ns()}.json"
            )
            trace_path = os.path.join(trace_dir, fname)
            with open(trace_path, "w") as fh:
                json.dump(record, fh)
            return completed
        except Exception:
            stopped = time.perf_counter()
            record = {
                "pid": pid,
                "task_order": task_order,
                "col_start": col_start,
                "col_stop": col_stop,
                "started": started,
                "stopped": stopped,
                "completed_columns": -1,
            }
            fname = (
                f"pid_{pid}_order_{task_order}_"
                f"c{col_start}_{col_stop}_"
                f"ns_{time.time_ns()}.json"
            )
            trace_path = os.path.join(trace_dir, fname)
            with open(trace_path, "w") as fh:
                json.dump(record, fh)
            raise

    _bm._parallel_worker = _traced_worker  # type: ignore[assignment]

    try:
        basis_kw: dict[str, Any] = {
            "image_shape": tuple(cfg["image_shape"]),
            "legendre_orders": cfg["legendre_orders"],
            "sampling": cfg.get("sampling", "polar"),
            "rmax": cfg["rmax"],
            "radial_step": cfg["radial_step"],
            "n_theta": cfg["n_theta"],
            "projection_step": cfg["projection_step"],
            "dtype": dtype,
        }

        basis = pypbasex.PBasexBasis(**basis_kw)

        t0 = time.perf_counter()
        basis.prepare(n_jobs=worker_count, progress=False)
        wall = time.perf_counter() - t0

        # Collect trace files
        trace_files = sorted(f for f in os.listdir(trace_dir) if f.endswith(".json"))
        traces = []
        for tf in trace_files:
            with open(os.path.join(trace_dir, tf)) as fh:
                traces.append(json.load(fh))

        return {
            "wall_seconds": wall,
            "task_count": len(traces),
            "traces": traces,
        }
    finally:
        _bm._parallel_worker = original_worker  # type: ignore[assignment]


def _run_subprocess(
    cfg: dict[str, Any],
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

    cfg_json = json.dumps(cfg)
    script = f"""
import json, os, sys
sys.path.insert(0, {json.dumps(os.getcwd())})
os.makedirs({json.dumps(trace_dir)}, exist_ok=True)
from benchmarks.benchmark_prepare_global_queue import _run_one_prepare
result = _run_one_prepare(
    cfg_json={json.dumps(cfg_json)},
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
    result = json.loads(completed.stdout)
    result["trace_dir"] = trace_dir
    return result


def _compute_worker_finish_spread(traces: list[dict[str, Any]]) -> float | None:
    """Compute the difference between the latest and earliest final task
    stop time, grouped by PID.  Returns None when fewer than 2 PIDs exist.
    """
    if not traces:
        return None
    by_pid: dict[int, float] = {}
    for rec in traces:
        pid = rec["pid"]
        stopped = rec["stopped"]
        if pid not in by_pid or stopped > by_pid[pid]:
            by_pid[pid] = stopped
    if len(by_pid) < 2:
        return None
    stops = list(by_pid.values())
    return max(stops) - min(stops)


def _system_info() -> dict[str, Any]:
    import numpy as np
    import scipy

    try:
        import joblib

        jl_ver = joblib.__version__
    except ImportError:
        jl_ver = "not installed"

    return {
        "platform": _platform.platform(),
        "machine": _platform.machine(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": jl_ver,
        "logical_cpu_count": os.cpu_count(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="prepare() scheduling benchmark")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--run-evaluation", action="store_true")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, -2])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--phase", type=str, required=True)
    parser.add_argument("--json", type=str, required=True)
    args = parser.parse_args()

    if args.smoke:
        cfg = SMOKE
        config_label = "smoke"
    else:
        cfg = EVALUATION
        config_label = "evaluation"

    import tempfile

    trace_parent = tempfile.mkdtemp(prefix=".pbasex_bench_")

    runs: dict[str, dict[str, Any]] = {}
    for w in args.workers:
        w_runs: list[dict[str, Any]] = []
        for _ in range(args.repeats):
            sub = _run_subprocess(cfg, workers=w, trace_parent_dir=trace_parent)
            w_runs.append(sub)
        # Aggregate across repeats
        wall_times = [r["wall_seconds"] for r in w_runs]
        all_traces = []
        for r in w_runs:
            all_traces.extend(r.get("traces", []))
        pids = sorted({t["pid"] for t in all_traces})
        finish_spread = _compute_worker_finish_spread(all_traces)

        total_columns = sum(
            t["completed_columns"] for t in all_traces if t["completed_columns"] > 0
        )
        expected_columns = len(cfg["legendre_orders"]) * (
            cfg["rmax"] // cfg["radial_step"] + 1
        )
        if w != 1 and total_columns != expected_columns:
            raise RuntimeError(
                f"workers={w}: traced columns {total_columns} != "
                f"expected {expected_columns}"
            )

        runs[str(w)] = {
            "effective_n_jobs": _effective_n_jobs(w),
            "wall_seconds": wall_times,
            "task_count": w_runs[0]["task_count"],
            "worker_count_observed": len(pids),
            "worker_finish_spread_seconds": finish_spread,
        }

    payload: dict[str, Any] = {
        "phase": args.phase,
        "configuration": {
            "label": config_label,
            **{k: v for k, v in cfg.items()},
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
