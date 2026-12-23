"""Serial versus parallel projection benchmark for pBasex.

Each (case, image-size, worker-count) tuple runs in its own subprocess so
peak RSS is uncontaminated.  The parent assembles results and writes JSON.

Usage:
    python benchmarks/benchmark_calc_projection_parallel.py --smoke
    python benchmarks/benchmark_calc_projection_parallel.py --run-evaluation
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

SMOKE = {
    "image_shape": (30, 30),
    "legendre_orders": [0, 2],
    "rmax": 14,
    "radial_step": 2,
    "n_theta": 30,
    "projection_step": 0.1,
}

EVALUATION = [
    {
        "label": "120x120",
        "image_shape": (120, 120),
        "legendre_orders": [0, 2, 4, 6],
        "rmax": 59,
        "radial_step": 2,
        "n_theta": 60,
        "projection_step": 0.1,
        "dtype": "float64",
    },
    {
        "label": "240x240",
        "image_shape": (240, 240),
        "legendre_orders": [0, 2, 4, 6],
        "rmax": 119,
        "radial_step": 2,
        "n_theta": 60,
        "projection_step": 0.1,
        "dtype": "float64",
    },
]


def _regression_assertions(model: Any, result: Any) -> dict[str, bool]:
    """Return Boolean checks that identify the intended projection path.

    Check the stored origin and result fields. For Cartesian sampling, check
    whether valid reflected column coordinates require interpolation.
    """
    import numpy as np

    checks: dict[str, bool] = {}
    # Origin must genuinely be subpixel for Cartesian subpixel cases
    origin = model.geometry.origin
    checks["origin_is_float_tuple"] = (
        isinstance(origin, tuple)
        and isinstance(origin[0], float)
        and isinstance(origin[1], float)
    )
    checks["origin_column_is_subpixel"] = origin[1] != float(int(origin[1]))

    # Projection uses interpolation for fractional reflection
    from pypbasex.sampling import CartesianSamplingGrid

    if isinstance(model._grid, CartesianSamplingGrid):
        reflected = model._grid.reflected_columns[model._grid.valid]
        rounded = np.rint(reflected)
        all_integer_reflected = bool(
            np.all(reflected == rounded)
            and np.all(rounded >= 0)
            and np.all(rounded < model.geometry.image_shape[1])
        )
        checks["uses_interpolation"] = not all_integer_reflected

    # fitted_input and sliced exist on result
    checks["result_has_fitted_input"] = result.fitted_input is not None
    checks["result_has_no_calc_projection"] = not hasattr(result, "calc_projection")

    return checks


def _run_one_worker(
    *,
    cfg_json: str,
    worker_count: int,
    repeats: int,
) -> dict[str, Any]:
    """Run one projection timing for *worker_count*, returning all metrics.

    *worker_count == 1* uses the serial ``model.project_cartesian()`` path.
    *worker_count >= 2* uses processes for integration and threads for interpolation.
    """
    import numpy as np

    cfg: dict[str, Any] = json.loads(cfg_json)
    dtype = np.dtype(cfg.get("dtype", "float64"))

    import pypbasex

    basis_kw: dict[str, Any] = {
        "image_shape": tuple(cfg["image_shape"]),
        "legendre_orders": cfg["legendre_orders"],
        "sampling": cfg.get("sampling", "polar"),
        "rmax": cfg["rmax"],
        "radial_step": cfg["radial_step"],
        "projection_step": cfg["projection_step"],
        "dtype": dtype,
    }
    if "n_theta" in cfg:
        basis_kw["n_theta"] = cfg["n_theta"]
    if "origin" in cfg:
        basis_kw["origin"] = tuple(cfg["origin"])

    basis = pypbasex.PBasexBasis(**basis_kw).prepare(progress=False)
    model = basis.factorize(progress=False)

    image = np.ones(cfg["image_shape"], dtype=dtype)
    result = model.transform(image, progress=False)
    serial_projection = model.project_cartesian(result, n_jobs=1, progress=False)

    regression = _regression_assertions(model, result)

    # --- measure ---
    raw_times: list[float] = []
    worker_projection: np.ndarray | None = None

    inside_count = int(np.count_nonzero(serial_projection != 0.0))

    # Warmup, then time the production method for every worker count.
    model.project_cartesian(result, n_jobs=worker_count, progress=False)
    for _ in range(repeats):
        t0 = time.perf_counter()
        worker_projection = model.project_cartesian(
            result,
            n_jobs=worker_count,
            progress=False,
        )
        raw_times.append(time.perf_counter() - t0)

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    equivalent: bool = True
    if worker_count != 1 and worker_projection is not None:
        equivalent = bool(
            np.allclose(serial_projection, worker_projection, rtol=1e-13, atol=1e-13)
        )

    return {
        "raw": raw_times,
        "median": float(np.median(raw_times)) if raw_times else None,
        "equivalent": equivalent,
        "peak_rss_native": peak_rss,
        "inside_count": inside_count,
        "regression": regression,
    }


def _run_subprocess(cfg: dict[str, Any], workers: int, repeats: int) -> dict[str, Any]:
    """Launch an isolated subprocess for one (case, image-size, workers) tuple.

    The subprocess builds the model fresh, runs the projection with
    the given worker count, and reports uncontaminated peak RSS.
    """
    cfg_json = json.dumps(cfg)
    script = f"""
import json, sys
sys.path.insert(0, {json.dumps(os.getcwd())})
from benchmarks.benchmark_calc_projection_parallel import _run_one_worker
result = _run_one_worker(
    cfg_json={json.dumps(cfg_json)},
    worker_count={workers},
    repeats={repeats},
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


def _system_info() -> dict[str, Any]:
    """Collect dependency versions, CPU count and available BLAS metadata.

    Use NumPy build configuration and threadpoolctl information when available.
    Return a mapping suitable for the benchmark's JSON report.
    """
    import multiprocessing
    import platform

    import joblib
    import numpy as np
    import scipy

    jl_ver = joblib.__version__

    # Capture real BLAS configuration
    blas_info: dict[str, str] = {}
    try:
        np_show = np.show_config(mode="dicts")
        blas_info["numpy_show_config"] = str(np_show)
    except Exception:
        pass

    # Also try threadpoolctl for BLAS info
    try:
        from threadpoolctl import threadpool_info

        blas_info["threadpoolctl"] = str(threadpool_info())
    except Exception:
        pass

    return {
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": jl_ver,
        "cpu_count": multiprocessing.cpu_count(),
        "blas": blas_info,
    }


def main() -> None:
    """Run full-detector projection benchmarks for the requested worker counts.

    Choose smoke or evaluation workloads from the CLI. Compare polar and
    subpixel Cartesian cases across processes and optionally write a JSON report.
    """
    parser = argparse.ArgumentParser(description="calc_projection parallel benchmark")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--run-evaluation", action="store_true")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()

    authoritative = args.run_evaluation

    if args.smoke:
        smoke_polar = dict(SMOKE, sampling="polar")
        # Default detector center shifted horizontally by +0.25 pixels.
        # For square n, centre = (n-1)/2, origin = (centre, centre + 0.25).
        n_smoke = SMOKE["image_shape"][0]
        centre_smoke = (n_smoke - 1) / 2.0
        smoke_cart = dict(
            SMOKE,
            sampling="cartesian",
            origin=(centre_smoke, centre_smoke + 0.25),
        )
        configs = [smoke_polar, smoke_cart]
        case_labels = ["polar", "cartesian_subpixel"]
        repeats = args.repeats
    else:
        configs = []
        case_labels = []
        for eval_cfg in EVALUATION:
            label = eval_cfg["label"]
            configs.append(dict(eval_cfg, sampling="polar"))
            case_labels.append(f"{label}_polar")
            n_eval = eval_cfg["image_shape"][0]
            centre_eval = (n_eval - 1) / 2.0
            cart_cfg = dict(eval_cfg, sampling="cartesian")
            cart_cfg["origin"] = (centre_eval, centre_eval + 0.25)
            configs.append(cart_cfg)
            case_labels.append(f"{label}_cartesian_subpixel")
        repeats = args.repeats

    cases: dict[str, Any] = {}
    for case_label, cfg in zip(case_labels, configs):
        case_result: dict[str, Any] = {
            "cfg": {
                k: v for k, v in cfg.items() if k not in ("dtype",) or v != "float64"
            },
            "timings": {},
            "equivalent": {},
            "peak_rss_native": {},
            "regression": {},
            "speedup": {},
            "rss_ratio": {},
        }
        for w in args.workers:
            sub = _run_subprocess(cfg, workers=w, repeats=repeats)
            case_result["timings"][str(w)] = {
                "raw": sub["raw"],
                "median": sub["median"],
            }
            case_result["equivalent"][str(w)] = sub["equivalent"]
            case_result["peak_rss_native"][str(w)] = sub["peak_rss_native"]
            if w == 1:
                case_result["regression"] = sub.get("regression", {})
                case_result["inside_count"] = sub.get("inside_count")
            serial_median = case_result["timings"].get("1", {}).get("median")
            if serial_median and sub["median"]:
                case_result["speedup"][str(w)] = round(serial_median / sub["median"], 3)
            serial_rss = case_result["peak_rss_native"].get("1", 1)
            w_rss = sub["peak_rss_native"]
            case_result["rss_ratio"][str(w)] = round(w_rss / max(serial_rss, 1), 3)

        cases[case_label] = case_result

    payload: dict[str, Any] = {
        "authoritative": authoritative,
        "cases": cases,
        "system": _system_info(),
        "rss_methodology": {
            "method": "resource.getrusage(resource.RUSAGE_SELF).ru_maxrss",
            "platform_note": sys.platform,
            "macos_units": "bytes",
            "linux_units": "kilobytes",
            "limitation": (
                "RUSAGE_SELF captures only the coordinator subprocess, "
                "not loky child worker processes. Peak RSS for parallel "
                "workers may be underestimated."
            ),
        },
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=2)
    else:
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
