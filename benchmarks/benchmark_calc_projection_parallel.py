"""Serial versus loky coordinate-block feasibility benchmark for pBasex projection.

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


# ── Worker run inside subprocess ───────────────────────────────────────────


def _project_coordinate_block(
    *,
    indices: "np.ndarray",  # type: ignore[name-defined]
    radii: "np.ndarray",  # type: ignore[name-defined]
    cosine: "np.ndarray",  # type: ignore[name-defined]
    centers: "np.ndarray",  # type: ignore[name-defined]
    orders: "np.ndarray",  # type: ignore[name-defined]
    coefficients: "np.ndarray",  # type: ignore[name-defined]
    fwhm: float,
    projection_step: float,
    projection_cutoff: float,
    dtype: object,
) -> "tuple[np.ndarray, np.ndarray]":  # type: ignore[name-defined]
    """Evaluate one coordinate block, returning (indices, values)."""
    import numpy as np

    from pypbasex.projection import (
        project_cartesian_block,  # type: ignore[import-untyped]
    )

    resolved = np.dtype(dtype)
    values = np.zeros(indices.size, dtype=resolved)
    for order_index, order in enumerate(orders):
        block = project_cartesian_block(
            radii[indices],
            cosine[indices],
            centers,
            int(order),
            fwhm=fwhm,
            projection_step=projection_step,
            projection_cutoff=projection_cutoff,
            dtype=resolved,
        )
        values += block @ coefficients[order_index]
    return indices, values


def _regression_assertions(model: Any, result: Any) -> dict[str, bool]:
    """Verify the model configuration matches what the benchmark intends."""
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

    # Projection must use the direct path (not fast reflection)
    from pypbasex.sampling import CartesianSamplingGrid

    if isinstance(model._grid, CartesianSamplingGrid):
        reflected = model._grid.reflected_columns[model._grid.valid]
        rounded = np.rint(reflected)
        all_integer_reflected = bool(
            np.all(reflected == rounded)
            and np.all(rounded >= 0)
            and np.all(rounded < model.geometry.image_shape[1])
        )
        checks["uses_direct_path"] = not all_integer_reflected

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

    *worker_count == 1* uses the serial ``model.project()`` path.
    *worker_count >= 2* uses the experimental ``loky`` coordinate-block path.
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
    serial_projection = model.project(result, progress=False)

    regression = _regression_assertions(model, result)

    # --- measure ---
    raw_times: list[float] = []
    worker_values: np.ndarray | None = None

    inside_count = int(np.count_nonzero(serial_projection != 0.0))

    if worker_count == 1:
        # Serial path — warmup then timed
        model.project(result, progress=False)
        for _ in range(repeats):
            t0 = time.perf_counter()
            model.project(result, progress=False)
            raw_times.append(time.perf_counter() - t0)
    else:
        from joblib import Parallel, delayed, parallel_config

        rows, columns = np.indices(model.geometry.image_shape, dtype=model.dtype)
        radius = np.hypot(
            columns - model.geometry.origin[1],
            model.geometry.origin[0] - rows,
        )
        inside = np.flatnonzero(radius.ravel() <= model.geometry.rmax)
        flat_radii = radius.ravel()[inside]
        cosine = np.zeros_like(radius)
        np.divide(
            model.geometry.origin[0] - rows,
            radius,
            out=cosine,
            where=radius > 0.0,
        )
        flat_cosine = cosine.ravel()[inside]
        indices = np.arange(inside.size)
        chunks = np.array_split(indices, worker_count)
        chunks = [c for c in chunks if len(c) > 0]

        task_kwargs = dict(
            radii=flat_radii,
            cosine=flat_cosine,
            centers=model.radial_centers,
            orders=model.legendre_orders,
            coefficients=result.coefficients,
            fwhm=model.fwhm,
            projection_step=model.projection_step,
            projection_cutoff=model.projection_cutoff,
            dtype=model.dtype,
        )
        tasks = [{"indices": c, **task_kwargs} for c in chunks]

        # Warmup
        with parallel_config(backend="loky", inner_max_num_threads=1):
            Parallel(n_jobs=worker_count)(
                delayed(_project_coordinate_block)(**task) for task in tasks
            )

        for _ in range(repeats):
            t0 = time.perf_counter()
            with parallel_config(backend="loky", inner_max_num_threads=1):
                completed = Parallel(n_jobs=worker_count)(
                    delayed(_project_coordinate_block)(**task) for task in tasks
                )
            flat = np.zeros(inside.size, dtype=model.dtype)
            for idx, vals in completed:
                flat[idx] = vals
            worker_values = flat.copy()
            raw_times.append(time.perf_counter() - t0)

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    equivalent: bool = True
    if worker_values is not None:
        worker_projection = np.zeros(model.geometry.image_shape, dtype=model.dtype)
        worker_projection.ravel()[serial_projection.ravel() != 0.0] = worker_values
        # Actually, let's compute inside mask the same way for comparison
        rows, columns = np.indices(model.geometry.image_shape, dtype=model.dtype)
        radius = np.hypot(
            columns - model.geometry.origin[1],
            model.geometry.origin[0] - rows,
        )
        inside = np.flatnonzero(radius.ravel() <= model.geometry.rmax)
        worker_proj_flat = np.zeros(radius.size, dtype=model.dtype)
        worker_proj_flat[inside] = worker_values
        worker_projection = worker_proj_flat.reshape(model.geometry.image_shape)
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
    import multiprocessing
    import platform

    import numpy as np
    import scipy

    try:
        import joblib

        jl_ver = joblib.__version__
    except ImportError:
        jl_ver = None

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
