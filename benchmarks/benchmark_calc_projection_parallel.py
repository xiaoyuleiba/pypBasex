"""Serial versus loky coordinate-block feasibility benchmark for pBasex projection.

Usage:
    python benchmarks/benchmark_calc_projection_parallel.py --smoke
    python benchmarks/benchmark_calc_projection_parallel.py --run-evaluation
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from typing import Any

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
        "dtype": np.float64,
    },
    {
        "label": "240x240",
        "image_shape": (240, 240),
        "legendre_orders": [0, 2, 4, 6],
        "rmax": 119,
        "radial_step": 2,
        "n_theta": 60,
        "projection_step": 0.1,
        "dtype": np.float64,
    },
]


def _project_coordinate_block(
    *,
    indices: np.ndarray,
    radii: np.ndarray,
    cosine: np.ndarray,
    centers: np.ndarray,
    orders: np.ndarray,
    coefficients: np.ndarray,
    fwhm: float,
    projection_step: float,
    projection_cutoff: float,
    dtype: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one coordinate block, returning (indices, values)."""
    from pypbasex.projection import project_cartesian_block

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


def _time_one(model: Any, result: Any, repeats: int) -> dict[str, Any]:
    """Time the serial project path."""
    raw_times: list[float] = []
    # Warmup
    model.project(result, progress=False)
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.project(result, progress=False)
        raw_times.append(time.perf_counter() - t0)
    return {
        "raw": raw_times,
        "median": float(np.median(raw_times)),
    }


def _time_parallel(
    model: Any,
    result: Any,
    workers: int,
    repeats: int,
) -> dict[str, Any]:
    """Time the experimental loky parallel path."""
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
    chunks = np.array_split(indices, workers)
    # Drop empty chunks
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

    raw_times: list[float] = []
    worker_values: np.ndarray | None = None

    # Warmup
    with parallel_config(backend="loky", inner_max_num_threads=1):
        completed = Parallel(n_jobs=workers)(
            delayed(_project_coordinate_block)(**task) for task in tasks
        )
    flat = np.zeros(inside.size, dtype=model.dtype)
    for idx, vals in completed:
        flat[idx] = vals
    worker_values = flat.copy()

    for _ in range(repeats):
        t0 = time.perf_counter()
        with parallel_config(backend="loky", inner_max_num_threads=1):
            completed = Parallel(n_jobs=workers)(
                delayed(_project_coordinate_block)(**task) for task in tasks
            )
        flat = np.zeros(inside.size, dtype=model.dtype)
        for idx, vals in completed:
            flat[idx] = vals
        worker_values = flat.copy()
        raw_times.append(time.perf_counter() - t0)

    return {
        "raw": raw_times,
        "median": float(np.median(raw_times)),
        "values": worker_values,
    }


def _run_case(
    cfg: dict[str, Any], workers: list[int], repeats: int, authoritative: bool
) -> dict[str, Any]:
    """Run one evaluation case (polar or Cartesian subpixel)."""
    import pypbasex

    basis = pypbasex.PBasexBasis(
        image_shape=cfg["image_shape"],
        legendre_orders=cfg["legendre_orders"],
        sampling=cfg.get("sampling", "polar"),
        rmax=cfg["rmax"],
        radial_step=cfg["radial_step"],
        n_theta=cfg.get("n_theta", 60),
        projection_step=cfg["projection_step"],
        dtype=cfg.get("dtype", np.float64),
    ).prepare(progress=False)
    model = basis.factorize(progress=False)

    image = np.ones(cfg["image_shape"], dtype=cfg.get("dtype", np.float64))
    result = model.transform(image, progress=False)
    serial_projection = model.project(result, progress=False)

    timings: dict[str, Any] = {}
    equivalent: dict[str, bool] = {}

    for w in workers:
        if w == 1:
            t = _time_one(model, result, repeats)
        else:
            t = _time_parallel(model, result, w, repeats)
        timings[str(w)] = {"raw": t["raw"], "median": t["median"]}
        if "values" in t:
            worker_projection = np.zeros(model.geometry.image_shape, dtype=model.dtype)
            rows, columns = np.indices(model.geometry.image_shape, dtype=model.dtype)
            radius = np.hypot(
                columns - model.geometry.origin[1],
                model.geometry.origin[0] - rows,
            )
            inside = np.flatnonzero(radius.ravel() <= model.geometry.rmax)
            flat = worker_projection.ravel()
            flat[inside] = t["values"]
            eq = np.allclose(
                serial_projection, worker_projection, rtol=1e-13, atol=1e-13
            )
            equivalent[str(w)] = bool(eq)
        else:
            equivalent[str(w)] = True

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"timings": timings, "equivalent": equivalent, "peak_rss_kb": peak_rss}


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

    blas_info: dict[str, str] = {}
    try:
        blas_info["numpy_config"] = str(np.__config__.openblas_info)  # type: ignore[attr-defined]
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
        repeats = args.repeats
    else:
        repeats = args.repeats

    cases: dict[str, Any] = {}
    if args.smoke:
        # Polar case
        cases["polar"] = _run_case(
            dict(SMOKE),
            workers=args.workers,
            repeats=repeats,
            authoritative=False,
        )
        # Cartesian subpixel case
        cart_cfg = dict(SMOKE)
        cart_cfg["sampling"] = "cartesian"
        cart_cfg["origin"] = (SMOKE["rmax"] + 1 + 0.25, SMOKE["rmax"] + 1)
        cases["cartesian_subpixel"] = _run_case(
            cart_cfg,
            workers=args.workers,
            repeats=repeats,
            authoritative=False,
        )
    else:
        for eval_cfg in EVALUATION:
            label = eval_cfg["label"]
            # Polar
            cases[f"{label}_polar"] = _run_case(
                eval_cfg,
                workers=args.workers,
                repeats=repeats,
                authoritative=True,
            )
            # Cartesian subpixel
            cart_cfg = dict(eval_cfg)
            cart_cfg["sampling"] = "cartesian"
            cart_cfg["origin"] = (
                eval_cfg["rmax"] + 1 + 0.25,
                eval_cfg["rmax"] + 1,
            )
            cases[f"{label}_cartesian_subpixel"] = _run_case(
                cart_cfg,
                workers=args.workers,
                repeats=repeats,
                authoritative=True,
            )

    payload: dict[str, Any] = {
        "authoritative": authoritative,
        "cases": cases,
        "system": _system_info(),
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=2)
    else:
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
