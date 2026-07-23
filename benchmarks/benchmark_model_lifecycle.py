#!/usr/bin/env python3
"""Manual benchmark for the explicit basis–model lifecycle.

**Not** collected by pytest.  Run only with an explicit `--run-large` flag:

    uv run python benchmarks/benchmark_model_lifecycle.py --run-large

Canonical configuration
-----------------------
image_shape        = (1000, 1000)
legendre_orders    = [0, 1, 2, 3, 4, 5, 6]
dtype              = float64
fwhm               = 2.0
radial_step        = 2
projection_step    = 0.1
projection_cutoff  = 10.0
sampling           = polar and cartesian

Each case runs in its own subprocess.  Each timed phase runs five times.
Reports raw values, median, minimum, and maximum.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import platform
import sys
import time
import tracemalloc
from typing import Any

import numpy as np

import pypbasex

CANONICAL = {
    "image_shape": (1000, 1000),
    "legendre_orders": [0, 1, 2, 3, 4, 5, 6],
    "dtype": np.float64,
    "fwhm": 2.0,
    "radial_step": 2,
    "n_theta": 180,
    "projection_step": 0.1,
    "projection_cutoff": 10.0,
}

REPEATS = 5


def _timed(label: str, fn: Any, warmup: int = 0) -> dict[str, object]:
    for _ in range(warmup):
        fn()
    raw: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        raw.append(time.perf_counter() - t0)
    return {
        "label": label,
        "raw": raw,
        "median": float(np.median(raw)),
        "min": float(np.min(raw)),
        "max": float(np.max(raw)),
    }


def _rss_mb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_case(sampling: str, tmp_dir: str) -> dict[str, object]:
    """Run one benchmark case (polar or Cartesian)."""
    results: dict[str, object] = {"sampling": sampling}
    cfg = dict(CANONICAL)
    cfg["sampling"] = sampling

    # --- 0. System info ---
    results["system"] = {
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
    }
    try:
        import scipy

        results["system"]["scipy"] = scipy.__version__  # type: ignore[union-attr]
    except ImportError:
        pass

    # --- 1. Basis preparation ---
    basis: pypbasex.PBasexBasis | None = None

    def _do_prepare() -> None:
        nonlocal basis
        basis = pypbasex.PBasexBasis(**cfg)
        basis.prepare()

    tracemalloc.start()
    _do_prepare()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results["prepare"] = {
        "peak_rss_mb": _rss_mb(),
        "peak_traced_mb": peak_bytes / (1024 * 1024),
    }
    results["prepare"]["timing"] = _timed("prepare", _do_prepare, warmup=1)

    assert basis is not None and basis._projected is not None
    total_nnz = sum(csr.nnz for csr in basis._projected.values())
    total_elems = sum(csr.shape[0] * csr.shape[1] for csr in basis._projected.values())
    results["prepare"]["nnz"] = total_nnz
    results["prepare"]["density"] = total_nnz / total_elems if total_elems > 0 else 0.0

    # --- 2. Basis save ---
    basis_path = os.path.join(tmp_dir, f"bench_basis_{sampling}")

    results["basis_save"] = _timed("basis_save", lambda: basis.save(basis_path))
    basis_size = 0
    for root, _, files in os.walk(basis_path):
        for f in files:
            basis_size += os.path.getsize(os.path.join(root, f))
    results["basis_save"]["size_bytes"] = basis_size

    # --- 3. Basis load ---
    def _do_load() -> None:
        pypbasex.PBasexBasis.load(basis_path)

    results["basis_load"] = _timed("basis_load", _do_load, warmup=1)

    # --- 4. Factorize ---
    factorization_cases = [
        ("full", None, None, None),
        ("orders_only", [0, 2, 4, 6], None, None),
        ("radius_only", None, (0, 300), (0, 300)),
        ("combined", [0, 2, 4, 6], (0, 300), (20, 300)),
    ]

    fact_results: dict[str, object] = {}
    for name, orders, centers, fit in factorization_cases:

        def _do_fact() -> None:
            basis.factorize(
                legendre_orders=orders,
                radial_center_range=centers,
                fit_radius=fit,
            )

        fact_results[name] = _timed(f"factorize_{name}", _do_fact)

    results["factorize"] = fact_results

    # --- 5. Model save/load ---
    model = basis.factorize()
    model_path = os.path.join(tmp_dir, f"bench_model_{sampling}")

    for comp in ("compressed", "uncompressed"):
        results[f"model_save_{comp}"] = _timed(
            f"model_save_{comp}",
            lambda c=comp: model.save(model_path, compression=c),
        )
        size = 0
        for root, _, files in os.walk(model_path):
            for f in files:
                size += os.path.getsize(os.path.join(root, f))
        results[f"model_save_{comp}_size_bytes"] = size

        results[f"model_load_{comp}"] = _timed(
            f"model_load_{comp}",
            lambda p=model_path: pypbasex.PBasex.load(p),
            warmup=1,
        )

    # --- 6. Transform ---
    image = np.ones(CANONICAL["image_shape"], dtype=CANONICAL["dtype"])
    results["transform"] = _timed("transform", lambda: model.transform(image), warmup=1)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="pypBasex lifecycle benchmark")
    parser.add_argument(
        "--run-large",
        action="store_true",
        help="Actually run the large benchmark (required)",
    )
    parser.add_argument(
        "--sampling",
        choices=("polar", "cartesian", "both"),
        default="both",
    )
    parser.add_argument("--tmp-dir", default=None, help="Scratch directory")
    args = parser.parse_args()

    if not args.run_large:
        print("Pass --run-large to execute the canonical benchmark.")
        print("WARNING: requires several GiB of RAM.")
        return

    tmp = args.tmp_dir or os.environ.get("TMPDIR", "/tmp")
    os.makedirs(tmp, exist_ok=True)

    samplings = ["polar", "cartesian"] if args.sampling == "both" else [args.sampling]

    all_results: dict[str, object] = {}
    for sampling in samplings:
        print(f"\n{'=' * 60}")
        print(f"  Running {sampling} case ...")
        print(f"{'=' * 60}\n")
        # Run in subprocess for clean memory measurement
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(1) as pool:
            result = pool.apply(run_case, (sampling, tmp))
        all_results[sampling] = result
        _print_case(result)

    print("\nBenchmark complete.")


def _print_case(result: dict[str, object]) -> None:
    sampling = result["sampling"]
    prep = result.get("prepare", {})
    prep_t = prep.get("timing", {}) if isinstance(prep, dict) else {}
    print(f"--- {sampling} ---")
    if isinstance(prep, dict):
        print(
            f"  prepare: {prep_t.get('median', '?'):.3f}s "
            f"(peak RSS {prep.get('peak_rss_mb', '?'):.0f} MB, "
            f"nnz={prep.get('nnz', '?')})"
        )
    bs = result.get("basis_save", {})
    if isinstance(bs, dict):
        print(
            f"  basis save: {bs.get('median', '?'):.3f}s "
            f"({bs.get('size_bytes', 0) / 1024 / 1024:.1f} MiB)"
        )
    bl = result.get("basis_load", {})
    if isinstance(bl, dict):
        print(f"  basis load (metadata): {bl.get('median', '?'):.3f}s")
    fact = result.get("factorize", {})
    if isinstance(fact, dict):
        for name, t in fact.items():  # type: ignore[assignment]
            if isinstance(t, dict):
                print(f"  factorize/{name}: {t.get('median', '?'):.3f}s")
    tr = result.get("transform", {})
    if isinstance(tr, dict):
        print(f"  transform: {tr.get('median', '?'):.3f}s")


if __name__ == "__main__":
    main()
