#!/usr/bin/env python3
"""Manual benchmark for the explicit basis-model lifecycle.

Not collected by pytest. Run with flags:

    uv run python benchmarks/benchmark_model_lifecycle.py --smoke --sampling both --repeats 1
    uv run python benchmarks/benchmark_model_lifecycle.py --run-large

Reports shapes, byte counts, per-order density, rank, singular-value range,
system/BLAS/memory info, load-reuse, and numerical equivalence.
"""

from __future__ import annotations

import argparse
import json as json_mod
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
import uuid
from typing import Any

import numpy as np

import pypbasex

# ---------------------------------------------------------------------------
# Canonical configuration (large, multi-GiB)
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Smoke configuration (small, CI-friendly)
# ---------------------------------------------------------------------------
SMOKE = {
    "image_shape": (30, 30),
    "legendre_orders": [0, 2],
    "dtype": np.float64,
    "fwhm": 2.0,
    "radial_step": 2,
    "n_theta": 30,
    "projection_step": 0.1,
    "projection_cutoff": 10.0,
}


def _timed(fn: Any, warmup: int = 0, repeats: int = 5) -> dict[str, object]:
    """Run a zero-argument callable and summarize its measured wall time.

    Discard ``warmup`` calls before taking ``repeats`` measurements. Return raw,
    median, minimum and maximum durations in seconds and the sample count.
    """
    for _ in range(warmup):
        fn()
    raw: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        raw.append(time.perf_counter() - t0)
    return {
        "raw_s": raw,
        "median_s": float(np.median(raw)),
        "min_s": float(np.min(raw)),
        "max_s": float(np.max(raw)),
        "repeats": repeats,
    }


def _rss_mb() -> float:
    """Return the current process's peak resident set size in MiB.

    Normalize the OS units reported by getrusage, bytes on macOS and KiB on Linux.
    """
    import resource

    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _measure_load_rss_subprocess(load_target: str) -> float:
    """Measure peak RSS (MiB) of ``PBasex.load`` in a clean subprocess.

    Uses a separate Python process so *ru_maxrss* is not contaminated by
    previous load runs.  ``run_case`` executes inside a ``multiprocessing``
    worker (daemon), so we must use ``subprocess`` rather than another
    ``multiprocessing.Pool``.
    """
    code = (
        "import resource, sys; "
        "from pypbasex import PBasex; "
        "PBasex.load(sys.argv[1]); "
        "rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; "
        f"divisor = {1024.0 * 1024.0!r} if sys.platform == 'darwin' else 1024.0; "
        "print(rss / divisor)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, load_target],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"subprocess load failed: {result.stderr.strip()}")
    try:
        return float(result.stdout.strip())
    except ValueError:
        raise RuntimeError(
            f"could not parse RSS from subprocess output: {result.stdout!r}"
        )


def _blas_info() -> dict[str, str]:
    """Collect scalar build and BLAS/LAPACK settings from SciPy and NumPy.

    Return string-valued entries for available settings. Omit sources whose
    configuration cannot be read.
    """
    info: dict[str, str] = {}
    try:
        import scipy

        cfg = scipy.show_config(mode="dicts")  # type: ignore[attr-defined]
        for section in ("Build", "BLAS", "LAPACK"):
            d = cfg.get(section, {})
            if isinstance(d, dict):
                for k, v in d.items():
                    if isinstance(v, (str, int, float)):
                        info[f"{section}:{k}"] = str(v)
    except Exception:
        pass
    try:
        np_cfg = np.show_config(mode="dicts")  # type: ignore[attr-defined]
        for section in ("Build", "BLAS", "LAPACK"):
            d = np_cfg.get(section, {})
            if isinstance(d, dict):
                for k, v in d.items():
                    key = f"numpy_{section}:{k}"
                    if key not in info and isinstance(v, (str, int, float)):
                        info[key] = str(v)
    except Exception:
        pass
    return info


def _dir_size(path: str) -> int:
    """Sum the byte sizes of files under a benchmark artifact directory.

    Traverse subdirectories and return the sum of file lengths.
    """
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def run_case(cfg: dict[str, object], tmp_dir: str, repeats: int) -> dict[str, object]:
    """Benchmark the lifecycle for one detector and basis configuration.

    Use ``tmp_dir`` for scratch artifacts and ``repeats`` for per-operation timing.
    Return the sampling mode, timings, memory and storage metrics, and checks
    comparing in-memory results to both persisted model formats.
    """
    sampling = str(cfg.get("sampling", "polar"))
    results: dict[str, object] = {"sampling": sampling}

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
    results["system"]["blas"] = _blas_info()
    results["config"] = {
        k: (str(v) if isinstance(v, np.dtype) else v) for k, v in cfg.items()
    }

    # Session temp root
    session_root = tempfile.mkdtemp(prefix="pypbasex-bench-", dir=tmp_dir)
    counter = [0]  # mutable counter for unique names

    def _unique_target(prefix: str) -> str:
        """Allocate an unused scratch path named from the
        supplied prefix and counter.
        """
        counter[0] += 1
        return os.path.join(
            session_root, f"{prefix}_{counter[0]}_{uuid.uuid4().hex[:8]}"
        )

    try:
        # --- 1. Basis preparation ---
        basis: pypbasex.PBasexBasis | None = None

        def _do_prepare() -> None:
            """Construct and prepare the basis retained for the
            memory and sparsity measurements.
            """
            nonlocal basis
            basis = pypbasex.PBasexBasis(**cfg)  # type: ignore[arg-type]
            basis.prepare()

        tracemalloc.start()
        _do_prepare()
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results["prepare"] = {
            "peak_rss_mb": _rss_mb(),
            "peak_traced_mb": peak_bytes / (1024 * 1024),
        }

        def _prepare_timed() -> None:
            """Construct and prepare a fresh basis for each duration sample."""
            b = pypbasex.PBasexBasis(**cfg)  # type: ignore[arg-type]
            b.prepare()

        results["prepare"]["timing"] = _timed(_prepare_timed, warmup=1, repeats=repeats)

        assert basis is not None and basis._projected is not None
        total_nnz = sum(csr.nnz for csr in basis._projected.values())
        total_elems = sum(
            csr.shape[0] * csr.shape[1] for csr in basis._projected.values()
        )
        per_order_density = {
            int(o): csr.nnz / (csr.shape[0] * csr.shape[1]) if csr.shape[0] > 0 else 0.0
            for o, csr in basis._projected.items()
        }
        results["prepare"]["nnz"] = total_nnz
        results["prepare"]["total_elements"] = total_elems
        results["prepare"]["overall_density"] = (
            total_nnz / total_elems if total_elems > 0 else 0.0
        )
        results["prepare"]["per_order_density"] = per_order_density

        shapes: dict[str, object] = {
            "rmax": basis.geometry.rmax,
            "n_centers": len(basis.radial_centers),
            "n_orders": len(basis.legendre_orders),
        }
        if sampling == "polar":
            shapes["n_theta"] = basis.n_theta
            shapes["solver_rows"] = basis.n_theta * (basis.geometry.rmax + 1)
        results["shapes"] = shapes

        # --- 2. Basis save ---
        def _do_basis_save() -> None:
            """Save the prepared basis to a fresh scratch path for
            this timing sample.
            """
            bp = _unique_target("basis")
            basis.save(bp)

        results["basis_save"] = _timed(_do_basis_save, warmup=1, repeats=repeats)
        # Save once for size
        bp_size = _unique_target("basis_size")
        basis.save(bp_size)
        results["basis_save"]["total_size_bytes"] = _dir_size(bp_size)

        # --- 3. Basis load ---
        bp_load = _unique_target("basis_load")
        basis.save(bp_load)

        # 3a. Metadata-only load
        def _meta_load() -> None:
            """Load basis metadata from the benchmark artifact
            without requesting a CSR order.
            """
            pypbasex.PBasexBasis.load(bp_load)

        results["basis_load_meta"] = _timed(_meta_load, warmup=1, repeats=repeats)

        # 3b. First order load
        first_order = int(basis.legendre_orders[0])

        def _first_order_load() -> None:
            """Load the basis and request its lowest order once,
            including physical CSR loading.
            """
            loaded = pypbasex.PBasexBasis.load(bp_load)
            loaded._load_order(first_order)

        results["basis_load_first_order"] = _timed(
            _first_order_load, warmup=1, repeats=repeats
        )

        # 3c. Repeated same-instance reuse
        def _order_reuse() -> None:
            """Load a fresh basis and request the same order twice
            to include cache reuse.
            """
            loaded2 = pypbasex.PBasexBasis.load(bp_load)
            loaded2._load_order(first_order)
            loaded2._load_order(first_order)  # cached

        results["basis_load_reuse"] = _timed(_order_reuse, warmup=1, repeats=repeats)

        # --- 4. Factorization cases ---
        rmax = basis.geometry.rmax
        available_orders = [int(o) for o in basis.legendre_orders]

        factorization_cases: list[tuple[str, object, object, object]] = [
            ("full", None, None, None),
        ]
        if {0, 2, 4, 6}.issubset(set(available_orders)):
            factorization_cases.append(("orders_only", [0, 2, 4, 6], None, None))
        if rmax >= 10:
            factorization_cases.append(
                ("radius_only", None, (0.0, 300.0), (0.0, 300.0))
            )
            if {0, 2, 4, 6}.issubset(set(available_orders)):
                factorization_cases.append(
                    ("combined", [0, 2, 4, 6], (0.0, 300.0), (20.0, 300.0))
                )

        fact_results: dict[str, object] = {}
        for name, orders, centers, fit in factorization_cases:

            def _do_fact(o=orders, c=centers, f=fit) -> None:
                """Factorize with this case's captured orders, center
                interval and fit radius.
                """
                basis.factorize(
                    legendre_orders=o,  # type: ignore[arg-type]
                    radial_center_range=c,  # type: ignore[arg-type]
                    fit_radius=f,  # type: ignore[arg-type]
                )

            fact_results[name] = _timed(_do_fact, repeats=repeats)

        results["factorize"] = fact_results

        # --- 5. Model details ---
        model = basis.factorize()
        # Numerical rank threshold consistent with solver.py
        eps = np.finfo(model.factors.s.dtype).eps
        numerical_rcond = eps * max(model.factors.u.shape[0], model.factors.vh.shape[1])
        num_rank = int(np.sum(model.factors.s > numerical_rcond * model.factors.s[0]))
        results["model"] = {
            "rank": num_rank,
            "singular_value_range": (
                float(model.factors.s[0]),
                float(model.factors.s[-1]),
            ),
            "n_coefficients": int(
                model.legendre_orders.size * model.radial_centers.size
            ),
            "byte_size": {
                "u_bytes": int(model.factors.u.nbytes),
                "s_bytes": int(model.factors.s.nbytes),
                "vh_bytes": int(model.factors.vh.nbytes),
                "weights_bytes": int(model.weights.nbytes),
            },
            "shapes": {
                "U": list(model.factors.u.shape),
                "s": list(model.factors.s.shape),
                "Vh": list(model.factors.vh.shape),
                "weights": list(model.weights.shape),
            },
        }

        # --- 6. Model save/load per compression ---
        for comp in ("compressed", "uncompressed"):

            def _do_model_save(c=comp) -> None:
                """Save the model with this case's compression to an
                unused scratch path.
                """
                target = _unique_target(f"model_{c}")
                model.save(target, compression=c)

            results[f"model_save_{comp}"] = _timed(
                _do_model_save, warmup=1, repeats=repeats
            )

            size_target = _unique_target(f"model_{comp}_size")
            model.save(size_target, compression=comp)
            results[f"model_{comp}_total_size_bytes"] = _dir_size(size_target)

            # Load timing + peak RSS
            load_target = _unique_target(f"model_{comp}_load")
            model.save(load_target, compression=comp)

            def _do_model_load(p=load_target) -> None:
                """Load the saved model at the path captured for this
                compression case.
                """
                pypbasex.PBasex.load(p)

            results[f"model_load_{comp}"] = _timed(
                _do_model_load, warmup=2, repeats=repeats
            )

            # Measure peak RSS in an isolated subprocess so each
            # compression's measurement is independent.
            results[f"model_load_{comp}_peak_rss_mb"] = _measure_load_rss_subprocess(
                load_target
            )

        # --- 7. Transform ---
        image = np.ones(cfg["image_shape"], dtype=cfg["dtype"])  # type: ignore[arg-type]

        def _do_transform() -> None:
            """Apply the fitted model to the fixed unit-valued detector image."""
            model.transform(image)

        results["transform"] = _timed(_do_transform, warmup=1, repeats=repeats)

        results["spectra"] = _timed(
            lambda: model.transform(image, output="spectra", progress=False),
            warmup=1,
            repeats=repeats,
        )

        # --- 7b. Project ---
        transform_result = model.transform(image, progress=False)

        def _do_project() -> None:
            """Reproject the fixed inversion result with progress reporting disabled."""
            model.project_cartesian(transform_result, progress=False)

        results["project"] = _timed(_do_project, warmup=1, repeats=repeats)

        # --- 8. Numerical equivalence ---
        eq_target = _unique_target("eq")
        model.save(eq_target, compression="uncompressed")
        loaded_uncomp = pypbasex.PBasex.load(eq_target)

        eq_target_c = _unique_target("eq_c")
        model.save(eq_target_c, compression="compressed")
        loaded_comp = pypbasex.PBasex.load(eq_target_c)

        orig_r = model.transform(image)
        orig_c = orig_r.coefficients
        eq = {
            "in_memory_vs_loaded_coefficients_match": bool(
                np.allclose(orig_c, loaded_uncomp.transform(image).coefficients)
            ),
            "in_memory_vs_compressed_coefficients_match": bool(
                np.allclose(orig_c, loaded_comp.transform(image).coefficients)
            ),
            "in_memory_vs_loaded_projection_match": bool(
                np.allclose(
                    model.project_cartesian(orig_r, progress=False),
                    loaded_uncomp.project_cartesian(
                        loaded_uncomp.transform(image, progress=False),
                        progress=False,
                    ),
                )
            ),
            "dtype": str(model.dtype),
            "versions": {
                "pypbasex": pypbasex.__version__,
                "numpy": np.__version__,
            },
        }
        try:
            import scipy

            eq["versions"]["scipy"] = scipy.__version__  # type: ignore[union-attr]
        except ImportError:
            pass
        results["numerical_equivalence"] = eq

        # --- 9. Compression release-rule evaluation ---
        sz_u = results.get("model_uncompressed_total_size_bytes", 0)
        sz_c = results.get("model_compressed_total_size_bytes", 0)
        t_u = results.get("model_load_uncompressed", {})
        t_c = results.get("model_load_compressed", {})
        mu = float(
            t_u.get("median_s", float("inf")) if isinstance(t_u, dict) else float("inf")
        )
        mc = float(
            t_c.get("median_s", float("inf")) if isinstance(t_c, dict) else float("inf")
        )
        rss_u = float(results.get("model_load_uncompressed_peak_rss_mb", 0))
        rss_c = float(results.get("model_load_compressed_peak_rss_mb", 0))

        # Release conditions
        # 1. size: compressed <= 75% of uncompressed
        size_ok = sz_c <= 0.75 * sz_u if sz_u > 0 else False
        # 2. load time: compressed <= min(1.25×uncompressed, uncompressed+5s)
        max_allowed = (
            min(1.25 * mu, mu + 5.0) if mu > 0 and mu != float("inf") else None
        )
        load_time_ok = mc <= max_allowed if max_allowed is not None else None
        # 3. peak RSS: compressed <= 1.25×uncompressed
        rss_ok = rss_c <= 1.25 * rss_u if rss_u > 0 else False

        release_ok = size_ok and load_time_ok is True and rss_ok

        release_eval = {
            "size_ratio": sz_c / sz_u if sz_u > 0 else None,
            "load_time_ratio": mc / mu if mu > 0 else None,
            "compressed_smaller": size_ok,
            "compressed_load_median": mc if mc != float("inf") else None,
            "uncompressed_load_median": mu if mu != float("inf") else None,
            "compressed_load_peak_rss_mb": rss_c,
            "uncompressed_load_peak_rss_mb": rss_u,
            "rss_ratio": rss_c / rss_u if rss_u > 0 else None,
            "size_ok": size_ok,
            "load_time_ok": load_time_ok,
            "rss_ok": rss_ok,
            "release_ok": release_ok,
            "smoke_note": (
                "smoke results are non-authoritative; canonical benchmark required"
            ),
        }
        results["release_rule_eval"] = release_eval

    finally:
        shutil.rmtree(session_root, ignore_errors=True)

    return results


def _print_case(result: dict[str, object]) -> None:
    """Print selected metrics from a completed benchmark result.

    Include sampling mode, preparation time and peak RSS, sparsity, coefficient
    equivalence and the artifact size ratio when those fields are present.
    """
    sampling = result.get("sampling", "?")
    print(f"\n--- {sampling} ---")
    prep = result.get("prepare", {})
    if isinstance(prep, dict):
        t = prep.get("timing", {})
        if isinstance(t, dict):
            print(
                f"  prepare: median={t.get('median_s', '?'):.3f}s RSS={prep.get('peak_rss_mb', 0):.0f}MB"
            )
        print(
            f"  sparse: nnz={prep.get('nnz', '?')} density={prep.get('overall_density', 0):.4f}"
        )
    eq = result.get("numerical_equivalence", {})
    if isinstance(eq, dict):
        print(f"  equivalence: {eq.get('in_memory_vs_loaded_coefficients_match')}")
    release = result.get("release_rule_eval", {})
    if isinstance(release, dict):
        print(f"  release-eval size_ratio: {release.get('size_ratio')}")


def main() -> None:
    """Run lifecycle benchmarks through the command-line interface.

    Select the smoke or canonical case and the sampling backends. Isolate each
    backend run in a child process and optionally write aggregate metrics to JSON.
    """
    parser = argparse.ArgumentParser(description="pypBasex lifecycle benchmark")
    parser.add_argument(
        "--run-large", action="store_true", help="Run canonical multi-GiB benchmark"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run small CI-friendly smoke test"
    )
    parser.add_argument(
        "--sampling", choices=("polar", "cartesian", "both"), default="polar"
    )
    parser.add_argument(
        "--repeats", type=int, default=5, help="Timing repetitions (default 5)"
    )
    parser.add_argument(
        "--json", type=str, default=None, help="Write raw JSON results to PATH"
    )
    parser.add_argument("--tmp-dir", default=None, help="Scratch directory")
    args = parser.parse_args()

    if args.smoke:
        cfg = dict(SMOKE)
    elif args.run_large:
        cfg = dict(CANONICAL)
        print("Running canonical benchmark — several GiB of RAM required.")
    else:
        print("Pass --smoke (CI) or --run-large (canonical).")
        return

    tmp = args.tmp_dir or os.environ.get("TMPDIR", "/tmp")
    os.makedirs(tmp, exist_ok=True)

    samplings = ["polar", "cartesian"] if args.sampling == "both" else [args.sampling]

    all_results: dict[str, object] = {}
    for sampling in samplings:
        cfg["sampling"] = sampling
        print(f"\n{'=' * 60}")
        print(f"  Running {sampling} case ...")
        print(f"{'=' * 60}\n")
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(1) as pool:
            result = pool.apply(run_case, (cfg, tmp, args.repeats))
        all_results[sampling] = result
        _print_case(result)

    if args.json:
        with open(args.json, "w") as f:
            json_mod.dump(all_results, f, indent=2, sort_keys=True, default=str)

    print("\nBenchmark complete.")
    if args.smoke:
        print("Smoke results are non-authoritative for release decisions.")


if __name__ == "__main__":
    main()
