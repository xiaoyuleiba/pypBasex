"""Profile exact propagation on the default polar basis in separate processes.

Run prepare once, then reference and optimized on the same saved SVD.
The reference keeps the original order-major batched sensitivity loop.
"""

import argparse
import cProfile
import json
import pstats
import resource
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pypbasex import PBasex, PBasexBasis, uncertainty


def reference_domain(op, variance, origin_column):
    """Keep both detector halves for comparison with the original loop."""
    return op, np.sqrt(variance)


def reference_covariance(op, root, n, block, advance):
    """Pre-optimization algorithm. Each block traverses U independently."""
    nr = op.radial.shape[1]
    cov = np.empty((n, n, nr))
    root = root.ravel()
    for start in range(0, nr, block):
        basis = op.radial[:, start : start + block].T
        g = op.apply(np.kron(np.eye(n), basis))
        g *= root[:, None]
        rows = g.T.reshape(n, len(basis), -1).transpose(1, 0, 2)
        cov[:, :, start : start + block] = (rows @ rows.swapaxes(1, 2)).transpose(
            1, 2, 0
        )
        advance(len(basis))
        del rows, g
    return cov


def rss() -> float:
    """Process high water mark in MiB on macOS and Linux."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def prepare(path: Path, side: int, jobs: int) -> dict:
    start = perf_counter()
    basis = PBasexBasis(
        (side, side), legendre_orders=list(range(5)), n_theta=180, radial_step=2, fwhm=2
    ).prepare(n_jobs=jobs, progress=False)
    prepared = perf_counter()
    model = basis.factorize(progress=False)
    measured = dict(
        prepare=prepared - start,
        factorize=perf_counter() - prepared,
        shape=model.factors.u.shape,
        peak_mib=rss(),
    )
    model.save(str(path))
    return measured


def measure(folder: Path, mode: str, block: int) -> dict:
    model = PBasex.load(str(folder / "model"))
    image = np.full(model.geometry.image_shape, 100.0)

    def run(x, v=None):
        return model.transform(
            x,
            variance=v is not None,
            reconstruct=False,
            progress=False,
            uncertainty_block_size=block,
        )

    run(image)
    t = perf_counter()
    for _ in range(5):
        run(image)
    stats = dict(nominal=(perf_counter() - t) / 5, block=block, side=len(image))
    rng = np.random.default_rng(123)
    t = perf_counter()
    np.std([run(rng.poisson(image)).harmonics for _ in range(100)], axis=0, ddof=1)
    stats["mc100"] = perf_counter() - t
    stats["mc_peak_mib"] = rss()
    method = (
        reference_covariance if mode == "reference" else uncertainty._point_covariance
    )
    profiler = cProfile.Profile()
    domain = reference_domain if mode == "reference" else uncertainty._covariance_domain
    with (
        patch.object(uncertainty, "_covariance_domain", domain),
        patch.object(uncertainty, "_point_covariance", method),
    ):
        t = perf_counter()
        profiler.enable()
        result = run(image, image)
        profiler.disable()
        stats["analytical"] = perf_counter() - t
        stats["peak_mib"] = rss()
        np.savez(
            folder / f"{mode}.npz",
            h=result.harmonics,
            c=result.uncertainty.harmonics_cov,
            b=result.uncertainty.beta_cov,
        )
        pstats.Stats(profiler).sort_stats("tottime").print_stats(20)
        del result
        if mode == "optimized":
            t = perf_counter()
            run(image, image)
            stats["repeat"] = perf_counter() - t
            stats["repeat_peak_mib"] = rss()
            with (
                np.load(folder / "reference.npz") as old,
                np.load(folder / "optimized.npz") as new,
            ):
                for key in ("h", "c", "b"):
                    np.testing.assert_allclose(
                        new[key], old[key], rtol=1e-10, atol=1e-12
                    )
                sd = np.sqrt(old["c"].diagonal().T)
                stats["max_scaled_error"] = float(
                    np.max(abs(new["c"] - old["c"]) / (sd[:, None] * sd[None, :]))
                )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "reference", "optimized"])
    parser.add_argument(
        "--folder", type=Path, default=Path("build/default-uncertainty")
    )
    parser.add_argument("--side", type=int, default=1199)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--block", type=int, default=2)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    if args.mode == "prepare":
        data = prepare(args.folder / "model", args.side, args.jobs)
    else:
        data = measure(args.folder, args.mode, args.block)
    report = json.dumps(data, indent=2)
    (args.folder / f"{args.mode}.json").write_text(report + "\n")
    print(report)
