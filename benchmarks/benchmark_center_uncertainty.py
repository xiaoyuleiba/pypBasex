"""Compare radial-center and output-radius adjoints on a bounded test case.

Run uv run python benchmarks/benchmark_center_uncertainty.py
The experimental center method stores every coefficient sensitivity and
does not respect the production detector workspace bound.
"""

from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pypbasex import PBasexBasis, uncertainty


def center_covariance(op, root, n, block, advance):
    """Transform center weights first, then reconstruct radii in pixel tiles."""
    k, nr = op.radial.shape
    samples = op.samples(np.eye(n * k))
    sensitivities = np.empty((root.size, n * k))
    for start in range(0, n * k, n * block):
        part = slice(start, start + n * block)
        sensitivities[:, part] = op.to_pixels(samples[:, part])
    sensitivities *= root.reshape(-1, 1)
    cov = np.zeros((nr, n, n))
    for start in range(0, len(sensitivities), 512):
        rows = sensitivities[start : start + 512].reshape(-1, k) @ op.radial
        rows = rows.reshape(-1, n, nr).transpose(2, 1, 0)
        cov += rows @ rows.swapaxes(1, 2)
    advance(nr)
    return cov.transpose(1, 2, 0)


def main() -> None:
    side = 257
    image = np.random.default_rng(3).poisson(120.0, size=(side, side))
    for step, width in [(2, 2), (4, 6)]:
        model = (
            PBasexBasis(
                image.shape,
                legendre_orders=list(range(5)),
                radial_step=step,
                fwhm=width,
                n_theta=48,
                projection_step=0.25,
            )
            .prepare(progress=False)
            .factorize(progress=False)
        )
        storage = (
            side
            * (side // 2 + 1)
            * model.legendre_orders.size
            * model.radial_centers.size
            * 8
        )
        print("step", step, "center sensitivities MiB", storage / 2**20)
        for method in (uncertainty._point_covariance, center_covariance):
            times = []
            with patch.object(uncertainty, "_point_covariance", method):
                for _ in range(3):
                    start = perf_counter()
                    cov = model.transform(
                        image,
                        variance="poisson",
                        uncertainty_block_size=2,
                        progress=False,
                        reconstruct=False,
                    ).uncertainty.harmonics_cov
                    times.append(perf_counter() - start)
            if method is not center_covariance:
                reference = cov
            print(
                method.__name__,
                median(times),
                "s",
                "max_abs",
                np.max(abs(cov - reference)),
            )
            np.testing.assert_allclose(cov, reference, atol=1e-12, rtol=1e-10)


if __name__ == "__main__":
    main()
