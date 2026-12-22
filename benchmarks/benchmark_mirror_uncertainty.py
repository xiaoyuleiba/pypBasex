"""Compare full and folded covariance using one saved centered odd model.

Run uv run python benchmarks/benchmark_mirror_uncertainty.py build/perf/model
or use a model saved by benchmark_default_uncertainty.py prepare.
"""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pypbasex import PBasex, uncertainty


def full_domain(op, variance, origin_column):
    return op, np.sqrt(variance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--block", type=int, default=2)
    args = parser.parse_args()
    model = PBasex.load(str(args.model))
    shape = model.geometry.image_shape
    if shape[1] < 3 or shape[1] % 2 == 0 or model.geometry.origin[1] != shape[1] // 2:
        parser.error("Use an odd detector centered on its middle column.")
    rng = np.random.default_rng(42)
    image = rng.poisson(np.linspace(5.0, 200.0, shape[1]), size=shape).astype(float)
    model.transform(image, reconstruct=False, progress=False)

    def measure(domain):
        with patch.object(uncertainty, "_covariance_domain", domain):
            start = perf_counter()
            result = model.transform(
                image,
                variance="poisson",
                reconstruct=False,
                progress=False,
                uncertainty_block_size=args.block,
            )
            print(domain.__name__, perf_counter() - start, "s", flush=True)
        u = result.uncertainty
        return u.harmonics_cov, u.beta_cov

    reference = measure(full_domain)
    actual = measure(uncertainty._covariance_domain)
    for name, a, b in zip(
        ("harmonics_cov", "beta_cov"), reference, actual, strict=True
    ):
        if a is None:
            assert b is None
            continue
        sd = np.sqrt(a.diagonal().T)
        scale = sd[:, None] * sd[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            diff = abs(a - b)
            valid = np.isfinite(scale) & (scale > 0)
            print(
                name,
                "max_abs",
                np.nanmax(diff, initial=0.0),
                "max_scaled",
                np.max(diff[valid] / scale[valid], initial=0.0),
            )
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True)


if __name__ == "__main__":
    main()
