"""Validate first-order paired uncertainties against independent Poisson trials."""

import argparse
from pathlib import Path
from runpy import run_path

import numpy as np

from pypbasex import tools


def simulate(trials: int, scale: float, seed: int) -> None:
    """Compare beta1, beta3 and LPECD at radii 6 and 9 px."""
    example = Path(__file__).resolve().parents[1] / "docs/manual/examples/spectra.py"
    model, means = run_path(str(example))["experiment"]()
    rng = np.random.default_rng(seed)
    radii = [6, 9]
    # Independent linear map from detector impulses, without the adjoint or cache.
    n = means[0].size
    operator = np.stack(
        [
            model.transform(x.reshape(means[0].shape), reconstruct=False).harmonics[
                [0, 1, 3]
            ][:, radii]
            for x in np.eye(n)
        ]
    )
    left, right = [
        model.transform(scale * x, variance=True, reconstruct=False) for x in means
    ]
    pair = tools.pecd.paired_process(left, right, variance=True)

    def samples(mu):
        x = rng.poisson(scale * mu.ravel(), size=(trials, n))
        totals = x.sum(axis=1)
        if np.any(totals == 0):
            raise ValueError("Exposure with zero counts")
        return ((x / totals[:, None]) @ operator.reshape(n, -1)).reshape(trials, 3, 2)

    a, b = map(samples, means)
    odd = (a[:, 1:] - b[:, 1:]) / (a[:, :1] + b[:, :1])
    estimates = np.column_stack((odd, 2 * odd[:, 0:1] - 0.5 * odd[:, 1:2]))
    values, sd, _ = pair.lpecd_result
    mean = np.vstack((pair.odd_beta, values))[:, radii]
    sigma = np.vstack((pair.odd_beta_std, sd))[:, radii]
    pull = (estimates - mean) / sigma
    ratio = sigma / estimates.std(axis=0, ddof=1)
    coverage = np.mean(abs(pull) <= 1.96, axis=0)
    for j, r in enumerate(radii):
        cov = np.cov(odd[:, :, j].T)[0, 1]
        print(scale, r, "C13", pair.odd_beta_cov[0, 1, r], cov)
        for k, key in enumerate(("b1", "b3", "LPECD")):
            print(
                key,
                *np.round(
                    [
                        sigma[k, j],
                        estimates[:, k, j].std(ddof=1),
                        ratio[k, j],
                        pull[:, k, j].mean(),
                        pull[:, k, j].std(ddof=1),
                        coverage[k, j],
                    ],
                    6,
                ),
            )
    if scale == 1 and trials >= 2000:
        np.testing.assert_allclose(ratio[:, 0], 1, atol=4 / np.sqrt(trials))
        np.testing.assert_allclose(pull[:, :, 0].mean(0), 0, atol=5 / np.sqrt(trials))
        np.testing.assert_allclose(coverage[:, 0], 0.95, atol=1.5 / np.sqrt(trials))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10000)
    args = parser.parse_args()
    for factor in (1, 0.001):
        simulate(args.trials, factor, 3132)
