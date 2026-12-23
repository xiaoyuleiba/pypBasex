"""Run in separate processes with baseline and candidate src on PYTHONPATH."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from pypbasex import PBasexBasis


def timed(name, fn, repeats=1):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        out = fn()
        times.append(perf_counter() - start)
    print(name, round(1000 * np.median(times), 3), flush=True)
    return out


def run(n, folder, fast):
    print(n, flush=True)
    y, x = np.indices((n, n)) - n // 2
    r = np.hypot(x, y)
    mu = -y / np.maximum(r, 1)
    image = np.random.default_rng(42).poisson(
        4
        + (1 + 0.04 * mu + 0.3 * mu**2 - 0.06 * mu**3 + 0.1 * mu**4)
        * sum(500 * np.exp(-(((r / n - c) / 0.018) ** 2)) for c in [0.14, 0.29, 0.4])
    )
    options = {"compressed": True} if fast else {}
    basis = timed(
        "prepare",
        lambda: PBasexBasis(image.shape, legendre_orders=list(range(5))).prepare(
            **options
        ),
    )
    model = timed("factor", lambda: basis.factorize())
    opts = {"output": "spectra"} if fast else {}

    def spectra(**kw):
        return model.transform(image, reconstruct=False, **opts, **kw)

    timed("first", spectra)
    timed("warm", spectra, 9)
    result = timed("full", lambda: model.transform(image), 3)
    noise = timed(
        "poisson", lambda: spectra(variance=True if fast else "poisson"), 3
    ).uncertainty
    if fast and n <= 513:

        def cached():
            return spectra(variance=True, variance_cache_bytes=4 << 30)

        timed("cache_build", cached)
        hot = timed("cached", cached, 5).uncertainty
        np.testing.assert_allclose(
            hot.harmonics_cov, noise.harmonics_cov, rtol=1e-9, atol=1e-12
        )
    if fast:
        direct = timed("direct", lambda: model.project_cartesian(result, n_jobs=1), 3)
        preview = timed(
            "preview",
            lambda: model.project_cartesian(result, use_fitting=True, n_jobs=1),
            3,
        )
        print(
            "projection_relative_l2",
            np.linalg.norm(preview - direct) / np.linalg.norm(direct),
        )
        print("projection_max_abs", np.max(np.abs(preview - direct)))
    data = {
        key: getattr(result, key)
        for key in (
            "coefficients",
            "harmonics",
            "beta",
            "intensity",
            "sliced",
            "fitted_input",
        )
    }
    data.update(
        {
            key: getattr(noise, key)
            for key in (
                "harmonics_std",
                "intensity_std",
                "beta_std",
                "harmonics_cov",
                "beta_cov",
            )
        }
    )
    a = np.zeros_like(result.harmonics)
    a[1, int(0.25 * n) : int(0.33 * n)] = 1
    data["odd_variance"] = noise.linear_variance(a)
    data["odd"] = result.harmonics[1::2]
    path = folder / f"{n}.npz"
    if fast:
        with np.load(path) as ref:
            for key, value in data.items():
                diff = value - ref[key]
                print(
                    key,
                    np.linalg.norm(diff) / np.linalg.norm(ref[key]),
                    np.max(np.abs(diff)),
                    flush=True,
                )
                np.testing.assert_allclose(value, ref[key], rtol=1e-8, atol=1e-9)
    else:
        np.savez(path, **data)


if __name__ == "__main__":
    mode, directory, *sizes = sys.argv[1:]
    if mode not in ("baseline", "fast"):
        raise ValueError("use baseline or fast")
    for size in sizes:
        run(int(size), Path(directory), mode == "fast")
