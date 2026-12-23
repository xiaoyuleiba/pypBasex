"""Integration tests for spectral output and portable polar artifacts."""

import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pypbasex import PBasex, PBasexBasis, tools


def polar(compressed=True):
    return PBasexBasis((17, 17), legendre_orders=range(5), n_theta=24).prepare(
        compressed=compressed
    )


def test_spectral_tools_and_kernel():
    images = np.random.default_rng(326).poisson(120, (2, 17, 17))

    def evaluate(model, budget):
        left, right = [
            model.transform(
                x, variance=True, output="spectra", variance_cache_bytes=budget
            )
            for x in images
        ]
        pair = tools.pecd.paired_process(left, right, variance=True)
        es = tools.energy_spectrum(left, 0.02, variance=True)
        # On a unit radial grid interior trapezoidal weights are 2*k*r.
        # The last bin contributes a half-step correction k/2.
        assert_allclose(
            np.trapezoid(es.spectrum, es.pKE) + 0.01 * es.spectrum[-1],
            np.trapezoid(left.intensity, left.radii),
            rtol=1e-12,
        )
        return (
            pair.odd_beta,
            pair.odd_beta_cov,
            *pair.lpecd_result[:2],
            es.spectrum,
            es.std,
        )

    reference = evaluate(polar(False).factorize(), 0)
    model = polar().factorize()
    budget = 8 * 9 * 15 * 17 * 9
    for limit in (budget - 1, budget, budget):
        for a, b in zip(evaluate(model, limit), reference):
            assert_allclose(a, b, atol=1e-9, rtol=1e-8)
        assert (model._cache.kernel is None) == (limit < budget)
    kernel = model._cache.kernel
    evaluate(model, 0)
    assert model._cache.kernel is kernel
    model.clear_variance_cache()
    assert model._cache.kernel is None and model._cache.scatter is not None


def test_shared_kernel_with_different_cutoffs():
    model = polar().factorize()
    image = np.random.default_rng(543).poisson(20, (17, 17))

    def solve(cut, budget=1 << 22):
        return model.transform(
            image, variance=True, rcond=cut, variance_cache_bytes=budget
        ).uncertainty.harmonics_cov

    cuts = [0.0, 0.2, 0.05, 0.0, 0.2, 0.05]
    expected = [solve(c, 0) for c in cuts]
    with ThreadPoolExecutor(3) as pool:
        for actual, ref in zip(pool.map(solve, cuts), expected):
            assert_allclose(actual, ref, atol=1e-11)


def test_loaded_deferred_image_retains_model(tmp_path):
    model = polar().factorize()
    model.save(tmp_path / "m")
    x = np.arange(289, dtype=float).reshape(17, 17)
    expected = model.transform(x)
    deferred = PBasex.load(tmp_path / "m").transform(x, output="spectra")
    x.fill(0)
    assert_allclose(deferred.original, expected.original)
    assert_allclose(deferred.fitted_input, expected.fitted_input, atol=1e-10)


def test_legacy_benchmark_and_artifacts(tmp_path):
    """CI supplies the pinned 2.0.1 checkout, independent of clone depth."""
    src = os.environ.get("PYPBASEX_BASELINE_SRC")
    if not src:
        pytest.skip("Set PYPBASEX_BASELINE_SRC to bf6dacc/src for cross-version checks")
    assert (Path(src) / "pypbasex" / "model.py").is_file()
    basis = polar()
    basis.save(tmp_path / "basis")
    model = basis.factorize()
    model.save(tmp_path / "model")
    np.save(tmp_path / "fit.npy", model.transform(np.eye(17)).harmonics)
    old = dict(os.environ, PYTHONPATH=str(Path(src).resolve()))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import numpy as np
from pypbasex import PBasex, PBasexBasis
for m in [PBasex.load("model"), PBasexBasis.load("basis").factorize()]:
    np.testing.assert_allclose(m.transform(np.eye(17)).harmonics,
                               np.load("fit.npy"),atol=1e-11)
""",
        ],
        cwd=tmp_path,
        env=old,
        check=True,
        timeout=60,
    )
    # Compare the public adjoint workflow with 2.0.1 explicit variance input.
    rng = np.random.default_rng(42)
    signal = rng.poisson(30, (17, 17)).astype(float)
    background = rng.poisson(50, signal.shape).astype(float)
    x = signal - 0.5 * background
    v = signal + 0.25 * background
    np.savez(tmp_path / "inputs.npz", x=x, v=v)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pickle
import numpy as np
from pypbasex import PBasex, __version__
assert __version__ == "2.0.1"
data = np.load("inputs.npz")
model = PBasex.load("model")
r = model.transform(data["x"], variance=data["v"])
w = np.zeros_like(r.harmonics)
w[0, 2:6] = 4 * np.pi * r.radii[2:6] ** 2
np.save("variance.npy", r.uncertainty.linear_variance(w))
with open("result.pkl", "wb") as stream:
    pickle.dump(r, stream)
""",
        ],
        cwd=tmp_path,
        env=old,
        check=True,
        timeout=60,
    )
    current = model.transform(x, variance=False)
    weights = np.zeros_like(current.harmonics)
    weights[0, 2:6] = 4 * np.pi * current.radii[2:6] ** 2
    gradient = current.adjoint(weights)
    assert_allclose(
        np.sum(v * gradient**2), np.load(tmp_path / "variance.npy"), rtol=1e-11
    )
    with (tmp_path / "result.pkl").open("rb") as stream:
        legacy = pickle.load(stream)
    assert legacy.original is legacy.sampled_input is legacy.sliced_polar is None
    assert_allclose(legacy.adjoint(weights), gradient, atol=1e-11, rtol=1e-11)
    for mode, env in [("baseline", old), ("fast", os.environ)]:
        subprocess.run(
            [
                sys.executable,
                "benchmarks/benchmark_polar_qr.py",
                mode,
                str(tmp_path),
                "25",
            ],
            env=env,
            check=True,
            timeout=60,
        )


@pytest.mark.parametrize("sampling", ["polar", "cartesian"])
@pytest.mark.parametrize("compression", ["compressed", "uncompressed"])
def test_read_201_artifacts(tmp_path, sampling, compression):
    """A legacy basis and model must reproduce the old weighted inversion."""
    src = os.environ.get("PYPBASEX_BASELINE_SRC")
    if not src:
        pytest.skip("Set PYPBASEX_BASELINE_SRC to bf6dacc/src for cross-version checks")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import numpy as np
from pypbasex import PBasexBasis, __version__
assert __version__ == "2.0.1"
sampling, compression = sys.argv[1:]
rng = np.random.default_rng(212)
image = rng.poisson(80, (17, 17))
basis = PBasexBasis(image.shape, legendre_orders=range(5), n_theta=24,
                    sampling=sampling).prepare()
basis.save("basis")
shape = (24, 9) if sampling == "polar" else (17, 9)
weights = rng.uniform(0.3, 1.2, size=shape)
model = basis.factorize(legendre_orders=[0, 1, 4], radial_center_range=(2, 6),
                        fit_radius=(1, 7), weights=weights)
model.save("model", compression=compression)
r = model.transform(image, variance="poisson", rcond=0.05)
np.savez("reference.npz", image=image, weights=weights, harmonics=r.harmonics,
         coefficients=r.coefficients, fitted=r.fitted_input, sliced=r.sliced,
         covariance=r.uncertainty.harmonics_cov, std=r.uncertainty.harmonics_std)
""",
            sampling,
            compression,
        ],
        check=True,
        cwd=tmp_path,
        timeout=60,
        env=dict(os.environ, PYTHONPATH=str(Path(src).resolve())),
    )
    with np.load(tmp_path / "reference.npz") as ref:
        basis = PBasexBasis.load(tmp_path / "basis")
        rebuilt = basis.factorize(
            legendre_orders=[0, 1, 4],
            radial_center_range=(2, 6),
            fit_radius=(1, 7),
            weights=ref["weights"],
        )
        for model in (PBasex.load(tmp_path / "model"), rebuilt):
            r = model.transform(
                ref["image"], variance=True, rcond=0.05, output="spectra"
            )
            np.testing.assert_array_equal(r.legendre_orders, [0, 1, 4])
            for name, actual in (
                ("harmonics", r.harmonics),
                ("coefficients", r.coefficients),
                ("fitted", r.fitted_input),
                ("sliced", r.sliced),
                ("covariance", r.uncertainty.harmonics_cov),
                ("std", r.uncertainty.harmonics_std),
            ):
                assert_allclose(actual, ref[name], rtol=1e-10, atol=1e-11)
