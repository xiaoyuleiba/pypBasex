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


def test_spectral_tools_and_streaming():
    images = np.random.default_rng(326).poisson(120, (2, 17, 17))

    def evaluate(model):
        left, right = [model.transform(x) for x in images]
        reports = left.compute_uncertainty(), right.compute_uncertainty()
        pair = tools.pecd.paired_process(left, right, uncertainty=reports)
        es = tools.energy_spectrum(left, 0.02, uncertainty=reports[0])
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

    reference = evaluate(polar(False).factorize())
    model = polar().factorize()
    for a, b in zip(evaluate(model), reference):
        assert_allclose(a, b, atol=1e-9, rtol=1e-8)


def test_concurrent_streaming_with_different_cutoffs():
    model = polar().factorize()
    image = np.random.default_rng(543).poisson(20, (17, 17))

    def solve(cut):
        return model.transform(image, rcond=cut).compute_uncertainty().harmonics_cov

    cuts = [0.0, 0.2, 0.05, 0.0, 0.2, 0.05]
    expected = [solve(c) for c in cuts]
    with ThreadPoolExecutor(3) as pool:
        for actual, ref in zip(pool.map(solve, cuts), expected):
            assert_allclose(actual, ref, atol=1e-11)


def test_loaded_deferred_image_retains_model(tmp_path):
    model = polar().factorize()
    model.save(tmp_path / "m")
    x = np.arange(289, dtype=float).reshape(17, 17)
    expected = model.transform(x)
    deferred = PBasex.load(tmp_path / "m").transform(x)
    x.fill(0)
    assert_allclose(deferred.original, expected.original)
    assert_allclose(deferred.sliced, expected.sliced, atol=1e-10)


def test_legacy_benchmark_and_artifacts(tmp_path):
    """CI supplies the pinned 2.0.1 checkout, independent of clone depth."""
    src = os.environ.get("PYPBASEX_BASELINE_SRC")
    if not src:
        pytest.skip("Set PYPBASEX_BASELINE_SRC to bf6dacc/src for cross-version checks")
    assert (Path(src) / "pypbasex" / "model.py").is_file()
    basis = polar(False)
    basis.save(tmp_path / "basis")
    model = basis.factorize()
    model.save(tmp_path / "model")
    qr_basis = polar(True)
    qr_basis.save(tmp_path / "qr-basis")
    qr_basis.factorize().save(tmp_path / "qr-model")
    np.save(tmp_path / "fit.npy", model.transform(np.eye(17)).harmonics)
    old = dict(os.environ, PYTHONPATH=str(Path(src).resolve()))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import numpy as np
from pypbasex import PBasex, PBasexBasis
from pypbasex.errors import PBasexArtifactVersionError
for m in [PBasex.load("model"), PBasexBasis.load("basis").factorize()]:
    np.testing.assert_allclose(m.transform(np.eye(17)).harmonics,
                               np.load("fit.npy"),atol=1e-11)
for loader, path in [(PBasexBasis.load, "qr-basis"), (PBasex.load, "qr-model")]:
    try:
        loader(path)
    except PBasexArtifactVersionError:
        pass
    else:
        raise AssertionError(f"expected PBasexArtifactVersionError for {path}")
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
    current = model.transform(x)
    weights = np.zeros_like(current.harmonics)
    weights[0, 2:6] = 4 * np.pi * current.radii[2:6] ** 2
    gradient = current.adjoint(weights)
    assert_allclose(
        np.sum(v * gradient**2), np.load(tmp_path / "variance.npy"), rtol=1e-11
    )
    with (tmp_path / "result.pkl").open("rb") as stream:
        legacy = pickle.load(stream)
    assert legacy.original is legacy.sampled_input is legacy.sliced_polar is None
    assert_allclose(legacy.harmonics, current.harmonics, atol=1e-11, rtol=1e-11)
    assert_allclose(legacy.beta[0], 1)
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
            r = model.transform(ref["image"], rcond=0.05)
            np.testing.assert_array_equal(r.legendre_orders, [0, 1, 4])
            u = r.compute_uncertainty()
            for name, actual in (
                ("harmonics", r.harmonics),
                ("coefficients", r.coefficients),
                ("fitted", model._native_fit(r)),
                ("sliced", r.sliced),
                ("covariance", u.harmonics_cov),
                ("std", u.harmonics_std),
            ):
                assert_allclose(actual, ref[name], rtol=1e-10, atol=1e-11)


def test_v300_artifacts_and_pickles(tmp_path):
    """Verify v3.0.0 artifact/pickle loading and schema-version rejection."""
    src = os.environ.get("PYPBASEX_V3_SRC")
    if not src:
        pytest.skip(
            "Set PYPBASEX_V3_SRC to d7d5081/src for v3.0.0 cross-version checks"
        )
    assert (Path(src) / "pypbasex" / "model.py").is_file()
    old = dict(os.environ, PYTHONPATH=str(Path(src).resolve()))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pickle
import numpy as np
from pypbasex import PBasexBasis, __version__
assert __version__ == "3.0.0"
rng = np.random.default_rng(300)
image = rng.poisson(90, (17, 17))
basis = PBasexBasis(image.shape, legendre_orders=range(5), n_theta=24).prepare(
    compressed=True
)
basis.save("v3-basis")
model = basis.factorize(legendre_orders=[0, 1, 4], radial_center_range=(2, 6))
model.save("v3-model", compression="compressed")
full = model.transform(image, variance=True, rcond=0.05)
spectra = model.transform(image, reconstruct=False, output="spectra", rcond=0.05)
w = np.zeros_like(full.harmonics)
w[0, 2:6] = 4 * np.pi * full.radii[2:6] ** 2
with open("result_full.pkl", "wb") as stream:
    pickle.dump(full, stream)
with open("result_spectra.pkl", "wb") as stream:
    pickle.dump(spectra, stream)
with open("uncertainty.pkl", "wb") as stream:
    pickle.dump(full.uncertainty, stream)
np.savez(
    "v3_ref.npz",
    image=image,
    harmonics=full.harmonics,
    coefficients=full.coefficients,
    original=full.original,
    sampled_input=full.sampled_input,
    sliced=full.sliced,
    sliced_polar=full.sliced_polar,
    beta=full.beta,
    harmonics_cov=full.uncertainty.harmonics_cov,
    harmonics_std=full.uncertainty.harmonics_std,
    beta_std=full.uncertainty.beta_std,
    beta_cov=full.uncertainty.beta_cov,
    linear_variance=full.uncertainty.linear_variance(w),
    weights=w,
)
""",
        ],
        cwd=tmp_path,
        env=old,
        check=True,
        timeout=60,
    )
    with np.load(tmp_path / "v3_ref.npz") as ref:
        basis = PBasexBasis.load(tmp_path / "v3-basis")
        rebuilt = basis.factorize(legendre_orders=[0, 1, 4], radial_center_range=(2, 6))
        for model in (PBasex.load(tmp_path / "v3-model"), rebuilt):
            r = model.transform(ref["image"], rcond=0.05)
            u = r.compute_uncertainty()
            assert_allclose(r.harmonics, ref["harmonics"], rtol=1e-10, atol=1e-11)
            assert_allclose(r.coefficients, ref["coefficients"], rtol=1e-10, atol=1e-11)
            assert_allclose(r.sliced, ref["sliced"], rtol=1e-10, atol=1e-11)
            assert_allclose(r.sliced_polar, ref["sliced_polar"], rtol=1e-10, atol=1e-11)
            assert_allclose(
                u.harmonics_cov, ref["harmonics_cov"], rtol=1e-10, atol=1e-11
            )
            assert_allclose(
                u.harmonics_std, ref["harmonics_std"], rtol=1e-10, atol=1e-11
            )

        with (tmp_path / "result_full.pkl").open("rb") as stream:
            legacy_full = pickle.load(stream)
        assert not hasattr(legacy_full, "uncertainty")
        np.testing.assert_array_equal(legacy_full.beta_orders, [0, 1, 4])
        assert_allclose(legacy_full.beta[0], 1.0)
        assert_allclose(legacy_full.beta[1:], ref["beta"], rtol=1e-12, atol=1e-12)
        assert_allclose(legacy_full.original, ref["original"])
        assert_allclose(legacy_full.sampled_input, ref["sampled_input"])
        assert_allclose(legacy_full.sliced, ref["sliced"])
        assert_allclose(legacy_full.sliced_polar, ref["sliced_polar"])

        with (tmp_path / "result_spectra.pkl").open("rb") as stream:
            legacy_spectra = pickle.load(stream)
        assert legacy_spectra.sliced is None
        assert legacy_spectra.sliced_polar is None
        assert_allclose(legacy_spectra.harmonics, ref["harmonics"])

        with (tmp_path / "uncertainty.pkl").open("rb") as stream:
            legacy_u = pickle.load(stream)
        assert_allclose(legacy_u.beta_std[0], 0.0)
        assert_allclose(legacy_u.beta_std[1:], ref["beta_std"])
        assert_allclose(legacy_u.beta_cov[0, :, :], 0.0)
        assert_allclose(legacy_u.beta_cov[:, 0, :], 0.0)
        assert_allclose(legacy_u.beta_cov[1:, 1:, :], ref["beta_cov"])
        assert_allclose(
            legacy_u.linear_variance(ref["weights"]),
            ref["linear_variance"],
            rtol=1e-12,
        )

    # Uncompressed v4 artifacts load in v3.0.0; QR schema 3/5 must raise VersionError.
    native_basis = polar(False)
    native_basis.save(tmp_path / "v4-native-basis")
    native_model = native_basis.factorize()
    native_model.save(tmp_path / "v4-native-model")
    qr_basis = polar(True)
    qr_basis.save(tmp_path / "v4-qr-basis")
    qr_basis.factorize().save(tmp_path / "v4-qr-model")
    np.save(tmp_path / "v4-fit.npy", native_model.transform(np.eye(17)).harmonics)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import numpy as np
from pypbasex import PBasex, PBasexBasis
from pypbasex.errors import PBasexArtifactVersionError
for m in [
    PBasex.load("v4-native-model"),
    PBasexBasis.load("v4-native-basis").factorize(),
]:
    np.testing.assert_allclose(
        m.transform(np.eye(17)).harmonics, np.load("v4-fit.npy"), atol=1e-11
    )
for loader, path in [
    (PBasexBasis.load, "v4-qr-basis"),
    (PBasex.load, "v4-qr-model"),
]:
    try:
        loader(path)
    except PBasexArtifactVersionError:
        pass
    else:
        raise AssertionError(f"expected PBasexArtifactVersionError for {path}")
""",
        ],
        cwd=tmp_path,
        env=old,
        check=True,
        timeout=60,
    )
