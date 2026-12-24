"""Regression checks for compressed polar inversion and streaming propagation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pypbasex import PBasex, PBasexBasis
from pypbasex.result import _DeferredArray


def make(orders=(0, 1, 2, 3, 4), compressed=True, **kwargs):
    return PBasexBasis((21, 21), legendre_orders=orders, n_theta=32, **kwargs).prepare(
        compressed=compressed
    )


@pytest.mark.parametrize("orders", [(0, 1, 2, 3, 4), (0, 2, 4), (1, 3), (4,)])
@pytest.mark.parametrize("kind", ["uniform", "radial", "angular"])
def test_compressed_fit(orders, kind):
    rng = np.random.default_rng(1)
    image = rng.poisson(30, (21, 21))
    weights = np.ones((32, 11))
    if kind == "radial":
        weights *= np.arange(11)
    if kind == "angular":
        weights *= rng.random(weights.shape)
    opts = dict(weights=weights, fit_radius=(1, 9), radial_center_range=(0, 8))
    model = make(orders).factorize(**opts)
    assert (model.factors.angular is None) == (kind == "angular")
    ref = make(orders, False).factorize(**opts)
    for rcond in (0, 0.05):
        kw = dict(rcond=rcond)
        a = model.transform(image, **kw)
        b = ref.transform(image, **kw)
        for name in (
            "sampled_input",
            "sliced",
            "sliced_polar",
            "coefficients",
            "harmonics",
            "intensity",
            "beta",
        ):
            if 0 not in orders and name in ("intensity", "beta"):
                for result in (a, b):
                    with pytest.raises(ValueError, match="order zero"):
                        getattr(result, name)
            else:
                assert_allclose(
                    getattr(a, name), getattr(b, name), rtol=2e-9, atol=1e-10
                )
        ua = a.compute_uncertainty(block_size=3)
        ub = b.compute_uncertainty()
        for name in (
            "harmonics_std",
            "harmonics_cov",
            "intensity_std",
            "beta_std",
            "beta_cov",
        ):
            if 0 not in orders and name in ("intensity_std", "beta_std", "beta_cov"):
                for report in (ua, ub):
                    with pytest.raises(ValueError, match="order zero"):
                        getattr(report, name)
            else:
                assert_allclose(
                    getattr(ua, name),
                    getattr(ub, name),
                    rtol=2e-8,
                    atol=1e-9,
                )
        w = rng.random(a.harmonics.shape)
        assert_allclose(ua.adjoint(w), ub.adjoint(w), atol=1e-11)


def test_lazy_and_serialization(tmp_path):
    basis = make()
    model = basis.factorize(fit_radius=(2, 9))
    image = np.random.default_rng(2).random((21, 21))
    assert model.factors.u.shape[0] == 5 * 8
    result = model.transform(image)
    repr(result)
    for name in ("sliced_polar", "sliced", "beta"):
        pending = object.__getattribute__(result, "_beta" if name == "beta" else name)
        assert isinstance(pending, _DeferredArray) and pending.value is None
        value = getattr(result, name)
        assert value is getattr(result, name) and not value.flags.writeable
    basis.save(tmp_path / "b")
    model.save(tmp_path / "m", compression="compressed")
    for copy in [
        PBasexBasis.load(tmp_path / "b").factorize(fit_radius=(2, 9)),
        PBasex.load(tmp_path / "m"),
    ]:
        assert copy.factors.u.shape == model.factors.u.shape
        assert_allclose(copy.factors.angular, model.factors.angular)
        other = copy.transform(image)
        assert_allclose(
            copy.project(other, mode="polared"),
            model.project(result, mode="polared"),
            atol=1e-11,
        )
        assert_allclose(
            other.compute_uncertainty().harmonics_cov,
            result.compute_uncertainty().harmonics_cov,
            atol=1e-11,
        )


@pytest.mark.parametrize("origin", [(10, 10), (9.7, 9.6)])
def test_cache_reuses_geometry_only(origin):
    rng = np.random.default_rng(3)
    model = make(origin=origin).factorize()
    for rcond in [0, 0.2]:
        image = rng.random((21, 21))
        kw = dict(rcond=rcond)
        a = model.transform(image, rcond=rcond).compute_uncertainty(block_size=3)
        b = model.transform(image, **kw)
        assert_allclose(
            a.harmonics_cov, b.compute_uncertainty().harmonics_cov, atol=1e-12
        )
        assert_allclose(a.beta_std, b.compute_uncertainty().beta_std, rtol=1e-10)
        assert not hasattr(model._cache, "kernel")


def test_validation():
    with pytest.raises(ValueError):
        make((0, 6))
    with pytest.raises(ValueError):
        make(sampling="cartesian")
    model = make().factorize()
    with pytest.raises(TypeError):
        model.transform(np.ones((21, 21)), output="bad")


@pytest.mark.parametrize("options", [{}, {"n_theta": 16, "legendre_orders": [4]}])
def test_auto_compresses_supported_basis(options):
    shape = (21, 21)
    default = PBasexBasis(shape, **options).prepare()
    assert default._angular is not None
    assert default.prepare(compressed=False)._angular is not None
    explicit = PBasexBasis(shape, **options).prepare(compressed="auto")
    assert_allclose(default._angular, explicit._angular)
    native = PBasexBasis(shape, **options).prepare(compressed=False)
    assert native.prepare()._angular is None
    image = np.random.default_rng(3).poisson(30, shape)
    fit = default.factorize().transform(image)
    reference = native.factorize().transform(image)
    assert_allclose(fit.coefficients, reference.coefficients, rtol=2e-9, atol=1e-10)


@pytest.mark.parametrize(
    "options, acceleration",
    [
        ({"sampling": "cartesian"}, True),
        ({"n_theta": 15}, True),
        ({"legendre_orders": [0, 6]}, True),
        ({}, False),
    ],
)
def test_auto_falls_back_to_native(options, acceleration):
    basis = PBasexBasis((11, 11), **options).prepare(acceleration=acceleration)
    assert basis._angular is None
    with pytest.raises(ValueError, match="compressed preparation"):
        basis.prepare(compressed=True, acceleration=acceleration)


@pytest.mark.parametrize(
    "invalid", [None, 0, 1, "yes", np.bool_(True), np.array(["auto"])]
)
def test_compression_validation_on_ready_basis(invalid):
    with pytest.raises(TypeError, match="compressed"):
        make().prepare(compressed=invalid)


@pytest.mark.parametrize("sampling", ["cartesian", "polar"])
def test_projection_modes_and_lazy_outputs(sampling):
    model = make(sampling=sampling, compressed=False).factorize()
    result = model.transform(np.random.default_rng(33).poisson(60, (21, 21)))
    assert not hasattr(result, "fitted_input")
    repr(result)
    names = ["harmonics", "_intensity", "_beta", "sliced", "sliced_polar"]
    pending = {key: object.__getattribute__(result, key) for key in names}
    assert all(x.value is None for x in pending.values())
    direct = model.project(result, mode="polared")
    fit = model.project(result, mode="polared", use_fitting=True)
    assert direct.shape == fit.shape == (32 if sampling == "polar" else 180, 11)
    assert not direct.flags.writeable and not fit.flags.writeable
    # At angle zero the target points are exact Cartesian pixel centers.
    cart = model.project(result)
    assert_allclose(direct[0], cart[10::-1, 10], atol=1e-10)
    assert_allclose(fit[0], direct[0], atol=1e-10)
    if sampling == "polar":
        assert_allclose(direct, fit)
        assert model.project(result, use_fitting=True).shape == cart.shape
    else:
        assert np.max(abs(direct - fit)) > 1e-6
    assert all(x.value is None for x in pending.values())
    assert result.intensity is result.intensity
    assert all(pending[k].value is None for k in ["sliced", "sliced_polar", "_beta"])
    with pytest.raises(ValueError, match="mode"):
        model.project(result, mode="bad")
    with pytest.raises(TypeError, match="use_fitting"):
        model.project(result, use_fitting=1)


def test_separate_uncertainty_and_zero_degree():
    model = make((0, 2, 4)).factorize()
    result = model.transform(np.zeros((21, 21)))
    assert not hasattr(result, "uncertainty")
    report = result.compute_uncertainty()
    beta = report.beta_std
    assert not hasattr(result, "uncertainty")
    with pytest.raises(TypeError):
        tuple(report)
    np.testing.assert_array_equal(result.beta_orders, [0, 2, 4])
    np.testing.assert_array_equal(result.beta[0], 1)
    np.testing.assert_array_equal(beta[0], 0)
    np.testing.assert_array_equal(report.beta_cov[0], 0)
    np.testing.assert_array_equal(report.beta_cov[:, 0], 0)
    assert np.isnan(beta[1:]).all()
    with pytest.raises(ValueError, match="nonnegative"):
        model.transform(-np.ones((21, 21))).compute_uncertainty()
    with pytest.raises(ValueError, match="block_size"):
        result.compute_uncertainty(block_size=0)


def test_qr_subset_round_trip_and_corruption(tmp_path):
    from pypbasex.errors import PBasexArtifactIntegrityError

    basis = make()
    basis.save(tmp_path / "b")
    PBasexBasis.load(tmp_path / "b").save(tmp_path / "copy")
    model = PBasexBasis.load(tmp_path / "copy").factorize(
        legendre_orders=[0, 2], fit_radius=(1, 7)
    )
    model.save(tmp_path / "model")
    loaded = PBasex.load(tmp_path / "model")
    assert loaded.factors.u.shape == (35, 12)
    assert not loaded.factors.angular.flags.writeable
    image = np.eye(21)
    assert_allclose(
        loaded.project(loaded.transform(image), mode="polared"),
        model.project(model.transform(image), mode="polared"),
    )
    (tmp_path / "model" / "angular.npy").write_bytes(b"corrupt")
    with pytest.raises(PBasexArtifactIntegrityError):
        PBasex.load(tmp_path / "model")


def test_lazy_arrays_thread_safe_and_full_agrees():
    from concurrent.futures import ThreadPoolExecutor

    model = make().factorize()
    counts = np.random.default_rng(42).poisson(100, (21, 21))
    result = model.transform(counts)
    eager = model.transform(counts)
    with ThreadPoolExecutor(4) as pool:
        for key in ("beta", "harmonics", "intensity", "sliced_polar", "sliced"):
            values = list(pool.map(lambda _: getattr(result, key), range(8)))
            assert all(value is values[0] for value in values)
            assert not values[0].flags.writeable
            assert_allclose(values[0], getattr(eager, key))


def test_invalid_qr_frame_rejected(tmp_path):
    import json

    from pypbasex._artifact_io import sha256_hex
    from pypbasex.errors import PBasexArtifactFormatError

    path = tmp_path / "b"
    make().save(path)
    q = path / "angular.npy"
    np.save(q, np.zeros_like(np.load(q)))
    meta = path / "metadata.json"
    data = json.loads(meta.read_text())
    data["digests"]["angular.npy"] = sha256_hex(q)
    meta.write_text(json.dumps(data))
    with pytest.raises(PBasexArtifactFormatError, match="angular"):
        PBasexBasis.load(path)
