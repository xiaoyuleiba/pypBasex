"""Regression checks for compressed polar inversion and cached propagation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pypbasex import PBasex, PBasexBasis
from pypbasex.result import _DeferredImage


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
        kw = dict(variance=True, rcond=rcond, uncertainty_block_size=3)
        a = model.transform(image, output="spectra", **kw)
        b = ref.transform(image, **kw)
        for name in (
            "sampled_input",
            "fitted_input",
            "sliced",
            "sliced_polar",
            "coefficients",
            "harmonics",
            "intensity",
            "beta",
        ):
            if getattr(b, name) is not None:
                assert_allclose(
                    getattr(a, name), getattr(b, name), rtol=2e-9, atol=1e-10
                )
        for name in (
            "harmonics_std",
            "harmonics_cov",
            "intensity_std",
            "beta_std",
            "beta_cov",
        ):
            if getattr(b.uncertainty, name) is not None:
                assert_allclose(
                    getattr(a.uncertainty, name),
                    getattr(b.uncertainty, name),
                    rtol=2e-8,
                    atol=1e-9,
                )
        w = rng.random(a.harmonics.shape)
        assert_allclose(a.uncertainty.adjoint(w), b.uncertainty.adjoint(w), atol=1e-11)


def test_lazy_and_serialization(tmp_path):
    basis = make()
    model = basis.factorize(fit_radius=(2, 9))
    image = np.random.default_rng(2).random((21, 21))
    assert model.factors.u.shape[0] == 5 * 8
    result = model.transform(image, output="spectra", variance=True)
    repr(result)
    for name in ("sliced_polar", "sliced", "fitted_input"):
        pending = object.__getattribute__(result, name)
        assert isinstance(pending, _DeferredImage) and pending.value is None
        value = getattr(result, name)
        assert value is getattr(result, name) and not value.flags.writeable
    assert model.transform(image, output="spectra", reconstruct=False).sliced is None
    basis.save(tmp_path / "b")
    model.save(tmp_path / "m", compression="compressed")
    for copy in [
        PBasexBasis.load(tmp_path / "b").factorize(fit_radius=(2, 9)),
        PBasex.load(tmp_path / "m"),
    ]:
        other = copy.transform(image, variance=True)
        assert_allclose(other.fitted_input, result.fitted_input, atol=1e-11)
        assert_allclose(
            other.uncertainty.harmonics_cov,
            result.uncertainty.harmonics_cov,
            atol=1e-11,
        )


@pytest.mark.parametrize("origin", [(10, 10), (9.7, 9.6)])
def test_cache_reuses_geometry_only(origin):
    rng = np.random.default_rng(3)
    model = make(origin=origin).factorize()
    for rcond, budget in [
        (0, 1),
        (0, 1 << 24),
        (0, 1 << 24),
        (0.2, 1 << 24),
        (0.2, 1 << 24),
    ]:
        image = rng.random((21, 21))
        kw = dict(variance=True, rcond=rcond, uncertainty_block_size=3)
        a = model.transform(image, variance_cache_bytes=budget, **kw)
        b = model.transform(image, **kw)
        assert_allclose(
            a.uncertainty.harmonics_cov, b.uncertainty.harmonics_cov, atol=1e-12
        )
        assert_allclose(a.uncertainty.beta_std, b.uncertainty.beta_std, rtol=1e-10)
        if budget == 1:
            assert model._cache.kernel is None
        else:
            assert model._cache.kernel[0] == rcond
    model.clear_variance_cache()
    assert model._cache.kernel is None


def test_validation():
    with pytest.raises(ValueError):
        make((0, 6))
    with pytest.raises(ValueError):
        make(sampling="cartesian")
    model = make().factorize()
    for kw in [dict(output="bad"), dict(variance_cache_bytes=-1)]:
        with pytest.raises(ValueError):
            model.transform(np.ones((21, 21)), **kw)
