"""Independent pixel impulse and adjoint tests."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pypbasex import PBasexBasis
from pypbasex.sampling import sample_cartesian_image, sample_polar_image
from pypbasex.uncertainty import _prefilter_transpose, _scatter


@pytest.mark.parametrize("sampling", ["cartesian", "polar"])
@pytest.mark.parametrize(
    "origin,cut,dtype",
    [(None, 0, float), ((4.3, 3.8), 0.2, float), ((4.3, 3.8), 0, np.float32)],
)
def test_impulses(sampling, origin, cut, dtype):
    rng = np.random.default_rng(42)
    shape = (9, 9)
    basis = PBasexBasis(
        shape,
        sampling=sampling,
        origin=origin,
        legendre_orders=[0, 2, 4],
        n_theta=9,
        dtype=dtype,
    ).prepare()
    model = basis.factorize()
    grid = model._grid
    x = rng.normal(size=shape)
    polar = sampling == "polar"
    y = (sample_polar_image if polar else sample_cartesian_image)(x, grid)
    a = rng.normal(size=y.shape)
    if not polar:
        # Include even out-of-bounds reflections in the isolated sampling test.
        from dataclasses import replace

        grid = replace(grid, valid=np.ones_like(grid.valid))
    g = _scatter(grid, None, shape) @ a.ravel()
    assert_allclose(
        np.sum(a * y),
        np.sum(x * _prefilter_transpose(g.reshape(9, 9, 1))[:, :, 0]),
        atol=2e-13,
    )
    model = basis.factorize(weights=rng.random(y.shape), fit_radius=(1, 3))

    def solve(image, **kwargs):
        return model.transform(image, reconstruct=False, rcond=cut, **kwargs)

    v = rng.random(shape)
    plain = solve(x)
    assert plain.uncertainty is None
    r = solve(x, variance=v, uncertainty_block_size=2)
    np.testing.assert_array_equal(plain.harmonics, r.harmonics)
    u = r.uncertainty
    h = r.harmonics
    t = np.stack(
        [solve(e.reshape(shape)).harmonics.ravel() for e in np.eye(x.size)], axis=1
    )
    ref = (t * v.ravel()) @ t.T
    # Float32 rounds samples and both solver products, float64 error is
    # dominated by accumulation order. Allow absolute error near zero.
    tol = 3e-5 if dtype == np.float32 else 2e-12
    for i, c in enumerate(u.harmonics_cov.transpose(2, 0, 1)):
        assert_allclose(c, ref[i :: h.shape[1], i :: h.shape[1]], atol=tol, rtol=tol)
        assert_allclose(c, c.T, atol=1e-14)
        assert np.linalg.eigvalsh(c).min() > -1e-13
        assert_allclose(c.diagonal(), u.harmonics_std[:, i] ** 2)
    v.fill(0)
    window = np.zeros_like(h)
    window[2, 1:3] = 1
    b = rng.normal(size=h.shape)
    for w in (window, b, np.eye(h.size)[2].reshape(h.shape)):
        assert_allclose(np.sum(w * h), np.sum(x * u.adjoint(w)), atol=tol, rtol=tol)
        assert_allclose(
            u.linear_covariance(w, b), w.ravel() @ ref @ b.ravel(), atol=tol, rtol=tol
        )
        assert_allclose(
            u.linear_variance(w), w.ravel() @ ref @ w.ravel(), atol=tol, rtol=tol
        )


@pytest.fixture(scope="module")
def model():
    return (
        PBasexBasis((9, 9), legendre_orders=[0, 1, 2, 3, 4], n_theta=12)
        .prepare()
        .factorize()
    )


@pytest.mark.parametrize(
    "bad", [-1, np.nan, np.inf, "invalid", np.ones(81), np.zeros((8, 8)), 1j]
)
def test_invalid(model, bad):
    x = np.ones((9, 9))
    with pytest.raises(ValueError):
        model.transform(
            x, variance=bad if isinstance(bad, (str, np.ndarray)) else bad * x
        )


def test_normalization(model):
    x = np.arange(81).reshape(9, 9) * 1e5
    with pytest.raises(ValueError):
        model.transform(-x, variance="poisson")
    with pytest.raises(ValueError):
        model.transform(x, variance=x, uncertainty_block_size=0)
    r = model.transform(x, variance="poisson")
    u = r.uncertainty
    assert u.beta_valid.all()
    assert_allclose(
        u.harmonics_cov, model.transform(-x, variance=x).uncertainty.harmonics_cov
    )
    assert_allclose(u.intensity_std, 4 * np.pi * r.radii**2 * u.harmonics_std[0])
    q, s = r.normalized_combination({1: 2, 3: -0.5})
    assert_allclose(q, 2 * r.beta[0] - 0.5 * r.beta[2])
    assert_allclose(
        s**2, 4 * u.beta_std[0] ** 2 + 0.25 * u.beta_std[2] ** 2 - 2 * u.beta_cov[0, 2]
    )
    for i, d in enumerate(r.harmonics[0]):
        j = np.eye(5)[1:]
        j[:, 0] = -r.beta[:, i]
        assert_allclose(
            u.beta_cov[:, :, i], j @ u.harmonics_cov[:, :, i] @ j.T / d**2, atol=1e-18
        )
    for arr in (
        q,
        s,
        u.beta_std,
        u.beta_cov,
        u.harmonics_cov,
        u.harmonics_std,
        u.beta_valid,
    ):
        assert not arr.flags.writeable
    with pytest.raises(ValueError):
        r.normalized_combination({5: 1})
    for image in (x * 0, x * 1e-16):
        low = model.transform(image, variance=x)
        assert np.isnan(low.uncertainty.beta_std).all()
        assert np.isnan(low.normalized_combination({1: 1})[1]).all()


@pytest.mark.parametrize("orders", [[1, 3], [0]])
def test_zero(orders):
    m = PBasexBasis((9, 9), legendre_orders=orders).prepare().factorize()
    x = np.ones((9, 9))
    r = m.transform(x, variance=x * 0)
    assert not r.uncertainty.harmonics_std.any()
    if 0 not in orders:
        assert r.uncertainty.beta_cov is None
        with pytest.raises(ValueError):
            r.normalized_combination({1: 1})
    else:
        assert r.uncertainty.beta_cov.shape == (0, 0, 5)


def test_loaded_model_and_scaling(model, tmp_path):
    from pypbasex import PBasex

    path = str(tmp_path / "solver")
    model.save(path)
    loaded = PBasex.load(path)
    x = np.arange(81).reshape(9, 9) * 10000.0
    a = model.transform(x, variance="poisson")
    b = loaded.transform(4 * x, variance="poisson", uncertainty_block_size=3)
    assert_allclose(b.harmonics, 4 * a.harmonics)
    assert_allclose(b.beta, a.beta)
    assert_allclose(b.uncertainty.harmonics_std, 2 * a.uncertainty.harmonics_std)
    assert_allclose(b.uncertainty.beta_std, a.uncertainty.beta_std / 2)
    with pytest.raises(ValueError):
        a.uncertainty.linear_variance(x)
    with pytest.raises(ValueError):
        model.transform(x).normalized_combination({1: 2})


def test_gaussian_draws(model):
    rng = np.random.default_rng(31)
    v = np.arange(81).reshape(9, 9) + 1.0
    u = model.transform(v, variance=v).uncertainty
    samples = np.array(
        [
            model.transform(
                v + rng.normal(size=v.shape) * np.sqrt(v), reconstruct=False
            ).harmonics[1, 2]
            for _ in range(500)
        ]
    )
    # Five approximate standard errors for one preselected Gaussian SD.
    assert_allclose(samples.std(ddof=1), u.harmonics_std[1, 2], rtol=5 / np.sqrt(998))


def test_parallel_covariance(monkeypatch):
    """Parallel stripes, odd final batch and nonuniform noise versus serial."""
    import pypbasex.uncertainty as uncertainty

    shape = (257, 257)
    m = (
        PBasexBasis(
            shape, rmax=8, legendre_orders=[0, 1, 3], n_theta=18, origin=(127.6, 129.1)
        )
        .prepare()
        .factorize()
    )
    x = np.random.default_rng(199).uniform(1.0, 5.0, shape)
    monkeypatch.setattr(uncertainty, "cpu_count", lambda: 4)
    actual = m.transform(
        x, variance=x, reconstruct=False, uncertainty_block_size=2
    ).uncertainty
    monkeypatch.setattr(uncertainty, "cpu_count", lambda: 1)
    expected = m.transform(x, variance=x, reconstruct=False).uncertainty
    assert_allclose(
        actual.harmonics_cov, expected.harmonics_cov, atol=1e-14, rtol=1e-12
    )
    for i in range(3):
        a = np.zeros((3, 9))
        a[i, -1] = 1
        assert_allclose(
            actual.linear_variance(a), actual.harmonics_cov[i, i, -1], rtol=1e-12
        )
