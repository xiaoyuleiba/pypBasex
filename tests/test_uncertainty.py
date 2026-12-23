"""Independent pixel impulse and adjoint tests."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix

from pypbasex import PBasex, PBasexBasis
from pypbasex._progress import _ProgressReporter
from pypbasex.sampling import sample_cartesian_image, sample_polar_image
from pypbasex.uncertainty import (
    _beta_uncertainty,
    _prefilter_transpose,
    _scatter,
    _stencil,
)


@pytest.mark.parametrize("sampling", ["cartesian", "polar"])
@pytest.mark.parametrize(
    "origin,cut,dtype",
    [(None, 0, float), ((4.3, 3.8), 0.2, float), ((4.3, 3.8), 0, float)],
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
        return model._transform(image, reconstruct=False, rcond=cut, **kwargs)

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
    tol = 2e-12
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
        assert_allclose(plain.adjoint(w).ravel(), t.T @ w.ravel(), atol=tol, rtol=tol)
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
    "bad", [-1, np.nan, np.inf, "poisson", None, 1, np.ones(81), np.zeros((9, 9)), 1j]
)
def test_invalid(model, bad):
    x = np.ones((9, 9))
    with pytest.raises(TypeError):
        model.transform(x, variance=bad)


def test_normalization(model):
    x = np.arange(81).reshape(9, 9) * 1e5
    with pytest.raises(ValueError):
        model.transform(-x, variance=True)
    r = model.transform(x, variance=True)
    u = r.uncertainty
    assert u.beta_valid.all()
    assert_allclose(u.beta_snr, abs(r.harmonics[0]) / u.harmonics_std[0])
    assert_allclose(
        u.harmonics_cov, model._transform(-x, variance=x).uncertainty.harmonics_cov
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
        u.beta_snr,
    ):
        assert not arr.flags.writeable
    with pytest.raises(ValueError):
        r.normalized_combination({5: 1})


def test_low_snr_preserves_normalized_uncertainties(model):
    x = np.arange(81).reshape(9, 9) * 1e5
    weights = {1: 2, 3: -0.5}
    scale = 1e-16
    nominal = model.transform(x, variance=True)
    low = model._transform(scale * x, variance=x)
    assert low.uncertainty.beta_valid.all()
    assert (low.uncertainty.beta_snr < 5).all()
    assert_allclose(low.uncertainty.beta_snr, scale * nominal.uncertainty.beta_snr)
    assert_allclose(scale * low.uncertainty.beta_std, nominal.uncertainty.beta_std)
    assert_allclose(scale**2 * low.uncertainty.beta_cov, nominal.uncertainty.beta_cov)
    q, s = nominal.normalized_combination(weights)
    low_q, low_s = low.normalized_combination(weights)
    assert_allclose(low_q, q)
    assert_allclose(scale * low_s, s)


def test_beta_with_zero_and_tiny_denominators():
    h = np.array([[0.0, 0.0, 1e-20, -1e-20, 2.0], [1.0] * 5])
    cov = np.repeat(np.eye(2)[:, :, None], h.shape[1], axis=2)
    cov[:, :, 1] = cov[:, :, 4] = 0
    valid, snr, std, beta_cov = _beta_uncertainty(h, cov)
    np.testing.assert_array_equal(valid, [False, False, True, True, True])
    assert_allclose(snr, [0, np.nan, 1e-20, 1e-20, np.inf])
    assert_allclose(std[0], [np.nan, np.nan, 1e40, 1e40, 0])
    assert_allclose(beta_cov[0, 0], [np.nan, np.nan, 1e80, 1e80, 0])


def test_zero_denominator_normalization(model):
    x = np.zeros((9, 9))
    result = model._transform(x, variance=np.ones_like(x))
    u = result.uncertainty
    assert not u.beta_valid.any()
    assert_allclose(u.beta_snr, 0)
    assert np.isnan(u.beta_std).all()
    assert np.isnan(u.beta_cov).all()
    q, s = result.normalized_combination({1: 1})
    assert np.isnan(q).all()
    assert np.isnan(s).all()


@pytest.mark.parametrize("orders", [[1, 3], [0]])
def test_zero(orders):
    m = PBasexBasis((9, 9), legendre_orders=orders).prepare().factorize()
    x = np.ones((9, 9))
    r = m._transform(x, variance=x * 0)
    assert not r.uncertainty.harmonics_std.any()
    if 0 not in orders:
        assert r.uncertainty.beta_cov is None
        assert r.uncertainty.beta_snr is None
        with pytest.raises(ValueError):
            r.normalized_combination({1: 1})
    else:
        assert r.uncertainty.beta_cov.shape == (0, 0, 5)
        assert np.isposinf(r.uncertainty.beta_snr).all()


def test_loaded_model_and_scaling(model, tmp_path):
    path = str(tmp_path / "solver")
    model.save(path)
    loaded = PBasex.load(path)
    x = np.arange(81).reshape(9, 9) * 10000.0
    a = model.transform(x, variance=True)
    b = loaded.transform(4 * x, variance=True, uncertainty_block_size=3)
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
    u = model.transform(v, variance=True).uncertainty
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
        x, variance=True, reconstruct=False, uncertainty_block_size=2
    ).uncertainty
    monkeypatch.setattr(uncertainty, "cpu_count", lambda: 1)
    expected = m.transform(x, variance=True, reconstruct=False).uncertainty
    assert_allclose(
        actual.harmonics_cov, expected.harmonics_cov, atol=1e-14, rtol=1e-12
    )
    for i in range(3):
        a = np.zeros((3, 9))
        a[i, -1] = 1
        assert_allclose(
            actual.linear_variance(a), actual.harmonics_cov[i, i, -1], rtol=1e-12
        )


@pytest.mark.parametrize("block", [True, np.bool_(True), 2.0, "2", None])
def test_block_type(model, block):
    with pytest.raises(TypeError, match="uncertainty_block_size"):
        model.transform(np.ones((9, 9)), uncertainty_block_size=block)


@pytest.mark.parametrize("block", [0, np.int64(-1)])
def test_block_range(model, block):
    with pytest.raises(ValueError, match="uncertainty_block_size"):
        model.transform(np.ones((9, 9)), uncertainty_block_size=block)


@pytest.mark.parametrize("block", [np.int64(2), np.uint64(2)])
def test_numpy_block_and_fractional_poisson(model, block):
    image = np.arange(81).reshape(9, 9) + 0.25
    expected = model.transform(image, variance=True).uncertainty
    actual = model.transform(
        image, variance=True, uncertainty_block_size=block
    ).uncertainty
    assert_allclose(
        actual.harmonics_cov, expected.harmonics_cov, atol=1e-13, rtol=1e-13
    )


def test_uncertainty_progress(
    model: PBasex,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report completed radii, including a partial final batch, when enabled."""
    image = np.arange(81).reshape(9, 9)
    increments: list[int] = []
    advance = _ProgressReporter.advance

    def record_advance(reporter: _ProgressReporter, completed: int) -> None:
        if reporter._operation == "uncertainty":
            increments.append(completed)
        advance(reporter, completed)

    monkeypatch.setattr(_ProgressReporter, "advance", record_advance)
    result = model.transform(
        image, variance=True, uncertainty_block_size=2, progress=True
    )
    output = capsys.readouterr().err
    assert result.radii.size == 5
    assert increments == [2, 2, 1]
    assert "uncertainty: 0/5 0%" in output
    assert "uncertainty: 5/5 100%" in output

    quiet = model.transform(
        image, variance=True, uncertainty_block_size=2, progress=False
    )
    assert capsys.readouterr().err == ""
    assert result.uncertainty is not None and quiet.uncertainty is not None
    np.testing.assert_array_equal(
        result.uncertainty.harmonics_cov, quiet.uncertainty.harmonics_cov
    )


def test_fortran_scatter_output(model, monkeypatch):
    image = np.arange(81).reshape(9, 9)
    expected = model.transform(image, variance=True).uncertainty
    multiply = csr_matrix.__matmul__

    def fortran_product(matrix, samples):
        return np.asfortranarray(multiply(matrix, samples))

    monkeypatch.setattr(csr_matrix, "__matmul__", fortran_product)
    actual = model.transform(image, variance=True).uncertainty
    assert_allclose(
        actual.harmonics_cov, expected.harmonics_cov, atol=1e-13, rtol=1e-13
    )
    op = actual._operator
    pixels = op.to_pixels(np.ones((op.scatter.shape[1], 3)))
    assert pixels.flags.c_contiguous


def test_constant_boundary_adjoint():
    x = np.array([-0.6, -1e-9, 0, 1e-9, 0.4, 7.8, 8 - 1e-9, 8, 8 + 1e-9, 8.3])
    indices, weights = _stencil(x, 9)
    scattered = np.zeros((9, 1, len(x)))
    np.add.at(scattered[:, 0], (indices, np.arange(len(x))[:, None]), weights)
    actual = _prefilter_transpose(scattered)[:, 0]
    expected = np.stack(
        [map_coordinates(row, [x], order=3, mode="constant") for row in np.eye(9)]
    )
    assert_allclose(actual, expected, atol=2e-15, rtol=2e-15)


@pytest.mark.parametrize("sampling", ["polar", "cartesian"])
@pytest.mark.parametrize("cut", [0.0, 0.1])
def test_mirror_covariance_asymmetric_counts(sampling, cut):
    """Include odd orders, a fractional row, masked samples and a short final batch."""
    from pypbasex.uncertainty import _covariance_domain, _point_covariance

    rng = np.random.default_rng(124)
    basis = PBasexBasis(
        (21, 21),
        origin=(10.25, 10),
        rmax=9,
        sampling=sampling,
        n_theta=18,
        legendre_orders=[0, 1, 3],
        radial_step=3,
    ).prepare(progress=False)
    shape = (18, 10) if sampling == "polar" else (21, 11)
    m = basis.factorize(weights=rng.uniform(0.2, 1.0, shape), fit_radius=(1, 8))
    image = rng.poisson(np.linspace(2, 110, 21), size=(21, 21))
    u = m.transform(
        image, variance=True, uncertainty_block_size=3, rcond=cut
    ).uncertainty
    op = u._operator
    assert op.shape == (21, 21)
    folded, root = _covariance_domain(op, image.astype(float), 10.0)
    assert folded.shape == (21, 11)
    assert_allclose(root[:, 0] ** 2, 4 * image[:, 10])
    assert_allclose(root[:, 1:] ** 2, image[:, 11:] + image[:, 9::-1])
    expected = _point_covariance(op, np.sqrt(image), 3, 3, lambda _: None)
    assert_allclose(u.harmonics_cov, expected, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("column", [0, 4, 8])
def test_mirror_variance_single_column(model, column):
    """Include the physical edge and the spline endpoint at the mirror axis."""
    v = np.zeros((9, 9))
    v[:, column] = np.arange(1, 10)
    u = model._transform(np.ones_like(v), variance=v).uncertainty
    for radius in range(5):
        weights = np.zeros((5, 5))
        weights[:, radius] = np.arange(1, 6)
        g = u.adjoint(weights)
        assert g.shape == v.shape
        assert_allclose(
            weights[:, radius] @ u.harmonics_cov[:, :, radius] @ weights[:, radius],
            np.sum(v * g**2),
            rtol=1e-11,
            atol=1e-13,
        )


@pytest.mark.parametrize(
    "side,column", [(8, 3.5), (8, 4.0), (9, 4.01), (9, 3.0), (1, 0.0)]
)
def test_mirror_domain_fallback(side, column):
    from types import SimpleNamespace

    from pypbasex.uncertainty import _covariance_domain

    op = SimpleNamespace(shape=(side, side))
    v = np.arange(side * side, dtype=float).reshape(op.shape)
    full, root = _covariance_domain(op, v, column)
    assert full is op
    np.testing.assert_array_equal(root, np.sqrt(v))


def test_mirror_standard_deviation_avoids_overflow(model):
    from pypbasex.uncertainty import _covariance_domain

    x = np.ones((9, 9))
    op = model.transform(x, variance=True).uncertainty._operator
    v = np.full_like(x, np.finfo(float).max)
    with np.errstate(over="raise"):
        _, root = _covariance_domain(op, v, 4.0)
    assert np.all(np.isfinite(root))
    assert_allclose(root[:, 1:] / np.sqrt(v[:, 5:]), np.sqrt(2.0))


@pytest.mark.parametrize("compressed", [False, True])
def test_signed_background_adjoint(compressed):
    rng = np.random.default_rng(42)
    signal = rng.poisson(30, (17, 17)).astype(float)
    background = rng.poisson(50, signal.shape).astype(float)
    a = 0.5
    x = signal - a * background
    assert x.min() < 0
    model = (
        PBasexBasis(x.shape, legendre_orders=[0, 2], n_theta=24)
        .prepare(compressed=compressed)
        .factorize()
    )
    result = model.transform(x, variance=False, output="spectra")
    weights = np.zeros_like(result.harmonics)
    weights[0, 2:6] = 4 * np.pi * result.radii[2:6] ** 2
    g = result.adjoint(weights)
    assert result.uncertainty is None and model._cache.kernel is None
    assert not g.flags.writeable and g.shape == x.shape
    assert g.dtype == np.float64
    assert_allclose(np.sum(weights * result.harmonics), np.sum(g * x), rtol=1e-12)
    v = signal + a**2 * background
    expected = model._transform(x, variance=v).uncertainty.linear_variance(weights)
    assert_allclose(np.sum(v * g**2), expected, rtol=1e-12)


@pytest.mark.parametrize("variance", [False, True])
def test_result_adjoint_validates_weights(model, variance):
    result = model.transform(np.eye(9), variance=variance)
    w = np.ones_like(result.harmonics)
    for invalid in [w.ravel(), w * 1j, w * np.nan, w * np.inf, w.astype(bool)]:
        with pytest.raises(ValueError, match="weights"):
            result.adjoint(invalid)
