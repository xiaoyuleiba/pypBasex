"""Half-sum and half-difference inversions of independent detector counts."""

from dataclasses import fields

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pypbasex import PBasexBasis, PBasexResult, tools


@pytest.fixture(scope="module")
def model():
    return PBasexBasis((9, 9), legendre_orders=range(5)).prepare().factorize()


def test_original_and_signed_difference(model):
    x = np.arange(81, dtype=np.uint16).reshape(9, 9)
    y = x[::-1].copy() + 200
    left = model.transform(x, output="spectra", rcond=0.1, variance=True)
    right = model.transform(y, rcond=0.1)
    assert "original" in PBasexResult.__annotations__
    expected = x.astype(float)
    x[:] = 0
    assert_array_equal(left.original, expected)
    assert not left.original.flags.writeable
    out = tools.pecd.paired_process(left, right)
    assert out.lcp_total == expected.sum()
    assert out.rcp_total == y.sum()
    for p, raw, total in [
        (out.lcp_normalized, expected, out.lcp_total),
        (out.rcp_normalized, y, out.rcp_total),
    ]:
        assert not p.flags.writeable
        assert_allclose(p.sum(), 1)
        assert_allclose(p * total, raw)
    for image, result, sign in [
        (out.averaged_image, out.averaged_result, 1),
        (out.diff_image, out.diff_result, -1),
    ]:
        ref = (expected / expected.sum() + sign * y.astype(float) / y.sum()) / 2
        assert_array_equal(image, ref)
        assert_array_equal(result.original, ref)
        assert_allclose(result.harmonics, model.transform(ref, rcond=0.1).harmonics)
        assert result.uncertainty is None
        assert not image.flags.writeable
    for name in ("odd_beta", "even_beta", "odd_harmonics", "even_harmonics"):
        assert getattr(out, name + "_std") is None
        assert not getattr(out, name).flags.writeable


def test_pecd_covariance(model):
    rng = np.random.default_rng(752)
    x, y = rng.uniform(2, 150, (2, 9, 9))
    left, right = [model.transform(a, variance=True) for a in (x, y)]
    out = tools.pecd.paired_process(left, right, variance=True)
    avg, diff = out.averaged_result, out.diff_result
    assert_allclose(out.even_harmonics, avg.harmonics[[0, 2, 4]])
    assert_allclose(out.odd_harmonics, diff.harmonics[[1, 3]])
    assert_allclose(out.even_beta, avg.beta[[1, 3]])
    assert_allclose(out.odd_beta, diff.harmonics[[1, 3]] / avg.harmonics[0])
    t = np.stack([model.transform(e.reshape(9, 9)).harmonics for e in np.eye(81)])

    def gradient(z):
        n = z.sum()
        return (t - np.einsum("p,pir->ir", z.ravel() / n, t)) / (2 * n)

    gl, gr = gradient(x), gradient(y)
    cov = sum(
        np.einsum("p,pir,pjr->ijr", z.ravel(), g, g) for z, g in [(x, gl), (y, gr)]
    )
    for result in (avg, diff):
        assert_allclose(result.uncertainty.harmonics_cov, cov, atol=1e-13)
    assert_allclose(out.even_harmonics_std, avg.uncertainty.harmonics_std[[0, 2, 4]])
    assert_allclose(out.odd_harmonics_std, diff.uncertainty.harmonics_std[[1, 3]])
    assert_allclose(out.even_beta_std, avg.uncertainty.beta_std[[1, 3]])
    for result in (avg, diff):
        w = rng.normal(size=avg.harmonics.shape)
        v = rng.normal(size=w.shape)
        for a in (w, v):
            ref = sum(
                z.ravel()
                @ (np.einsum("pir,ir->p", g, w) * np.einsum("pir,ir->p", g, a))
                for z, g in [(x, gl), (y, gr)]
            )
            assert_allclose(result.uncertainty.linear_covariance(w, a), ref)
            if a is w:
                assert_allclose(result.uncertainty.linear_variance(w), ref)
    # Compute the ratio gradient directly for every LCP and RCP pixel.
    for i, degree in enumerate((1, 3)):
        b = out.odd_beta[i]
        dl = (gl[:, degree] - b * gl[:, 0]) / avg.harmonics[0]
        dr = (-gr[:, degree] - b * gr[:, 0]) / avg.harmonics[0]
        assert_allclose(out.odd_beta_std[i] ** 2, x.ravel() @ dl**2 + y.ravel() @ dr**2)
    swapped = tools.pecd.paired_process(right, left, True)
    assert_allclose(swapped.lpecd_result.lpecd, -out.lpecd_result.lpecd)
    assert_allclose(swapped.lpecd_result.lpecd_std, out.lpecd_result.lpecd_std)
    assert_allclose(swapped.odd_beta, -out.odd_beta)
    assert_allclose(swapped.odd_beta_std, out.odd_beta_std)


def test_requirements_and_zero(model):
    x = np.zeros((9, 9))
    a = model.transform(x)
    b = model.transform(x, variance=True)
    for pair in [(a, a), (a, b), (b, a)]:
        with pytest.raises(ValueError, match="both"):
            tools.pecd.paired_process(*pair, variance=True)
    with pytest.raises(TypeError, match="Boolean"):
        tools.pecd.paired_process(b, b, "poisson")
    with pytest.raises(ValueError, match="rcond"):
        tools.pecd.paired_process(a, model.transform(x, rcond=0.1))
    other = PBasexBasis(x.shape, legendre_orders=[1, 3]).prepare().factorize()
    c = other.transform(x)
    with pytest.raises(ValueError, match="legendre_orders"):
        tools.pecd.paired_process(a, c)
    with pytest.raises(ValueError, match="order zero"):
        tools.pecd.paired_process(c, c)
    with pytest.raises(ValueError, match="positive total"):
        tools.pecd.paired_process(b, model.transform(x, variance=True), True)


def test_normalized_scaling(model):
    x = np.arange(81).reshape(9, 9)

    def fit(k):
        return tools.pecd.paired_process(
            model.transform(k * x, variance=True),
            model.transform(k * x[::-1], variance=True),
            True,
        )

    a, b = fit(1), fit(4)
    assert_allclose(a.averaged_image.sum(), 1)
    assert_allclose(a.diff_image.sum(), 0, atol=1e-15)
    assert_allclose(a.odd_beta, b.odd_beta)
    assert_allclose(a.odd_beta_std, 2 * b.odd_beta_std)
    same = tools.pecd.paired_process(model.transform(x), model.transform(4 * x))
    assert_array_equal(same.diff_image, 0)
    assert_array_equal(same.diff_result.beta, 0)


def test_single_occupied_pixel_has_fixed_normalized_shape(model):
    image = np.zeros((9, 9))
    image[2, 3] = 42
    left = model.transform(image, variance=True)
    right = model.transform(image[::-1], variance=True)
    pair = tools.pecd.paired_process(left, right, True)
    assert_array_equal(pair.even_harmonics_std, 0)
    assert_array_equal(pair.odd_harmonics_std, 0)
    assert_array_equal(pair.odd_beta_std[:, pair.even_harmonics[0] != 0], 0)


@pytest.mark.parametrize(
    "orders", [[0], [0, 4, 8], [0, 3, 7], [0, 1, 2, 4, 5, 7, 8], range(8)]
)
@pytest.mark.parametrize("variance", [False, True])
def test_fitted_orders(orders, variance):
    model = PBasexBasis((15, 15), legendre_orders=orders).prepare().factorize()
    x, y = np.random.default_rng(80).uniform(2, 100, (2, 15, 15))
    left, right = [model.transform(z, variance=variance) for z in (x, y)]
    pair = tools.pecd.paired_process(left, right, variance)
    avg, diff = pair.averaged_result, pair.diff_result
    even = [i for i, degree in enumerate(orders) if degree % 2 == 0]
    odd = [i for i, degree in enumerate(orders) if degree % 2]
    beta = [i - 1 for i in even if i]
    assert_array_equal(pair.even_orders, [orders[i] for i in even])
    assert_array_equal(pair.odd_orders, [orders[i] for i in odd])
    assert_array_equal(pair.even_beta_orders, pair.even_orders[1:])
    for labels in (pair.even_orders, pair.odd_orders, pair.even_beta_orders):
        assert not labels.flags.writeable
    assert_allclose(pair.even_harmonics, avg.harmonics[even])
    assert_allclose(pair.odd_harmonics, diff.harmonics[odd])
    assert_allclose(pair.even_beta, avg.beta[beta])
    assert_allclose(pair.odd_beta, diff.harmonics[odd] / avg.harmonics[0])
    for name in ("even_harmonics", "odd_harmonics", "even_beta", "odd_beta"):
        values = getattr(pair, name)
        assert not values.flags.writeable
        sd = getattr(pair, name + "_std")
        if variance:
            assert sd.shape == values.shape
            assert not sd.flags.writeable
        else:
            assert sd is None
    if not variance:
        return
    assert_allclose(pair.even_harmonics_std, avg.uncertainty.harmonics_std[even])
    assert_allclose(pair.odd_harmonics_std, diff.uncertainty.harmonics_std[odd])
    assert_allclose(pair.even_beta_std, avg.uncertainty.beta_std[beta])
    # Check each odd ratio against the two raw detector gradients.
    for i, row in enumerate(odd):
        w = np.zeros_like(avg.harmonics)
        r = 3
        w[0, r] = -pair.odd_beta[i, r]
        expected = 0.0
        for sign, raw in [(1, left), (-1, right)]:
            w[row, r] = sign
            g = raw.uncertainty.adjoint(w) / (2 * avg.harmonics[0, r])
            n = raw.original.sum()
            g = (g - np.sum(raw.original * g) / n) / n
            expected += np.sum(raw.original * g**2)
        assert_allclose(pair.odd_beta_std[i, r] ** 2, expected, rtol=1e-10)


@pytest.mark.parametrize("orders", [[0, 2], [0, 3, 7], [0, 1, 2, 3, 5, 7, 9]])
def test_lpecd(orders):
    model = PBasexBasis((15, 15), legendre_orders=orders).prepare().factorize()
    x, y = np.random.default_rng(215).uniform(1, 80, (2, 15, 15))
    left, right = [model.transform(z, variance=True) for z in (x, y)]
    pair = tools.pecd.paired_process(left, right, True)
    plain = tools.pecd.paired_process(left, right)
    coeff = {1: 2, 3: -1 / 2, 5: 1 / 4, 7: -5 / 32, 9: 7 / 64}
    expected = np.zeros_like(pair.averaged_result.radii, dtype=float)
    for degree, beta in zip(pair.odd_orders, pair.odd_beta, strict=True):
        expected += coeff[degree] * beta
    for result in (pair.lpecd_result, plain.lpecd_result):
        assert_array_equal(result.calc_order, pair.odd_orders)
        assert result.calc_order.dtype == np.int64
        assert not result.calc_order.flags.writeable
    assert_allclose(plain.lpecd_result.lpecd, expected)
    assert_allclose(pair.lpecd_result.lpecd, expected)
    assert plain.lpecd_result.lpecd_std is None
    assert not pair.lpecd_result.lpecd.flags.writeable
    assert not pair.lpecd_result.lpecd_std.flags.writeable
    # Propagate the whole weighted ratio directly from independent raw pixels.
    variance = np.zeros_like(expected)
    for r, h0 in enumerate(pair.even_harmonics[0]):
        for sign, raw in [(1, left), (-1, right)]:
            w = np.zeros_like(raw.harmonics)
            w[0, r] = -expected[r]
            for i, degree in enumerate(orders):
                if degree % 2:
                    w[i, r] = sign * coeff[degree]
            g = raw.uncertainty.adjoint(w) / (2 * h0)
            n = raw.original.sum()
            g = (g - np.sum(raw.original * g) / n) / n
            variance[r] += np.sum(raw.original * g**2)
    assert_allclose(pair.lpecd_result.lpecd_std**2, variance, rtol=1e-10)


def test_lpecd_defaults_to_all_fitted_odd_orders():
    basis = PBasexBasis((15, 15), legendre_orders=[0, 2, 3, 4, 7])
    model = basis.prepare().factorize()
    x = np.random.default_rng(73).uniform(1, 50, (15, 15))
    result = model.transform(x, variance=True)
    expected = tools.pecd.lpecd(result, [3, 7], variance=True)
    plain = tools.pecd.lpecd(result)
    assert_array_equal(plain.calc_order, [3, 7])
    assert_allclose(plain.lpecd, expected.lpecd)
    assert plain.lpecd_std is None
    for out in (
        tools.pecd.lpecd(result, variance=True),
        tools.pecd.lpecd(result, None, variance=True),
    ):
        assert_array_equal(out.calc_order, [3, 7])
        assert_allclose(out.lpecd, expected.lpecd)
        assert_allclose(out.lpecd_std, expected.lpecd_std)


def test_selected_orders_and_covariance():
    basis = PBasexBasis((15, 15), legendre_orders=[0, 1, 2, 3, 7, 11])
    model = basis.prepare().factorize()
    x = np.random.default_rng(42).uniform(1, 50, (15, 15))
    result = model.transform(x, variance=True)
    beta, cov = result.beta, result.uncertainty.beta_cov
    chosen = np.array([11, 7], dtype=np.int32)
    values, sd, used = tools.pecd.lpecd(result, chosen, variance=True)
    chosen[:] = 1
    assert_array_equal(used, [11, 7])
    assert not used.flags.writeable
    a, b = -21 / 256, -5 / 32
    assert_allclose(values, a * beta[-1] + b * beta[-2])
    expected = a**2 * cov[-1, -1] + b**2 * cov[-2, -2] + 2 * a * b * cov[-1, -2]
    assert_allclose(sd**2, expected, rtol=1e-10)
    assert not values.flags.writeable
    assert not sd.flags.writeable
    plain = tools.pecd.lpecd(result, [7])
    assert_allclose(plain.lpecd, b * beta[-2])
    assert plain.lpecd_std is None


@pytest.mark.parametrize("variance", [False, True])
def test_lpecd_rejects_paired_result(model, variance):
    fit = model.transform(np.ones((9, 9)), variance=True)
    pair = tools.pecd.paired_process(fit, fit, variance=True)
    assert not pair.odd_beta_cov.flags.writeable
    with pytest.raises(TypeError, match="PBasexResult"):
        tools.pecd.lpecd(pair, [1], variance=variance)


def test_lpecd_validation(model):
    x = np.ones((9, 9))
    fit = model.transform(x)
    assert tools.pecd.lpecd(fit, [1]).lpecd_std is None
    with pytest.raises(ValueError, match="uncertainty"):
        tools.pecd.lpecd(fit, [1], True)
    for orders in ([1, 5], [2], [-1], [1, 1], [], np.array([[1]])):
        with pytest.raises(ValueError, match="calc_order"):
            tools.pecd.lpecd(fit, orders)
    for orders in (1, [1.0], [True, 3], np.array([False])):
        with pytest.raises(TypeError, match="calc_order"):
            tools.pecd.lpecd(fit, orders)
    with pytest.raises(TypeError, match="Boolean"):
        tools.pecd.lpecd(fit, [1], 1)
    with pytest.raises(TypeError, match="PBasexResult"):
        tools.pecd.lpecd(x, [1])
    for orders in ([0, 2], [1, 3]):
        fit = (
            PBasexBasis(x.shape, legendre_orders=orders)
            .prepare()
            .factorize()
            .transform(x)
        )
        with pytest.raises(ValueError, match="odd order"):
            tools.pecd.lpecd(fit)
        with pytest.raises(ValueError, match="odd order"):
            tools.pecd.lpecd(fit, [1])


@pytest.mark.parametrize("variance", [False, True])
def test_pair_selection_only_changes_lpecd(variance):
    model = PBasexBasis((15, 15), legendre_orders=[0, 1, 2, 3, 7]).prepare().factorize()
    data = np.random.default_rng(29).uniform(1, 50, (2, 15, 15))
    fits = [model.transform(x, variance=variance) for x in data]
    full = tools.pecd.paired_process(*fits, variance=variance)
    pair = tools.pecd.paired_process(
        *fits, variance=variance, calc_order=np.array([7, 3])
    )
    assert isinstance(pair.lpecd_result, tools.pecd.LPECDResult)
    assert not hasattr(pair, "lpecd_std")
    assert not hasattr(pair, "lpecd")
    values, sd, used = pair.lpecd_result
    assert_array_equal(used, [7, 3])
    assert not used.flags.writeable
    a, b = -5 / 32, -1 / 2
    assert_allclose(values, a * full.odd_beta[2] + b * full.odd_beta[1])
    if variance:
        cov = full.odd_beta_cov
        expected = a**2 * cov[2, 2] + b**2 * cov[1, 1] + 2 * a * b * cov[2, 1]
        assert_allclose(sd**2, expected, rtol=1e-10)
    else:
        assert sd is None
    for field in fields(pair):
        if field.name == "lpecd_result":
            continue
        actual, ref = getattr(pair, field.name), getattr(full, field.name)
        if isinstance(actual, PBasexResult):
            assert_array_equal(actual.harmonics, ref.harmonics)
            assert_array_equal(actual.beta, ref.beta)
            if variance:
                assert_array_equal(
                    actual.uncertainty.beta_cov, ref.uncertainty.beta_cov
                )
        else:
            assert_array_equal(actual, ref)


def test_pair_calc_order_validation(model):
    fit = model.transform(np.ones((9, 9)))
    for orders in ([5], [2], [1, 1], [], np.array([[1]])):
        with pytest.raises(ValueError, match="calc_order"):
            tools.pecd.paired_process(fit, fit, calc_order=orders)
    with pytest.raises(TypeError, match="calc_order"):
        tools.pecd.paired_process(fit, fit, calc_order=[1.0])


@pytest.mark.parametrize("orders", [[0, 1, 2, 3, 6], [0, 1, 2, 3], [0, 1, 2, 4, 5]])
def test_pair_requires_matching_full_orders(model, orders):
    x = np.ones((9, 9))
    left = model.transform(x)
    right = (
        PBasexBasis(x.shape, legendre_orders=orders).prepare().factorize().transform(x)
    )
    with pytest.raises(ValueError, match="identical legendre_orders"):
        tools.pecd.paired_process(left, right, calc_order=[1])


def test_matching_orders_still_require_same_model(model):
    x = np.ones((9, 9))
    other = PBasexBasis(x.shape, legendre_orders=range(5)).prepare().factorize()
    with pytest.raises(ValueError, match="same model"):
        tools.pecd.paired_process(model.transform(x), other.transform(x))
