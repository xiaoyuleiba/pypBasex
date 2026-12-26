"""Energy calibration and propagation of radial yield uncertainties."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pypbasex import PBasexBasis, tools


@pytest.fixture(scope="module")
def model():
    return PBasexBasis((9, 9), legendre_orders=[0, 2]).prepare().factorize()


@pytest.mark.parametrize("variance", [False, True])
def test_energy_spectrum(model, variance):
    result = model.transform(np.ones((9, 9)))
    k = 0.125
    with np.errstate(divide="raise", invalid="raise"):
        u = result.compute_uncertainty() if variance else None
        out = tools.energy_spectrum(result, k, uncertainty=u)
    assert_allclose(out.pKE, [0, 0.125, 0.5, 1.125, 2])
    jac = 2 * k * result.radii[1:]
    assert out.spectrum[0] == 0
    assert_allclose(out.spectrum[1:] * jac, result.intensity[1:], rtol=1e-13)
    fields = ("pKE", "spectrum")
    if not variance:
        assert isinstance(out, tools.EnergySpectrum)
        assert not hasattr(out, "std")
    else:
        assert isinstance(out, tools.EnergySpectrumWithStd)
        fields += ("std",)
        assert out.std[0] == 0
        assert_allclose(out.std[1:] * jac, u.intensity_std[1:], rtol=1e-13)
    assert out._fields == fields
    assert tuple(type(out).__annotations__) == fields
    for name in fields:
        assert not getattr(out, name).flags.writeable


def test_uncertainty_is_opt_in(model):
    result = model.transform(np.ones((9, 9)))
    default = tools.energy_spectrum(result, 1)
    plain = tools.energy_spectrum(result, 1, uncertainty=None)
    propagated = tools.energy_spectrum(
        result, 1, uncertainty=result.compute_uncertainty()
    )
    for out in (default, plain):
        assert isinstance(out, tools.EnergySpectrum)
        assert not hasattr(out, "std")
        assert_allclose(out.pKE, propagated.pKE)
        assert_allclose(out.spectrum, propagated.spectrum)


def test_mismatched_uncertainty(model):
    result = model.transform(np.eye(9))
    other = model.transform(np.ones((9, 9)))
    with pytest.raises(ValueError, match="uncertainty"):
        tools.energy_spectrum(result, 1, uncertainty=other.compute_uncertainty())


@pytest.mark.parametrize("variance", [0, 1, True, "True", np.bool_(True)])
def test_invalid_variance(model, variance):
    result = model.transform(np.ones((9, 9)))
    with pytest.raises(TypeError, match="uncertainty"):
        tools.energy_spectrum(result, 1, uncertainty=variance)


@pytest.mark.parametrize("k", [0, -1, np.nan, np.inf, True, "1"])
def test_invalid_calibration(model, k):
    result = model.transform(np.ones((9, 9)))
    with pytest.raises(
        TypeError if isinstance(k, (bool, str)) else ValueError, match="k"
    ):
        tools.energy_spectrum(result, k)


def test_missing_order_zero():
    model = PBasexBasis((9, 9), legendre_orders=[2]).prepare().factorize()
    with pytest.raises(ValueError, match="order zero"):
        tools.energy_spectrum(model.transform(np.ones((9, 9))), 1)


@pytest.mark.parametrize("variance", [False, True])
@pytest.mark.parametrize("normalization", [None, "minmax", "area"])
def test_normalization(model, variance, normalization):
    result = model.transform(np.eye(9))
    u = result.compute_uncertainty() if variance else None
    raw = tools.energy_spectrum(result, 0.125, uncertainty=u)
    out = tools.energy_spectrum(
        result, 0.125, uncertainty=u, normalization=normalization
    )
    assert_allclose(out.pKE, raw.pKE)
    offset, scale = 0.0, 1.0
    if normalization == "minmax":
        offset, scale = raw.spectrum.min(), np.ptp(raw.spectrum)
        assert_allclose([out.spectrum.min(), out.spectrum.max()], [0, 1])
    elif normalization == "area":
        scale = np.trapezoid(raw.spectrum, x=raw.pKE)
        assert_allclose(np.trapezoid(out.spectrum, x=out.pKE), 1, rtol=1e-13)
    assert_allclose(out.spectrum, (raw.spectrum - offset) / scale, rtol=1e-13)
    assert not out.spectrum.flags.writeable
    if variance:
        assert_allclose(out.std, raw.std / abs(scale), rtol=1e-13)
        assert not out.std.flags.writeable


@pytest.mark.parametrize("mode", ["minmax", "area"])
def test_zero_spectrum(model, mode):
    result = model.transform(np.zeros((9, 9)))
    assert_allclose(tools.energy_spectrum(result, 1).spectrum, 0)
    with pytest.raises(ValueError, match="normalization"):
        tools.energy_spectrum(result, 1, normalization=mode)


@pytest.mark.parametrize("mode, error", [("unknown", ValueError), (True, TypeError)])
def test_invalid_normalization(model, mode, error):
    result = model.transform(np.ones((9, 9)))
    with pytest.raises(error, match="normalization"):
        tools.energy_spectrum(result, 1, normalization=mode)


@pytest.mark.parametrize("mode", ["area", "minmax"])
def test_fixed_normalization_does_not_cancel_peak_noise(model, mode):
    """Use a negative area and a noisy maximum to distinguish the SD convention."""
    from dataclasses import replace

    r = model.transform(np.eye(9))
    report = r.compute_uncertainty()
    h = r.harmonics.copy()
    h[0] = [0, 2, -1, -2, -3]
    r = replace(r, harmonics=h)
    report = replace(report, _harmonics=h)
    raw = tools.energy_spectrum(r, 0.125, uncertainty=report)
    out = tools.energy_spectrum(r, 0.125, uncertainty=report, normalization=mode)
    if mode == "area":
        divisor = np.trapezoid(raw.spectrum, raw.pKE)
        assert divisor < 0
    else:
        divisor = np.ptp(raw.spectrum)
        assert out.spectrum[1] == 1
    assert out.std[1] > 0
    assert_allclose(out.std * abs(divisor), raw.std, rtol=1e-13)
