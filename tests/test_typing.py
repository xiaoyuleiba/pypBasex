"""Public calls checked by Pyright, Pylance and ty as well as pytest."""

from importlib.resources import files

import numpy as np
import pytest
from numpy.typing import NDArray

import pypbasex as pbx


def test_numeric_inputs() -> None:
    assert files("pypbasex").joinpath("py.typed").is_file()
    basis = pbx.PBasexBasis(
        image_shape=(1199, 1199),
        fwhm=6,
        radial_step=4,
        legendre_orders=[0, 1, 2, 3, 4],
    )
    assert basis.fwhm == 6.0
    with pytest.raises(TypeError):
        pbx.PBasexBasis((17, 17), fwhm=True)


def test_typed_spectrum_and_weights() -> None:
    basis = pbx.PBasexBasis(
        (17, 17),
        origin=(8, 8.0),
        fwhm=np.int64(2),
        projection_step=np.float32(0.25),
        projection_cutoff=10,
        legendre_orders=[0, 1, 2],
    )
    model = basis.prepare(compressed=True).factorize()
    result = model.transform(np.ones((17, 17)), rcond=1e-8)
    report = result.compute_uncertainty()
    plain: pbx.tools.EnergySpectrum = pbx.tools.energy_spectrum(result, 0.1169)
    with_std: pbx.tools.EnergySpectrumWithStd = pbx.tools.energy_spectrum(
        result, np.float32(0.1169), uncertainty=report
    )
    std: NDArray[np.float64] = with_std.std
    values, errors = report.normalized_combination({1: 2, 2: -0.5})
    assert std.shape == plain.spectrum.shape == values.shape == errors.shape == (9,)


def test_order_zero_and_paired_outputs() -> None:
    model = (
        pbx.PBasexBasis((17, 17), legendre_orders=[0, 1, 2], n_theta=12)
        .prepare()
        .factorize()
    )
    image = np.ones((17, 17))
    left = model.transform(image)
    right = model.transform(2 * image)
    raw_slice: NDArray[np.float64] = model.transform(image).sliced
    assert raw_slice.shape == image.shape
    beta: NDArray[np.float64] = left.beta
    energy, density = pbx.tools.energy_spectrum(left, 0.1169)
    values, orders = pbx.tools.pecd.lpecd(left)
    assert energy.shape == density.shape == values.shape == (9,)
    assert orders.tolist() == [1]
    lu, ru = left.compute_uncertainty(), right.compute_uncertainty()
    pair = pbx.tools.pecd.paired_process(left, right, uncertainty=(lu, ru))
    energy, density, sd = pbx.tools.energy_spectrum(left, 0.1169, uncertainty=lu)
    assert sd.shape == energy.shape == density.shape
    for fit, report in zip(
        [left, right, pair.averaged_result, pair.diff_result],
        [lu, ru, pair.averaged_uncertainty, pair.diff_uncertainty],
    ):
        spectrum = pbx.tools.energy_spectrum(fit, 0.1169, uncertainty=report)
        lp = pbx.tools.pecd.lpecd(fit, uncertainty=report)
        rows = np.vstack([fit.beta[1], report.beta_std[1], spectrum.std, lp.lpecd_std])
        assert rows.shape == (4, beta.shape[1])
        assert fit.sliced.shape == image.shape
    assert pair.odd_beta_std.shape == pair.even_beta_std.shape == (1, 9)
    assert pair.lpecd_result.lpecd_std.shape == (9,)
