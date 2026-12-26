"""Check the downloadable VMI and PECD examples without a plotting dependency."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from pypbasex import PBasexBasis

WORKFLOW = run_path(
    str(Path(__file__).parents[1] / "docs/manual/examples/workflows.py")
)


@pytest.fixture(scope="module")
def noisy_fits():
    basis = PBasexBasis(
        (21, 21), n_theta=18, legendre_orders=[0, 1, 2, 3], radial_step=3
    ).prepare(progress=False)
    y, x = np.mgrid[-10:11, -10:11]
    image = 300 * np.exp(-(x**2 + y**2) / 45)
    return WORKFLOW["poisson_example"](
        basis, image, image * (1 + y / 15), image * (1 - y / 15)
    )


def test_vmi_error_bars(noisy_fits):
    result, u = noisy_fits[0]
    np.testing.assert_allclose(
        u.intensity_std, 4 * np.pi * result.radii**2 * u.harmonics_std[0]
    )
    weights = np.zeros_like(result.harmonics)
    weights[:, 4] = [-result.beta[1, 4], 1]
    weights /= result.harmonics[0, 4]
    np.testing.assert_allclose(
        u.beta_std[1, 4] ** 2, u.linear_variance(weights), rtol=1e-11
    )


@pytest.mark.parametrize("ell", [1, 3])
def test_pair_error_bars_against_independent_detector_gradients(noisy_fits, ell):
    _, left, right = noisy_fits
    (a, ua), (b, ub) = left, right
    sd = WORKFLOW["paired_beta_std"](left, right, ell)
    den = a.harmonics[0] + b.harmonics[0]
    np.testing.assert_array_equal(np.isfinite(sd), den > 0.05 * den.max())
    for i in np.flatnonzero(np.isfinite(sd)):
        expected = 0.0
        for sign, report in ((1, ua), (-1, ub)):
            w = np.zeros_like(a.harmonics)
            w[ell, i] = sign / den[i]
            w[0, i] = -(a.harmonics[ell, i] - b.harmonics[ell, i]) / den[i] ** 2
            expected += report.linear_variance(w)
        np.testing.assert_allclose(sd[i] ** 2, expected, rtol=1e-11)
    np.testing.assert_allclose(
        sd, WORKFLOW["paired_beta_std"](right, left, ell), equal_nan=True
    )
