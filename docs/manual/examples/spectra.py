"""Two independent exposures on a centered 25 by 25 detector."""

import numpy as np

from pypbasex import PBasexBasis, tools
from pypbasex.forward import build_calc_projection


def experiment():
    model = (
        PBasexBasis((25, 25), legendre_orders=[0, 1, 2, 3], n_theta=32)
        .prepare(compressed=True)
        .factorize()
    )
    means = [
        build_calc_projection(
            geometry=model.geometry,
            radial_centers=[6],
            legendre_orders=model.legendre_orders,
            coefficients=scale * np.array([[1], [sign * 0.2], [0.3], [-sign * 0.08]]),
            fwhm=2,
            projection_step=0.1,
            projection_cutoff=10,
        )
        for sign, scale in [(1, 1000), (-1, 500)]
    ]
    return model, means


if __name__ == "__main__":
    model, means = experiment()
    rng = np.random.default_rng(42)
    left, right = [
        model.transform(
            rng.poisson(mu),
        )
        for mu in means
    ]
    reports = left.compute_uncertainty(), right.compute_uncertainty()
    pair = tools.pecd.paired_process(left, right, uncertainty=reports)
    print("Totals", pair.lcp_total, pair.rcp_total)
    for ell, beta, sd in zip(pair.odd_orders, pair.odd_beta, pair.odd_beta_std):
        print("Order", ell, beta[6], sd[6])
    values, sd, orders = pair.lpecd_result
    print("LPECD", values[6], sd[6])
    np.testing.assert_allclose(values, 2 * pair.odd_beta[0] - 0.5 * pair.odd_beta[1])
    for mode in (None, "area", "minmax"):
        es = tools.energy_spectrum(
            left, k=0.01, normalization=mode, uncertainty=reports[0]
        )
        peak = np.argmax(es.spectrum)
        area = np.trapezoid(es.spectrum, es.pKE)
        print(mode, es.pKE[peak], es.spectrum[peak], es.std[peak], area)
        assert peak == 6
        if mode == "area":
            np.testing.assert_allclose(area, 1)
        if mode is None:
            radial = np.trapezoid(left.intensity, left.radii)
            np.testing.assert_allclose(area + 0.005 * es.spectrum[-1], radial)
