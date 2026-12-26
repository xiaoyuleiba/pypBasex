"""Paired unequal-exposure PECD and kinetic-energy spectrum example."""

import numpy as np

from pypbasex import PBasexBasis, tools
from pypbasex.forward import build_calc_projection


def build_synthetic_pair():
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
    model, means = build_synthetic_pair()
    rng = np.random.default_rng(42)
    left, right = [model.transform(rng.poisson(mu)) for mu in means]
    reports = left.compute_uncertainty(), right.compute_uncertainty()

    pair = tools.pecd.paired_process(left, right, uncertainty=reports)
    print(f"Totals: LCP = {pair.lcp_total:.0f}, RCP = {pair.rcp_total:.0f}")
    for ell, beta, sd in zip(pair.odd_orders, pair.odd_beta, pair.odd_beta_std):
        print(f"b_{ell}(6 px) = {beta[6]:+.4f} +/- {sd[6]:.4f}")

    lpecd, lpecd_sd, orders = pair.lpecd_result
    print(
        f"LPECD(6 px) = {lpecd[6]:.4f} +/- {lpecd_sd[6]:.4f} (orders {orders.tolist()})"
    )

    for mode in (None, "area", "minmax"):
        es = tools.energy_spectrum(
            left, k=0.01, normalization=mode, uncertainty=reports[0]
        )
        peak = int(np.argmax(es.spectrum))
        area = float(np.trapezoid(es.spectrum, es.pKE))
        print(
            f"normalization={mode!r}: peak = {es.pKE[peak]:.2f} eV, "
            f"S = {es.spectrum[peak]:.3f} +/- {es.std[peak]:.3f}, "
            f"area = {area:.2f}"
        )
