"""Synthetic VMI study. Run from the repository root."""

from pathlib import Path

import numpy as np

from pypbasex import PBasexBasis
from pypbasex.basis import gaussian_radial_basis
from pypbasex.forward import build_calc_projection

OUT = Path("build/uncertainty")
K = 5000
PEAK = 6
SEED = 3132
CHIRAL = [1, 0.22, 0.35, -0.16, 0.1]


def simulate(name, angular=CHIRAL, level=1000, cut=0.0, sampling="polar"):
    rng = np.random.default_rng(SEED)
    model = (
        PBasexBasis(
            (21, 21),
            legendre_orders=list(range(5)),
            n_theta=24,
            sampling=sampling,
            origin=(10.25, 9.7) if sampling == "cartesian" else None,
        )
        .prepare(progress=False)
        .factorize(progress=False)
    )

    def project(c):
        return build_calc_projection(
            geometry=model.geometry,
            radial_centers=[PEAK],
            legendre_orders=model.legendre_orders,
            coefficients=c[:, None],
            fwhm=2,
            projection_step=0.1,
            projection_cutoff=10,
        )

    r = np.arange(model.geometry.rmax + 1)
    c = level * np.array(angular)
    left = project(c)
    mu = v = left
    if name == "difference":
        opposite = c * np.array([1, -1, 1, -1, 1])
        right = project(opposite)
        mu, v = left - right, left + right
        c = c - opposite
    elif name == "gaussian":
        v = 50 + np.arange(mu.size).reshape(mu.shape)
    truth = c[:, None] * gaussian_radial_basis(r, [PEAK], fwhm=2)

    def solve(x, variance=None):
        return model._transform(
            x, variance=variance, reconstruct=False, progress=False, rcond=cut
        )

    ref = solve(mu, v)
    u = ref.uncertainty

    def draw():
        if name == "difference":
            return rng.poisson(left) - rng.poisson(right)
        if name == "gaussian":
            return mu + np.sqrt(v) * rng.normal(size=v.shape)
        return rng.poisson(left)

    h = np.stack([solve(draw()).harmonics for _ in range(K)])
    mean = h.mean(0)
    dev = h - mean
    empirical = np.einsum("klr,kmr->lmr", dev, dev) / (K - 1)
    sd = u.harmonics_std
    mc = h.std(0, ddof=1)
    ratio = sd / mc
    pull = (h[:, 0, PEAK] - ref.harmonics[0, PEAK]) / sd[0, PEAK]
    bias = ref.harmonics - truth
    # SE of the mean squared fluctuation around the known estimator mean.
    squares = (h - ref.harmonics) ** 2
    z = (squares.mean(0) - sd**2) / (squares.std(0, ddof=1) / np.sqrt(K))
    scale = sd[:, None] * sd[None, :]
    print(
        name,
        "sd",
        sd[0, PEAK],
        mc[0, PEAK],
        "ratio-1",
        np.quantile(ratio - 1, [0.05, 0.5, 0.95]),
        "maxZ",
        abs(z).max(),
        "cov13",
        u.harmonics_cov[1, 3, PEAK],
        empirical[1, 3, PEAK],
        "pull",
        pull.mean(),
        pull.std(ddof=1),
        np.mean(abs(pull) <= 1.96),
        "bias",
        bias[0, PEAK],
        flush=True,
    )
    data = dict(
        r=r,
        truth=truth,
        expected=ref.harmonics,
        mean=mean,
        sd=sd,
        mc=mc,
        ratio=ratio,
        cov=u.harmonics_cov,
        empirical=empirical,
        scaled_error=(empirical - u.harmonics_cov) / scale,
        pull=pull,
        z=z,
        bias=bias,
        mse=bias**2 + sd**2,
        mc_mse=((h - truth) ** 2).mean(0),
        counts=left.sum(),
        valid=u.beta_valid,
        beta_snr=u.beta_snr,
        mu=mu,
        v=v,
        cut=cut,
    )
    if name != "difference":
        w = np.array([2, 0, -0.5, 0])
        q, qs = ref.normalized_combination({1: 2, 3: -0.5})
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = h[:, 1:] / h[:, :1]
            pecd = np.einsum("i,kir->kr", w, beta)
            qmc = pecd.std(0, ddof=1)
            bmc = beta.std(0, ddof=1)
        d = ref.harmonics[0]
        fixed = np.sqrt(np.einsum("i,ijr,j->r", w, u.harmonics_cov[1:, 1:], w)) / abs(d)
        diagonal = np.sqrt((w**2) @ sd[1:] ** 2 + (q * sd[0]) ** 2) / abs(d)
        crossing = (h[:, 0] * d <= 0).mean(0)
        grad = np.vstack((-w @ ref.beta, np.broadcast_to(w[:, None], ref.beta.shape)))
        raw = np.sqrt(np.einsum("ir,ijr,jr->r", grad, u.harmonics_cov, grad)) / abs(d)
        print(
            "beta,pecd,diag,fixed,raw,mc,cross",
            u.beta_std[:, PEAK],
            bmc[:, PEAK],
            qs[PEAK],
            diagonal[PEAK],
            fixed[PEAK],
            raw[PEAK],
            qmc[PEAK],
            crossing[PEAK],
            flush=True,
        )
        data.update(
            beta=ref.beta,
            bmean=beta.mean(0),
            bs=u.beta_std,
            bmc=bmc,
            q=q,
            qs=qs,
            qmc=qmc,
            fixed=fixed,
            diagonal=diagonal,
            crossing=crossing,
            raw=raw,
        )
        if name in ("chiral", "low", "medium", "high"):
            plugin = (
                np.array(
                    [
                        model.transform(
                            draw(),
                            variance=True,
                            reconstruct=False,
                            progress=False,
                            rcond=cut,
                        ).uncertainty.harmonics_std[0, PEAK]
                        for _ in range(100)
                    ]
                )
                / sd[0, PEAK]
            )
            print("plugin", plugin.mean(), plugin.std(ddof=1), flush=True)
            data.update(plugin=plugin)
    np.savez(OUT / f"{name}.npz", **data)
    return abs(z).max()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cases = dict(
        isotropic=dict(angular=[1, 0, 0, 0, 0]),
        even=dict(angular=[1, 0, 0.35, 0, 0.1]),
        chiral={},
        difference={},
        gaussian={},
        low=dict(level=0.1),
        medium=dict(level=10),
        high=dict(level=100000),
        cartesian=dict(sampling="cartesian"),
        truncated=dict(cut=0.15),
    )
    assert max([simulate(name, **kwargs) for name, kwargs in cases.items()]) < 5
