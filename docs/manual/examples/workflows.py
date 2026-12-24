"""Run the synthetic ordinary VMI and PECD examples and save their figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from pypbasex import PBasexBasis
from pypbasex.geometry import polar_sampling_grid
from pypbasex.sampling import sample_polar_image

SHAPE = (199, 199)
ORIGIN = (99.0, 99.0)
RMAX = 98
N_THETA = 72
RCOND = 1e-5
SHELLS = (45, 80)
ANGLES = (0, 60, 120, 165)


def analytic_harmonics(r):
    """Return the four reference profiles H0, H1, H2 and H3 at radius ``r``.

    Use radii in pixels and two shells with fixed, independent Legendre amplitudes.
    """
    inner = 20.0 * np.exp(-(((r - SHELLS[0]) / 8.5) ** 2))
    outer = 10.0 * np.exp(-(((r - SHELLS[1]) / 10.0) ** 2))
    return (
        inner + outer,
        0.12 * inner - 0.08 * outer,
        0.45 * inner - 0.20 * outer,
        (-0.05 * inner + 0.07 * outer),
    )


def coordinates():
    """Return detector coordinate arrays (x, y) in pixels with shape SHAPE.

    For pixel (row, column), set ``x = column - ORIGIN[1]`` and
    ``y = ORIGIN[0] - row``.
    """
    row, col = np.indices(SHAPE, dtype=float)
    return col - ORIGIN[1], ORIGIN[0] - row


def density(x, y, w, helicity):
    """Evaluate the analytic three-dimensional density at broadcast coordinates.

    Use detector x and y and line-of-sight w in pixels. Evaluate the Legendre
    terms about +y, and scale the odd orders by the helicity parameter.
    """
    r = np.sqrt(x**2 + y**2 + w**2)
    u = np.divide(y, r, out=np.zeros_like(r), where=r > 0)
    h0, h1, h2, h3 = analytic_harmonics(r)
    return (
        h0 + h2 * (3 * u**2 - 1) / 2 + helicity * (h1 * u + h3 * (5 * u**3 - 3 * u) / 2)
    )


def detector_image(helicity):
    """Return the reference detector array for a single helicity.

    Integrate the analytic density over line-of-sight coordinates from -180
    to +180 pixels using 192-point Gauss-Legendre quadrature.
    """
    x, y = coordinates()
    nodes, weights = leggauss(192)
    extent = 180
    return sum(
        extent * weight * density(x, y, extent * node, helicity)
        for node, weight in zip(nodes, weights)
    )


# begin-analysis
def analyze():
    """Invert noiseless images in order 0, +1, -1 using one basis."""
    ordinary = detector_image(0)
    plus, minus = detector_image(+1), detector_image(-1)
    basis = PBasexBasis(
        SHAPE,
        origin=ORIGIN,
        rmax=RMAX,
        sampling="polar",
        n_theta=N_THETA,
        fwhm=10.0,
        radial_step=4,
        legendre_orders=[0, 1, 2, 3],
    ).prepare(progress=False)

    even = basis.factorize(legendre_orders=[0, 2], progress=False)
    signed = basis.factorize(progress=False)
    vmi = even.transform(ordinary, rcond=RCOND, progress=False)
    a = signed.transform(plus, rcond=RCOND, progress=False)
    b = signed.transform(minus, rcond=RCOND, progress=False)
    return basis, ordinary, plus, minus, vmi, a, b


def paired_beta(a, b, ell):
    """Mask radii at or below 5% of peak mean H0."""
    if ell not in (1, 3):
        raise ValueError("ell must be 1 or 3 in this example")
    h0 = (a.harmonics[0] + b.harmonics[0]) / 2
    odd = (a.harmonics[ell] - b.harmonics[ell]) / 2
    return np.divide(odd, h0, out=np.full_like(h0, np.nan), where=h0 > 0.05 * h0.max())


# end-analysis


# begin-poisson
def poisson_example(basis, ordinary, plus, minus):
    """Draw independent detector counts from the three synthetic mean images."""
    rng = np.random.default_rng(42)
    even = basis.factorize(legendre_orders=[0, 2], progress=False)
    signed = basis.factorize(progress=False)

    def fit(model, mean):
        result = model.transform(
            rng.poisson(mean),
            rcond=RCOND,
            progress=False,
        )

        return result, result.compute_uncertainty(progress=False)

    return fit(even, ordinary), fit(signed, plus), fit(signed, minus)


# end-poisson


# begin-paired-error
def paired_beta_std(left, right, ell):
    """Pointwise delta-method SD for independent fits in order [0, 1, 2, 3]."""
    (a, ua), (b, ub) = left, right
    ratio = paired_beta(a, b, ell)
    denominator = a.harmonics[0] + b.harmonics[0]
    variance = np.zeros_like(ratio)
    for sign, report in ((1, ua), (-1, ub)):
        cov = report.harmonics_cov
        variance += (
            cov[ell, ell] + ratio**2 * cov[0, 0] - 2 * sign * ratio * cov[ell, 0]
        )
    return np.divide(
        np.sqrt(variance),
        denominator,
        out=np.full_like(ratio, np.nan),
        where=np.isfinite(ratio),
    )


# end-paired-error


def render_errors(output, ordinary, left, right):
    """Compare pointwise counting SDs with the analytic profiles near both shells."""
    from matplotlib import pyplot as plt

    vmi, u = ordinary
    a, b = left[0], right[0]
    r = vmi.radii
    h0, h1, h2, h3 = analytic_harmonics(r)
    curves = {
        "vmi": [
            ("dN/dr", vmi.intensity, u.intensity_std, 4 * np.pi * r**2 * h0),
            (r"$\beta_2$", vmi.beta[1], u.beta_std[1], h2 / h0),
        ],
        "pecd": [
            (
                rf"$b_{ell}$",
                paired_beta(a, b, ell),
                paired_beta_std(left, right, ell),
                h / h0,
            )
            for ell, h in ((1, h1), (3, h3))
        ],
    }
    for name, profiles in curves.items():
        sharey = "row" if name == "pecd" else False
        fig, axes = plt.subplots(
            2, 2, figsize=(8.2, 4.6), sharex="col", sharey=sharey, layout="constrained"
        )
        for row, (label, values, sd, truth) in enumerate(profiles):
            is_ratio = not (name == "vmi" and row == 0)
            for col, center in enumerate(SHELLS):
                ax = axes[row, col]
                sel = abs(r - center) <= 8
                color = ("#105a81", "#a23e18")[row]
                ax.grid(axis="y", color="#dae0e4", lw=0.6)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
                if is_ratio:
                    ax.axhline(0, color="0.65", lw=0.8, zorder=1)
                ax.errorbar(
                    r[sel],
                    values[sel],
                    yerr=sd[sel],
                    fmt="o",
                    ms=3.2,
                    lw=1.05,
                    capsize=2.4,
                    color=color,
                    label=r"Fit $\pm 1\sigma$",
                )
                ax.plot(
                    r[sel], truth[sel], "--", color="#26272a", lw=1.25, label="Analytic"
                )
                if is_ratio and not sharey:
                    lo, hi = ax.get_ylim()
                    lo, hi = min(lo, 0.0), max(hi, 0.0)
                    pad = 0.08 * (hi - lo)
                    ax.set_ylim(lo - pad, hi + pad)
                ax.set_xticks(np.arange(center - 8, center + 9, 4))
                if col == 0 or not sharey:
                    ax.set_ylabel(label)
                if row == 0:
                    ax.set_title(f"r = {center} px", fontweight="bold", loc="left")
                else:
                    ax.set_xlabel("r (px)")
                print(name, label, center, values[center], sd[center])
            if row == 0:
                handles, labels = axes[0, 1].get_legend_handles_labels()
                axes[0, 1].legend(
                    handles,
                    labels,
                    loc="lower right",
                    bbox_to_anchor=(1, 1),
                    frameon=False,
                    ncols=2,
                    fontsize=9,
                    borderaxespad=0,
                )
        fig.savefig(output / f"{name}-errors.svg", metadata={"Date": None})
        plt.close(fig)


def check(ordinary, plus, minus, vmi, a, b):
    """Verify the synthetic images and their inversions against reference values.

    Assert the detector row-reversal relation for opposite helicities,
    ordinary spectral recovery within 7 percent relative L2, and the expected
    normalized odd harmonics at each shell radius within 0.015.
    """
    np.testing.assert_allclose(ordinary, (plus + minus) / 2, atol=1e-11)
    np.testing.assert_allclose(plus, minus[::-1, :], atol=1e-11)
    assert min(plus.min(), minus.min()) >= 0
    r = vmi.radii
    h0, h1, _, h3 = analytic_harmonics(r)
    truth = 4 * np.pi * r**2 * h0
    assert np.linalg.norm(vmi.intensity - truth) / np.linalg.norm(truth) < 0.07
    for ell, expected in ((1, h1 / h0), (3, h3 / h0)):
        recovered = paired_beta(a, b, ell)
        np.testing.assert_allclose(
            recovered[list(SHELLS)], expected[list(SHELLS)], atol=0.015
        )


def panel(ax, image, tag, extent=None, signed=False, limit=None):
    """Draw a row-major image with the specified panel title and data extent.

    Use the upper origin. For signed data use limits ±``limit`` or the largest
    absolute sample. If an unsigned limit is supplied, scale from zero to it.
    """
    kwargs = dict(cmap="RdBu_r" if signed else "viridis")
    if signed:
        limit = np.max(np.abs(image)) if limit is None else limit
        kwargs.update(vmin=-limit, vmax=limit)
    elif limit is not None:
        kwargs.update(vmin=0, vmax=limit)
    ax.imshow(image, origin="upper", extent=extent, interpolation="none", **kwargs)
    ax.set_title(tag, loc="left", fontweight="bold")


def render(output, basis, ordinary, plus, minus, vmi, a, b):
    """Write the six-panel VMI and PECD SVG figures to ``output``.

    Use the prepared basis to sample the analytic detector arrays and use the
    three results for fitted input, slices and radial curves.
    """
    from matplotlib import pyplot as plt

    grid = polar_sampling_grid(basis.geometry, n_theta=N_THETA)
    sampled = sample_polar_image(ordinary, grid)
    difference = sample_polar_image((plus - minus) / 2, grid)
    cart = (-99.5, 99.5, -99.5, 99.5)
    polar = (-0.5, RMAX + 0.5, 180 - 90 / N_THETA, -90 / N_THETA)
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    r = vmi.radii

    def label_image(ax, x="x (px)", y="y (px)"):
        """Set the image axis labels, defaulting to detector x and y in pixels."""
        ax.set(xlabel=x, ylabel=y)

    def rays(ax, curve, *, fit=None, ylabel="I (a.u.)"):
        """Plot radial rows of the angle-by-radius array at the fixed ray angles.

        Select each row by rounding degrees times N_THETA divided by 180.
        If a fit array is given, overlay the matching fitted radial curves.
        """
        for color, degrees in zip(cols, ANGLES):
            idx = round(degrees * N_THETA / 180)
            ax.plot(r, curve[idx], color=color, label=f"{degrees}°")
            if fit is not None:
                ax.plot(r, fit[idx], "--", lw=1.0, color=color)
        ax.set(xlabel="ρ (px)", ylabel=ylabel)
        ax.legend(fontsize=8, ncols=2)

    def polar_panel(ax, array, tag, *, signed=False):
        """Draw an angle-by-radius array on the example's polar coordinate extent.

        Label radii in pixels and angles in degrees. Mark the selected angular
        rows with horizontal guides.
        """
        panel(ax, array, tag, polar, signed)
        ax.set(aspect="auto", xlabel="ρ (px)", ylabel="θ (deg)")
        for color, deg in zip(cols, ANGLES):
            ax.axhline(deg, color=color, lw=0.85, ls="--")

    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.7), layout="constrained")
    ax1, ax2, ax3, ax4, ax5, ax6 = axs.flat
    panel(ax1, ordinary, "1", cart)
    label_image(ax1)
    for color, deg in zip(cols, ANGLES):
        angle = np.deg2rad(deg)
        ax1.plot([0, RMAX * np.sin(angle)], [0, RMAX * np.cos(angle)], color=color)
    polar_panel(ax2, sampled, "2")
    ax3.set_title("3", loc="left", fontweight="bold")
    fit = basis.factorize(legendre_orders=[0, 2]).project(vmi, mode="polared")
    signed = basis.factorize()
    rays(ax3, sampled, fit=fit)
    polar_panel(ax4, fit, "4")
    panel(ax5, vmi.sliced, "5", cart)
    label_image(ax5)
    ax6.set_title("6", loc="left", fontweight="bold")
    ax6.plot(r, vmi.intensity, label="pypBasex")
    ax6.plot(r, 4 * np.pi * r**2 * analytic_harmonics(r)[0], "--", label="ref.")
    ax6.set(xlabel="r (px)", ylabel="dN/dr (a.u.)")
    ax6.legend(fontsize=8)
    fig.savefig(output / "vmi.svg", metadata={"Date": None})
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.7), layout="constrained")
    ax1, ax2, ax3, ax4, ax5, ax6 = axs.flat
    panel(ax1, plus, "1   h = +1", cart, limit=plus.max())
    panel(ax2, minus, "2   h = −1", cart, limit=plus.max())
    label_image(ax1)
    label_image(ax2)
    polar_panel(ax3, difference, "3", signed=True)
    ax4.set_title("4", loc="left", fontweight="bold")
    rays(
        ax4,
        difference,
        fit=(signed.project(a, mode="polared") - signed.project(b, mode="polared")) / 2,
        ylabel="ΔI/2 (a.u.)",
    )
    panel(ax5, (a.sliced - b.sliced) / 2, "5", cart, signed=True)
    label_image(ax5)
    ax6.set_title("6", loc="left", fontweight="bold")
    h0, h1, _, h3 = analytic_harmonics(r)
    for color, ell, h in zip(cols, (1, 3), (h1, h3)):
        recovered = paired_beta(a, b, ell)
        ax6.plot(r, recovered, color=color, label=rf"$b_{ell}$")
        ax6.plot(r, np.where(np.isfinite(recovered), h / h0, np.nan), "--", color=color)
    ax6.axhline(0, lw=0.7, color="0.55")
    ax6.set(xlabel="r (px)", ylabel="bℓ")
    ax6.legend(fontsize=8)
    fig.savefig(output / "pecd.svg", metadata={"Date": None})
    plt.close(fig)


def main():
    """Run the VMI and PECD example from the command line.

    Check reference agreement, print numeric comparisons at the shell radii
    and write all four SVG figures below the chosen output directory.
    """
    from matplotlib import pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/manual/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"svg.hashsalt": "pypbasex-manual", "font.size": 10})
    basis, ordinary, plus, minus, vmi, a, b = analyze()
    check(ordinary, plus, minus, vmi, a, b)
    print(
        "Ordinary VMI relative spectral error:",
        np.linalg.norm(
            vmi.intensity - 4 * np.pi * vmi.radii**2 * analytic_harmonics(vmi.radii)[0]
        )
        / np.linalg.norm(4 * np.pi * vmi.radii**2 * analytic_harmonics(vmi.radii)[0]),
    )
    print("PECD b1 at shells:", paired_beta(a, b, 1)[list(SHELLS)])
    print("PECD b3 at shells:", paired_beta(a, b, 3)[list(SHELLS)])
    render(args.output, basis, ordinary, plus, minus, vmi, a, b)
    render_errors(args.output, *poisson_example(basis, ordinary, plus, minus))
    for name in ("vmi.svg", "pecd.svg", "vmi-errors.svg", "pecd-errors.svg"):
        figure = args.output / name
        lines = figure.read_text(encoding="utf-8").splitlines()
        figure.write_text(
            "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
