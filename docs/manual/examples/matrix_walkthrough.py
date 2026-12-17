"""Trace VMI inversion from individual detector pixels through a thin SVD."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from numpy.polynomial.legendre import leggauss
from scipy.ndimage import map_coordinates
from scipy.special import eval_legendre

SIDE = 199
CENTER = (SIDE - 1) // 2
RHO = np.arange(0.0, 99.0, 2.0)
THETA = np.linspace(0.0, np.pi, 41)
CENTERS = np.arange(0.0, 96.0, 5.0)
SIGMA = 7.0
R = np.linspace(0.0, 99.0, 199)
RCOND = 1e-8
WMAX = 180.0
SHELLS = (45, 80)
ROW = 50 * 12 + 22


def gaussian(r, center, width):
    """Evaluate ``exp(-((r - center) / width)**2)`` with NumPy broadcasting.

    Use radii, center and positive width in pixels. The amplitude falls to
    ``exp(-1)`` one width away from the center.
    """
    return np.exp(-(((r - center) / width) ** 2))


def truth(r, helicity):
    """Evaluate the two-shell reference harmonics at radii ``r`` in pixels.

    Return an array with H0 through H3 in its last axis. The helicity parameter
    scales the odd orders and leaves the even orders invariant.
    """
    a = gaussian(r, 45, 7.5)
    b = 0.8 * gaussian(r, 80, 10.0)
    return np.stack(
        (
            a + b,
            helicity * (0.20 * a - 0.14 * b),
            0.30 * a - 0.15 * b,
            helicity * (-0.06 * a + 0.10 * b),
        ),
        axis=-1,
    )


def geometry(x, y, w):
    """Convert detector x, upward y and line-of-sight w to radius and cosine.

    Broadcast the coordinates in pixels, returning ``sqrt(x**2 + y**2 + w**2)``
    and ``y / r``. Define the direction cosine as zero at the origin.
    """
    r = np.sqrt(x**2 + y**2 + w**2)
    return r, np.divide(y, r, out=np.zeros_like(r), where=r > 0)


def projected_pixels(x, y, n, profiles):
    """Project radial/Legendre products at detector pixel centers.

    Equal detector radii share their quadrature nodes. Expand P0–P3 into
    powers of y/r so we need only radial moments on the distinct radii.
    """
    rho2, index = np.unique(x**2 + y**2, return_inverse=True)
    nodes, weights = leggauss(n)
    r = np.sqrt(rho2[:, None] + (WMAX * nodes) ** 2)
    inv = 1 / r
    w = WMAX * weights
    index = index.reshape(y.shape)
    projected = []
    for radial, ell in profiles:
        h = radial(r)

        def moment(power):
            """Integrate the profile times ``(y / r)**power`` along the line of sight.

            Reuse the quadrature results for pixels of equal detector radius and
            return samples in the detector array shape.
            """
            return ((h * inv**power) @ w)[index] * y**power

        if ell == 0:
            value = moment(0)
        elif ell == 1:
            value = moment(1)
        elif ell == 2:
            value = (3 * moment(2) - moment(0)) / 2
        elif ell == 3:
            value = (5 * moment(3) - 3 * moment(1)) / 2
        else:
            raise ValueError("This teaching implementation only uses P0–P3.")
        projected.append(value)
    return np.array(projected)


# begin-sample
def sample(image, angles=THETA, radii=RHO):
    """Fold bilinear detector samples across the axis at x = 0.

    Angles are measured in radians from +y and radii in pixels. Use row
    ``CENTER - rho*cos(theta)`` and columns ``CENTER ± rho*sin(theta)``,
    returning an array indexed by (angle, radius).
    """
    theta, rho = np.meshgrid(angles, radii, indexing="ij")
    x, y = rho * np.sin(theta), rho * np.cos(theta)
    right = map_coordinates(image, [CENTER - y, CENTER + x], order=1)
    left = map_coordinates(image, [CENTER - y, CENTER - x], order=1)
    return (right + left) / 2


# end-sample


def basis_fields(r, u, orders, centers=CENTERS, sigma=SIGMA):
    """Yield the Gaussian-Legendre field at the supplied radii and cosines.

    Iterate radial centers in pixels outside the Legendre degree loop, so
    degree changes fastest. Each yielded array uses the broadcast shape of r and u.
    """
    for center in centers:
        for ell in orders:
            yield gaussian(r, center, sigma) * eval_legendre(ell, u)


# begin-solve
def factorize(g):
    """Compute the thin SVD and truncated pseudoinverse of design matrix ``g``.

    Return ``(u, s, vt, cutoff, gplus)``. The cutoff multiplies the largest
    singular value by the larger of RCOND and machine epsilon times the largest
    dimension of g.
    """
    u, s, vt = np.linalg.svd(g, full_matrices=False)
    cutoff = max(RCOND, np.finfo(g.dtype).eps * max(g.shape)) * s[0]
    inverse = np.divide(1, s, out=np.zeros_like(s), where=s > cutoff)
    return u, s, vt, cutoff, vt.T @ (inverse[:, None] * u.T)


def solve(polar, g, gplus, orders, centers=CENTERS, sigma=SIGMA):
    """Recover coefficients and harmonics from a polar sample and pseudoinverse.

    Flatten ``polar`` in angle-major C order. Return measured, coefficient, fitted
    and residual vectors, the coefficients reshaped to (center, order), the
    radial Gaussian matrix and reconstructed harmonics indexed by (radius, order).
    """
    p = polar.ravel(order="C")
    c = gplus @ p
    fitted = g @ c
    residual = p - fitted
    c_grid = c.reshape(centers.size, len(orders))
    radial_basis = gaussian(R[:, None], centers, sigma)
    harmonics = radial_basis @ c_grid
    return p, c, fitted, residual, c_grid, radial_basis, harmonics


# end-solve


def run_case(
    orders,
    helicities,
    *,
    angles=THETA,
    radii=RHO,
    centers=CENTERS,
    sigma=SIGMA,
):
    """Run the dense walkthrough for the selected Legendre orders and helicities.

    Build the polar design matrix using angles in radians and radial samples
    and Gaussian centers in pixels. Return a dictionary of intermediate
    matrices and per-helicity samples, coefficients, harmonics and projections.
    The paired-helicity case uses signs (1, -1) and degrees (0, 1, 2, 3).
    """
    j, i = np.indices((SIDE, SIDE))
    x, y = (i - CENTER).astype(float), (CENTER - j).astype(float)
    theta, rho = np.meshgrid(angles, radii, indexing="ij")
    sx, sy = rho * np.sin(theta), rho * np.cos(theta)
    r0, u0 = geometry(x, y, 0)
    profiles = [
        (lambda r, center=center: gaussian(r, center, sigma), ell)
        for center in centers
        for ell in orders
    ]
    projected = projected_pixels(x, y, 128, profiles)
    g = np.column_stack([sample(im, angles, radii).ravel() for im in projected])
    u_svd, s, vt, cutoff, gplus = factorize(g)
    np.testing.assert_allclose((u_svd * s) @ vt, g, atol=2e-12)
    np.testing.assert_allclose(g @ gplus @ g, g, atol=2e-10)
    audit = {
        "rho": radii,
        "theta_degrees": np.rad2deg(angles),
        "x_sample": sx,
        "y_sample": sy,
        "column_k_ell": np.array(
            [(k, ell) for k in range(centers.size) for ell in orders]
        ),
        "radial_centers": centers,
        "sigma": np.asarray(sigma),
        "r": R,
        "G": g,
        "GT": g.T,
        "GTG": g.T @ g,
        "U": u_svd,
        "s": s,
        "Sigma": np.diag(s),
        "Sigma_plus": np.diag(np.divide(1, s, out=np.zeros_like(s), where=s > cutoff)),
        "VT": vt,
        "V": vt.T,
        "UT": u_svd.T,
        "Gplus": gplus,
        "GplusG": gplus @ g,
        "svd_error": g - (u_svd * s) @ vt,
        "cutoff": np.asarray(cutoff),
    }
    for sign in helicities:

        def density(r, u):
            """Evaluate the current reference helicity at radius ``r`` and cosine ``u``.

            Combine only the selected Legendre degrees to obtain the reference slice.
            """
            h = truth(r, sign)
            return sum(h[..., ell] * eval_legendre(ell, u) for ell in orders)

        truth_profiles = [
            (lambda r, ell=ell: truth(r, sign)[..., ell], ell) for ell in orders
        ]
        image = projected_pixels(x, y, 192, truth_profiles).sum(axis=0)
        polar_meas = sample(image, angles, radii)
        solved = solve(polar_meas, g, gplus, orders, centers, sigma)
        p, c, fit, e, c_grid, hr, h = solved
        fields = basis_fields(r0, u0, orders, centers, sigma)
        slice_fit = sum(value * f for value, f in zip(c, fields))
        reproj = np.tensordot(c, projected, axes=1)
        np.testing.assert_allclose(
            sample(reproj, angles, radii).ravel(), fit, atol=3e-11
        )
        pack = dict(
            image=image,
            polar=polar_meas,
            p=p,
            c=c,
            C=c_grid,
            fit=fit,
            e=e,
            fit_polar=fit.reshape(polar_meas.shape),
            e_polar=e.reshape(polar_meas.shape),
            gt_p=g.T @ p,
            gt_e=g.T @ e,
            H_grid=hr,
            H=h,
            H_true=truth(R, sign)[:, orders],
            slice=slice_fit,
            slice_true=density(r0, u0),
            projection=reproj,
            full_residual=image - reproj,
        )
        audit.update({f"{key}_{sign}": value for key, value in pack.items()})
    if 1 in helicities:
        plus, minus = audit["H_1"], audit["H_-1"]
        h0 = (plus[:, 0] + minus[:, 0]) / 2
        odd = (plus - minus)[:, [1, 3]] / 2
        mask = h0 > 0.05 * h0.max()
        audit["beta"] = np.divide(
            odd, h0[:, None], out=np.full_like(odd, np.nan), where=mask[:, None]
        )
        truth_plus = truth(R, 1)
        audit["beta_true"] = np.where(
            mask[:, None], truth_plus[:, [1, 3]] / truth_plus[:, :1], np.nan
        )
        np.testing.assert_allclose(
            audit["image_1"], audit["image_-1"][::-1], atol=1e-11
        )
        np.testing.assert_allclose(
            audit["polar_1"], audit["polar_-1"][::-1], atol=1e-11
        )
        np.testing.assert_allclose(
            (audit["Gplus"] @ (audit["p_1"] - audit["p_-1"])) / 2,
            (audit["c_1"] - audit["c_-1"]) / 2,
            atol=1e-11,
        )
    return audit


def render(out, ordinary, pecd):
    """Save matrix walkthrough figures for the ordinary VMI and PECD cases.

    Read array dictionaries from run_case and write the SVG panels beneath ``out``.
    """

    def plots(shape=(2, 3)):
        """Create a grid of Matplotlib axes from the (rows, columns)
        shape and return it with its figure.
        """
        return plt.subplots(*shape, figsize=(9.4, 3.0 * shape[0]), layout="constrained")

    def image(ax, data, label, signed=False, limit=None):
        """Plot the supplied array with a title and colorbar on the given axes.

        Signed data use symmetric limits around zero, determined by ``limit`` or
        the maximum absolute array entry.
        """
        opts = {}
        if signed:
            limit = abs(data).max() if limit is None else limit
            opts.update(vmin=-limit, vmax=limit, cmap="RdBu_r")
        m = ax.imshow(data, interpolation="nearest", aspect="auto", **opts)
        ax.set_title(label, loc="left")
        ax.figure.colorbar(m, ax=ax, shrink=0.77)

    def save(fig, name):
        """Write a figure to ``out / "matrix-<name>.svg"`` and close it.

        Suppress the SVG date and remove trailing whitespace from the exported file.
        """
        target = out / f"matrix-{name}.svg"
        fig.savefig(target, metadata={"Date": None})
        plt.close(fig)
        target.write_text(
            "\n".join(line.rstrip() for line in target.read_text().splitlines()) + "\n"
        )

    v, d = ordinary, pecd
    angles = (0, 12, 28, 40)
    deg = np.rad2deg(THETA)
    fig, axes = plots()
    a, b, c, e, f, h = axes.flat
    image(a, v["image_0"], "(a) Ordinary VMI")
    image(e, (d["image_1"] - d["image_-1"]) / 2, "(d) PECD half-difference", True)
    for ax in (a, e):
        for idx in angles:
            ax.plot(
                CENTER + v["x_sample"][idx],
                CENTER - v["y_sample"][idx],
                ".-",
                ms=3,
                lw=0.8,
                label=f"{deg[idx]:.0f}°",
            )
        ax.set(xlabel="Column", ylabel="Row", aspect="equal")
    image(b, v["polar_0"], "(b) Sample array")
    image(f, (d["polar_1"] - d["polar_-1"]) / 2, "(e) Signed sample array", True)
    for ax in (b, f):
        ax.set(xlabel="Radius index i", ylabel="Angle index j")
    for idx in angles:
        c.plot(RHO, v["polar_0"][idx], ".-", label=f"{deg[idx]:.0f}°")
        h.plot(RHO, (d["polar_1"][idx] - d["polar_-1"][idx]) / 2, ".-")
    c.legend(ncols=2, fontsize=8)
    c.set_title("(c) Radial traces", loc="left")
    h.set_title("(f) Signed radial traces", loc="left")
    for ax in (c, h):
        ax.set(xlabel="ρ (px)", ylabel="Signal (a.u.)")
    save(fig, "sampling")

    fig, axes = plots()
    a, b, c, e, f, h = axes.flat
    for ell, ax in enumerate((a, b, c)):
        image(
            ax,
            d["G"][:, 36 + ell].reshape(THETA.size, RHO.size),
            f"({ell + 1}) k=9, ℓ={ell}",
            ell == 1,
        )
        ax.set(xlabel="Radius index i", ylabel="Angle index j")
    image(e, d["G"], "(4) Design matrix", True)
    e.set(xlabel="Basis column m", ylabel="Sample row q")
    image(f, d["GTG"], "(5) Normal matrix", True)
    f.set(xlabel="Basis column m", ylabel="Basis column")
    for case, label in ((v, "Ordinary"), (d, "PECD")):
        h.semilogy(case["s"] / case["s"][0], ".-", label=label)
    h.axhline(RCOND, color="0.5", ls=":")
    h.set(xlabel="Index", ylabel="Relative singular value")
    h.set_title("(6) Singular spectrum", loc="left")
    h.legend(fontsize=8)
    save(fig, "operators")

    for case, name, sign in ((v, "vmi", 0), (d, "pecd", 1)):
        fig, axes = plots((3, 3))
        a, b, c, e, f, h, i, j, k = axes.flat

        def diff(key):
            """Select the current case array for ``key``.

            Return the helicity-zero array for ordinary VMI or (positive - negative) / 2
            for PECD.
            """
            if sign:
                return (case[f"{key}_1"] - case[f"{key}_-1"]) / 2
            return case[f"{key}_0"]

        peak = abs(diff("image")).max()
        for ax, key, label in zip(
            (a, b, c, e, f, h),
            ("polar", "fit_polar", "e_polar", "slice_true", "slice", "full_residual"),
            (
                "(a) Sample",
                "(b) Fit",
                "(c) Residual (% peak)",
                "(d) True slice",
                "(e) Recovered slice",
                "(f) Full residual (% peak)",
            ),
        ):
            is_residual = key in ("e_polar", "full_residual")
            data = 100 * diff(key) / peak if is_residual else diff(key)
            image(
                ax,
                data,
                label,
                bool(sign) or is_residual,
                limit=0.05 if is_residual else None,
            )
        for ax in (a, b, c):
            ax.set(xlabel="Radius index i", ylabel="Angle index j")
        for ax in (e, f, h):
            ax.set(xlabel="Column", ylabel="Row", aspect="equal")
        image(i, diff("C"), "(g) Coefficients", True)
        i.set(xlabel="Order index", ylabel="Radial center index k")
        cols = (1, 3) if sign else (0, 1)
        for idx, col in enumerate(cols):
            ell = col if sign else (0, 2)[idx]
            j.plot(R, diff("H")[:, col], color=f"C{idx}", label=f"H{ell}")
            j.plot(R, diff("H_true")[:, col], "--", color=f"C{idx}")
        j.set(xlabel="r (px)", title="(h) Radial harmonics")
        if sign:
            for idx, ell in enumerate((1, 3)):
                k.plot(R, case["beta"][:, idx], color=f"C{idx}", label=f"b{ell}")
                k.plot(R, case["beta_true"][:, idx], "--", color=f"C{idx}")
            k.axhline(0, lw=0.7, color="0.55")
            k.set(xlabel="r (px)", title="(i) Paired odd coefficients")
        else:
            k.plot(R, 4 * np.pi * R**2 * diff("H")[:, 0], label="Recovered")
            k.plot(R, 4 * np.pi * R**2 * diff("H_true")[:, 0], "--", label="Truth")
            k.set(xlabel="r (px)", title="(i) Radial yield")
        for ax in (j, k):
            ax.legend(fontsize=8)
        save(fig, name)


def detector_pair(ordinary, pecd):
    """Return (target, fit) array pairs on the full detector grid.

    The first pair uses the helicity-zero data and projection. The second uses
    half the plus-minus helicity difference for both arrays.
    """
    return (
        (ordinary["image_0"], ordinary["projection_0"]),
        (
            (pecd["image_1"] - pecd["image_-1"]) / 2,
            (pecd["projection_1"] - pecd["projection_-1"]) / 2,
        ),
    )


def detector_error(y, y_fit):
    """Return full-detector relative L2 error as a percentage.

    Compute ``100 * norm(y - y_fit) / norm(y)``, with matching arrays and a
    nonzero target norm.
    """
    return 100 * np.linalg.norm(y - y_fit) / np.linalg.norm(y)


def render_projection(out, pairs):
    """Write a detector comparison SVG for ordinary VMI and PECD.

    Each pair supplies a target and fitted detector array. Plot their residual
    as a percentage of the peak absolute target, with limits of ±0.05 percent.
    """
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.5), layout="constrained")
    for idx, (target, fit) in enumerate(pairs):
        peak = abs(target).max()
        vmin = -peak if idx else 0
        cmap = "RdBu_r" if idx else "viridis"
        label = ("VMI", "PECD Δ/2")[idx]
        a, b, c = axes[idx]
        a.imshow(target, cmap=cmap, vmin=vmin, vmax=peak)
        b.imshow(fit, cmap=cmap, vmin=vmin, vmax=peak)
        a.set_title(f"{label}: input")
        b.set_title(f"{label}: reprojected fit")
        c.set_title(f"Residual: {detector_error(target, fit):.4f}% L2")
        image = c.imshow(
            100 * (target - fit) / peak, cmap="RdBu_r", vmin=-0.05, vmax=0.05
        )
        fig.colorbar(image, ax=c, shrink=0.72, label="% of input peak")
        for ax in (a, b, c):
            ax.set(xlabel="Column", ylabel="Row")
    path = out / "matrix-projection.svg"
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


def angle_sweep(out, baseline):
    """Write VMI and PECD full-detector errors for five angular sample counts.

    For each count, sample uniformly from 0 to pi and keep other fit settings
    fixed. Reuse the supplied detector pairs when the count matches THETA.
    """
    with (out / "angle-sweep.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["angles", "vmi_detector_l2_percent", "pecd_half_difference_l2_percent"]
        )
        for n in (11, 21, 41, 81, 161):
            if n == THETA.size:
                pair = baseline
            else:
                kwargs = {"angles": np.linspace(0, np.pi, n)}
                pair = detector_pair(
                    run_case((0, 2), (0,), **kwargs),
                    run_case((0, 1, 2, 3), (1, -1), **kwargs),
                )
            writer.writerow([n, *(f"{detector_error(a, b):.8f}" for a, b in pair)])


def main():
    """Generate the dense VMI and PECD walkthrough and check detector errors.

    Write SVG figures and compressed NumPy archives under the CLI output path.
    With the angle-sweep flag, also save the angular convergence data as CSV.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("matrix-walkthrough"))
    parser.add_argument("--angle-sweep", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"svg.hashsalt": "pypbasex-matrix-walkthrough", "font.size": 9})
    ordinary, pecd = run_case((0, 2), (0,)), run_case((0, 1, 2, 3), (1, -1))
    render(args.output, ordinary, pecd)
    pairs = detector_pair(ordinary, pecd)
    errors = [detector_error(a, b) for a, b in pairs]
    assert max(errors) < 0.015, errors
    print("Full-detector relative L2 (%):", errors)
    print(
        "Full-frame max |e| (% peak):",
        [100 * abs(a - b).max() / abs(a).max() for a, b in pairs],
    )
    render_projection(args.output, pairs)
    if args.angle_sweep:
        angle_sweep(args.output, pairs)
    for name, case, sign in (("vmi", ordinary, 0), ("pecd", pecd, 1)):
        np.savez_compressed(args.output / f"{name}-arrays.npz", **case)
        p = case[f"p_{sign}"]
        print(
            name, case["G"].shape, "rank", np.count_nonzero(case["s"] > case["cutoff"])
        )
        print(
            "  cond(G), cond(GT @ G):",
            np.linalg.cond(case["G"]),
            np.linalg.cond(case["GTG"]),
        )
        print(
            "  ||e|| / ||p||:",
            np.linalg.norm(case[f"e_{sign}"]) / np.linalg.norm(p),
        )
        retained = case["s"] > 0.01 * case["s"][0]
        left = case["U"][:, retained]
        print(
            "  At rcond=0.01, rank and relative residual:",
            retained.sum(),
            np.linalg.norm(p - left @ (left.T @ p)) / np.linalg.norm(p),
        )
        column = 36 if sign else 18
        print(
            f"  p[{ROW}], G[{ROW}, {column}], max|GT @ e|:",
            p[ROW],
            case["G"][ROW, column],
            abs(case[f"gt_e_{sign}"]).max(),
        )
    h0 = ordinary["H_true_0"][:, 0]
    print(
        "Ordinary H0 relative error:",
        np.linalg.norm(ordinary["H_0"][:, 0] - h0) / np.linalg.norm(h0),
    )
    print("PECD b1/b3 at r=45,80:", pecd["beta"][2 * np.array(SHELLS)])
    q = ROW
    xp = ordinary["x_sample"][12, 22]
    yp = ordinary["y_sample"][12, 22]
    i0, j0 = int(CENTER - yp), int(CENTER + xp)
    print(
        "Pixel sample:",
        (xp, yp),
        (CENTER - yp, CENTER + xp),
        ordinary["image_0"][i0 : i0 + 2, j0 : j0 + 2],
    )
    print("p_hat[622], e[622]:", ordinary["fit_0"][q], ordinary["e_0"][q])


if __name__ == "__main__":
    main()
