"""Time the direct detector stage of model.project_cartesian, excluding fitting and setup.

Run with uv run python benchmarks/benchmark_project.py
Use --radius 599 --samples 256 to check a subset against direct quadrature.
"""

import argparse
from statistics import median
from time import perf_counter

import numpy as np

from pypbasex.basis import radial_centers
from pypbasex.forward import _project_coordinate_block, build_calc_projection
from pypbasex.geometry import DetectorGeometry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", type=int, default=31)
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    r = args.radius
    geometry = DetectorGeometry.create((2 * r + 1,) * 2, rmax=r)
    centers = radial_centers(r, radial_step=4)
    orders = np.arange(5)
    rng = np.random.default_rng(42)
    coefficients = rng.normal(size=(5, centers.size))
    params = dict(fwhm=6.0, projection_step=0.1, projection_cutoff=10.0)
    y, x = np.ogrid[r : -r - 1 : -1, -r : r + 1]
    rho = np.hypot(x, y)
    inside = np.flatnonzero(rho <= r)
    print("pixels", inside.size, "radii", np.unique(rho.flat[inside]).size)
    modes = [(True, 1), (True, args.jobs)]
    if args.samples:
        selected = np.unique(
            np.r_[
                inside[[0, inside.size // 2, -1]],
                rng.choice(inside, args.samples, replace=False),
            ]
        )
        radii = rho.flat[selected]
        cosine = np.divide(
            y.ravel()[selected // rho.shape[1]],
            radii,
            out=np.zeros_like(radii),
            where=radii > 0,
        )
        _, _, reference = _project_coordinate_block(
            radii=radii,
            cosine=cosine,
            centers=centers,
            orders=orders,
            coefficients=coefficients,
            start=0,
            stop=selected.size,
            dtype=np.float64,
            **params,
        )
        print("reference pixels", selected.size)
    else:
        selected = np.arange(rho.size)
        modes.insert(0, (False, 1))
    times = {mode: [] for mode in modes}
    for i in range(args.repeat):
        for fast, jobs in modes:
            start = perf_counter()
            result = build_calc_projection(
                geometry=geometry,
                radial_centers=centers,
                legendre_orders=orders,
                coefficients=coefficients,
                n_jobs=jobs,
                acceleration=fast,
                **params,
            )
            elapsed = perf_counter() - start
            times[fast, jobs].append(elapsed)
            values = result.flat[selected]
            if not fast:
                reference = values
            np.testing.assert_allclose(values, reference, atol=1e-12, rtol=1e-13)
            print(
                i,
                fast,
                jobs,
                elapsed,
                "max_abs",
                np.max(np.abs(values - reference)),
                flush=True,
            )
    for mode, seconds in times.items():
        print(mode, "median seconds", median(seconds))


if __name__ == "__main__":
    main()
