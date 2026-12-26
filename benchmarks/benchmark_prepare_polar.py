"""Compare legacy queues and joint polar moments on a 1199² detector.

Run with uv run python benchmarks/benchmark_prepare_polar.py > timings.jsonl
"""

import json
from statistics import median
from time import perf_counter

import numpy as np

from pypbasex import PBasexBasis

CONFIG = {
    "image_shape": (1199, 1199),
    "origin": (599, 599),
    "rmax": 599,
    "sampling": "polar",
    "n_theta": 180,
    "legendre_orders": [0, 1, 2, 3, 4],
    "fwhm": 6.0,
    "radial_step": 4,
    "projection_step": 0.1,
    "projection_cutoff": 10.0,
    "dtype": "float64",
}


def main() -> None:
    """Rotate execution order and verify every CSR block outside the timer."""
    print(json.dumps(CONFIG), flush=True)
    reference = None
    methods = ["serial", "parallel", "moments_serial", "moments_parallel"]
    timings: dict[str, list[float]] = {name: [] for name in methods}
    for repeat in range(len(methods)):
        for name in methods[repeat:] + methods[:repeat]:
            jobs = 1 if name in ("serial", "moments_serial") else 6
            basis = PBasexBasis(**CONFIG)
            start = perf_counter()
            basis.prepare(
                n_jobs=jobs,
                acceleration=name.startswith("moments_"),
                compressed=False,
                progress=False,
            )
            seconds = perf_counter() - start
            timings[name].append(seconds)
            if reference is None:
                reference = basis._projected
            errors = {}
            for order in CONFIG["legendre_orders"]:
                block = basis._projected[order]
                expected = reference[order]
                assert (
                    block.shape
                    == expected.shape
                    == (
                        basis.n_theta * (basis.geometry.rmax + 1),
                        basis.radial_centers.size,
                    )
                )
                np.testing.assert_array_equal(block.indptr, expected.indptr)
                np.testing.assert_array_equal(block.indices, expected.indices)
                np.testing.assert_allclose(
                    block.data, expected.data, rtol=1e-13, atol=1e-13
                )
                errors[order] = float(
                    np.max(abs(block.data - expected.data), initial=0)
                )
            row = dict(
                repeat=repeat + 1,
                method=name,
                jobs=jobs,
                seconds=seconds,
                max_abs_error=errors,
            )
            print(json.dumps(row), flush=True)
            del basis
    print(json.dumps({"median_seconds": {k: median(v) for k, v in timings.items()}}))


if __name__ == "__main__":
    main()
