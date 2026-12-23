"""Run each detector size in a fresh process to isolate peak RSS."""

import json
import resource
import sys
from time import perf_counter

import numpy as np

from pypbasex import PBasexBasis


def benchmark(size: int, block: int) -> None:
    shape = (size, size)
    step = max(2, size // 40)
    rng = np.random.default_rng(123)
    image = np.full(shape, 100.0)
    start = perf_counter()
    model = (
        PBasexBasis(
            shape,
            legendre_orders=list(range(5)),
            radial_step=step,
            fwhm=step,
            n_theta=32,
            projection_step=0.5,
        )
        .prepare(progress=False)
        .factorize(progress=False)
    )
    stats = dict(
        size=size, step=step, block=block, prepare_factor_s=perf_counter() - start
    )

    def run(x, variance=None):
        return model.transform(
            x,
            variance=variance is not None,
            uncertainty_block_size=block,
            reconstruct=False,
            progress=False,
        )

    for key, v in [("nominal", None), ("analytical", image), ("repeat", image)]:
        start = perf_counter()
        run(image, v)
        stats[key] = perf_counter() - start
        print(key, stats[key], flush=True)
    start = perf_counter()
    np.std([run(rng.poisson(image)).harmonics for _ in range(100)], axis=0, ddof=1)
    stats["mc100"] = perf_counter() - start
    stats["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    benchmark(int(sys.argv[1]), int(sys.argv[2]))
