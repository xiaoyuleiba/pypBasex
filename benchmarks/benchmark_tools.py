"""Median time per operation in ms, excluding input fits."""

from statistics import median
from timeit import repeat

import numpy as np

from pypbasex import PBasexBasis, tools


def main() -> None:
    model = (
        PBasexBasis((65, 65), legendre_orders=range(5))
        .prepare(compressed=True)
        .factorize()
    )
    a, b = [
        model.transform(x) for x in np.random.default_rng(17).poisson(100, (2, 65, 65))
    ]
    ua, ub = a.compute_uncertainty(), b.compute_uncertainty()
    for variance in (False, True):
        u = ua if variance else None
        for name, fn in [
            ("energy", lambda: tools.energy_spectrum(a, 0.01, uncertainty=u)),
            ("lpecd", lambda: tools.pecd.lpecd(a, uncertainty=u)),
            (
                "pair",
                lambda: tools.pecd.paired_process(
                    a, b, uncertainty=(ua, ub) if variance else None
                ),
            ),
        ]:
            print(
                name, variance, round(median(repeat(fn, number=10, repeat=5)) * 100, 4)
            )


if __name__ == "__main__":
    main()
