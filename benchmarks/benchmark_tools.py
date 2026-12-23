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
        model.transform(x, variance=True, output="spectra")
        for x in np.random.default_rng(17).poisson(100, (2, 65, 65))
    ]
    for variance in (False, True):
        for name, fn in [
            ("energy", lambda: tools.energy_spectrum(a, 0.01, variance)),
            ("lpecd", lambda: tools.pecd.lpecd(a, variance=variance)),
            ("pair", lambda: tools.pecd.paired_process(a, b, variance)),
        ]:
            print(
                name, variance, round(median(repeat(fn, number=10, repeat=5)) * 100, 4)
            )


if __name__ == "__main__":
    main()
