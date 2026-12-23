"""Check selected entries of the independent Abel matrix at 50 decimal digits."""

from pathlib import Path
from runpy import run_path

import mpmath as mp


def main() -> None:
    """Compare one polar grid point per order, with lengths in pixels."""
    reference = run_path(
        str(Path(__file__).resolve().parents[2] / "tests/reference_paper.py")
    )
    with mp.workdps(50):
        for degree, (i, j, k) in enumerate(
            [(0, 0, 2), (1, 13, 0), (4, 3, 4), (2, 5, 2), (3, 11, 4)]
        ):
            x = i * mp.sin(j * mp.pi / 16)
            z = i * mp.cos(j * mp.pi / 16)

            def integrand(t):
                s = x + t * t
                radius = mp.sqrt(s * s + z * z)
                return (
                    4
                    * s
                    / mp.sqrt(s + x)
                    * mp.exp(-((radius - k) ** 2) / 2)
                    * mp.legendre(degree, z / radius)
                )

            value = mp.quad(integrand, [0, 1, 2, 4, mp.inf])
            other = reference["abel"](i, reference["ANGLES"][j], k, degree)
            error = abs(value - other)
            print(degree, mp.nstr(value, 22), mp.nstr(error, 5))
            assert error < mp.mpf("1e-13")


if __name__ == "__main__":
    main()
