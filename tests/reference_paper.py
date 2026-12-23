"""Small dense 2004 pBasex reference. No production imports or angular compression."""

from math import exp, hypot, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.linalg import svd

RADII = np.arange(5)
CENTERS = np.array([0, 2, 4])
ANGLES = np.arange(16) * np.pi / 16
SIGMA = 2.0


def polynomial(order: int, u: float) -> float:
    """Legendre P_order evaluated at the axial direction cosine."""
    return (
        np.ones_like(u),
        u,
        (3 * u**2 - 1) / 2,
        (5 * u**3 - 3 * u) / 2,
        (35 * u**4 - 30 * u**2 + 3) / 8,
    )[order]


def abel(rho: float, theta: float, center: float, order: int) -> float:
    """Eq. (4) in pixels with cylindrical radius s = |x| + t²."""
    x = abs(rho * np.sin(theta))
    z = rho * np.cos(theta)

    def integrand(t):
        s = x + t * t
        radius = hypot(s, z)
        return (
            4
            * s
            / sqrt(s + x)
            * exp(-((radius - center) ** 2) / SIGMA)
            * polynomial(order, z / radius)
        )

    return quad(integrand, 0, np.inf, epsabs=2e-13, epsrel=2e-13)[0]


def design() -> np.ndarray:
    """Dense Eq. (7), rows (angle, radius), columns (order, center)."""
    return np.array(
        [
            [abel(r, t, k, degree) for degree in range(5) for k in CENTERS]
            for t in ANGLES
            for r in RADII
        ]
    )


def sample(image: np.ndarray) -> np.ndarray:
    """Eq. (6) with tensor cubic splines, zero end slopes and mirror averaging."""
    pixels = np.arange(9)
    along_rows = CubicSpline(pixels, image, bc_type="clamped")
    data = []
    for theta in ANGLES:
        for rho in RADII:
            row = 4 - rho * np.cos(theta)
            offset = rho * np.sin(theta)
            spline = CubicSpline(pixels, along_rows(row), bc_type="clamped")
            data.append(spline([4 - offset, 4 + offset]).mean())
    return np.array(data)


def solve(matrix: np.ndarray, data: np.ndarray, cut: float) -> np.ndarray:
    """Dense Eq. (7), QR-iteration SVD with a relative singular value cutoff."""
    u, s, vt = svd(matrix, full_matrices=False, lapack_driver="gesvd")
    keep = s > cut * s[0]
    return (vt[keep].T @ ((u[:, keep].T @ data) / s[keep])).reshape(5, 3)


def distribution(c: np.ndarray, r: float, u: float) -> float:
    """Eqs. (1) and (2) at radius r in pixels and axial cosine u."""
    return sum(
        c[degree, j] * exp(-((r - k) ** 2) / SIGMA) * polynomial(degree, u)
        for degree in range(5)
        for j, k in enumerate(CENTERS)
    )


def observables(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover harmonics by angular integration and apply Eqs. (9), (12), (13)."""
    nodes, weights = np.polynomial.legendre.leggauss(5)
    f = np.array([[distribution(c, r, u) for r in RADII] for u in nodes])
    h = np.array(
        [
            (2 * degree + 1) / 2 * (weights * polynomial(degree, nodes)) @ f
            for degree in range(5)
        ]
    )
    raw = RADII**2 * (weights @ f)
    return h, raw / raw.max(), h[1:] / h[0]


def discrete_design() -> np.ndarray:
    """Direct Eq. (4) on the branch's default line-of-sight trapezoids."""
    matrix = np.zeros((16, 5, 5, 3))
    for i in RADII:
        for j, k in enumerate(CENTERS):
            outer = k + sqrt(10 * SIGMA)
            if i >= outer:
                continue
            end = sqrt(outer**2 - i**2)
            w = np.append(np.arange(0, end, 0.1), end)
            r = np.hypot(i, w)
            u = i * np.cos(ANGLES[:, None]) / np.where(r == 0, 1, r)
            for degree in range(5):
                f = np.exp(-((r - k) ** 2) / SIGMA) * polynomial(degree, u)
                matrix[:, i, degree, j] = (f[:, 1:] + f[:, :-1]) @ np.diff(w)
    return matrix.reshape(80, 15)
