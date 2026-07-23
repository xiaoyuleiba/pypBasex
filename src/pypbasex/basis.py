"""Gaussian radial and Legendre angular pBasex basis functions."""

from __future__ import annotations

from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import eval_legendre

_GAUSSIAN_EXPONENT = 4.0 * np.log(2.0)


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def _positive_real(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return resolved


def _nonnegative_vector(
    values: ArrayLike,
    *,
    name: str,
    dtype: np.dtype[np.float32] | np.dtype[np.float64],
) -> NDArray[np.floating]:
    result = np.asarray(values, dtype=dtype)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(result < 0.0):
        raise ValueError(f"{name} must contain only nonnegative values")
    return result


def canonicalize_legendre_orders(
    legendre_orders: Sequence[int] | None,
) -> NDArray[np.int64]:
    """Return unique requested orders in strictly increasing order."""
    if legendre_orders is None:
        raw_orders: Sequence[int] = (0, 2)
    else:
        raw_orders = legendre_orders
    if len(raw_orders) == 0:
        raise ValueError("Legendre orders must be nonempty")
    for order in raw_orders:
        if type(order) is not int:
            raise TypeError("Legendre orders must be built-in integers")
        if order < 0:
            raise ValueError("Legendre orders must be nonnegative")
    result = np.array(sorted(set(raw_orders)), dtype=np.int64)
    result.setflags(write=False)
    return result


def radial_centers(
    rmax: int,
    *,
    radial_step: int = 1,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Return centers from zero through rmax, appending rmax when needed."""
    if type(rmax) is not int:
        raise TypeError("rmax must be a built-in integer")
    if rmax < 0:
        raise ValueError("rmax must be nonnegative")
    if type(radial_step) is not int:
        raise TypeError("radial_step must be a built-in integer")
    if radial_step <= 0:
        raise ValueError("radial_step must be positive")
    resolved_dtype = _floating_dtype(dtype)
    result = np.arange(0, rmax + 1, radial_step, dtype=resolved_dtype)
    if result[-1] != rmax:
        result = np.append(result, resolved_dtype.type(rmax))
    return result


def gaussian_radial_basis(
    radii: ArrayLike,
    centers: ArrayLike,
    *,
    fwhm: Real = 2.0,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Evaluate Gaussian rows shaped `(n_centers, n_radii)` in pixels."""
    resolved_dtype = _floating_dtype(dtype)
    resolved_fwhm = _positive_real(fwhm, name="fwhm")
    radius_values = _nonnegative_vector(
        radii,
        name="radii",
        dtype=resolved_dtype,
    )
    center_values = _nonnegative_vector(
        centers,
        name="centers",
        dtype=resolved_dtype,
    )
    scaled = (
        radius_values[np.newaxis, :] - center_values[:, np.newaxis]
    ) / resolved_dtype.type(resolved_fwhm)
    return np.exp(-resolved_dtype.type(_GAUSSIAN_EXPONENT) * scaled**2).astype(
        resolved_dtype,
        copy=False,
    )


def legendre_angular_basis(
    cosine: ArrayLike,
    legendre_orders: Sequence[int],
    *,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Evaluate Legendre rows shaped `(n_orders, n_points)`."""
    resolved_dtype = _floating_dtype(dtype)
    orders = canonicalize_legendre_orders(legendre_orders)
    cosine_values = np.asarray(cosine, dtype=resolved_dtype)
    if cosine_values.ndim != 1:
        raise ValueError("cosine must be one-dimensional")
    if not np.all(np.isfinite(cosine_values)):
        raise ValueError("cosine must contain only finite values")
    if np.any(np.abs(cosine_values) > 1.0):
        raise ValueError("cosine values must lie from -1 through 1")
    result = np.empty((orders.size, cosine_values.size), dtype=resolved_dtype)
    for row, order in enumerate(orders):
        result[row] = eval_legendre(int(order), cosine_values)
    return result
