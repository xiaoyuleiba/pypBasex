"""Gaussian radial and Legendre angular pBasex basis functions."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.special import eval_legendre

from pypbasex._validation import RealScalar
from pypbasex._validation import (
    floating_dtype as _floating_dtype,
)
from pypbasex._validation import (
    nonnegative_vector as _nonnegative_vector,
)
from pypbasex._validation import (
    positive_real as _positive_real,
)

_GAUSSIAN_EXPONENT = 4.0 * np.log(2.0)


def canonicalize_legendre_orders(
    legendre_orders: Sequence[int] | None,
) -> NDArray[np.int64]:
    """Sort and deduplicate a validated sequence of Legendre orders.

    Parameters
    ----------
    legendre_orders : sequence of int or None
        Nonempty sequence of nonnegative built-in integers; None means (0, 2).

    Returns
    -------
    ndarray of int64
        A read-only one-dimensional array in strictly increasing order.
    """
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
    dtype: DTypeLike = np.float64,
) -> NDArray[np.float64]:
    """Generate Gaussian radial centers in detector pixels.

    Parameters
    ----------
    rmax : int
        Nonnegative built-in integer indicating the highest center.
    radial_step : int, optional
        Positive built-in integer spacing (default 1 for this function).
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    ndarray
        Centers beginning at zero; rmax is appended when needed.
    """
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
    fwhm: RealScalar = 2.0,
    dtype: DTypeLike = np.float64,
) -> NDArray[np.float64]:
    """Evaluate the radial Gaussian family, with unit peak at each center.

    Parameters
    ----------
    radii, centers : array-like
        Finite nonnegative one-dimensional pixel radii and Gaussian centers.
    fwhm : float, optional
        Positive Gaussian full width at half maximum in pixels (default 2.0).
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    ndarray
        Basis values shaped (n_centers, n_radii).
    """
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
    dtype: DTypeLike = np.float64,
) -> NDArray[np.float64]:
    """Evaluate Legendre polynomials at the supplied angular cosines.

    Parameters
    ----------
    cosine : array-like
        Finite one-dimensional cosines in [-1, 1].
    legendre_orders : sequence of int
        Nonempty sequence of nonnegative built-in integer orders.
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    ndarray
        Basis shaped (n_distinct_orders, n_points), ordered by increasing order.
    """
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
