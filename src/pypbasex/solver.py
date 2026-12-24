"""Weighted economy-SVD factorization and application for pBasex."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.linalg import svd
from numpy.typing import ArrayLike, DTypeLike, NDArray

from pypbasex._result_state import readonly_state
from pypbasex._validation import RealScalar
from pypbasex._validation import floating_dtype as _floating_dtype


def _readonly_copy(
    values: ArrayLike,
    *,
    dtype: np.dtype[np.float64],
) -> NDArray[np.float64]:
    """Copy array-like values to the requested floating dtype and freeze them.

    Return a new, read-only ndarray with the original shape, independent of the
    source's memory and writeability.
    """
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@readonly_state
@dataclass(frozen=True, slots=True)
class SVDFactors:
    """Hold economy SVD factors of the residual-weighted design matrix.

    Attributes
    ----------
    u : ndarray, shape (m, k)
        Left singular vectors. The stored row count m is n_samples for
        the dense path or n_modes * n_fit_radii for angular compression.
    s : ndarray, shape (k,)
        Singular values in descending order.
    vh : ndarray, shape (k, n_basis)
        Transposed right singular vectors.
    weights : ndarray, shape (n_samples,)
        Residual multipliers used to scale the design rows and the data.

    angular : ndarray or None
        Orthonormal columns on the original angular grid, shape
        (n_theta, n_modes). Weights always refer to native sample rows.

    Here k is min(m, n_basis). Arrays produced by
    ``factorize_weighted()`` are read-only.
    """

    u: NDArray[np.float64]
    s: NDArray[np.float64]
    vh: NDArray[np.float64]
    weights: NDArray[np.float64]
    # Q maps compressed angular rows back to the original sampling grid.
    angular: NDArray[np.float64] | None = None

    def expand(self, rows: NDArray) -> NDArray:
        """Lift (angular modes * radii, batch) to native sample rows."""
        if self.angular is None:
            return rows
        q = self.angular
        return (q @ rows.reshape(q.shape[1], -1)).reshape(-1, rows.shape[1])


def assemble_polar_design(
    projected: ArrayLike,
    *,
    dtype: DTypeLike = np.float64,
) -> NDArray[np.float64]:
    """Flatten the projected polar basis into a two-dimensional solver design.

    Parameters
    ----------
    projected : array-like
        Finite nonempty array shaped (n_orders, n_theta, n_radius, n_centers).
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    ndarray
        Design of shape (n_theta*n_radius, n_orders*n_centers), with radius
        varying fastest within each sample angle, and basis center fastest
        within each Legendre order.
    """
    resolved_dtype = _floating_dtype(dtype)
    values = np.asarray(projected, dtype=resolved_dtype)
    if values.ndim != 4:
        raise ValueError("projected polar basis must be four-dimensional")
    if any(size == 0 for size in values.shape):
        raise ValueError("projected polar basis dimensions must be nonempty")
    if not np.all(np.isfinite(values)):
        raise ValueError("projected polar basis must contain only finite values")
    n_orders, n_theta, n_radius, n_centers = values.shape
    return values.transpose(1, 2, 0, 3).reshape(
        n_theta * n_radius,
        n_orders * n_centers,
    )


def factorize_weighted(
    design_matrix: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    dtype: DTypeLike = np.float64,
) -> SVDFactors:
    """Compute the economy SVD of the residual-weighted design.

    Parameters
    ----------
    design_matrix : array-like
        Finite nonempty design of shape (n_samples, n_basis).
    weights : array-like or None, optional
        One finite nonnegative residual multiplier per sample. None means
        unit weights; otherwise at least one weight must be positive.
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    SVDFactors
        Read-only factors and weights for solving with ``solve_weighted()``.
    """
    resolved_dtype = _floating_dtype(dtype)
    design = np.asarray(design_matrix, dtype=resolved_dtype)
    if design.ndim != 2:
        raise ValueError("design_matrix must be two-dimensional")
    n_samples, n_basis = design.shape
    if n_samples == 0 or n_basis == 0:
        raise ValueError("design_matrix dimensions must be nonempty")
    if not np.all(np.isfinite(design)):
        raise ValueError("design_matrix must contain only finite values")

    if weights is None:
        resolved_weights = np.ones(n_samples, dtype=resolved_dtype)
    else:
        resolved_weights = np.asarray(weights, dtype=resolved_dtype)
        if resolved_weights.ndim != 1:
            raise ValueError("weights must be one-dimensional")
        if resolved_weights.size != n_samples:
            raise ValueError("weights must have one entry per design row")
        if not np.all(np.isfinite(resolved_weights)):
            raise ValueError("weights must contain only finite values")
        if np.any(resolved_weights < 0.0):
            raise ValueError("weights must be nonnegative")
        if not np.any(resolved_weights > 0.0):
            raise ValueError("weights must contain at least one positive value")

    weighted_design = resolved_weights[:, np.newaxis] * design
    # NumPy releases the GIL during SVD so the progress monitor can refresh.
    u, singular_values, vh = svd(
        weighted_design,
        full_matrices=False,
    )
    return SVDFactors(
        u=_readonly_copy(u, dtype=resolved_dtype),
        s=_readonly_copy(singular_values, dtype=resolved_dtype),
        vh=_readonly_copy(vh, dtype=resolved_dtype),
        weights=_readonly_copy(resolved_weights, dtype=resolved_dtype),
    )


def validate_rcond(rcond: RealScalar) -> float:
    """Convert a non-Boolean real cutoff to a finite nonnegative float.

    Raises
    ------
    TypeError
        The supplied cutoff is not a real number, or is Boolean.
    ValueError
        The cutoff is negative or nonfinite.
    """
    if isinstance(rcond, bool) or not isinstance(rcond, Real):
        raise TypeError("rcond must be a real number")
    resolved = float(rcond)
    if not np.isfinite(resolved) or resolved < 0.0:
        raise ValueError("rcond must be finite and nonnegative")
    return resolved


def solve_weighted(
    factors: SVDFactors,
    data: ArrayLike,
    *,
    rcond: RealScalar = 0.0,
) -> NDArray[np.float64]:
    """Return the truncated-SVD solution for a single residual-weighted fit.

    Parameters
    ----------
    factors : SVDFactors
        Economy SVD of the weighted design plus its residual weights.
    data : array-like
        Finite one-dimensional data with one value per solver row, before
        weighting. This routine applies the stored weights.
    rcond : float, optional
        Finite nonnegative relative cutoff (default 0.0). Only singular
        values strictly larger than the largest singular value times
        max(rcond, eps(dtype)*max(n_samples, n_basis)) are retained.

    Returns
    -------
    ndarray
        Minimum-norm coefficient vector for the retained singular subspace.
    """
    if not isinstance(factors, SVDFactors):
        raise TypeError("factors must be SVDFactors")
    dtype = factors.s.dtype
    values = np.asarray(data, dtype=dtype)
    if values.ndim != 1:
        raise ValueError("data must be one-dimensional")
    if values.size != factors.weights.size:
        raise ValueError("data must have one entry per factor row")
    if not np.all(np.isfinite(values)):
        raise ValueError("data must contain only finite values")
    resolved_rcond = validate_rcond(rcond)

    reciprocal = _inverse_singular_values(factors, resolved_rcond)
    weighted_data = factors.weights * values
    if factors.angular is not None:
        q = factors.angular
        weighted_data = (q.T @ weighted_data.reshape(q.shape[0], -1)).ravel()
    return factors.vh.T @ (reciprocal * (factors.u.T @ weighted_data))


def _inverse_singular_values(
    factors: SVDFactors, resolved_rcond: float
) -> NDArray[np.float64]:
    """Share the exact dtype-dependent truncation with the adjoint."""
    dtype = factors.s.dtype
    numerical_rcond = np.finfo(dtype).eps * max(
        factors.weights.size,
        factors.vh.shape[1],
    )
    effective_rcond = max(resolved_rcond, numerical_rcond)
    retained = factors.s > dtype.type(effective_rcond) * factors.s[0]
    reciprocal = np.zeros_like(factors.s)
    np.divide(
        dtype.type(1.0),
        factors.s,
        out=reciprocal,
        where=retained,
    )
    return reciprocal
