"""Weighted economy-SVD factorization and application for pBasex."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import svd


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def _readonly_copy(
    values: ArrayLike,
    *,
    dtype: np.dtype[np.float32] | np.dtype[np.float64],
) -> NDArray[np.floating]:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class SVDFactors:
    """Immutable factors of the residual-weighted design matrix."""

    u: NDArray[np.floating]
    s: NDArray[np.floating]
    vh: NDArray[np.floating]
    weights: NDArray[np.floating]


def assemble_polar_design(
    projected: ArrayLike,
    *,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Flatten order-first polar blocks into solver rows and basis columns."""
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
    dtype: object = np.float64,
) -> SVDFactors:
    """Factor `diag(weights) @ design_matrix` with an economy SVD."""
    resolved_dtype = _floating_dtype(dtype)
    design = np.asarray(design_matrix, dtype=resolved_dtype)
    if design.ndim != 2:
        raise ValueError("design_matrix must be two-dimensional")
    n_samples, n_basis = design.shape
    if n_samples == 0 or n_basis == 0:
        raise ValueError("design_matrix dimensions must be nonempty")
    if n_samples < n_basis:
        raise ValueError(
            "design_matrix must have at least as many samples as basis columns"
        )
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
    u, singular_values, vh = svd(
        weighted_design,
        full_matrices=False,
        check_finite=False,
    )
    return SVDFactors(
        u=_readonly_copy(u, dtype=resolved_dtype),
        s=_readonly_copy(singular_values, dtype=resolved_dtype),
        vh=_readonly_copy(vh, dtype=resolved_dtype),
        weights=_readonly_copy(resolved_weights, dtype=resolved_dtype),
    )


def solve_weighted(
    factors: SVDFactors,
    data: ArrayLike,
    *,
    rcond: Real = 0.0,
) -> NDArray[np.floating]:
    """Apply SVD factors with numerical-rank and transform-time truncation."""
    if not isinstance(factors, SVDFactors):
        raise TypeError("factors must be SVDFactors")
    dtype = factors.s.dtype
    values = np.asarray(data, dtype=dtype)
    if values.ndim != 1:
        raise ValueError("data must be one-dimensional")
    if values.size != factors.u.shape[0]:
        raise ValueError("data must have one entry per factor row")
    if not np.all(np.isfinite(values)):
        raise ValueError("data must contain only finite values")
    if isinstance(rcond, bool) or not isinstance(rcond, Real):
        raise TypeError("rcond must be a real number")
    resolved_rcond = float(rcond)
    if not np.isfinite(resolved_rcond) or resolved_rcond < 0.0:
        raise ValueError("rcond must be finite and nonnegative")

    numerical_rcond = np.finfo(dtype).eps * max(
        factors.u.shape[0],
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
    weighted_data = factors.weights * values
    return factors.vh.T @ (reciprocal * (factors.u.T @ weighted_data))
