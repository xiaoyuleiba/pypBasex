"""Internal shared validation helpers for pBasex numerical modules."""

from __future__ import annotations

from numbers import Real
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

# Static checkers do not model virtual subclasses of numbers.Real.
RealScalar: TypeAlias = float | np.integer[Any] | np.floating[Any] | Real


def floating_dtype(dtype: DTypeLike) -> np.dtype[np.float64]:
    """Resolve a NumPy dtype specifier to the supported computation precision.

    Raise TypeError for any precision other than float64.
    """
    resolved = np.dtype(dtype)
    if resolved != np.dtype(np.float64):
        raise TypeError("dtype must be numpy.float64")
    return cast(np.dtype[np.float64], resolved)


def positive_real(value: object, *, name: str) -> float:
    """Convert a finite, strictly positive real scalar to a Python float.

    Use ``name`` in error messages. Raise TypeError for Boolean or non-real
    inputs and ValueError for nonpositive or non-finite values.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return resolved


def finite_real(value: object, *, name: str) -> float:
    """Convert a finite real scalar, including a NumPy real, to a Python float.

    Use ``name`` in error messages. Raise TypeError for Boolean or non-real
    inputs and ValueError for NaN or infinity.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return resolved


def validate_n_jobs(value: object) -> int:
    """Normalize a worker count before dispatching to Joblib.

    Map None to the serial count 1. Preserve positive and negative built-in
    integers. Raise TypeError for other types and ValueError for zero.
    """
    if value is None:
        return 1
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError("n_jobs must be a built-in integer or None")
    if value == 0:
        raise ValueError("n_jobs must be nonzero")
    return value


def nonnegative_vector(
    values: ArrayLike,
    *,
    name: str,
    dtype: np.dtype[np.float64],
) -> NDArray[np.float64]:
    """Convert array-like values to a one-dimensional array of ``dtype``.

    Raise ValueError if the result has another rank or contains negative or
    non-finite entries. A matching input ndarray may share the returned storage.
    Use ``name`` to identify the input in error messages.
    """
    result = np.asarray(values, dtype=floating_dtype(dtype))
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(result < 0.0):
        raise ValueError(f"{name} must contain only nonnegative values")
    return result
