"""Internal shared validation helpers for pBasex numerical modules."""

from __future__ import annotations

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    """Return *dtype* as a NumPy dtype, rejecting anything but float32/float64."""
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def positive_real(value: object, *, name: str) -> float:
    """Return *value* as a finite positive ``float``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return resolved


def finite_real(value: object, *, name: str) -> float:
    """Return *value* as a finite ``float``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return resolved


def validate_n_jobs(value: object) -> int:
    """Normalize a Joblib worker count, preserving serial as one worker."""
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
    dtype: np.dtype[np.float32] | np.dtype[np.float64],
) -> NDArray[np.floating]:
    """Return a 1-D copy of *values* with all elements finite and >= 0."""
    result = np.asarray(values, dtype=dtype)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(result < 0.0):
        raise ValueError(f"{name} must contain only nonnegative values")
    return result
