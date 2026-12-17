"""Tests for shared numerical validation helpers."""

import numpy as np
import pytest

import pypbasex._validation as validation
from pypbasex._validation import (
    finite_real,
    floating_dtype,
    nonnegative_vector,
    positive_real,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_floating_dtype_accepts_supported_types(dtype: object) -> None:
    """Resolve supported dtype arguments to NumPy float32 or float64 dtype objects."""
    assert floating_dtype(dtype) == np.dtype(dtype)


def test_floating_dtype_rejects_unsupported_type() -> None:
    """Reject any dtype outside the two supported floating precisions."""
    with pytest.raises(TypeError, match="dtype"):
        floating_dtype(np.float16)


@pytest.mark.parametrize("value", [0.0, -1.0, np.inf])
def test_positive_real_rejects_nonpositive_or_nonfinite(value: float) -> None:
    """Reject real scalar values that are nonpositive, infinite or NaN."""
    with pytest.raises(ValueError, match="positive"):
        positive_real(value, name="step")


def test_finite_real_rejects_boolean() -> None:
    """Reject Boolean input even though bool is a subclass of int in Python."""
    with pytest.raises(TypeError, match="real number"):
        finite_real(True, name="origin")


def test_nonnegative_vector_returns_typed_one_dimensional_values() -> None:
    """Convert a sequence of nonnegative values to a vector of the requested dtype."""
    result = nonnegative_vector([0, 2], name="weights", dtype=np.dtype(np.float32))
    np.testing.assert_array_equal(result, np.array([0, 2], dtype=np.float32))


@pytest.mark.parametrize("values", [[1, -1], [1, np.nan], [[1, 2]]])
def test_nonnegative_vector_rejects_invalid_values(values: object) -> None:
    """Reject vectors with invalid rank, non-finite entries or negative values."""
    with pytest.raises(ValueError):
        nonnegative_vector(values, name="weights", dtype=np.dtype(np.float64))


@pytest.mark.parametrize("value, expected", [(None, 1), (1, 1), (2, 2), (-1, -1)])
def test_validate_n_jobs_accepts_joblib_values(
    value: object,
    expected: int,
) -> None:
    """Check that None maps to serial execution and Joblib's
    integer requests are preserved.
    """
    assert validation.validate_n_jobs(value) == expected


@pytest.mark.parametrize("value", [True, False, np.int64(2), 2.0, "2"])
def test_validate_n_jobs_rejects_non_builtin_integer(value: object) -> None:
    """Reject Boolean, NumPy integer and other worker count types
    outside the built-in int contract.
    """
    with pytest.raises(TypeError, match="n_jobs"):
        validation.validate_n_jobs(value)


def test_validate_n_jobs_rejects_zero() -> None:
    """Reject zero as an invalid Joblib worker count."""
    with pytest.raises(ValueError, match="nonzero"):
        validation.validate_n_jobs(0)
