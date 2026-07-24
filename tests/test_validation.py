"""Tests for shared numerical validation helpers."""

import numpy as np
import pytest

from pypbasex._validation import (
    finite_real,
    floating_dtype,
    nonnegative_vector,
    positive_real,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_floating_dtype_accepts_supported_types(dtype: object) -> None:
    assert floating_dtype(dtype) == np.dtype(dtype)


def test_floating_dtype_rejects_unsupported_type() -> None:
    with pytest.raises(TypeError, match="dtype"):
        floating_dtype(np.float16)


@pytest.mark.parametrize("value", [0.0, -1.0, np.inf])
def test_positive_real_rejects_nonpositive_or_nonfinite(value: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        positive_real(value, name="step")


def test_finite_real_rejects_boolean() -> None:
    with pytest.raises(TypeError, match="real number"):
        finite_real(True, name="origin")


def test_nonnegative_vector_returns_typed_one_dimensional_values() -> None:
    result = nonnegative_vector([0, 2], name="weights", dtype=np.dtype(np.float32))
    np.testing.assert_array_equal(result, np.array([0, 2], dtype=np.float32))


@pytest.mark.parametrize("values", [[1, -1], [1, np.nan], [[1, 2]]])
def test_nonnegative_vector_rejects_invalid_values(values: object) -> None:
    with pytest.raises(ValueError):
        nonnegative_vector(values, name="weights", dtype=np.dtype(np.float64))
