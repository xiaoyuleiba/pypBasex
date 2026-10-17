import time

import numpy as np
import pytest

from pypbasex._progress import _ProgressReporter
from pypbasex.solver import (
    assemble_polar_design,
    factorize_weighted,
    solve_weighted,
    validate_rcond,
)


def test_polar_design_uses_angle_radius_rows_and_order_center_columns() -> None:
    projected = np.arange(16, dtype=np.float64).reshape(2, 2, 2, 2)

    design = assemble_polar_design(projected)

    expected = np.array(
        [
            [0.0, 1.0, 8.0, 9.0],
            [2.0, 3.0, 10.0, 11.0],
            [4.0, 5.0, 12.0, 13.0],
            [6.0, 7.0, 14.0, 15.0],
        ]
    )
    np.testing.assert_array_equal(design, expected)


def test_economy_factors_reconstruct_weighted_design_matrix() -> None:
    design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    weights = np.array([1.0, 2.0, 0.5])

    factors = factorize_weighted(design, weights)

    assert factors.u.shape == (3, 2)
    assert factors.s.shape == (2,)
    assert factors.vh.shape == (2, 2)
    np.testing.assert_allclose(
        (factors.u * factors.s) @ factors.vh,
        weights[:, np.newaxis] * design,
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_factorization_allows_progress_refreshes_during_svd(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type[np.floating],
) -> None:
    import pypbasex.solver as solver_module

    refreshes: list[float] = []
    svd_times: list[float] = []
    original_svd = solver_module.svd

    class Renderer:
        def render(self, text: str) -> None:
            refreshes.append(time.monotonic())

        def close(self) -> None:
            pass

    def timed_svd(*args: object, **kwargs: object) -> object:
        svd_times.append(time.monotonic())
        result = original_svd(*args, **kwargs)
        svd_times.append(time.monotonic())
        return result

    monkeypatch.setattr(solver_module, "svd", timed_svd)
    design = np.random.default_rng(0).normal(size=(1800, 1200)).astype(dtype)
    interval = 0.01
    with _ProgressReporter(
        "factorize", total=None, renderer=Renderer(), interval=interval
    ):
        factorize_weighted(design, dtype=dtype)

    started, finished = svd_times
    assert any(started + interval < tick < finished - interval for tick in refreshes)


def test_weighted_solver_recovers_known_coefficients() -> None:
    design = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]])
    expected = np.array([2.0, -3.0])
    weights = np.array([1.0, 0.0, 2.0, 0.5])

    actual = solve_weighted(
        factorize_weighted(design, weights),
        design @ expected,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_rcond_is_applied_when_solving_not_factorizing() -> None:
    design = np.diag([4.0, 1.0])
    factors = factorize_weighted(design)

    untruncated = solve_weighted(factors, np.array([4.0, 1.0]))
    truncated = solve_weighted(factors, np.array([4.0, 1.0]), rcond=0.3)

    np.testing.assert_allclose(untruncated, [1.0, 1.0])
    np.testing.assert_allclose(truncated, [1.0, 0.0])


def test_exact_zero_singular_values_have_zero_reciprocal() -> None:
    factors = factorize_weighted(np.zeros((3, 2)))

    np.testing.assert_array_equal(solve_weighted(factors, np.ones(3)), [0.0, 0.0])


def test_default_solver_truncates_numerical_null_space() -> None:
    design = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    data = np.array([1e-12, -1e-12, 1e-12])

    actual = solve_weighted(factorize_weighted(design), data)

    np.testing.assert_allclose(actual, [1e-12 / 14.0, 1e-12 / 14.0])


def test_factorization_owns_immutable_weights_and_factor_arrays() -> None:
    weights = np.array([1.0, 2.0, 3.0])

    factors = factorize_weighted(
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        weights,
    )
    weights[:] = 0.0

    np.testing.assert_array_equal(factors.weights, [1.0, 2.0, 3.0])
    for values in (factors.u, factors.s, factors.vh, factors.weights):
        assert not values.flags.writeable


def test_solver_preserves_float32() -> None:
    design = np.array([[1.0], [2.0]], dtype=np.float32)

    factors = factorize_weighted(design, dtype=np.float32)
    coefficients = solve_weighted(factors, np.array([3.0, 6.0], dtype=np.float32))

    assert factors.u.dtype == np.float32
    assert factors.s.dtype == np.float32
    assert factors.vh.dtype == np.float32
    assert factors.weights.dtype == np.float32
    assert coefficients.dtype == np.float32
    assert (
        assemble_polar_design(
            np.ones((1, 2, 2, 1), dtype=np.float32),
            dtype=np.float32,
        ).dtype
        == np.float32
    )


@pytest.mark.parametrize(
    ("design", "message"),
    [
        ([1.0, 2.0], "two-dimensional"),
        (np.ones((1, 1, 1)), "two-dimensional"),
        (np.empty((0, 1)), "nonempty"),
        (np.empty((1, 0)), "nonempty"),
        (np.array([[1.0], [np.nan]]), "finite"),
    ],
)
def test_invalid_design_matrix_is_rejected(
    design: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        factorize_weighted(design)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([[1.0], [1.0]], "one-dimensional"),
        ([1.0], "one entry per"),
        ([1.0, -1.0], "nonnegative"),
        ([1.0, np.nan], "finite"),
        ([0.0, 0.0], "positive"),
    ],
)
def test_invalid_weights_are_rejected(weights: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        factorize_weighted(np.ones((2, 1)), weights)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([[1.0], [2.0]], "one-dimensional"),
        ([1.0], "one entry per"),
        ([1.0, np.inf], "finite"),
    ],
)
def test_invalid_solver_data_is_rejected(data: object, message: str) -> None:
    factors = factorize_weighted(np.ones((2, 1)))

    with pytest.raises(ValueError, match=message):
        solve_weighted(factors, data)


@pytest.mark.parametrize(
    ("rcond", "error"),
    [
        (True, TypeError),
        (-1.0, ValueError),
        (np.inf, ValueError),
    ],
)
def test_invalid_rcond_is_rejected(
    rcond: object,
    error: type[Exception],
) -> None:
    factors = factorize_weighted(np.ones((2, 1)))

    with pytest.raises(error, match="rcond"):
        solve_weighted(factors, np.ones(2), rcond=rcond)


@pytest.mark.parametrize(
    "projected",
    [
        np.ones((2, 2, 2)),
        np.empty((0, 2, 2, 1)),
        np.full((1, 2, 2, 1), np.nan),
    ],
)
def test_invalid_polar_projection_array_is_rejected(
    projected: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        assemble_polar_design(projected)


@pytest.mark.parametrize("dtype", [int, np.float16, np.int64])
def test_invalid_solver_dtype_is_rejected(dtype: object) -> None:
    with pytest.raises(TypeError, match=r"numpy\.float32 or numpy\.float64"):
        factorize_weighted(np.ones((2, 1)), dtype=dtype)


def test_underdetermined_1x2_min_norm() -> None:
    """Underdetermined 1x2 system must return min-norm solution."""
    design = np.array([[3.0, 4.0]])
    data = np.array([5.0])
    factors = factorize_weighted(design)
    coeffs = solve_weighted(factors, data)
    assert factors.s.shape == (1,)
    assert factors.vh.shape == (1, 2)
    np.testing.assert_allclose(coeffs, [0.6, 0.8], rtol=1e-13, atol=1e-13)


def test_underdetermined_recovers_known_min_norm_coefficients() -> None:
    """Underdetermined system with known min-norm solution."""
    design = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    # Known solution: min-norm of Ax=b where b = [14, 32]
    b = design @ np.array([1.0, 2.0, 3.0])  # b = [14, 32]
    factors = factorize_weighted(design)
    coeffs = solve_weighted(factors, b)
    # Must recover exact data fit
    np.testing.assert_allclose(design @ coeffs, b, rtol=1e-12, atol=1e-12)
    # Min-norm means coeffs are the exact initialization
    np.testing.assert_allclose(coeffs, [1.0, 2.0, 3.0], rtol=1e-12, atol=1e-12)


# ── validate_rcond ──────────────────────────────────────────────────────────


def test_validate_rcond_accepts_zero_and_positive() -> None:
    assert validate_rcond(0.0) == 0.0
    assert validate_rcond(1.0) == 1.0
    assert validate_rcond(0.5) == 0.5


def test_validate_rcond_accepts_numpy_real() -> None:
    assert validate_rcond(np.float64(0.5)) == 0.5
    assert validate_rcond(np.float32(1.0)) == 1.0


@pytest.mark.parametrize(
    ("rcond", "error", "match"),
    [
        (True, TypeError, "rcond"),
        (False, TypeError, "rcond"),
        ("string", TypeError, "rcond"),
        (None, TypeError, "rcond"),
        (-1.0, ValueError, "rcond"),
        (np.nan, ValueError, "rcond"),
        (np.inf, ValueError, "rcond"),
    ],
)
def test_validate_rcond_rejects_invalid(
    rcond: object,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        validate_rcond(rcond)
