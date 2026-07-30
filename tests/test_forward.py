"""Tests for direct forward-fit evaluation."""

import numpy as np
import pytest

import pypbasex.forward as forward_module
from pypbasex.forward import build_fitted_outputs
from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
from pypbasex.projection import project_polar_block
from pypbasex.sampling import cartesian_sampling_grid


def test_polar_fitted_input_is_direct_projected_basis_combination() -> None:
    geometry = DetectorGeometry.create((7, 7), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    centers = np.array([0.0, 2.0])
    orders = np.array([0, 1], dtype=np.int64)
    coefficients = np.array([[1.0, 0.25], [-0.5, 0.75]])

    fitted_input, calc_projection = build_fitted_outputs(
        geometry=geometry,
        grid=grid,
        radial_centers=centers,
        legendre_orders=orders,
        coefficients=coefficients,
        fwhm=2.0,
        projection_step=0.05,
        projection_cutoff=10.0,
    )

    expected = np.zeros((4, 3))
    cosine = np.cos(grid.theta)
    for order_index, order in enumerate(orders):
        block = project_polar_block(
            grid.radii,
            cosine,
            centers,
            int(order),
            fwhm=2.0,
            projection_step=0.05,
            projection_cutoff=10.0,
        )
        expected += block @ coefficients[order_index]

    np.testing.assert_allclose(fitted_input, expected, rtol=1e-13, atol=1e-13)
    assert calc_projection.shape == geometry.image_shape


def test_cartesian_fitted_input_is_extracted_from_calculated_projection() -> None:
    geometry = DetectorGeometry.create(
        (7, 7),
        origin=(3.0, 2.75),
        rmax=2,
    )
    grid = cartesian_sampling_grid(geometry)
    fitted_input, calc_projection = build_fitted_outputs(
        geometry=geometry,
        grid=grid,
        radial_centers=np.array([0.0, 2.0]),
        legendre_orders=np.array([0, 1], dtype=np.int64),
        coefficients=np.array([[1.0, 0.25], [-0.5, 0.75]]),
        fwhm=2.0,
        projection_step=0.05,
        projection_cutoff=10.0,
    )

    row_indices = grid.rows.astype(np.intp)
    column_indices = grid.columns.astype(np.intp)
    expected = calc_projection[row_indices, column_indices]
    expected = np.where(grid.valid, expected, 0.0)

    np.testing.assert_allclose(fitted_input, expected, rtol=0.0, atol=0.0)


def test_forward_outputs_preserve_float32() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    outputs = build_fitted_outputs(
        geometry=geometry,
        grid=polar_sampling_grid(geometry, n_theta=4, dtype=np.float32),
        radial_centers=np.array([1.0], dtype=np.float32),
        legendre_orders=np.array([1], dtype=np.int64),
        coefficients=np.array([[2.0]], dtype=np.float32),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
        dtype=np.float32,
    )
    assert all(output.dtype == np.float32 for output in outputs)


def test_forward_progress_counts_completed_point_order_pairs() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    increments: list[int] = []
    build_fitted_outputs(
        geometry=geometry,
        grid=grid,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([0, 1], dtype=np.int64),
        coefficients=np.array([[1.0], [2.0]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
        advance=increments.append,
    )
    inside = 13
    native = 4 * 3
    assert sum(increments) == 2 * (inside + native)


def test_forward_odd_only_calculated_projection_antisymmetric() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    _, calc_projection = build_fitted_outputs(
        geometry=geometry,
        grid=grid,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([1], dtype=np.int64),
        coefficients=np.array([[2.0]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
    )
    cx = geometry.origin[1]
    np.testing.assert_allclose(
        calc_projection[0, int(cx)],
        -calc_projection[4, int(cx)],
    )


def test_forward_bounded_memory_cartesian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cartesian forward evaluation never exceeds _FORWARD_BASIS_ELEMENTS."""
    from pypbasex.projection import project_cartesian_block as original_cartesian

    recorded_sizes: list[int] = []

    def recording_cartesian(
        radii: object,
        cosine: object,
        centers: object,
        order: int,
        **keywords: object,
    ) -> np.ndarray:
        arr = np.asarray(radii)
        recorded_sizes.append(arr.size * np.asarray(centers).size)
        return original_cartesian(radii, cosine, centers, order, **keywords)

    monkeypatch.setattr(
        forward_module,
        "_FORWARD_BASIS_ELEMENTS",
        48,
        raising=False,
    )
    monkeypatch.setattr(
        forward_module,
        "project_cartesian_block",
        recording_cartesian,
    )

    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    build_fitted_outputs(
        geometry=geometry,
        grid=grid,
        radial_centers=np.array([1.0, 2.0]),
        legendre_orders=np.array([0], dtype=np.int64),
        coefficients=np.array([[1.0, 0.5]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
    )
    assert max(recorded_sizes) <= 48


def test_forward_bounded_memory_polar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Polar forward evaluation never exceeds _FORWARD_BASIS_ELEMENTS."""
    from pypbasex.projection import project_polar_block as original_polar

    recorded_sizes: list[int] = []

    def recording_polar(
        radii: object,
        cosine: object,
        centers: object,
        order: int,
        **keywords: object,
    ) -> np.ndarray:
        n_pts = np.asarray(cosine).size * np.asarray(radii).size
        recorded_sizes.append(n_pts * np.asarray(centers).size)
        return original_polar(radii, cosine, centers, order, **keywords)

    monkeypatch.setattr(
        forward_module,
        "_FORWARD_BASIS_ELEMENTS",
        48,
        raising=False,
    )
    monkeypatch.setattr(
        forward_module,
        "project_polar_block",
        recording_polar,
    )

    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    build_fitted_outputs(
        geometry=geometry,
        grid=grid,
        radial_centers=np.array([1.0, 2.0]),
        legendre_orders=np.array([0], dtype=np.int64),
        coefficients=np.array([[1.0, 0.5]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
    )
    assert max(recorded_sizes) <= 48
