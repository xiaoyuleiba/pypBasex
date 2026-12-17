import numpy as np
import pytest

from pypbasex.geometry import (
    DetectorGeometry,
    detector_coordinates,
    polar_sampling_grid,
)


@pytest.mark.parametrize(
    ("image_shape", "expected_origin", "expected_rmax"),
    [
        ((5, 5), (2.0, 2.0), 2),
        ((4, 4), (1.5, 1.5), 1),
        ((1023, 1023), (511.0, 511.0), 511),
        ((1024, 1024), (511.5, 511.5), 511),
    ],
)
def test_default_geometry_uses_geometric_center_and_inscribed_radius(
    image_shape: tuple[int, int],
    expected_origin: tuple[float, float],
    expected_rmax: int,
) -> None:
    """Check that the default origin lies at the midpoint and
    rmax stays inside the detector.
    """
    geometry = DetectorGeometry.create(image_shape)

    assert geometry.image_shape == image_shape
    assert geometry.origin == expected_origin
    assert geometry.rmax == expected_rmax


def test_explicit_subpixel_origin_controls_default_rmax() -> None:
    """Check that a fractional origin reduces the usable radius
    to the inscribed integer bound.
    """
    geometry = DetectorGeometry.create((8, 8), origin=(2.25, 4.5))

    assert geometry.origin == (2.25, 4.5)
    assert geometry.rmax == 2


def test_detector_coordinates_use_column_right_and_row_up() -> None:
    """Check detector coordinates against x = column - cx and y = cy - row."""
    rows = np.array([1.0, 2.0, 3.0])
    columns = np.array([1.0, 2.0, 3.0])

    x, y = detector_coordinates(rows, columns, origin=(2.0, 2.0))

    np.testing.assert_array_equal(x, [-1.0, 0.0, 1.0])
    np.testing.assert_array_equal(y, [1.0, 0.0, -1.0])


def test_polar_sampling_grid_has_angular_first_layout() -> None:
    """Check the polar grid's angle-first axis order and
    reflected column coordinates.
    """
    geometry = DetectorGeometry.create((5, 5))

    grid = polar_sampling_grid(geometry, n_theta=4, dtype=np.float64)

    np.testing.assert_array_equal(grid.radii, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(
        grid.theta,
        [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
    )
    assert grid.rows.shape == (4, 3)
    assert grid.columns_positive.shape == (4, 3)
    assert grid.columns_negative.shape == (4, 3)
    np.testing.assert_allclose(grid.rows[0], [2.0, 1.0, 0.0])
    np.testing.assert_allclose(grid.columns_positive[0], [2.0, 2.0, 2.0])
    np.testing.assert_allclose(grid.columns_negative[0], [2.0, 2.0, 2.0])
    np.testing.assert_allclose(grid.rows[2], [2.0, 2.0, 2.0], atol=1e-15)
    np.testing.assert_allclose(grid.columns_positive[2], [2.0, 3.0, 4.0])
    np.testing.assert_allclose(grid.columns_negative[2], [2.0, 1.0, 0.0])


def test_polar_sampling_grid_preserves_selected_dtype() -> None:
    """Check that every polar coordinate array uses the requested floating dtype."""
    geometry = DetectorGeometry.create((5, 5))

    grid = polar_sampling_grid(geometry, n_theta=3, dtype=np.float32)

    assert grid.radii.dtype == np.float32
    assert grid.theta.dtype == np.float32
    assert grid.rows.dtype == np.float32
    assert grid.columns_positive.dtype == np.float32
    assert grid.columns_negative.dtype == np.float32


@pytest.mark.parametrize(
    ("image_shape", "origin", "rmax", "message"),
    [
        ((0, 0), None, None, "positive"),
        ((5, 4), None, None, "square"),
        ((True, True), None, None, "built-in integers"),
        ((5, 5), (np.nan, 2.0), None, "finite"),
        ((5, 5), (2.0, 5.0), None, "inside"),
        ((5, 5), None, True, "built-in integer"),
        ((5, 5), None, 3, "inscribed radius"),
    ],
)
def test_invalid_geometry_is_rejected(
    image_shape: tuple[object, object],
    origin: tuple[object, object] | None,
    rmax: object,
    message: str,
) -> None:
    """Reject detector shapes, origins and radius values
    outside the geometry contract.
    """
    with pytest.raises((TypeError, ValueError), match=message):
        DetectorGeometry.create(image_shape, origin=origin, rmax=rmax)


@pytest.mark.parametrize("n_theta", [True, 0, -1, 2.5])
def test_invalid_polar_grid_count_is_rejected(n_theta: object) -> None:
    """Reject angular sample counts outside the positive-integer contract."""
    geometry = DetectorGeometry.create((5, 5))

    with pytest.raises((TypeError, ValueError), match="n_theta"):
        polar_sampling_grid(geometry, n_theta=n_theta)


@pytest.mark.parametrize("dtype", [int, np.float16, np.int64])
def test_invalid_computation_dtype_is_rejected(dtype: object) -> None:
    """Reject a dtype outside the supported float32 and float64 precisions."""
    geometry = DetectorGeometry.create((5, 5))

    with pytest.raises(TypeError, match=r"numpy\.float32 or numpy\.float64"):
        polar_sampling_grid(geometry, n_theta=4, dtype=dtype)
