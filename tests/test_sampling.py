import numpy as np
import pytest

from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
from pypbasex.sampling import (
    cartesian_sampling_grid,
    sample_cartesian_image,
    sample_polar_image,
)


def test_polar_sampler_averages_left_and_right_cubic_samples() -> None:
    """Compare folded polar samples against cubic interpolation at
    both reflected column coordinates.
    """
    image = np.zeros((5, 5), dtype=np.float64)
    image[2, 1] = 2.0
    image[2, 3] = 6.0
    geometry = DetectorGeometry.create((5, 5), rmax=1)
    grid = polar_sampling_grid(geometry, n_theta=2)

    sampled = sample_polar_image(image, grid)

    assert sampled.shape == (2, 2)
    np.testing.assert_allclose(sampled[1, 1], 4.0, atol=1e-12)


def test_cartesian_grid_uses_right_rectangle_and_inscribed_mask() -> None:
    """Check the Cartesian right-half rectangle and radius mask
    against integer pixel coordinates.
    """
    geometry = DetectorGeometry.create((5, 5))

    grid = cartesian_sampling_grid(geometry)

    assert grid.rows.shape == (5, 3)
    assert grid.columns.shape == (5, 3)
    assert grid.valid.shape == (5, 3)
    np.testing.assert_array_equal(grid.columns[0], [2.0, 3.0, 4.0])
    assert np.count_nonzero(grid.valid) == 9
    np.testing.assert_array_equal(grid.reflected_columns[2], [2.0, 1.0, 0.0])


def test_cartesian_grid_uses_subpixel_reflection_coordinates() -> None:
    """Check reflected columns against 2*cx - column for a fractional origin."""
    geometry = DetectorGeometry.create((6, 6), origin=(2.25, 2.25), rmax=2)

    grid = cartesian_sampling_grid(geometry)

    np.testing.assert_array_equal(grid.columns[0], [3.0, 4.0, 5.0])
    np.testing.assert_array_equal(grid.reflected_columns[0], [1.5, 0.5, -0.5])


def test_cartesian_sampler_averages_reflected_detector_values() -> None:
    """Compare the folded Cartesian samples to the mean of direct
    and reflected detector values.
    """
    image = np.arange(25, dtype=np.float64).reshape(5, 5)
    grid = cartesian_sampling_grid(DetectorGeometry.create((5, 5)))

    sampled = sample_cartesian_image(image, grid)

    np.testing.assert_allclose(sampled[2], [12.0, 12.0, 12.0], atol=1e-12)


def test_sampling_preserves_float32() -> None:
    """Verify that both sampling paths preserve float32 output."""
    geometry = DetectorGeometry.create((5, 5), rmax=1)
    polar = polar_sampling_grid(geometry, n_theta=2, dtype=np.float32)
    cartesian = cartesian_sampling_grid(geometry, dtype=np.float32)
    image = np.ones((5, 5), dtype=np.float32)

    assert sample_polar_image(image, polar, dtype=np.float32).dtype == np.float32
    assert (
        sample_cartesian_image(image, cartesian, dtype=np.float32).dtype == np.float32
    )


@pytest.mark.parametrize(
    "image",
    [
        np.ones(5),
        np.ones((5, 5, 1)),
        np.full((5, 5), np.nan),
    ],
)
def test_invalid_polar_source_image_is_rejected(image: np.ndarray) -> None:
    """Reject polar detector inputs with invalid rank or non-finite values."""
    grid = polar_sampling_grid(DetectorGeometry.create((5, 5), rmax=1), n_theta=2)

    with pytest.raises(ValueError):
        sample_polar_image(image, grid)


def test_source_image_must_cover_sampling_coordinates() -> None:
    """Check that source images too small to cover the grid are rejected."""
    polar = polar_sampling_grid(
        DetectorGeometry.create((5, 5), rmax=1),
        n_theta=2,
    )
    cartesian = cartesian_sampling_grid(DetectorGeometry.create((5, 5)))

    with pytest.raises(ValueError, match="cover"):
        sample_polar_image(np.ones((3, 3)), polar)
    with pytest.raises(ValueError, match="cover"):
        sample_cartesian_image(np.ones((3, 3)), cartesian)


@pytest.mark.parametrize("dtype", [int, np.float16, np.int64])
def test_invalid_sampling_dtype_is_rejected(dtype: object) -> None:
    """Reject unsupported dtype specifiers when constructing or sampling grids."""
    geometry = DetectorGeometry.create((5, 5), rmax=1)
    polar = polar_sampling_grid(geometry, n_theta=2)

    with pytest.raises(TypeError, match=r"numpy\.float32 or numpy\.float64"):
        cartesian_sampling_grid(geometry, dtype=dtype)
    with pytest.raises(TypeError, match=r"numpy\.float32 or numpy\.float64"):
        sample_polar_image(np.ones((5, 5)), polar, dtype=dtype)


def test_cartesian_grid_requires_detector_geometry() -> None:
    """Require a DetectorGeometry instance when constructing
    a Cartesian sampling grid.
    """
    with pytest.raises(TypeError, match="DetectorGeometry"):
        cartesian_sampling_grid((5, 5))  # type: ignore[arg-type]
