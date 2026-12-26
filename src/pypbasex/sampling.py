"""Image sampling on the pBasex polar and right-half Cartesian grids."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.ndimage import map_coordinates

from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid


def _finite_image(
    image: ArrayLike,
    *,
    dtype: np.dtype[np.float64],
) -> NDArray[np.float64]:
    """Convert an image to a finite array of the requested floating dtype.

    Return a two-dimensional (row, column) array. Raise ValueError for a
    different rank or any NaN or infinity.
    """
    values = np.asarray(image, dtype=dtype)
    if values.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if not np.all(np.isfinite(values)):
        raise ValueError("image must contain only finite values")
    return values


def _coordinates_are_covered(
    image: NDArray[np.float64],
    rows: NDArray[np.float64],
    columns: NDArray[np.float64],
) -> bool:
    """Check that all sample positions fall inside the image's pixel bounds.

    For nonempty coordinate arrays, require rows in [0, n_rows - 1] and
    columns in [0, n_columns - 1], including fractional positions and endpoints.
    """
    return bool(
        np.min(rows) >= 0.0
        and np.max(rows) <= image.shape[0] - 1
        and np.min(columns) >= 0.0
        and np.max(columns) <= image.shape[1] - 1
    )


def _sample(
    image: NDArray[np.float64],
    rows: NDArray[np.float64],
    columns: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate an image at matching row and column coordinate arrays.

    Return samples with the coordinate arrays' shape. Use cubic spline
    interpolation at fractional positions and zero outside the image bounds.
    """
    coordinates = np.stack((rows, columns))
    return map_coordinates(
        image,
        coordinates,
        order=3,
        mode="constant",
        cval=0.0,
    )


@dataclass(frozen=True, slots=True)
class CartesianSamplingGrid:
    """Describe right-half detector pixels and their reflected coordinates.

    Attributes
    ----------
    rows, columns, reflected_columns : ndarray
        Pixel-coordinate arrays of shape (n_rows, n_right_columns).
        Columns start at ceil(origin column); reflected columns may be fractional.
    radii : ndarray
        Distance from the origin in pixels, in the same shape.
    detector_cosine : ndarray
        Cosine from physical detector +y, zero at the origin by convention.
    valid : ndarray of bool
        Positions no farther than rmax from the origin.
    """

    rows: NDArray[np.float64]
    columns: NDArray[np.float64]
    reflected_columns: NDArray[np.float64]
    radii: NDArray[np.float64]
    detector_cosine: NDArray[np.float64]
    valid: NDArray[np.bool_]


def cartesian_sampling_grid(
    geometry: DetectorGeometry,
    *,
    dtype: DTypeLike = np.float64,
) -> CartesianSamplingGrid:
    """Build the right-half Cartesian rectangle and valid-radius mask.

    Parameters
    ----------
    geometry : DetectorGeometry
        Validated square detector geometry.
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    CartesianSamplingGrid
        Pixel and reflected coordinates, with a mask for radii at most rmax.
    """
    if not isinstance(geometry, DetectorGeometry):
        raise TypeError("geometry must be a DetectorGeometry")
    resolved_dtype = _floating_dtype(dtype)
    n_rows, n_columns = geometry.image_shape
    first_column = ceil(geometry.origin[1])
    row_values = np.arange(n_rows, dtype=resolved_dtype)
    column_values = np.arange(first_column, n_columns, dtype=resolved_dtype)
    shape = (row_values.size, column_values.size)
    rows = np.broadcast_to(row_values[:, np.newaxis], shape).copy()
    columns = np.broadcast_to(column_values[np.newaxis, :], shape).copy()

    origin_row = resolved_dtype.type(geometry.origin[0])
    origin_column = resolved_dtype.type(geometry.origin[1])
    x = columns - origin_column
    y = origin_row - rows
    radii = np.hypot(x, y)
    detector_cosine = np.zeros_like(radii)
    np.divide(y, radii, out=detector_cosine, where=radii > 0.0)
    reflected_columns = resolved_dtype.type(2.0) * origin_column - columns
    valid = radii <= resolved_dtype.type(geometry.rmax)
    return CartesianSamplingGrid(
        rows=rows,
        columns=columns,
        reflected_columns=reflected_columns,
        radii=radii,
        detector_cosine=detector_cosine,
        valid=valid,
    )


def sample_polar_image(
    image: ArrayLike,
    grid: PolarSamplingGrid,
    *,
    dtype: DTypeLike = np.float64,
) -> NDArray[np.float64]:
    """Average cubic samples across the vertical symmetry axis.

    Parameters
    ----------
    image : array-like
        Finite two-dimensional detector image.
    grid : PolarSamplingGrid
        Native grid containing coordinates for both detector sides.
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    ndarray
        Equal average of the sampled sides, shape (n_theta, n_radius).

    Notes
    -----
    Both sample coordinate sets must lie within the input image.
    This reflection preserves differences between lower and upper halves.
    """
    if not isinstance(grid, PolarSamplingGrid):
        raise TypeError("grid must be a PolarSamplingGrid")
    resolved_dtype = _floating_dtype(dtype)
    values = _finite_image(image, dtype=resolved_dtype)
    if not (
        _coordinates_are_covered(values, grid.rows, grid.columns_positive)
        and _coordinates_are_covered(values, grid.rows, grid.columns_negative)
    ):
        raise ValueError("image must cover all polar sampling coordinates")
    positive = _sample(values, grid.rows, grid.columns_positive)
    negative = _sample(values, grid.rows, grid.columns_negative)
    return (positive + negative) * resolved_dtype.type(0.5)


def sample_cartesian_image(
    image: ArrayLike,
    grid: CartesianSamplingGrid,
    *,
    dtype: DTypeLike = np.float64,
) -> NDArray[np.float64]:
    """Average cubic samples across the vertical symmetry axis.

    Parameters
    ----------
    image : array-like
        Finite two-dimensional detector image.
    grid : CartesianSamplingGrid
        Native grid containing coordinates for both detector sides.
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    ndarray
        Equal average of the sampled sides, shape (n_rows, n_right_columns).

    Notes
    -----
    The stored right-side coordinates must lie within the input image.
    Reflected coordinates outside the image use the constant boundary mode.
    This reflection preserves differences between lower and upper halves.
    """
    if not isinstance(grid, CartesianSamplingGrid):
        raise TypeError("grid must be a CartesianSamplingGrid")
    resolved_dtype = _floating_dtype(dtype)
    values = _finite_image(image, dtype=resolved_dtype)
    if not _coordinates_are_covered(values, grid.rows, grid.columns):
        raise ValueError("image must cover the Cartesian sampling coordinates")
    positive = _sample(values, grid.rows, grid.columns)
    negative = _sample(values, grid.rows, grid.reflected_columns)
    return (positive + negative) * resolved_dtype.type(0.5)


def _sample_cached(image, scatter):
    """Apply the transpose of the cached adjoint stencil to spline coefficients."""
    from scipy.ndimage import spline_filter

    values = _finite_image(image, dtype=np.dtype(np.float64))
    return scatter.T @ spline_filter(values, order=3, mode="mirror").ravel()
