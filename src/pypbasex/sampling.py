"""Image sampling on the pBasex polar and right-half Cartesian grids."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import map_coordinates

from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def _finite_image(
    image: ArrayLike,
    *,
    dtype: np.dtype[np.float32] | np.dtype[np.float64],
) -> NDArray[np.floating]:
    values = np.asarray(image, dtype=dtype)
    if values.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if not np.all(np.isfinite(values)):
        raise ValueError("image must contain only finite values")
    return values


def _coordinates_are_covered(
    image: NDArray[np.floating],
    rows: NDArray[np.floating],
    columns: NDArray[np.floating],
) -> bool:
    return bool(
        np.min(rows) >= 0.0
        and np.max(rows) <= image.shape[0] - 1
        and np.min(columns) >= 0.0
        and np.max(columns) <= image.shape[1] - 1
    )


def _sample(
    image: NDArray[np.floating],
    rows: NDArray[np.floating],
    columns: NDArray[np.floating],
) -> NDArray[np.floating]:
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
    """Right-half Cartesian solver arrays shaped `(n_rows, n_right_columns)`."""

    rows: NDArray[np.floating]
    columns: NDArray[np.floating]
    reflected_columns: NDArray[np.floating]
    radii: NDArray[np.floating]
    detector_cosine: NDArray[np.floating]
    valid: NDArray[np.bool_]


def cartesian_sampling_grid(
    geometry: DetectorGeometry,
    *,
    dtype: object = np.float64,
) -> CartesianSamplingGrid:
    """Build the right-half Cartesian rectangle and its valid-radius mask."""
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
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Sample and average both detector sides on an angular-first polar grid."""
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
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Sample and average the stored right side with its reflected coordinates."""
    if not isinstance(grid, CartesianSamplingGrid):
        raise TypeError("grid must be a CartesianSamplingGrid")
    resolved_dtype = _floating_dtype(dtype)
    values = _finite_image(image, dtype=resolved_dtype)
    if not _coordinates_are_covered(values, grid.rows, grid.columns):
        raise ValueError("image must cover the Cartesian sampling coordinates")
    positive = _sample(values, grid.rows, grid.columns)
    negative = _sample(values, grid.rows, grid.reflected_columns)
    return (positive + negative) * resolved_dtype.type(0.5)
