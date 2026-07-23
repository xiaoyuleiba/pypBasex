"""Detector geometry and canonical pBasex sampling coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor
from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _pair(value: Sequence[object], *, name: str) -> tuple[object, object]:
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    return value[0], value[1]


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


@dataclass(frozen=True, slots=True)
class DetectorGeometry:
    """Validated square detector geometry in row and column coordinates."""

    image_shape: tuple[int, int]
    origin: tuple[float, float]
    rmax: int

    @classmethod
    def create(
        cls,
        image_shape: Sequence[int],
        *,
        origin: Sequence[Real] | None = None,
        rmax: int | None = None,
    ) -> DetectorGeometry:
        """Create geometry with origin `(row, column)` measured in pixels."""
        raw_rows, raw_columns = _pair(image_shape, name="image_shape")
        if type(raw_rows) is not int or type(raw_columns) is not int:
            raise TypeError("image_shape values must be built-in integers")
        if raw_rows <= 0 or raw_columns <= 0:
            raise ValueError("image_shape values must be positive")
        if raw_rows != raw_columns:
            raise ValueError("image_shape must be square")

        if origin is None:
            center = (raw_rows - 1) / 2.0
            resolved_origin = (center, center)
        else:
            raw_row, raw_column = _pair(origin, name="origin")
            for coordinate in (raw_row, raw_column):
                if isinstance(coordinate, bool) or not isinstance(coordinate, Real):
                    raise TypeError("origin coordinates must be real numbers")
                if not np.isfinite(coordinate):
                    raise ValueError("origin coordinates must be finite")
            resolved_origin = (float(raw_row), float(raw_column))
            if not (
                0.0 <= resolved_origin[0] <= raw_rows - 1
                and 0.0 <= resolved_origin[1] <= raw_columns - 1
            ):
                raise ValueError("origin coordinates must lie inside the image")

        origin_row, origin_column = resolved_origin
        maximum_rmax = floor(
            min(
                origin_row,
                origin_column,
                raw_rows - 1 - origin_row,
                raw_columns - 1 - origin_column,
            )
        )
        if rmax is None:
            resolved_rmax = maximum_rmax
        else:
            if type(rmax) is not int:
                raise TypeError("rmax must be a built-in integer")
            if rmax < 0:
                raise ValueError("rmax must be nonnegative")
            if rmax > maximum_rmax:
                raise ValueError("rmax must not exceed the inscribed radius")
            resolved_rmax = rmax

        return cls(
            image_shape=(raw_rows, raw_columns),
            origin=resolved_origin,
            rmax=resolved_rmax,
        )


@dataclass(frozen=True, slots=True)
class PolarSamplingGrid:
    """Polar solver coordinates with arrays shaped `(n_theta, n_radius)`."""

    radii: NDArray[np.floating]
    theta: NDArray[np.floating]
    rows: NDArray[np.floating]
    columns_positive: NDArray[np.floating]
    columns_negative: NDArray[np.floating]


def detector_coordinates(
    rows: ArrayLike,
    columns: ArrayLike,
    *,
    origin: tuple[float, float],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Return physical `(x, y)` where x is column-right and y is row-up."""
    origin_row, origin_column = origin
    row_values = np.asarray(rows)
    column_values = np.asarray(columns)
    return column_values - origin_column, origin_row - row_values


def polar_sampling_grid(
    geometry: DetectorGeometry,
    *,
    n_theta: int = 180,
    dtype: object = np.float64,
) -> PolarSamplingGrid:
    """Build the right-half grid for `0 <= theta < pi`."""
    if type(n_theta) is not int:
        raise TypeError("n_theta must be a built-in integer")
    if n_theta <= 0:
        raise ValueError("n_theta must be positive")
    resolved_dtype = _floating_dtype(dtype)

    radii = np.arange(geometry.rmax + 1, dtype=resolved_dtype)
    theta = (
        np.arange(n_theta, dtype=resolved_dtype)
        * resolved_dtype.type(np.pi / n_theta)
    )
    radial = radii[np.newaxis, :]
    angular = theta[:, np.newaxis]
    x = radial * np.sin(angular)
    y = radial * np.cos(angular)
    origin_row, origin_column = geometry.origin
    rows = resolved_dtype.type(origin_row) - y
    columns_positive = resolved_dtype.type(origin_column) + x
    columns_negative = resolved_dtype.type(origin_column) - x
    return PolarSamplingGrid(
        radii=radii,
        theta=theta,
        rows=rows,
        columns_positive=columns_positive,
        columns_negative=columns_negative,
    )
