"""Detector geometry and canonical pBasex sampling coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor
from numbers import Real
from typing import Protocol, Sequence, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from pypbasex._validation import RealScalar
from pypbasex._validation import floating_dtype as _floating_dtype


class _FloatCoordinate(Protocol):
    """Geometry normalizes coordinates to built-in floats before use."""

    def is_integer(self) -> bool: ...


_T = TypeVar("_T")


def _pair(value: Sequence[_T], *, name: str) -> tuple[_T, _T]:
    """Return the two elements of a coordinate or shape sequence.

    The caller validates element types. Raise ValueError with ``name`` for strings,
    bytes and sequences whose length differs from two.
    """
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    return value[0], value[1]


@dataclass(frozen=True, slots=True)
class DetectorGeometry:
    """Represent a square detector geometry. Use ``create()`` to validate it.

    Attributes
    ----------
    image_shape : tuple of int
        Positive square detector shape (rows, columns).
    origin : tuple of float
        Zero-based origin in pixels, (row, column); fractions are allowed.
    rmax : int
        Maximum inscribed radius in pixels used by the model.
    """

    image_shape: tuple[int, int]
    origin: tuple[float, float]
    rmax: int

    @classmethod
    def create(
        cls,
        image_shape: Sequence[int],
        *,
        origin: Sequence[RealScalar] | None = None,
        rmax: int | None = None,
    ) -> DetectorGeometry:
        """Validate and construct a detector geometry.

        Parameters
        ----------
        image_shape : sequence of int
            Two positive equal built-in integers in array order (rows, columns).
        origin : sequence of float or None, optional
            In-bounds zero-based (row, column) in pixels. None selects
            the geometric center ((N - 1)/2, (N - 1)/2).
        rmax : int or None, optional
            Nonnegative integer radius in pixels, at most the floor of the
            nearest image edge distance. None uses that inscribed limit.

        Returns
        -------
        DetectorGeometry
            Frozen geometry with normalized array shape, origin and radius.
        """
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
                if not np.isfinite(cast(float, coordinate)):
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
    """Describe angular-first right-half polar samples and their reflections.

    Attributes
    ----------
    radii : ndarray, shape (n_radius,)
        Radii in pixels, including zero.
    theta : ndarray, shape (n_theta,)
        Angles in radians from physical detector +y.
    rows : ndarray, shape (n_theta, n_radius)
        Fractional row coordinate shared by each reflected sample pair.
    columns_positive, columns_negative : ndarray
        Column locations on opposite sides of the vertical symmetry axis,
        both of shape (n_theta, n_radius).
    """

    radii: NDArray[np.float64]
    theta: NDArray[np.float64]
    rows: NDArray[np.float64]
    columns_positive: NDArray[np.float64]
    columns_negative: NDArray[np.float64]


def detector_coordinates(
    rows: ArrayLike,
    columns: ArrayLike,
    *,
    origin: tuple[float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert array coordinates to physical detector coordinates in pixels.

    Parameters
    ----------
    rows, columns : array-like
        Zero-based array coordinates, not necessarily integers.
    origin : tuple of float
        Detector origin (row, column) in pixels.

    Returns
    -------
    x, y : ndarray
        Column minus origin column, and origin row minus row, respectively.
    """
    origin_row, origin_column = origin
    row_values = np.asarray(rows)
    column_values = np.asarray(columns)
    return column_values - origin_column, origin_row - row_values


def polar_sampling_grid(
    geometry: DetectorGeometry,
    *,
    n_theta: int = 180,
    dtype: DTypeLike = np.float64,
) -> PolarSamplingGrid:
    """Build the angular-first polar sampling grid and its left-side reflection.

    Parameters
    ----------
    geometry : DetectorGeometry
        Origin, detector shape and radius limit.
    n_theta : int, optional
        Number of equally spaced angles in [0, pi), from detector +y
        (default 180).
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    PolarSamplingGrid
        Right-half coordinates on unit-spaced radii from 0 through rmax,
        plus the mirrored column coordinates used for averaging.
    """
    if type(n_theta) is not int:
        raise TypeError("n_theta must be a built-in integer")
    if n_theta <= 0:
        raise ValueError("n_theta must be positive")
    resolved_dtype = _floating_dtype(dtype)

    radii = np.arange(geometry.rmax + 1, dtype=resolved_dtype)
    theta = np.arange(n_theta, dtype=resolved_dtype) * resolved_dtype.type(
        np.pi / n_theta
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
