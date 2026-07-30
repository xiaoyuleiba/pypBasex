"""Direct forward-fit evaluation on native and full detector grids."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Real
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid
from pypbasex.projection import project_cartesian_block, project_polar_block
from pypbasex.sampling import CartesianSamplingGrid

ProgressAdvance: TypeAlias = Callable[[int], None]
_FORWARD_BASIS_ELEMENTS = 1 << 20


def build_fitted_outputs(
    *,
    geometry: DetectorGeometry,
    grid: PolarSamplingGrid | CartesianSamplingGrid,
    radial_centers: ArrayLike,
    legendre_orders: ArrayLike,
    coefficients: ArrayLike,
    fwhm: Real,
    projection_step: Real,
    projection_cutoff: Real,
    dtype: object = np.float64,
    advance: ProgressAdvance | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Evaluate fitted model on the native grid and the full detector grid.

    Returns ``(fitted_input, calc_projection)``.

    ``fitted_input`` uses the solver's native sampling layout.  For
    ``sampling="polar"`` its shape is ``(n_theta, rmax + 1)``; for
    ``sampling="cartesian"`` it is extracted from *calc_projection* at the
    right-half rectangle coordinates.

    ``calc_projection`` always has shape ``geometry.image_shape`` and is
    evaluated directly on every detector pixel satisfying ``radius <= rmax``.
    """
    resolved_dtype = _floating_dtype(dtype)
    centers = np.asarray(radial_centers, dtype=resolved_dtype)
    orders = np.asarray(legendre_orders, dtype=np.int64)
    coefficient_values = np.asarray(coefficients, dtype=resolved_dtype)
    update = advance if advance is not None else lambda completed: None

    # --- validate inputs ---
    if centers.ndim != 1 or centers.size == 0:
        raise ValueError("radial_centers must be a nonempty one-dimensional array")
    if orders.ndim != 1 or orders.size == 0:
        raise ValueError("legendre_orders must be a nonempty one-dimensional array")
    expected_shape = (orders.size, centers.size)
    if coefficient_values.shape != expected_shape:
        raise ValueError(f"coefficients must have shape {expected_shape}")
    if not isinstance(geometry, DetectorGeometry):
        raise TypeError("geometry must be a DetectorGeometry")

    rows, columns = np.indices(geometry.image_shape, dtype=resolved_dtype)
    origin_row = resolved_dtype.type(geometry.origin[0])
    origin_column = resolved_dtype.type(geometry.origin[1])
    x = columns - origin_column
    y = origin_row - rows
    radii = np.hypot(x, y)
    cosine = np.zeros_like(radii)
    np.divide(y, radii, out=cosine, where=radii > 0.0)

    calc_flat = np.zeros(radii.size, dtype=resolved_dtype)
    inside = np.flatnonzero(radii.ravel() <= geometry.rmax)
    full_block_size = max(1, _FORWARD_BASIS_ELEMENTS // max(centers.size, 1))
    for order_index, order in enumerate(orders):
        for start in range(0, inside.size, full_block_size):
            selected = inside[start : start + full_block_size]
            projected = project_cartesian_block(
                radii.ravel()[selected],
                cosine.ravel()[selected],
                centers,
                int(order),
                fwhm=fwhm,
                projection_step=projection_step,
                projection_cutoff=projection_cutoff,
                dtype=resolved_dtype,
            )
            calc_flat[selected] += projected @ coefficient_values[order_index]
            update(int(selected.size))
    calc_projection = calc_flat.reshape(geometry.image_shape)

    if isinstance(grid, CartesianSamplingGrid):
        row_indices = grid.rows.astype(np.intp)
        column_indices = grid.columns.astype(np.intp)
        fitted_input = calc_projection[row_indices, column_indices].copy()
        fitted_input[~grid.valid] = 0.0
        return fitted_input, calc_projection

    if not isinstance(grid, PolarSamplingGrid):
        raise TypeError("grid must be a PolarSamplingGrid or CartesianSamplingGrid")
    fitted_input = np.zeros(
        (grid.theta.size, grid.radii.size),
        dtype=resolved_dtype,
    )
    theta_block_size = max(
        1,
        _FORWARD_BASIS_ELEMENTS // max(grid.radii.size * centers.size, 1),
    )
    detector_cosine = np.cos(grid.theta).astype(resolved_dtype, copy=False)
    for order_index, order in enumerate(orders):
        for start in range(0, grid.theta.size, theta_block_size):
            stop = min(start + theta_block_size, grid.theta.size)
            projected = project_polar_block(
                grid.radii,
                detector_cosine[start:stop],
                centers,
                int(order),
                fwhm=fwhm,
                projection_step=projection_step,
                projection_cutoff=projection_cutoff,
                dtype=resolved_dtype,
            )
            fitted_input[start:stop] += projected @ coefficient_values[order_index]
            update((stop - start) * grid.radii.size)
    return fitted_input, calc_projection
