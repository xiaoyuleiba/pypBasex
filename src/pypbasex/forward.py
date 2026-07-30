"""Direct forward-fit evaluation on native and full detector grids."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Real
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_array

from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid
from pypbasex.projection import project_cartesian_block, project_polar_block
from pypbasex.sampling import CartesianSamplingGrid

ProgressAdvance: TypeAlias = Callable[[int], None]
_FORWARD_BASIS_ELEMENTS = 1 << 20


def build_fitted_input(
    *,
    grid: PolarSamplingGrid | CartesianSamplingGrid,
    projected: dict[int, csr_array],
    legendre_orders: ArrayLike,
    coefficients: ArrayLike,
    dtype: object = np.float64,
    advance: ProgressAdvance | None = None,
) -> NDArray[np.floating]:
    """Return the fitted model evaluated on the native sampling grid.

    ``fitted_input`` uses the solver's native sampling layout.  For
    ``sampling="polar"`` its shape is ``(n_theta, rmax + 1)``; for
    ``sampling="cartesian"`` it is placed into a right-half rectangle
    array at valid grid positions.
    """
    resolved_dtype = _floating_dtype(dtype)
    orders = np.asarray(legendre_orders, dtype=np.int64)
    coefficient_values = np.asarray(coefficients, dtype=resolved_dtype)
    update = advance if advance is not None else lambda completed: None
    expected_shape = (
        orders.size,
        next(iter(projected.values())).shape[1],
    )
    if coefficient_values.shape != expected_shape:
        raise ValueError(f"coefficients must have shape {expected_shape}")

    if isinstance(grid, PolarSamplingGrid):
        native_rows = grid.theta.size * grid.radii.size
        flat = np.zeros(native_rows, dtype=resolved_dtype)
        for order_index, order in enumerate(orders):
            flat += projected[int(order)] @ coefficient_values[order_index]
            update(native_rows)
        return flat.reshape(grid.theta.size, grid.radii.size)

    if not isinstance(grid, CartesianSamplingGrid):
        raise TypeError(
            "grid must be a PolarSamplingGrid or CartesianSamplingGrid"
        )
    native_rows = int(np.count_nonzero(grid.valid))
    flat = np.zeros(native_rows, dtype=resolved_dtype)
    for order_index, order in enumerate(orders):
        flat += projected[int(order)] @ coefficient_values[order_index]
        update(native_rows)
    fitted = np.zeros(grid.valid.shape, dtype=resolved_dtype)
    fitted[grid.valid] = flat
    return fitted


def build_calc_projection(
    *,
    geometry: DetectorGeometry,
    radial_centers: ArrayLike,
    legendre_orders: ArrayLike,
    coefficients: ArrayLike,
    fwhm: Real,
    projection_step: Real,
    projection_cutoff: Real,
    dtype: object = np.float64,
    advance: ProgressAdvance | None = None,
) -> NDArray[np.floating]:
    """Evaluate fitted model on the full detector grid.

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
    return calc_flat.reshape(geometry.image_shape)
