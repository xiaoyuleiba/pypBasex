"""Direct forward-fit evaluation on native and full detector grids."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Real
from typing import TypeAlias

import numpy as np
from joblib import Parallel, delayed, parallel_config
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_array

from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex._validation import validate_n_jobs
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid
from pypbasex.projection import project_cartesian_block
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
    """Apply the projected basis on the solver's unmasked native grid.

    Parameters
    ----------
    grid : PolarSamplingGrid or CartesianSamplingGrid
        Sampling geometry and native layout.
    projected : dict of int to scipy.sparse.csr_array
        One unmasked design block per order, sample rows by basis centers.
    legendre_orders : array-like
        Order values in the same order as the coefficient rows.
    coefficients : array-like
        Basis weights shaped (n_orders, n_centers).
    dtype : dtype-like, optional
        Float32 or float64 (default float64).
    advance : callable or None, optional
        Callback receives the number of sample rows evaluated for each order.

    Returns
    -------
    ndarray
        Shape (n_theta, rmax + 1) for polar sampling, or the right-half
        rectangle for Cartesian sampling, with zero at invalid pixels.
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
        raise TypeError("grid must be a PolarSamplingGrid or CartesianSamplingGrid")
    native_rows = int(np.count_nonzero(grid.valid))
    flat = np.zeros(native_rows, dtype=resolved_dtype)
    for order_index, order in enumerate(orders):
        flat += projected[int(order)] @ coefficient_values[order_index]
        update(native_rows)
    fitted = np.zeros(grid.valid.shape, dtype=resolved_dtype)
    fitted[grid.valid] = flat
    return fitted


def _project_coordinate_block(
    *,
    radii: NDArray[np.floating],
    cosine: NDArray[np.floating],
    centers: NDArray[np.floating],
    orders: NDArray[np.integer],
    coefficients: NDArray[np.floating],
    start: int,
    stop: int,
    fwhm: Real,
    projection_step: Real,
    projection_cutoff: Real,
    dtype: object,
) -> tuple[int, int, NDArray[np.floating]]:
    """Evaluate a contiguous slice of flattened detector coordinates.

    At each point in ``[start, stop)``, combine projected radial columns with
    the corresponding coefficient row for every Legendre order. Return the
    slice bounds and one projected value per point in the working dtype.
    """
    resolved_dtype = _floating_dtype(dtype)
    values = np.zeros(stop - start, dtype=resolved_dtype)
    for order_index, order in enumerate(orders):
        block = project_cartesian_block(
            radii[start:stop],
            cosine[start:stop],
            centers,
            int(order),
            fwhm=fwhm,
            projection_step=projection_step,
            projection_cutoff=projection_cutoff,
            dtype=resolved_dtype,
        )
        values += block @ coefficients[order_index]
    return start, stop, values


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
    n_jobs: int | None = None,
    advance: ProgressAdvance | None = None,
) -> NDArray[np.floating]:
    """Evaluate a fitted forward projection directly on full detector pixels.

    Parameters
    ----------
    geometry : DetectorGeometry
        Full detector shape, origin and maximum radius.
    radial_centers : array-like
        Nonempty one-dimensional Gaussian centers in pixels.
    legendre_orders : array-like
        Nonempty one-dimensional orders matching coefficient rows.
    coefficients : array-like
        Basis weights shaped (n_orders, n_centers).
    fwhm, projection_step : float
        Gaussian full width and line-of-sight step, both in pixels.
    projection_cutoff : float
        Positive dimensionless Gaussian exponent cutoff.
    dtype : dtype-like, optional
        Float32 or float64 (default float64).
    n_jobs : int or None, optional
        None and 1 are serial. Other nonzero integers follow Joblib semantics.
    advance : callable or None, optional
        Callback receives the number of pixel-order evaluations completed.

    Returns
    -------
    ndarray
        Forward detector image in array order, zero beyond geometry.rmax.
    """
    resolved_dtype = _floating_dtype(dtype)
    resolved_n_jobs = validate_n_jobs(n_jobs)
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
    if resolved_n_jobs == 1:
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
    else:
        inside_radii = radii.ravel()[inside]
        inside_cosine = cosine.ravel()[inside]
        inside_values = np.zeros(inside.size, dtype=resolved_dtype)
        tasks = (
            delayed(_project_coordinate_block)(
                radii=inside_radii,
                cosine=inside_cosine,
                centers=centers,
                orders=orders,
                coefficients=coefficient_values,
                start=start,
                stop=min(start + full_block_size, inside.size),
                fwhm=fwhm,
                projection_step=projection_step,
                projection_cutoff=projection_cutoff,
                dtype=resolved_dtype,
            )
            for start in range(0, inside.size, full_block_size)
        )
        with parallel_config(backend="loky", inner_max_num_threads=1):
            completed = Parallel(
                n_jobs=resolved_n_jobs,
                return_as="generator_unordered",
            )(tasks)
            for start, stop, values in completed:
                inside_values[start:stop] = values
                update((stop - start) * orders.size)
        calc_flat[inside] = inside_values
    return calc_flat.reshape(geometry.image_shape)
