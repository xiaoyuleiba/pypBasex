"""Direct forward-fit evaluation on native and full detector grids."""

from __future__ import annotations

from collections.abc import Callable
from typing import Iterable, Protocol, TypeAlias, cast

import numpy as np
from joblib import Parallel, delayed, effective_n_jobs, parallel_config
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_array

from pypbasex._validation import RealScalar, positive_real, validate_n_jobs
from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid, _FloatCoordinate
from pypbasex.projection import (
    _moment_coefficients,
    _polar_moments,
    project_cartesian_block,
)
from pypbasex.sampling import CartesianSamplingGrid

ProgressAdvance: TypeAlias = Callable[[int], None]
_FORWARD_BASIS_ELEMENTS = 1 << 20
_MOMENT_CENTER_CHUNK = 32


def build_fitted_input(
    *,
    grid: PolarSamplingGrid | CartesianSamplingGrid,
    projected: dict[int, csr_array],
    legendre_orders: ArrayLike,
    coefficients: ArrayLike,
    dtype: DTypeLike = np.float64,
    advance: ProgressAdvance | None = None,
) -> NDArray[np.float64]:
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
        Only float64 is supported.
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
        cast(tuple[int, int], next(iter(projected.values())).shape)[1],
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


def _polar_fit_spline(
    grid: PolarSamplingGrid,
    orders: NDArray[np.int64],
    fitted: NDArray[np.float64],
) -> CubicSpline:
    """Recover projected angular coefficients at the integer detector radii."""
    # A projected degree l includes every lower degree of the same parity.
    degrees = sorted({n for order in orders for n in range(int(order), -1, -2)})
    angular = np.polynomial.legendre.legvander(np.cos(grid.theta), degrees[-1])
    coeff, _, rank, _ = np.linalg.lstsq(angular[:, degrees], fitted, rcond=None)
    if rank < len(degrees):
        raise ValueError(
            "n_theta cannot resolve the projected angular terms. "
            "Use use_fitting=False or increase n_theta."
        )
    radial = np.zeros((degrees[-1] + 1, grid.radii.size))
    radial[degrees] = coeff
    return CubicSpline(grid.radii, radial, axis=1, extrapolate=False)


def _project_fitted_input(
    grid: PolarSamplingGrid | CartesianSamplingGrid,
    fitted: NDArray[np.float64],
    orders: NDArray[np.int64],
    geometry: DetectorGeometry,
    radius: NDArray[np.float64],
    jobs: int,
    advance: ProgressAdvance,
) -> NDArray[np.float64]:
    """Expand a native fit onto detector pixels in independent row blocks."""
    cy, cx = geometry.origin
    image = np.zeros_like(radius)
    inside = radius <= geometry.rmax
    if isinstance(grid, PolarSamplingGrid):
        if geometry.rmax == 0:
            image[inside] = fitted[0, 0]
            advance(int(inside.sum()))
            return image
        spline = _polar_fit_spline(grid, orders, fitted)

        def evaluate(block: slice) -> int:
            rows, cols = np.nonzero(inside[block])
            rows += block.start
            rho = radius[rows, cols]
            mu = np.divide(cy - rows, rho, out=np.zeros_like(rho), where=rho > 0)
            image[rows, cols] = np.polynomial.legendre.legval(
                mu, spline(rho), tensor=False
            )
            return rows.size
    else:
        first = int(grid.columns[0, 0])
        image[:, first:] = fitted
        image[~inside] = 0
        if cast(_FloatCoordinate, 2 * cx).is_integer():
            rows, cols = np.nonzero(grid.valid)
            image[rows, int(2 * cx) - first - cols] = fitted[rows, cols]
            advance(int(inside.sum()))
            return image

        # Mirror into the native half. Clamp to the nearest valid sample
        # at the axis and rim instead of mixing in zero padding.
        counts = grid.valid.sum(axis=1)
        valid_rows = np.flatnonzero(counts)
        if not valid_rows.size:
            raise ValueError("no valid Cartesian fitted samples for reflection")
        source = np.arange(image.shape[0])
        for row in np.flatnonzero((counts == 0) & inside.any(axis=1)):
            source[row] = valid_rows[np.argmin(abs(valid_rows - row))]

        def evaluate(block: slice) -> int:
            rows, cols = np.nonzero(inside[block, :first])
            rows += block.start
            src = source[rows]
            end = counts[src] - 1
            x = np.clip(2 * cx - cols - first, 0, end)
            lo = x.astype(np.intp)
            hi = np.minimum(lo + 1, end)
            left = fitted[src, lo]
            image[rows, cols] = left + (x - lo) * (fitted[src, hi] - left)
            return int(inside[block].sum())

    height, width = image.shape
    size = min(max(1, 65536 // width), max(1, height // effective_n_jobs(jobs)))
    blocks = (slice(i, min(i + size, height)) for i in range(0, height, size))
    if jobs == 1:
        for block in blocks:
            advance(evaluate(block))
    else:
        completed = Parallel(
            n_jobs=jobs, require="sharedmem", return_as="generator_unordered"
        )(delayed(evaluate)(block) for block in blocks)
        for count in cast(Iterable[int], completed):
            advance(count)
    return image


def _project_coordinate_block(
    *,
    radii: NDArray[np.float64],
    cosine: NDArray[np.float64],
    centers: NDArray[np.float64],
    orders: NDArray[np.integer],
    coefficients: NDArray[np.float64],
    start: int,
    stop: int,
    fwhm: RealScalar,
    projection_step: RealScalar,
    projection_cutoff: RealScalar,
    dtype: DTypeLike,
) -> tuple[int, int, NDArray[np.float64]]:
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


def _contract_moments(
    start: int,
    radii: NDArray[np.float64],
    centers: NDArray[np.float64],
    powers: tuple[int, ...],
    terms: list[tuple[int, int]],
    coefficients: NDArray[np.float64],
    width: float,
    step: float,
    cutoff: float,
) -> tuple[int, NDArray[np.float64]]:
    """Sum over centers before expanding each (order index, power) in angle."""
    values = np.zeros((len(terms), radii.size))
    for offset in range(0, centers.size, _MOMENT_CENTER_CHUNK):
        chunk = slice(offset, offset + _MOMENT_CENTER_CHUNK)
        moments = _polar_moments(radii, centers[chunk], powers, width, step, cutoff)
        for row, (index, power) in enumerate(terms):
            values[row] += moments[powers.index(power)] @ coefficients[index, chunk]
    return start, values


class _OrderExtrema(Protocol):
    """Scalar reductions on a nonempty vector of integer degrees."""

    def min(self) -> np.int64: ...
    def max(self) -> np.int64: ...


def _project_by_radius(
    radii: NDArray[np.float64],
    cosine: NDArray[np.float64],
    centers: NDArray[np.float64],
    orders: NDArray[np.int64],
    coefficients: NDArray[np.float64],
    width: float,
    step: float,
    cutoff: float,
    jobs: int,
    update: ProgressAdvance,
) -> NDArray[np.float64]:
    """Group equal float64 radii without interpolation. Keep signed pixel cosines."""
    unique, inverse, counts = np.unique(radii, return_inverse=True, return_counts=True)
    terms = [
        (i, n)
        for i, order in enumerate(orders)
        for n in range(cast(int, order % 2), cast(int, order + 1), 2)
    ]
    powers = tuple(sorted({n for _, n in terms}))
    radial = np.empty((len(terms), unique.size))
    # Small radii have longer integration grids. Submit those blocks first.
    size = min(
        128, max(1, _FORWARD_BASIS_ELEMENTS // (_MOMENT_CENTER_CHUNK * len(powers)))
    )
    tasks = (
        (
            start,
            unique[start : start + size],
            centers,
            powers,
            terms,
            coefficients,
            width,
            step,
            cutoff,
        )
        for start in range(0, unique.size, size)
    )

    def collect(start: int, values: NDArray[np.float64]) -> None:
        block = slice(start, start + values.shape[1])
        radial[:, block] = values
        update(int(counts[block].sum()) * orders.size)

    if jobs == 1:
        for args in tasks:
            collect(*_contract_moments(*args))
    else:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            completed = Parallel(n_jobs=jobs, return_as="generator_unordered")(
                delayed(_contract_moments)(*args) for args in tasks
            )
            for start, values in cast(
                Iterable[tuple[int, NDArray[np.float64]]], completed
            ):
                collect(start, values)

    image = np.zeros_like(radii)
    for start in range(0, radii.size, 65536):
        pixels = slice(start, start + 65536)
        row = 0
        for order in orders:
            for weight in _moment_coefficients(int(order), cosine[pixels]):
                image[pixels] += weight * radial[row, inverse[pixels]]
                row += 1
    return image


def build_calc_projection(
    *,
    geometry: DetectorGeometry,
    radial_centers: ArrayLike,
    legendre_orders: ArrayLike,
    coefficients: ArrayLike,
    fwhm: RealScalar,
    projection_step: RealScalar,
    projection_cutoff: RealScalar,
    dtype: DTypeLike = np.float64,
    n_jobs: int | None = None,
    acceleration: bool = True,
    advance: ProgressAdvance | None = None,
) -> NDArray[np.float64]:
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
        Only float64 is supported.
    n_jobs : int or None, optional
        None and 1 are serial. Other nonzero integers follow Joblib semantics.
    acceleration : bool, optional
        Reuse shifted moments for orders 0 through 4 on larger grids.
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
    if (
        acceleration
        and inside.size >= 64
        and cast(_OrderExtrema, orders).min() >= 0
        and cast(_OrderExtrema, orders).max() <= 4
    ):
        if not np.all(np.isfinite(centers)) or np.any(centers < 0):
            raise ValueError("centers must be finite and nonnegative")
        calc_flat[inside] = _project_by_radius(
            radii.ravel()[inside],
            cosine.ravel()[inside],
            centers,
            orders,
            coefficient_values,
            positive_real(fwhm, name="fwhm"),
            positive_real(projection_step, name="projection_step"),
            positive_real(projection_cutoff, name="projection_cutoff"),
            resolved_n_jobs,
            update,
        )
        return calc_flat.reshape(geometry.image_shape)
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
            for start, stop, values in cast(
                Iterable[tuple[int, int, NDArray[np.float64]]], completed
            ):
                inside_values[start:stop] = values
                update((stop - start) * orders.size)
        calc_flat[inside] = inside_values
    return calc_flat.reshape(geometry.image_shape)


def _polar_from_cartesian(model, result, fitted):
    """Use direct polar quadrature or bilinear interpolation of the fitted half."""
    from pypbasex.geometry import polar_sampling_grid
    from pypbasex.projection import project_polar_block

    target = polar_sampling_grid(model.geometry)
    if fitted is not None:
        from scipy.ndimage import distance_transform_edt, map_coordinates

        # Extend the circular boundary by the nearest valid sample before
        # interpolation so zero padding cannot attenuate edge values.
        grid = model._grid
        nearest = distance_transform_edt(
            ~grid.valid, return_distances=False, return_indices=True
        )
        extended = fitted[tuple(cast(NDArray[np.int32], nearest))]
        return map_coordinates(
            extended,
            [target.rows, target.columns_positive - grid.columns[0, 0]],
            order=1,
            mode="nearest",
        )

    out = np.zeros_like(target.rows)
    for degree, coeff in zip(model.legendre_orders, result.coefficients, strict=True):
        for start in range(0, len(coeff), 16):
            part = slice(start, start + 16)
            block = project_polar_block(
                target.radii,
                np.cos(target.theta),
                model.radial_centers[part],
                int(degree),
                fwhm=model.fwhm,
                projection_step=model.projection_step,
                projection_cutoff=model.projection_cutoff,
                dtype=model.dtype,
            )
            out += block @ coeff[part]
    return out
