"""Numerical line-of-sight projection of pBasex basis functions."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.special import eval_legendre

from pypbasex._validation import RealScalar
from pypbasex._validation import (
    finite_real as _finite_real,
)
from pypbasex._validation import (
    floating_dtype as _floating_dtype,
)
from pypbasex._validation import (
    positive_real as _positive_real,
)

_GAUSSIAN_EXPONENT = 4.0 * np.log(2.0)

# Bounded chunk size for the multi-center kernel limits peak temporary-array
# memory regardless of the total number of centers.
_CENTER_CHUNK_SIZE = 64


def project_basis_point(
    detector_radius: RealScalar,
    detector_cosine: RealScalar,
    radial_center: RealScalar,
    legendre_order: int,
    *,
    fwhm: RealScalar = 2.0,
    projection_step: RealScalar = 0.1,
    projection_cutoff: RealScalar = 10.0,
    dtype: DTypeLike = np.float64,
) -> float:
    """Integrate Gaussian-Legendre basis values along the line of sight.

    Parameters
    ----------
    detector_radius : float
        Nonnegative detector radius in pixels.
    detector_cosine : float
        Cosine from the physical +y symmetry axis in [-1, 1].
    radial_center : float
        Nonnegative Gaussian center in pixels.
    legendre_order : int
        Nonnegative built-in integer Legendre order.
    fwhm : float, optional
        Gaussian radial full width at half maximum in pixels (default 2.0).
    projection_step : float, optional
        Positive line-of-sight integration step in pixels (default 0.1).
    projection_cutoff : float, optional
        Positive dimensionless exponent cutoff (default 10.0). The outer
        radius is center + fwhm * sqrt(cutoff / (4 * log(2))).
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    float
        The projected value at one detector coordinate.
    """
    resolved_dtype = _floating_dtype(dtype)
    radius_prime = _finite_real(detector_radius, name="detector_radius")
    if radius_prime < 0.0:
        raise ValueError("detector_radius must be nonnegative")
    cosine_prime = _finite_real(detector_cosine, name="detector_cosine")
    if abs(cosine_prime) > 1.0:
        raise ValueError("detector_cosine must lie from -1 through 1")
    center = _finite_real(radial_center, name="radial_center")
    if center < 0.0:
        raise ValueError("radial_center must be nonnegative")
    if type(legendre_order) is not int:
        raise TypeError("legendre_order must be a built-in integer")
    if legendre_order < 0:
        raise ValueError("legendre_order must be nonnegative")
    width = _positive_real(fwhm, name="fwhm")
    step = _positive_real(projection_step, name="projection_step")
    cutoff = _positive_real(projection_cutoff, name="projection_cutoff")

    return _project_basis_point_kernel(
        radius_prime=radius_prime,
        cosine_prime=cosine_prime,
        center=center,
        legendre_order=legendre_order,
        width=width,
        step=step,
        cutoff=cutoff,
        resolved_dtype=resolved_dtype,
    )


def _project_basis_point_kernel(
    *,
    radius_prime: float,
    cosine_prime: float,
    center: float,
    legendre_order: int,
    width: float,
    step: float,
    cutoff: float,
    resolved_dtype: np.dtype[np.float64],
) -> float:
    """Integrate a single Gaussian-Legendre term with validated scalar inputs.

    At detector radius ``radius_prime`` in pixels and direction ``cosine_prime``
    relative to +y, integrate along the positive line of sight at spacing ``step``
    and double the trapezoidal integral. The Gaussian has FWHM ``width`` in pixels
    and is centered at ``center``. Return zero at or beyond the cutoff radius.
    """
    cutoff_radius = center + width * np.sqrt(cutoff / _GAUSSIAN_EXPONENT)
    if radius_prime >= cutoff_radius:
        return 0.0
    maximum_u = np.sqrt(cutoff_radius**2 - radius_prime**2)
    if maximum_u == 0.0:
        return 0.0

    line_of_sight = np.arange(
        0.0,
        maximum_u,
        step,
        dtype=resolved_dtype,
    )
    line_of_sight = np.append(
        line_of_sight,
        resolved_dtype.type(maximum_u),
    )

    radius = np.hypot(resolved_dtype.type(radius_prime), line_of_sight)
    cosine = np.zeros_like(radius)
    np.divide(
        resolved_dtype.type(radius_prime * cosine_prime),
        radius,
        out=cosine,
        where=radius > 0.0,
    )
    gaussian = np.exp(
        -resolved_dtype.type(_GAUSSIAN_EXPONENT)
        * ((radius - resolved_dtype.type(center)) / resolved_dtype.type(width)) ** 2
    )
    angular = eval_legendre(legendre_order, cosine).astype(resolved_dtype, copy=False)
    return float(
        resolved_dtype.type(2.0) * np.trapezoid(gaussian * angular, x=line_of_sight)
    )


def _project_point_centers_kernel(
    *,
    radius_prime: float,
    cosine_prime: float,
    centers: NDArray[np.float64],
    legendre_order: int,
    width: float,
    step: float,
    cutoff: float,
    resolved_dtype: np.dtype[np.float64],
    out: NDArray[np.float64],
    out_offset: int,
) -> None:
    """Compute projections for one detector point × multiple centers.

    Populates ``out[out_offset : out_offset + len(centers)]`` in-place.

    The caller is responsible for bounding *centers* to at most
    ``_CENTER_CHUNK_SIZE`` elements.  All inputs are pre-validated
    scalars or arrays of matching *resolved_dtype*.
    """
    n = len(centers)
    if n == 0:
        return

    out_slice = out[out_offset : out_offset + n]
    out_slice.fill(0.0)

    # Blocks historically cast coordinates to the output dtype before each
    # scalar projection, then performed the cutoff calculation in float64.
    center_float64 = centers.astype(np.float64, copy=False)
    cutoff_radii = center_float64 + width * np.sqrt(cutoff / _GAUSSIAN_EXPONENT)
    active = radius_prime < cutoff_radii
    if not np.any(active):
        return

    active_indices = np.flatnonzero(active)
    active_centers = centers[active_indices]
    endpoints = np.sqrt(cutoff_radii[active] ** 2 - radius_prime**2)

    # Every fixed-step grid is a prefix of the grid with the largest endpoint.
    # Evaluate its radius and Legendre factor once, then vectorize the Gaussian
    # across all centers in this bounded chunk.
    maximum_endpoint = float(np.max(endpoints))
    line_of_sight = np.arange(
        0.0,
        maximum_endpoint,
        step,
        dtype=resolved_dtype,
    )
    counts = np.ceil(endpoints / step).astype(np.intp)
    if line_of_sight.size == 0:
        return
    counts = np.minimum(counts, line_of_sight.size)

    radius = np.hypot(resolved_dtype.type(radius_prime), line_of_sight)
    cosine = np.zeros_like(radius)
    np.divide(
        resolved_dtype.type(radius_prime * cosine_prime),
        radius,
        out=cosine,
        where=radius > 0.0,
    )
    angular = eval_legendre(legendre_order, cosine).astype(
        resolved_dtype,
        copy=False,
    )
    gaussian = np.exp(
        -resolved_dtype.type(_GAUSSIAN_EXPONENT)
        * (
            (radius[np.newaxis, :] - active_centers[:, np.newaxis])
            / resolved_dtype.type(width)
        )
        ** 2
    )
    integrand = gaussian * angular[np.newaxis, :]

    # Integrate each regular-grid prefix without a Python loop.
    regular_integral = np.zeros(active_indices.size, dtype=resolved_dtype)
    if line_of_sight.size > 1:
        intervals = (
            resolved_dtype.type(0.5)
            * (integrand[:, :-1] + integrand[:, 1:])
            * np.diff(line_of_sight)[np.newaxis, :]
        )
        interval_indices = np.arange(line_of_sight.size - 1)
        interval_mask = interval_indices[np.newaxis, :] < (counts[:, np.newaxis] - 1)
        regular_integral = np.sum(
            intervals,
            axis=1,
            where=interval_mask,
            initial=resolved_dtype.type(0.0),
        )

    # Append each center's exact endpoint and add its final partial interval.
    endpoint_x = endpoints.astype(resolved_dtype, copy=False)
    endpoint_radius = np.hypot(resolved_dtype.type(radius_prime), endpoint_x)
    endpoint_cosine = np.zeros_like(endpoint_radius)
    np.divide(
        resolved_dtype.type(radius_prime * cosine_prime),
        endpoint_radius,
        out=endpoint_cosine,
        where=endpoint_radius > 0.0,
    )
    endpoint_angular = eval_legendre(legendre_order, endpoint_cosine).astype(
        resolved_dtype,
        copy=False,
    )
    endpoint_gaussian = np.exp(
        -resolved_dtype.type(_GAUSSIAN_EXPONENT)
        * ((endpoint_radius - active_centers) / resolved_dtype.type(width)) ** 2
    )
    last_indices = counts - 1
    last_x = line_of_sight[last_indices]
    last_integrand = integrand[np.arange(active_indices.size), last_indices]
    final_integral = (
        resolved_dtype.type(0.5)
        * (last_integrand + endpoint_gaussian * endpoint_angular)
        * (endpoint_x - last_x)
    )
    out_slice[active_indices] = resolved_dtype.type(2.0) * (
        regular_integral + final_integral
    )


def project_polar_block(
    radii: ArrayLike,
    detector_cosine: ArrayLike,
    centers: ArrayLike,
    legendre_order: int,
    *,
    fwhm: RealScalar = 2.0,
    projection_step: RealScalar = 0.1,
    projection_cutoff: RealScalar = 10.0,
    dtype: DTypeLike = np.float64,
) -> NDArray[np.float64]:
    """Integrate Gaussian-Legendre basis values along the line of sight.

    Parameters
    ----------
    radii, detector_cosine : array-like
        Separate one-dimensional radial pixel and cosine grids; radii
        are nonnegative and cosines from physical +y lie in [-1, 1].
    centers : array-like
        One-dimensional nonnegative Gaussian centers in pixels.
    legendre_order : int
        Nonnegative built-in integer Legendre order.
    fwhm : float, optional
        Gaussian radial full width at half maximum in pixels (default 2.0).
    projection_step : float, optional
        Positive line-of-sight integration step in pixels (default 0.1).
    projection_cutoff : float, optional
        Positive dimensionless exponent cutoff (default 10.0). The outer
        radius is center + fwhm * sqrt(cutoff / (4 * log(2))).
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    ndarray
        Projected block shaped (n_theta, n_radius, n_centers).
    """
    # --- Validate fixed parameters once ---
    resolved_dtype = _floating_dtype(dtype)
    if type(legendre_order) is not int:
        raise TypeError("legendre_order must be a built-in integer")
    if legendre_order < 0:
        raise ValueError("legendre_order must be nonnegative")
    width = _positive_real(fwhm, name="fwhm")
    step = _positive_real(projection_step, name="projection_step")
    cutoff = _positive_real(projection_cutoff, name="projection_cutoff")

    radius_values = np.asarray(radii, dtype=resolved_dtype)
    cosine_values = np.asarray(detector_cosine, dtype=resolved_dtype)
    center_values = np.asarray(centers, dtype=resolved_dtype)
    for name, values in (
        ("radii", radius_values),
        ("detector_cosine", cosine_values),
        ("centers", center_values),
    ):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain only finite values")
    if np.any(radius_values < 0.0) or np.any(center_values < 0.0):
        raise ValueError("radii and centers must be nonnegative")
    if np.any(np.abs(cosine_values) > 1.0):
        raise ValueError("detector_cosine values must lie from -1 through 1")

    n_angular = cosine_values.size
    n_radial = radius_values.size
    n_centers = center_values.size
    # At every integration node P_l(cos(theta) * r / radius) is a
    # polynomial in cos(theta) with parity l. The trapezoid limits and
    # weights do not depend on theta. Reconstruct that polynomial from
    # at most three integrals per radius and center for degrees 0..4.
    if n_angular >= 16 and legendre_order <= 4:
        odd = legendre_order % 2
        size = legendre_order // 2 + 1
        nodes = np.sqrt(np.linspace(0.25 if odd else 0.0, 1.0, size))
        values = project_polar_block(
            radius_values,
            nodes,
            center_values,
            legendre_order,
            fwhm=width,
            projection_step=step,
            projection_cutoff=cutoff,
            dtype=resolved_dtype,
        )
        weights = np.ones((n_angular, size))
        for i, node in enumerate(nodes):
            if odd:
                weights[:, i] *= cosine_values / node
            for j, other in enumerate(nodes):
                if i != j:
                    weights[:, i] *= (cosine_values**2 - other**2) / (
                        node**2 - other**2
                    )
        return np.einsum("ai,irc->arc", weights, values)

    block = np.empty((n_angular, n_radial, n_centers), dtype=resolved_dtype)

    for angular_index in range(n_angular):
        cosine = cosine_values[angular_index]
        for radial_index in range(n_radial):
            radius = radius_values[radial_index]
            # Process centers in bounded chunks
            for chunk_start in range(0, n_centers, _CENTER_CHUNK_SIZE):
                chunk_end = min(chunk_start + _CENTER_CHUNK_SIZE, n_centers)
                chunk_slice = center_values[chunk_start:chunk_end]
                _project_point_centers_kernel(
                    radius_prime=float(radius),
                    cosine_prime=float(cosine),
                    centers=chunk_slice,
                    legendre_order=legendre_order,
                    width=width,
                    step=step,
                    cutoff=cutoff,
                    resolved_dtype=resolved_dtype,
                    out=block[angular_index, radial_index],
                    out_offset=chunk_start,
                )
    return block


def project_cartesian_block(
    radii: ArrayLike,
    detector_cosine: ArrayLike,
    centers: ArrayLike,
    legendre_order: int,
    *,
    fwhm: RealScalar = 2.0,
    projection_step: RealScalar = 0.1,
    projection_cutoff: RealScalar = 10.0,
    dtype: DTypeLike = np.float64,
) -> NDArray[np.float64]:
    """Integrate Gaussian-Legendre basis values along the line of sight.

    Parameters
    ----------
    radii, detector_cosine : array-like
        Same-length one-dimensional arrays of paired detector coordinates;
        radii are nonnegative pixels and cosines from +y lie in [-1, 1].
    centers : array-like
        One-dimensional nonnegative Gaussian centers in pixels.
    legendre_order : int
        Nonnegative built-in integer Legendre order.
    fwhm : float, optional
        Gaussian radial full width at half maximum in pixels (default 2.0).
    projection_step : float, optional
        Positive line-of-sight integration step in pixels (default 0.1).
    projection_cutoff : float, optional
        Positive dimensionless exponent cutoff (default 10.0). The outer
        radius is center + fwhm * sqrt(cutoff / (4 * log(2))).
    dtype : dtype-like, optional
        Only float64 is supported.

    Returns
    -------
    ndarray
        Projected block shaped (n_points, n_centers).
    """
    # --- Validate fixed parameters once ---
    resolved_dtype = _floating_dtype(dtype)
    if type(legendre_order) is not int:
        raise TypeError("legendre_order must be a built-in integer")
    if legendre_order < 0:
        raise ValueError("legendre_order must be nonnegative")
    width = _positive_real(fwhm, name="fwhm")
    step = _positive_real(projection_step, name="projection_step")
    cutoff = _positive_real(projection_cutoff, name="projection_cutoff")

    radius_values = np.asarray(radii, dtype=resolved_dtype)
    cosine_values = np.asarray(detector_cosine, dtype=resolved_dtype)
    center_values = np.asarray(centers, dtype=resolved_dtype)
    for name, values in (
        ("radii", radius_values),
        ("detector_cosine", cosine_values),
        ("centers", center_values),
    ):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain only finite values")
    if radius_values.size != cosine_values.size:
        raise ValueError("radii and detector_cosine must have the same length")
    if np.any(radius_values < 0.0) or np.any(center_values < 0.0):
        raise ValueError("radii and centers must be nonnegative")
    if np.any(np.abs(cosine_values) > 1.0):
        raise ValueError("detector_cosine values must lie from -1 through 1")

    n_points = radius_values.size
    n_centers = center_values.size
    block = np.empty((n_points, n_centers), dtype=resolved_dtype)

    for point_index in range(n_points):
        radius = radius_values[point_index]
        cosine = cosine_values[point_index]
        # Process centers in bounded chunks
        for chunk_start in range(0, n_centers, _CENTER_CHUNK_SIZE):
            chunk_end = min(chunk_start + _CENTER_CHUNK_SIZE, n_centers)
            chunk_slice = center_values[chunk_start:chunk_end]
            _project_point_centers_kernel(
                radius_prime=float(radius),
                cosine_prime=float(cosine),
                centers=chunk_slice,
                legendre_order=legendre_order,
                width=width,
                step=step,
                cutoff=cutoff,
                resolved_dtype=resolved_dtype,
                out=block[point_index],
                out_offset=chunk_start,
            )
    return block


def _moment_factors(
    a: NDArray[np.float64], powers: tuple[int, ...]
) -> NDArray[np.float64]:
    """Return a^(n mod 2) (a² - 1)^floor(n/2) for each requested degree n."""
    q = a * a - 1.0
    factors = (
        np.ones_like(a),
        a,
        q,
        a * q if 3 in powers else None,
        q * q if 4 in powers else None,
    )
    return np.stack(cast(list[NDArray[np.float64]], [factors[n] for n in powers]))


def _polar_moments(
    radii: NDArray[np.float64],
    centers: NDArray[np.float64],
    powers: tuple[int, ...],
    width: float,
    step: float,
    cutoff: float,
) -> NDArray[np.float64]:
    """Integrate shifted moments of G(r), indexed by power, detector radius and center.

    Use the same doubled trapezoids as the point kernel. The regular grid
    is shared across centers, with a distinct last partial interval for each.
    """
    result = np.zeros((len(powers), radii.size, centers.size))
    limits = centers + width * np.sqrt(cutoff / _GAUSSIAN_EXPONENT)
    for i, rho in enumerate(radii):
        active = np.flatnonzero(rho < limits)
        if not active.size:
            continue
        ends = np.sqrt(limits[active] ** 2 - rho**2)
        u = np.arange(0.0, ends.max(), step)
        if not u.size:
            continue
        r = np.hypot(rho, u)
        a = np.divide(rho, r, out=np.zeros_like(r), where=r > 0)
        # Each regular interval contributes its length at both ends.
        left = np.diff(u, prepend=0.0)
        weights = left.copy()
        weights[:-1] += left[1:]
        last = np.minimum(np.ceil(ends / step).astype(np.intp), u.size) - 1
        rows = np.arange(active.size)
        g = r[None, :] - centers[active, None]
        g /= width
        np.square(g, out=g)
        g *= -_GAUSSIAN_EXPONENT
        np.exp(g, out=g)
        tail = ends - u[last]
        last_g = g[rows, last]
        g *= weights
        g[rows, last] = last_g * (left[last] + tail)
        end_r = np.hypot(rho, ends)
        end_g = tail * np.exp(
            -_GAUSSIAN_EXPONENT * ((end_r - centers[active]) / width) ** 2
        )
        # Share Gaussian samples across all requested Legendre degrees.
        factors = _moment_factors(a, powers)
        endpoints = _moment_factors(rho / end_r, powers)
        # Zero samples beyond each center's own integration endpoint.
        # Short dot products bound rounding error on long integration grids.
        g[np.arange(u.size) > last[:, None]] = 0.0
        width_nodes = 128
        stop = u.size // width_nodes * width_nodes
        integral = factors[:, stop:] @ g[:, stop:].T
        if stop:
            f_blocks = factors[:, :stop].reshape(len(powers), -1, width_nodes)
            g_blocks = g[:, :stop].reshape(active.size, -1, width_nodes)
            partials = f_blocks.swapaxes(0, 1) @ g_blocks.transpose(1, 2, 0)
            integral += partials.sum(axis=0)
        result[:, i, active] = integral + endpoints * end_g
    return result


def _moment_coefficients(
    order: int, cosine: NDArray[np.float64]
) -> tuple[NDArray[np.float64], ...]:
    """Angular weights of the shifted moments, in increasing degree."""
    # Expand P_l(ac) around a²=1 to reduce cancellation near the
    # angular roots for the highest-weight samples (a close to one).
    t = cosine**2
    return (
        (np.ones_like(t),),
        (cosine,),
        (1.5 * t - 0.5, 1.5 * t),
        (cosine * (2.5 * t - 1.5), 2.5 * t * cosine),
        ((4.375 * t - 3.75) * t + 0.375, (8.75 * t - 3.75) * t, 4.375 * t * t),
    )[order]
