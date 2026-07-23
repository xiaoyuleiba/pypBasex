"""Numerical line-of-sight projection of pBasex basis functions."""

from __future__ import annotations

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import eval_legendre

_GAUSSIAN_EXPONENT = 4.0 * np.log(2.0)


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def _finite_real(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return resolved


def _positive_real(value: object, *, name: str) -> float:
    resolved = _finite_real(value, name=name)
    if resolved <= 0.0:
        raise ValueError(f"{name} must be positive")
    return resolved


def project_basis_point(
    detector_radius: Real,
    detector_cosine: Real,
    radial_center: Real,
    legendre_order: int,
    *,
    fwhm: Real = 2.0,
    projection_step: Real = 0.1,
    projection_cutoff: Real = 10.0,
    dtype: object = np.float64,
) -> float:
    """Project one basis at `(R_prime, cos(theta_prime))` in pixels."""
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
    angular = eval_legendre(legendre_order, cosine).astype(
        resolved_dtype,
        copy=False,
    )
    return float(
        resolved_dtype.type(2.0) * np.trapezoid(gaussian * angular, x=line_of_sight)
    )


def project_polar_block(
    radii: ArrayLike,
    detector_cosine: ArrayLike,
    centers: ArrayLike,
    legendre_order: int,
    *,
    fwhm: Real = 2.0,
    projection_step: Real = 0.1,
    projection_cutoff: Real = 10.0,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Return a projection block shaped `(n_theta, n_radius, n_centers)`."""
    resolved_dtype = _floating_dtype(dtype)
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

    block = np.empty(
        (cosine_values.size, radius_values.size, center_values.size),
        dtype=resolved_dtype,
    )
    for angular_index, cosine in enumerate(cosine_values):
        for radial_index, radius in enumerate(radius_values):
            for center_index, center in enumerate(center_values):
                block[angular_index, radial_index, center_index] = project_basis_point(
                    float(radius),
                    float(cosine),
                    float(center),
                    legendre_order,
                    fwhm=fwhm,
                    projection_step=projection_step,
                    projection_cutoff=projection_cutoff,
                    dtype=resolved_dtype,
                )
    return block


def project_cartesian_block(
    radii: ArrayLike,
    detector_cosine: ArrayLike,
    centers: ArrayLike,
    legendre_order: int,
    *,
    fwhm: Real = 2.0,
    projection_step: Real = 0.1,
    projection_cutoff: Real = 10.0,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Return a projection block shaped `(n_points, n_centers)`."""
    resolved_dtype = _floating_dtype(dtype)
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

    block = np.empty(
        (radius_values.size, center_values.size),
        dtype=resolved_dtype,
    )
    for point_index, (radius, cosine) in enumerate(
        zip(radius_values, cosine_values, strict=True)
    ):
        for center_index, center in enumerate(center_values):
            block[point_index, center_index] = project_basis_point(
                float(radius),
                float(cosine),
                float(center),
                legendre_order,
                fwhm=fwhm,
                projection_step=projection_step,
                projection_cutoff=projection_cutoff,
                dtype=resolved_dtype,
            )
    return block
