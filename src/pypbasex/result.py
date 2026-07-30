"""Immutable pBasex coefficients, radial distributions, and reconstruction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex.basis import gaussian_radial_basis, legendre_angular_basis
from pypbasex.geometry import DetectorGeometry

_AXIS_CONVENTION = "theta from +y; x=column-cx; y=cy-row"
_RECONSTRUCTION_BASIS_ELEMENTS = 1 << 20


def _readonly(values: NDArray[np.generic]) -> NDArray[np.generic]:
    result = np.array(values, copy=True)
    result.setflags(write=False)
    return result


def _canonical_orders(
    legendre_orders: Sequence[int] | NDArray[np.integer],
) -> NDArray[np.int64]:
    raw = np.asarray(legendre_orders)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("legendre_orders must be a nonempty one-dimensional array")
    if raw.dtype.kind not in ("i", "u"):
        raise TypeError("legendre_orders must contain integers")
    orders = np.asarray(raw, dtype=np.int64)
    if np.any(orders < 0):
        raise ValueError("legendre_orders must be nonnegative")
    if orders.size > 1 and np.any(np.diff(orders) <= 0):
        raise ValueError(
            "legendre_orders must be in canonical strictly increasing order"
        )
    return orders


@dataclass(frozen=True, slots=True)
class PBasexResult:
    """Immutable pBasex output with order-first radial arrays.

    ``coefficients`` has shape ``(n_orders, n_centers)`` and ``harmonics`` has shape
    ``(n_orders, rmax + 1)``.  Radii and radial centers are in detector pixels.
    ``origin`` is ``(row, column)``, and theta is measured from detector ``+y``, where
    ``x = column - cx`` and ``y = cy - row``.

    ``fitted_input`` is the fitted model evaluated on the solver's native sampling
    grid.  ``calc_projection`` is the fitted forward projection on the full detector
    grid.  ``sliced`` is the inverse-reconstructed Cartesian distribution.
    ``sampling`` is ``"polar"`` or ``"cartesian"``.
    """

    radii: NDArray[np.floating]
    radial_centers: NDArray[np.floating]
    legendre_orders: NDArray[np.int64]
    coefficients: NDArray[np.floating]
    harmonics: NDArray[np.floating]
    intensity: NDArray[np.floating] | None
    beta_orders: NDArray[np.int64] | None
    beta: NDArray[np.floating] | None
    fitted_input: NDArray[np.floating]
    calc_projection: NDArray[np.floating]
    sliced: NDArray[np.floating] | None
    sampling: str
    image_shape: tuple[int, int]
    origin: tuple[float, float]
    rmax: int
    axis_convention: str


def build_result(
    *,
    geometry: DetectorGeometry,
    radial_centers: ArrayLike,
    legendre_orders: Sequence[int] | NDArray[np.integer],
    coefficients: ArrayLike,
    fwhm: Real,
    fitted_input: ArrayLike,
    calc_projection: ArrayLike,
    sampling: str,
    reconstruct: bool = True,
    dtype: object = np.float64,
    advance: Callable[[int], None] | None = None,
) -> PBasexResult:
    """Build radial quantities and an optional Cartesian slice from coefficients."""
    if not isinstance(geometry, DetectorGeometry):
        raise TypeError("geometry must be a DetectorGeometry")
    if type(reconstruct) is not bool:
        raise TypeError("reconstruct must be a Boolean")
    if sampling not in ("polar", "cartesian"):
        raise ValueError("sampling must be 'polar' or 'cartesian'")
    resolved_dtype = _floating_dtype(dtype)
    centers = np.asarray(radial_centers, dtype=resolved_dtype)
    if centers.ndim != 1:
        raise ValueError("radial_centers must be one-dimensional")
    if centers.size == 0:
        raise ValueError("radial_centers must be nonempty")
    if not np.all(np.isfinite(centers)):
        raise ValueError("radial_centers must contain only finite values")
    if np.any(centers < 0.0):
        raise ValueError("radial_centers must be nonnegative")
    orders = _canonical_orders(legendre_orders)
    coefficient_values = np.asarray(coefficients, dtype=resolved_dtype)
    expected_shape = (orders.size, centers.size)
    if coefficient_values.shape != expected_shape:
        raise ValueError(f"coefficients must have shape {expected_shape}")
    if not np.all(np.isfinite(coefficient_values)):
        raise ValueError("coefficients must contain only finite values")

    # --- Validate fitted_input ---
    resolved_fitted = np.asarray(fitted_input, dtype=resolved_dtype)
    if resolved_fitted.ndim != 2:
        raise ValueError("fitted_input must be two-dimensional")
    if not np.all(np.isfinite(resolved_fitted)):
        raise ValueError("fitted_input must contain only finite values")

    # --- Validate calc_projection ---
    resolved_calc = np.asarray(calc_projection, dtype=resolved_dtype)
    if resolved_calc.shape != geometry.image_shape:
        raise ValueError(
            f"calc_projection must have image_shape {geometry.image_shape}"
        )
    if not np.all(np.isfinite(resolved_calc)):
        raise ValueError("calc_projection must contain only finite values")

    update = advance if advance is not None else lambda completed: None

    radii = np.arange(geometry.rmax + 1, dtype=resolved_dtype)
    radial_basis = gaussian_radial_basis(
        radii,
        centers,
        fwhm=fwhm,
        dtype=resolved_dtype,
    )
    harmonics = coefficient_values @ radial_basis

    zero_rows = np.flatnonzero(orders == 0)
    if zero_rows.size == 0:
        intensity = None
        beta_orders = None
        beta = None
    else:
        zero_row = int(zero_rows[0])
        isotropic = harmonics[zero_row]
        intensity = (resolved_dtype.type(4.0 * np.pi) * radii**2 * isotropic).astype(
            resolved_dtype, copy=False
        )
        beta_mask = orders != 0
        beta_orders = orders[beta_mask]
        beta = np.zeros(
            (np.count_nonzero(beta_mask), radii.size),
            dtype=resolved_dtype,
        )
        np.divide(
            harmonics[beta_mask],
            isotropic[np.newaxis, :],
            out=beta,
            where=isotropic[np.newaxis, :] != 0.0,
        )

    sliced = None
    if reconstruct:
        rows, columns = np.indices(geometry.image_shape, dtype=resolved_dtype)
        origin_row = resolved_dtype.type(geometry.origin[0])
        origin_column = resolved_dtype.type(geometry.origin[1])
        x = columns - origin_column
        y = origin_row - rows
        cartesian_radii = np.hypot(x, y)
        cosine = np.zeros_like(cartesian_radii)
        np.divide(y, cartesian_radii, out=cosine, where=cartesian_radii > 0.0)
        flat_radii = cartesian_radii.ravel()
        flat_cosine = cosine.ravel()
        inside = np.flatnonzero(flat_radii <= geometry.rmax)
        block_size = max(
            1,
            _RECONSTRUCTION_BASIS_ELEMENTS // max(centers.size, orders.size),
        )
        sliced_flat = np.zeros(flat_radii.size, dtype=resolved_dtype)
        for start in range(0, inside.size, block_size):
            selected = inside[start : start + block_size]
            radial_values = gaussian_radial_basis(
                flat_radii[selected],
                centers,
                fwhm=fwhm,
                dtype=resolved_dtype,
            )
            angular_values = legendre_angular_basis(
                flat_cosine[selected],
                orders.tolist(),
                dtype=resolved_dtype,
            )
            radial_components = coefficient_values @ radial_values
            sliced_flat[selected] = np.sum(
                radial_components * angular_values,
                axis=0,
                dtype=resolved_dtype,
            )
            update(int(selected.size))
        sliced = sliced_flat.reshape(geometry.image_shape)

    return PBasexResult(
        radii=_readonly(radii),
        radial_centers=_readonly(centers),
        legendre_orders=_readonly(orders),
        coefficients=_readonly(coefficient_values),
        harmonics=_readonly(harmonics),
        intensity=None if intensity is None else _readonly(intensity),
        beta_orders=None if beta_orders is None else _readonly(beta_orders),
        beta=None if beta is None else _readonly(beta),
        fitted_input=_readonly(resolved_fitted),
        calc_projection=_readonly(resolved_calc),
        sliced=(None if sliced is None else _readonly(sliced)),
        sampling=sampling,
        image_shape=geometry.image_shape,
        origin=geometry.origin,
        rmax=geometry.rmax,
        axis_convention=_AXIS_CONVENTION,
    )
