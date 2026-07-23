"""Immutable pBasex coefficients, radial distributions, and reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pypbasex.basis import gaussian_radial_basis, legendre_angular_basis
from pypbasex.geometry import DetectorGeometry

_AXIS_CONVENTION = "theta from +y; x=column-cx; y=cy-row"
_RECONSTRUCTION_BASIS_ELEMENTS = 1 << 20


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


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

    `coefficients` has shape `(n_orders, n_centers)` and `harmonics` has shape
    `(n_orders, rmax + 1)`. Radii and radial centers are in detector pixels.
    `origin` is `(row, column)`, and theta is measured from detector `+y`, where
    `x = column - cx` and `y = cy - row`.
    """

    radii: NDArray[np.floating]
    radial_centers: NDArray[np.floating]
    legendre_orders: NDArray[np.int64]
    coefficients: NDArray[np.floating]
    harmonics: NDArray[np.floating]
    intensity: NDArray[np.floating] | None
    beta_orders: NDArray[np.int64] | None
    beta: NDArray[np.floating] | None
    reconstructed: NDArray[np.floating] | None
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
    reconstruct: bool = False,
    dtype: object = np.float64,
) -> PBasexResult:
    """Build radial quantities and an optional Cartesian slice from coefficients."""
    if not isinstance(geometry, DetectorGeometry):
        raise TypeError("geometry must be a DetectorGeometry")
    if type(reconstruct) is not bool:
        raise TypeError("reconstruct must be a Boolean")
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

    reconstructed = None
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
        block_size = max(
            1,
            _RECONSTRUCTION_BASIS_ELEMENTS // max(centers.size, orders.size),
        )
        reconstructed_flat = np.empty(flat_radii.size, dtype=resolved_dtype)
        for start in range(0, flat_radii.size, block_size):
            stop = min(start + block_size, flat_radii.size)
            radial_values = gaussian_radial_basis(
                flat_radii[start:stop],
                centers,
                fwhm=fwhm,
                dtype=resolved_dtype,
            )
            angular_values = legendre_angular_basis(
                flat_cosine[start:stop],
                orders.tolist(),
                dtype=resolved_dtype,
            )
            radial_components = coefficient_values @ radial_values
            reconstructed_flat[start:stop] = np.sum(
                radial_components * angular_values,
                axis=0,
                dtype=resolved_dtype,
            )
        reconstructed = reconstructed_flat.reshape(geometry.image_shape)
        reconstructed[cartesian_radii > geometry.rmax] = 0.0

    return PBasexResult(
        radii=_readonly(radii),
        radial_centers=_readonly(centers),
        legendre_orders=_readonly(orders),
        coefficients=_readonly(coefficient_values),
        harmonics=_readonly(harmonics),
        intensity=None if intensity is None else _readonly(intensity),
        beta_orders=None if beta_orders is None else _readonly(beta_orders),
        beta=None if beta is None else _readonly(beta),
        reconstructed=(None if reconstructed is None else _readonly(reconstructed)),
        image_shape=geometry.image_shape,
        origin=geometry.origin,
        rmax=geometry.rmax,
        axis_convention=_AXIS_CONVENTION,
    )
