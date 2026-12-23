"""Immutable pBasex coefficients, radial distributions, and reconstruction."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pypbasex._result_state import readonly_state
from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex.basis import gaussian_radial_basis, legendre_angular_basis
from pypbasex.geometry import DetectorGeometry
from pypbasex.uncertainty import Uncertainty, _make_adjoint

if TYPE_CHECKING:
    from pypbasex.model import PBasex

_AXIS_CONVENTION = "theta from +y; x=column-cx; y=cy-row"
_RECONSTRUCTION_BASIS_ELEMENTS = 1 << 20


def _readonly(values: NDArray[np.generic]) -> NDArray[np.generic]:
    """Return a read-only copy of an array with the same shape and dtype.

    Use this for result fields that must stay independent of caller-owned arrays.
    """
    result = np.array(values, copy=True)
    result.setflags(write=False)
    return result


def _canonical_orders(
    legendre_orders: Sequence[int] | NDArray[np.integer],
) -> NDArray[np.int64]:
    """Validate Legendre order labels without reindexing coefficient rows.

    Return a nonempty one-dimensional int64 array in strictly increasing order.
    Raise TypeError for nonintegral dtypes and ValueError for invalid shape,
    negative values, duplicate degrees or out-of-order labels.
    """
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


class _DeferredImage:
    """Memoize a read-only image without retaining the model after evaluation."""

    def __init__(self, build):
        from threading import Lock

        self.lock = Lock()
        self.build = build
        self.value = None

    def get(self):
        with self.lock:
            if self.build is not None:
                self.value = _readonly(self.build())
                self.build = None
            return self.value


class _FitContext:
    """Keep live model references out of dataclass fields and serialized data."""

    __slots__ = ("_model_ref", "_rcond")

    @property
    def _model(self) -> PBasex | None:
        reference = getattr(self, "_model_ref", None)
        return None if reference is None else reference()


@readonly_state
@dataclass(frozen=True, slots=True)
class PBasexResult(_FitContext):
    """Hold an inversion result with read-only arrays produced by transform.

    All radii are in pixels. The angle is measured from physical +y,
    where x = column - cx and y = cy - row.

    Attributes
    ----------
    radii : ndarray, shape (rmax + 1,)
        Integer-spaced physical radii from zero to rmax.
    radial_centers : ndarray, shape (n_centers,)
        Gaussian centers in coefficient column order.
    legendre_orders : ndarray of int64, shape (n_orders,)
        Actual order for each row of coefficients and harmonics.
    coefficients : ndarray, shape (n_orders, n_centers)
        Expansion coefficients of the fitted radial basis.
    harmonics : ndarray, shape (n_orders, rmax + 1)
        Reconstructed Legendre components H_l(r).
    intensity : ndarray or None
        The radial yield 4*pi*r**2*H_0(r), or None if order zero was not fitted.
    beta_orders, beta : ndarray or None
        Nonzero orders and their H_l(r)/H_0(r) rows, respectively. Both are
        None without order zero. Where H_0(r) is exactly zero, beta is zero
        by convention, not a measured anisotropy.
    original : ndarray or None
        Read-only detector image before sampling, available after transform.
    sampled_input : ndarray
        Unweighted average of both detector sides on the fitted_input grid,
        before fit-radius selection. Cartesian values beyond rmax are zero.
    fitted_input : ndarray
        Fitted forward projection on the native grid; polar shape is
        (n_theta, rmax + 1), Cartesian uses the right-half rectangle.
    sliced_polar : ndarray or None
        Raw sum of H_l(r) P_l(cos(theta)) at all radii including zero.
        Shape (n_theta, rmax + 1), theta[i] = i*pi/n_theta. Cartesian
        models use 180 angles. None if reconstruction was disabled.
    sliced : ndarray or None
        Inverse central slice of shape image_shape, zero outside rmax,
        or None if reconstruction was disabled.
    sampling : {"polar", "cartesian"}
        Backend used for the result.
    image_shape : tuple of int
        Configured detector shape (rows, columns).
    origin : tuple of float
        Zero-based detector center (row, column).
    rmax : int
        Largest modeled radius, in pixels.
    axis_convention : str
        Identifier of the detector coordinate convention.
    """

    radii: NDArray[np.floating]
    radial_centers: NDArray[np.floating]
    legendre_orders: NDArray[np.int64]
    coefficients: NDArray[np.floating]
    harmonics: NDArray[np.floating]
    intensity: NDArray[np.floating] | None
    beta_orders: NDArray[np.int64] | None
    beta: NDArray[np.floating] | None
    fitted_input: NDArray[np.floating] = field(repr=False)
    sliced: NDArray[np.floating] | None = field(repr=False)
    sampling: str
    image_shape: tuple[int, int]
    origin: tuple[float, float]
    rmax: int
    axis_convention: str
    uncertainty: Uncertainty | None = None
    original: NDArray | None = field(default=None, repr=False, kw_only=True)
    sampled_input: NDArray[np.floating] | None = field(
        default=None, repr=False, kw_only=True
    )
    sliced_polar: NDArray[np.floating] | None = field(
        default=None, repr=False, kw_only=True
    )

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        clone.__setstate__(deepcopy(self.__getstate__(), memo))
        if self._model is not None:
            object.__setattr__(clone, "_model_ref", self._model_ref)
            object.__setattr__(clone, "_rcond", self._rcond)
        return clone

    def adjoint(self, weights: ArrayLike) -> NDArray[np.float64]:
        """Return the read-only detector gradient of sum(weights * harmonics).

        Supply finite real weights of shape (n_orders, rmax + 1). The output
        has image_shape in detector (row, column) order. With variance=False
        keep the original model alive. A pickled result needs stored uncertainty
        for this operation. No Poisson assumption is required.
        """
        if self.uncertainty is not None:
            return self.uncertainty.adjoint(weights)
        model = self._model
        if model is None:
            raise ValueError("adjoint requires the live transform model or uncertainty")
        op = _make_adjoint(
            self,
            model._grid,
            model._row_mask,
            model.factors,
            model.fwhm,
            self._rcond,
            model._cache,
        )
        return op.gradient(weights)

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        if name in ("fitted_input", "sliced", "sliced_polar") and isinstance(
            value, _DeferredImage
        ):
            return value.get()
        return value

    def normalized_combination(
        self, weights: Mapping[int, Real]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return sum(w_l H_l)/H_0 and delta SD by radius, keyed by degree."""
        if self.uncertainty is None:
            raise ValueError("transform requires variance for uncertainty")
        return self.uncertainty.normalized_combination(weights)


def build_result(
    *,
    geometry: DetectorGeometry,
    radial_centers: ArrayLike,
    legendre_orders: Sequence[int] | NDArray[np.integer],
    coefficients: ArrayLike,
    fwhm: Real,
    fitted_input: ArrayLike,
    sampled_input: ArrayLike | None = None,
    sampling: str,
    reconstruct: bool = True,
    dtype: object = np.float64,
    advance: Callable[[int], None] | None = None,
) -> PBasexResult:
    """Reconstruct radial quantities and optionally both inverse slices.

    Parameters
    ----------
    geometry : DetectorGeometry
        Output detector geometry and radius limit.
    radial_centers : array-like
        Nonempty one-dimensional array of Gaussian centers in pixels.
    legendre_orders : sequence of int or ndarray
        Strictly increasing nonnegative orders for coefficient rows.
    coefficients : array-like
        Finite array shaped (n_orders, n_centers).
    fwhm : float
        Positive Gaussian full width at half maximum in pixels.
    sampled_input : array-like or None, optional
        Native samples before weighting. Omit for coefficient-only results.
    fitted_input : array-like
        Finite two-dimensional fitted input on the caller's native grid.
    sampling : {"polar", "cartesian"}
        Native solver backend, recorded in the result.
    reconstruct : bool, optional
        Produce the Cartesian and polar inverse central slices (default True).
    dtype : dtype-like, optional
        Only float64 is supported.
    advance : callable or None, optional
        Callback receiving the number of reconstructed pixels in each block.

    Returns
    -------
    PBasexResult
        The result with order-first radial outputs and read-only arrays.
    """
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
    if isinstance(fitted_input, _DeferredImage):
        resolved_fitted = fitted_input
    else:
        resolved_fitted = np.asarray(fitted_input, dtype=resolved_dtype)
        if resolved_fitted.ndim != 2:
            raise ValueError("fitted_input must be two-dimensional")
        if not np.all(np.isfinite(resolved_fitted)):
            raise ValueError("fitted_input must contain only finite values")

        resolved_fitted = _readonly(resolved_fitted)

    if sampled_input is not None:
        sampled_input = np.asarray(sampled_input, dtype=resolved_dtype)
        if sampled_input.ndim != 2 or not np.all(np.isfinite(sampled_input)):
            raise ValueError("sampled_input must be finite and two-dimensional")
        if (
            not isinstance(resolved_fitted, _DeferredImage)
            and sampled_input.shape != resolved_fitted.shape
        ):
            raise ValueError("sampled_input must match fitted_input shape")
        sampled_input = _readonly(sampled_input)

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

    def make_slice():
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
        return sliced_flat.reshape(geometry.image_shape)

    sliced = sliced_polar = None
    if reconstruct:
        n_theta = 180
        if sampling == "polar":
            if sampled_input is not None:
                n_theta = sampled_input.shape[0]
            elif isinstance(resolved_fitted, _DeferredImage):
                raise ValueError("deferred polar fits require sampled_input")
            else:
                n_theta = resolved_fitted.shape[0]
            if n_theta == 0:
                raise ValueError("polar reconstruction requires at least one angle")

        def make_polar_slice():
            theta = np.arange(n_theta, dtype=resolved_dtype) * (np.pi / n_theta)
            angular = legendre_angular_basis(
                np.cos(theta), orders.tolist(), dtype=resolved_dtype
            )
            return angular.T @ harmonics

        if isinstance(fitted_input, _DeferredImage):
            sliced_polar = _DeferredImage(make_polar_slice)
            sliced = _DeferredImage(make_slice)
        else:
            sliced_polar = _readonly(make_polar_slice())
            sliced = _readonly(make_slice())

    return PBasexResult(
        radii=_readonly(radii),
        radial_centers=_readonly(centers),
        legendre_orders=_readonly(orders),
        coefficients=_readonly(coefficient_values),
        harmonics=_readonly(harmonics),
        intensity=None if intensity is None else _readonly(intensity),
        beta_orders=None if beta_orders is None else _readonly(beta_orders),
        beta=None if beta is None else _readonly(beta),
        sampled_input=sampled_input,
        fitted_input=resolved_fitted,
        sliced=sliced,
        sliced_polar=sliced_polar,
        sampling=sampling,
        image_shape=geometry.image_shape,
        origin=geometry.origin,
        rmax=geometry.rmax,
        axis_convention=_AXIS_CONVENTION,
    )
