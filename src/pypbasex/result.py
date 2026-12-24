"""Immutable pBasex coefficients, radial distributions, and reconstruction."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence, TypeVar, cast, overload

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from pypbasex._progress import ProgressSetting
from pypbasex._result_state import readonly_state
from pypbasex._validation import RealScalar, positive_real
from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex.basis import gaussian_radial_basis, legendre_angular_basis
from pypbasex.geometry import DetectorGeometry
from pypbasex.uncertainty import Uncertainty, _make_adjoint

if TYPE_CHECKING:
    from pypbasex.model import PBasex

_AXIS_CONVENTION = "theta from +y; x=column-cx; y=cy-row"
_RECONSTRUCTION_BASIS_ELEMENTS = 1 << 20


_Scalar = TypeVar("_Scalar", bound=np.generic)


def _readonly(values: NDArray[_Scalar]) -> NDArray[_Scalar]:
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


class _DeferredArray:
    """Memoize a read-only array without retaining the model after evaluation."""

    def __init__(self, build: Callable[[], NDArray[np.float64]]) -> None:
        from threading import Lock

        self.lock = Lock()
        self.build: Callable[[], NDArray[np.float64]] | None = build
        self.value: NDArray[np.float64] | None = None

    def get(self) -> NDArray[np.float64]:
        with self.lock:
            if self.build is not None:
                self.value = _readonly(self.build())
                self.build = None
            return cast(NDArray[np.float64], self.value)


class _FitContext:
    """Keep live model references out of dataclass fields and serialized data."""

    __slots__ = ("_model_ref", "_rcond", "_paired")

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
    intensity : ndarray
        The radial yield 4*pi*r**2*H_0(r), raises ValueError without order zero.
    beta_orders, beta : ndarray
        Fitted orders and H_l(r)/H_0(r), with beta_0 fixed at one. Both raise
        ValueError without order zero. Where H_0(r) is exactly zero, higher beta rows
        are zero by convention, not a measured anisotropy.
    original : ndarray or None
        Read-only detector image before sampling, available after transform.
    sampled_input : ndarray
        Unweighted average of both detector sides on the native grid,
        before fit-radius selection. Cartesian values beyond rmax are zero.
    sliced_polar : ndarray
        Raw sum of H_l(r) P_l(cos(theta)) at all radii including zero.
        Shape (n_theta, rmax + 1), theta[i] = i*pi/n_theta. Cartesian
        models use 180 angles.
    sliced : ndarray
        Inverse central slice of shape image_shape, zero outside rmax.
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

    radii: NDArray[np.float64]
    radial_centers: NDArray[np.float64]
    legendre_orders: NDArray[np.int64]
    coefficients: NDArray[np.float64]
    harmonics: NDArray[np.float64] = field(repr=False)
    _intensity: NDArray[np.float64] | None = field(repr=False)
    _beta_orders: NDArray[np.int64] | None
    _beta: NDArray[np.float64] | None = field(repr=False)
    sliced: NDArray[np.float64] = field(repr=False)
    sampling: str
    image_shape: tuple[int, int]
    origin: tuple[float, float]
    rmax: int
    axis_convention: str
    original: NDArray | None = field(default=None, repr=False, kw_only=True)
    sampled_input: NDArray[np.float64] | None = field(
        default=None, repr=False, kw_only=True
    )
    sliced_polar: NDArray[np.float64] = field(repr=False, kw_only=True)

    @property
    def intensity(self) -> NDArray[np.float64]:
        """Return intensity for fits containing Legendre order zero."""
        value = self._intensity
        if value is None:
            raise ValueError("intensity requires Legendre order zero")
        return value

    @property
    def beta_orders(self) -> NDArray[np.int64]:
        """Return beta_orders for fits containing Legendre order zero."""
        value = self._beta_orders
        if value is None:
            raise ValueError("beta_orders requires Legendre order zero")
        return value

    @property
    def beta(self) -> NDArray[np.float64]:
        """Return beta for fits containing Legendre order zero."""
        value = self._beta
        if value is None:
            raise ValueError("beta requires Legendre order zero")
        return value

    if TYPE_CHECKING:
        # Installed by the slotted dataclass and readonly_state decorators.
        def __getstate__(self) -> list[object]: ...
        def __setstate__(self, state: list[object]) -> None: ...

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        clone.__setstate__(deepcopy(self.__getstate__(), memo))
        if self._model is not None:
            object.__setattr__(clone, "_model_ref", self._model_ref)
            object.__setattr__(clone, "_rcond", self._rcond)
            object.__setattr__(clone, "_paired", getattr(self, "_paired", False))
        return clone

    def compute_uncertainty(
        self, *, block_size: int | np.integer = 1, progress: ProgressSetting = "auto"
    ) -> Uncertainty:
        """Propagate independent Poisson counts in batches of block_size radii.

        Return a separate report with named standard deviation and covariance arrays.
        Retain the model while computing the report.
        """
        if getattr(self, "_paired", False):
            raise ValueError(
                "normalized PECD images require paired_process with both exposure reports"
            )
        model = self._model
        if model is None or self.original is None:
            raise ValueError("uncertainty requires the live transform model and counts")
        return model._propagate(self, self.original, block_size, progress)

    def adjoint(self, weights: ArrayLike) -> NDArray[np.float64]:
        """Return the read-only detector gradient of sum(weights * harmonics).

        Supply finite real weights of shape (n_orders, rmax + 1). The output
        has image_shape in detector (row, column) order. Keep the original model alive.
        No Poisson assumption is required.
        """
        model = self._model
        if model is None:
            raise ValueError("adjoint requires the live transform model")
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
        if name in (
            "harmonics",
            "_intensity",
            "_beta",
            "sliced",
            "sliced_polar",
        ) and isinstance(value, _DeferredArray):
            return value.get()
        return value


def build_result(
    *,
    geometry: DetectorGeometry,
    radial_centers: ArrayLike,
    legendre_orders: Sequence[int] | NDArray[np.integer],
    coefficients: ArrayLike,
    fwhm: RealScalar,
    lazy: bool = True,
    sampled_input: ArrayLike | None = None,
    sampling: str,
    dtype: DTypeLike = np.float64,
    advance: Callable[[int], None] | None = None,
) -> PBasexResult:
    """Reconstruct radial quantities and both inverse slices.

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
    lazy : bool, optional
        Evaluate derived arrays on first access.
    sampling : {"polar", "cartesian"}
        Native solver backend, recorded in the result.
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
    if type(lazy) is not bool:
        raise TypeError("lazy must be a Boolean")
    if sampling not in ("polar", "cartesian"):
        raise ValueError("sampling must be 'polar' or 'cartesian'")
    resolved_dtype = _floating_dtype(dtype)
    fwhm = positive_real(fwhm, name="fwhm")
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

    if sampled_input is not None:
        sampled_input = np.asarray(sampled_input, dtype=resolved_dtype)
        if sampled_input.ndim != 2 or not np.all(np.isfinite(sampled_input)):
            raise ValueError("sampled_input must be finite and two-dimensional")
        if sampling == "polar" and sampled_input.shape[1] != geometry.rmax + 1:
            raise ValueError("sampled_input shape must cover all integer radii")
        sampled_input = _readonly(sampled_input)

    update = advance if advance is not None else lambda completed: None

    radii = np.arange(geometry.rmax + 1, dtype=resolved_dtype)
    coefficient_values = _readonly(coefficient_values)
    centers = _readonly(centers)
    orders = _readonly(orders)

    def make_harmonics():
        return coefficient_values @ gaussian_radial_basis(
            radii, centers, fwhm=fwhm, dtype=resolved_dtype
        )

    harmonics = _DeferredArray(make_harmonics)

    def make_beta():
        h = harmonics.get()
        beta = np.zeros_like(h)
        beta[0] = 1
        np.divide(h[1:], h[0], out=beta[1:], where=h[0] != 0)
        return beta

    intensity = beta_orders = beta = None
    if orders[0] == 0:
        beta_orders = orders
        intensity = _DeferredArray(lambda: 4 * np.pi * radii**2 * harmonics.get()[0])
        beta = _DeferredArray(make_beta)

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

    n_theta = 180
    if sampling == "polar":
        if sampled_input is not None:
            n_theta = sampled_input.shape[0]
        if n_theta == 0:
            raise ValueError("polar reconstruction requires at least one angle")

    def make_polar_slice():
        theta = np.arange(n_theta, dtype=resolved_dtype) * (np.pi / n_theta)
        angular = legendre_angular_basis(
            np.cos(theta), orders.tolist(), dtype=resolved_dtype
        )
        return angular.T @ harmonics.get()

    sliced_polar = _DeferredArray(make_polar_slice)
    sliced = _DeferredArray(make_slice)

    # PBasexResult.__getattribute__ exposes the resolved array in either mode.
    @overload
    def resolve(value: _DeferredArray) -> NDArray[np.float64]: ...

    @overload
    def resolve(value: None) -> None: ...

    def resolve(value: _DeferredArray | None) -> NDArray[np.float64] | None:
        return cast(
            NDArray[np.float64] | None, value if lazy or value is None else value.get()
        )

    return PBasexResult(
        radii=_readonly(radii),
        radial_centers=centers,
        legendre_orders=orders,
        coefficients=coefficient_values,
        harmonics=resolve(harmonics),
        _intensity=resolve(intensity),
        _beta_orders=None if beta_orders is None else _readonly(beta_orders),
        _beta=resolve(beta),
        sampled_input=sampled_input,
        sliced=resolve(sliced),
        sliced_polar=resolve(sliced_polar),
        sampling=sampling,
        image_shape=geometry.image_shape,
        origin=geometry.origin,
        rmax=geometry.rmax,
        axis_convention=_AXIS_CONVENTION,
    )
