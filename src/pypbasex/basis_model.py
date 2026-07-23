"""PBasexBasis — explicit projected-basis lifecycle."""

from __future__ import annotations

import enum
from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from pypbasex.basis import canonicalize_legendre_orders, radial_centers
from pypbasex.errors import PBasexBasisNotPreparedError
from pypbasex.geometry import DetectorGeometry


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def _positive_real(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return resolved


class _BasisState(enum.Enum):
    CONFIGURED = "configured"
    PREPARING = "preparing"
    READY = "ready"


class PBasexBasis:
    """Validated, frozen configuration for one projected pBasex basis.

    The constructor validates and freezes configuration but performs no
    numerical projection.  Call ``prepare()`` to generate the projected
    basis and transition to READY state.

    One basis covers exactly one sampling backend, detector geometry,
    computation dtype, and set of Legendre orders.
    """

    __slots__ = (
        "_initialized",
        "_state",
        "_projected",
        "_grid",
        "dtype",
        "fwhm",
        "geometry",
        "image_shape",
        "legendre_orders",
        "n_theta",
        "projection_cutoff",
        "projection_step",
        "radial_centers",
        "radial_step",
        "sampling",
    )

    def __init__(
        self,
        image_shape: Sequence[int],
        *,
        legendre_orders: Sequence[int] | None = None,
        sampling: str = "polar",
        dtype: object = np.float64,
        fwhm: Real = 2.0,
        radial_step: int = 2,
        n_theta: int = 180,
        projection_step: Real = 0.1,
        projection_cutoff: Real = 10.0,
        origin: Sequence[Real] | None = None,
        rmax: int | None = None,
    ) -> None:
        resolved_dtype = _floating_dtype(dtype)
        if sampling not in ("polar", "cartesian"):
            raise ValueError("sampling must be 'polar' or 'cartesian'")
        if type(n_theta) is not int:
            raise TypeError("n_theta must be a built-in integer")
        if n_theta <= 0:
            raise ValueError("n_theta must be positive")
        if type(radial_step) is not int:
            raise TypeError("radial_step must be a built-in integer")
        if radial_step <= 0:
            raise ValueError("radial_step must be positive")
        resolved_fwhm = _positive_real(fwhm, name="fwhm")
        resolved_projection_step = _positive_real(
            projection_step, name="projection_step"
        )
        resolved_projection_cutoff = _positive_real(
            projection_cutoff, name="projection_cutoff"
        )

        geometry = DetectorGeometry.create(
            image_shape,
            origin=origin,
            rmax=rmax,
        )
        orders = canonicalize_legendre_orders(legendre_orders)
        centers = radial_centers(
            geometry.rmax,
            radial_step=radial_step,
            dtype=resolved_dtype,
        )
        centers.setflags(write=False)

        self.image_shape = geometry.image_shape
        self.geometry = geometry
        self.legendre_orders = orders
        self.radial_centers = centers
        self.sampling = sampling
        self.dtype = resolved_dtype
        self.fwhm = resolved_fwhm
        self.radial_step = radial_step
        self.n_theta = n_theta
        self.projection_step = resolved_projection_step
        self.projection_cutoff = resolved_projection_cutoff
        self._state = _BasisState.CONFIGURED
        self._projected: dict[int, object] | None = None
        self._grid: object | None = None
        self._initialized = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_initialized", False):
            raise AttributeError("PBasexBasis configuration is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_initialized", False):
            raise AttributeError("PBasexBasis configuration is immutable")
        object.__delattr__(self, name)

    def prepare(self) -> PBasexBasis:
        """Generate the projected basis and transition to READY.

        This is a stub — full implementation in Task 3.
        """
        raise NotImplementedError("prepare() not yet implemented")

    def factorize(
        self,
        legendre_orders: Sequence[int] | None = None,
        radial_center_range: tuple[float, float] | None = None,
        fit_radius: tuple[float, float] | None = None,
        weights: NDArray[np.floating] | None = None,
    ) -> object:
        """Factorize the prepared basis into an independent PBasex model.

        This stub raises because the basis is not yet prepared.
        """
        if self._state is not _BasisState.READY:
            raise PBasexBasisNotPreparedError(
                "call prepare() before factorize()"
            )
        raise NotImplementedError("factorize() not yet implemented")

    def save(self, path: str) -> None:
        """Persist the ready basis to *path* as a directory artifact."""
        if self._state is not _BasisState.READY:
            raise PBasexBasisNotPreparedError(
                "call prepare() before save()"
            )
        raise NotImplementedError("save() not yet implemented")

    @classmethod
    def load(cls, path: str) -> PBasexBasis:
        """Load a basis artifact from *path*."""
        raise NotImplementedError("load() not yet implemented")
