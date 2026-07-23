"""PBasex — an already-factorized pBasex model."""

from __future__ import annotations

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pypbasex.basis import gaussian_radial_basis
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid
from pypbasex.result import PBasexResult, build_result
from pypbasex.sampling import CartesianSamplingGrid, sample_cartesian_image, sample_polar_image
from pypbasex.solver import SVDFactors, solve_weighted


class PBasex:
    """Immutable factorized pBasex model, ready to transform images.

    Users do not construct ``PBasex`` directly.  It is created by
    ``PBasexBasis.factorize()`` or ``PBasex.load(path)``.
    """

    __slots__ = (
        "_grid",
        "_initialized",
        "_row_mask",
        "dtype",
        "factors",
        "fwhm",
        "geometry",
        "legendre_orders",
        "radial_centers",
        "sampling",
        "weights",
    )

    def __init__(
        self,
        *,
        geometry: DetectorGeometry,
        legendre_orders: NDArray[np.integer],
        radial_centers: NDArray[np.floating],
        fwhm: float,
        sampling: str,
        dtype: np.dtype[np.float32] | np.dtype[np.float64],
        grid: PolarSamplingGrid | CartesianSamplingGrid,
        factors: SVDFactors,
        weights: NDArray[np.floating],
        row_mask: NDArray[np.bool_] | None = None,
    ) -> None:
        self.geometry = geometry
        self.legendre_orders = legendre_orders
        self.radial_centers = radial_centers
        self.fwhm = fwhm
        self.sampling = sampling
        self.dtype = dtype
        self._grid = grid
        self.factors = factors
        self.weights = weights
        self._row_mask: NDArray[np.bool_] | None = row_mask
        self._initialized = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_initialized", False):
            raise AttributeError("PBasex configuration is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_initialized", False):
            raise AttributeError("PBasex configuration is immutable")
        object.__delattr__(self, name)

    def transform(
        self,
        image: ArrayLike,
        *,
        rcond: Real = 0.0,
        reconstruct: bool = False,
    ) -> PBasexResult:
        """Invert one image shaped like the configured detector.

        ``rcond`` sets a relative cutoff no lower than the dtype-dependent
        numerical-rank floor.  Returned coefficients have shape
        ``(n_orders, n_centers)`` and harmonics have shape
        ``(n_orders, rmax + 1)``.
        """
        if type(reconstruct) is not bool:
            raise TypeError("reconstruct must be a Boolean")
        source = np.asarray(image)
        if source.ndim != 2:
            raise ValueError("image must be two-dimensional")
        if source.shape != self.geometry.image_shape:
            raise ValueError(f"image must have shape {self.geometry.image_shape}")

        if self.sampling == "polar":
            if not isinstance(self._grid, PolarSamplingGrid):
                raise RuntimeError("polar transform has an inconsistent grid")
            sampled = sample_polar_image(
                source,
                self._grid,
                dtype=self.dtype,
            ).ravel()
        else:
            if not isinstance(self._grid, CartesianSamplingGrid):
                raise RuntimeError("Cartesian transform has an inconsistent grid")
            sampled_rectangle = sample_cartesian_image(
                source,
                self._grid,
                dtype=self.dtype,
            )
            sampled = sampled_rectangle[self._grid.valid]

        if self._row_mask is not None:
            sampled = sampled[self._row_mask]

        coefficient_vector = solve_weighted(
            self.factors,
            sampled,
            rcond=rcond,
        )
        coefficients = coefficient_vector.reshape(
            self.legendre_orders.size,
            self.radial_centers.size,
        )
        return build_result(
            geometry=self.geometry,
            radial_centers=self.radial_centers,
            legendre_orders=self.legendre_orders,
            coefficients=coefficients,
            fwhm=self.fwhm,
            reconstruct=reconstruct,
            dtype=self.dtype,
        )

    def save(self, path: str, *, compression: str = "compressed") -> None:
        """Persist the model to *path* as a directory artifact."""
        raise NotImplementedError("save() not yet implemented")

    @classmethod
    def load(cls, path: str) -> PBasex:
        """Load a model artifact from *path*."""
        raise NotImplementedError("load() not yet implemented")
