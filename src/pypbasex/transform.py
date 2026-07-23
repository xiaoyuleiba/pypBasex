"""Public in-memory pBasex transform orchestration."""

from __future__ import annotations

from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pypbasex.basis import canonicalize_legendre_orders, radial_centers
from pypbasex.geometry import (
    DetectorGeometry,
    PolarSamplingGrid,
    polar_sampling_grid,
)
from pypbasex.projection import project_cartesian_block, project_polar_block
from pypbasex.result import PBasexResult, build_result
from pypbasex.sampling import (
    CartesianSamplingGrid,
    cartesian_sampling_grid,
    sample_cartesian_image,
    sample_polar_image,
)
from pypbasex.solver import (
    SVDFactors,
    assemble_polar_design,
    factorize_weighted,
    solve_weighted,
)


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


def _validated_weights(
    weights: ArrayLike | None,
    *,
    shape: tuple[int, int],
    valid: NDArray[np.bool_] | None,
    dtype: np.dtype[np.float32] | np.dtype[np.float64],
) -> NDArray[np.floating]:
    if weights is None:
        result = np.ones(shape, dtype=dtype)
    else:
        result = np.array(weights, dtype=dtype, copy=True)
        if result.shape != shape:
            raise ValueError(f"weights must have shape {shape}")
    active = result if valid is None else result[valid]
    if not np.all(np.isfinite(active)):
        raise ValueError("active weights must contain only finite values")
    if np.any(active < 0.0):
        raise ValueError("active weights must be nonnegative")
    if not np.any(active > 0.0):
        raise ValueError("active weights must contain at least one positive value")
    if valid is not None:
        result[~valid] = 0.0
    result.setflags(write=False)
    return result


def _freeze_sampling_grid(
    grid: PolarSamplingGrid | CartesianSamplingGrid,
) -> None:
    if isinstance(grid, PolarSamplingGrid):
        arrays = (
            grid.radii,
            grid.theta,
            grid.rows,
            grid.columns_positive,
            grid.columns_negative,
        )
    else:
        arrays = (
            grid.rows,
            grid.columns,
            grid.reflected_columns,
            grid.radii,
            grid.detector_cosine,
            grid.valid,
        )
    for values in arrays:
        values.setflags(write=False)


class PBasex:
    """Reusable immutable in-memory solver for one detector geometry.

    `image_shape` and `origin` use `(row, column)` order. Coordinates are measured
    in pixels with `x = column - cx`, `y = cy - row`, and theta from `+y`.
    Polar weights have shape `(n_theta, rmax + 1)`. Cartesian weights have shape
    `(N, N - ceil(cx))`, with entries outside the valid-radius mask ignored.
    Polar grids with more coefficient columns than independent angular-radial
    constraints return the numerical-rank minimum-norm solution.
    """

    __slots__ = (
        "_grid",
        "_initialized",
        "dtype",
        "factors",
        "fwhm",
        "geometry",
        "legendre_orders",
        "n_theta",
        "projection_cutoff",
        "projection_step",
        "radial_centers",
        "radial_step",
        "sampling",
        "weights",
    )

    def __init__(
        self,
        image_shape: Sequence[int],
        *,
        origin: Sequence[Real] | None = None,
        legendre_orders: Sequence[int] | None = None,
        rmax: int | None = None,
        fwhm: Real = 2.0,
        radial_step: int = 2,
        n_theta: int = 180,
        projection_step: Real = 0.1,
        projection_cutoff: Real = 10.0,
        sampling: str = "polar",
        weights: ArrayLike | None = None,
        dtype: object = np.float64,
    ) -> None:
        """Generate and factor one polar or right-half Cartesian solver."""
        resolved_dtype = _floating_dtype(dtype)
        if type(n_theta) is not int:
            raise TypeError("n_theta must be a built-in integer")
        if n_theta <= 0:
            raise ValueError("n_theta must be positive")
        if sampling not in ("polar", "cartesian"):
            raise ValueError("sampling must be 'polar' or 'cartesian'")
        resolved_fwhm = _positive_real(fwhm, name="fwhm")
        resolved_projection_step = _positive_real(
            projection_step,
            name="projection_step",
        )
        resolved_projection_cutoff = _positive_real(
            projection_cutoff,
            name="projection_cutoff",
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

        grid: PolarSamplingGrid | CartesianSamplingGrid
        if sampling == "polar":
            grid = polar_sampling_grid(
                geometry,
                n_theta=n_theta,
                dtype=resolved_dtype,
            )
            resolved_weights = _validated_weights(
                weights,
                shape=(n_theta, geometry.rmax + 1),
                valid=None,
                dtype=resolved_dtype,
            )
            projected = np.stack(
                [
                    project_polar_block(
                        grid.radii,
                        np.cos(grid.theta),
                        centers,
                        int(order),
                        fwhm=resolved_fwhm,
                        projection_step=resolved_projection_step,
                        projection_cutoff=resolved_projection_cutoff,
                        dtype=resolved_dtype,
                    )
                    for order in orders
                ]
            )
            design = assemble_polar_design(projected, dtype=resolved_dtype)
            solver_weights = resolved_weights.ravel()
        else:
            grid = cartesian_sampling_grid(geometry, dtype=resolved_dtype)
            resolved_weights = _validated_weights(
                weights,
                shape=grid.valid.shape,
                valid=grid.valid,
                dtype=resolved_dtype,
            )
            projected_blocks = [
                project_cartesian_block(
                    grid.radii[grid.valid],
                    grid.detector_cosine[grid.valid],
                    centers,
                    int(order),
                    fwhm=resolved_fwhm,
                    projection_step=resolved_projection_step,
                    projection_cutoff=resolved_projection_cutoff,
                    dtype=resolved_dtype,
                )
                for order in orders
            ]
            design = np.concatenate(projected_blocks, axis=1)
            solver_weights = resolved_weights[grid.valid]

        _freeze_sampling_grid(grid)
        self.geometry = geometry
        self.legendre_orders = orders
        self.radial_centers = centers
        self.fwhm = resolved_fwhm
        self.radial_step = radial_step
        self.n_theta = n_theta
        self.projection_step = resolved_projection_step
        self.projection_cutoff = resolved_projection_cutoff
        self.sampling = sampling
        self.weights = resolved_weights
        self.dtype = resolved_dtype
        self.factors: SVDFactors = factorize_weighted(
            design,
            solver_weights,
            dtype=resolved_dtype,
        )
        self._grid = grid
        self._initialized = True

    def __setattr__(self, name: str, value: object) -> None:
        """Reject configuration replacement after successful construction."""
        if getattr(self, "_initialized", False):
            raise AttributeError("PBasex configuration is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Reject configuration removal after successful construction."""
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
        """Invert one image shaped like the configured `(row, column)` detector.

        `rcond` sets a relative cutoff no lower than the dtype-dependent
        numerical-rank floor. Returned coefficients have shape
        `(n_orders, n_centers)`, and harmonics have shape
        `(n_orders, rmax + 1)`. With `reconstruct=True`, `reconstructed` has the
        configured square image shape and uses theta from detector `+y`.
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


def pbasex_transform(
    image: ArrayLike,
    *,
    origin: Sequence[Real] | None = None,
    legendre_orders: Sequence[int] | None = None,
    rmax: int | None = None,
    fwhm: Real = 2.0,
    radial_step: int = 2,
    n_theta: int = 180,
    projection_step: Real = 0.1,
    projection_cutoff: Real = 10.0,
    sampling: str = "polar",
    weights: ArrayLike | None = None,
    dtype: object = np.float64,
    rcond: Real = 0.0,
    reconstruct: bool = False,
) -> PBasexResult:
    """Invert one square `(row, column)` detector image with an in-memory solver.

    Radii, origins, Gaussian widths, and projection steps are in detector pixels.
    Polar weights use `(theta, radius)` axes. Cartesian weights use the stored
    right-half `(row, column)` rectangle. Odd Legendre signs follow theta measured
    from `+y`, where `x = column - cx` and `y = cy - row`.
    """
    source = np.asarray(image)
    if source.ndim != 2:
        raise ValueError("image must be two-dimensional")
    transform = PBasex(
        source.shape,
        origin=origin,
        legendre_orders=legendre_orders,
        rmax=rmax,
        fwhm=fwhm,
        radial_step=radial_step,
        n_theta=n_theta,
        projection_step=projection_step,
        projection_cutoff=projection_cutoff,
        sampling=sampling,
        weights=weights,
        dtype=dtype,
    )
    return transform.transform(
        source,
        rcond=rcond,
        reconstruct=reconstruct,
    )
