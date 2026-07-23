"""PBasexBasis — explicit projected-basis lifecycle."""

from __future__ import annotations

import enum
import threading
from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array

from pypbasex.basis import canonicalize_legendre_orders, radial_centers
from pypbasex.errors import PBasexBasisNotPreparedError
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid, polar_sampling_grid
from pypbasex.model import PBasex
from pypbasex.projection import project_cartesian_block, project_polar_block
from pypbasex.sampling import CartesianSamplingGrid, cartesian_sampling_grid
from pypbasex.solver import factorize_weighted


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


def _make_weights(
    weights: NDArray[np.floating] | None,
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
    return result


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
        "_prepare_lock",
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
        self._grid: PolarSamplingGrid | CartesianSamplingGrid | None = None
        self._prepare_lock = threading.Lock()
        self._initialized = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_initialized", False) and not name.startswith("_"):
            raise AttributeError("PBasexBasis configuration is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_initialized", False) and not name.startswith("_"):
            raise AttributeError("PBasexBasis configuration is immutable")
        object.__delattr__(self, name)

    def prepare(self) -> PBasexBasis:
        """Generate the projected basis and transition to READY.

        Idempotent — a ready basis returns immediately.  Concurrent callers
        share one active preparation via double-checked locking.  A failed
        preparation discards partial state and returns the basis to
        CONFIGURED.
        """
        if self._state is _BasisState.READY:
            return self

        with self._prepare_lock:
            if self._state is _BasisState.READY:
                return self
            self._state = _BasisState.PREPARING

            try:
                resolved_dtype = self.dtype
                if self.sampling == "polar":
                    grid = polar_sampling_grid(
                        self.geometry,
                        n_theta=self.n_theta,
                        dtype=resolved_dtype,
                    )
                    projected: dict[int, csr_array] = {}
                    for order in self.legendre_orders:
                        order_int = int(order)
                        dense = project_polar_block(
                            grid.radii,
                            np.cos(grid.theta),
                            self.radial_centers,
                            order_int,
                            fwhm=self.fwhm,
                            projection_step=self.projection_step,
                            projection_cutoff=self.projection_cutoff,
                            dtype=resolved_dtype,
                        )
                        n_theta, n_radius, n_centers = dense.shape
                        dense_2d = dense.reshape(n_theta * n_radius, n_centers)
                        projected[order_int] = csr_array(dense_2d)
                else:
                    grid = cartesian_sampling_grid(
                        self.geometry,
                        dtype=resolved_dtype,
                    )
                    projected = {}
                    for order in self.legendre_orders:
                        order_int = int(order)
                        dense = project_cartesian_block(
                            grid.radii[grid.valid],
                            grid.detector_cosine[grid.valid],
                            self.radial_centers,
                            order_int,
                            fwhm=self.fwhm,
                            projection_step=self.projection_step,
                            projection_cutoff=self.projection_cutoff,
                            dtype=resolved_dtype,
                        )
                        projected[order_int] = csr_array(dense)

                self._grid = grid
                self._projected = projected
                self._state = _BasisState.READY
            except BaseException:
                self._state = _BasisState.CONFIGURED
                self._projected = None
                self._grid = None
                raise

        return self

    def factorize(
        self,
        legendre_orders: Sequence[int] | None = None,
        radial_center_range: tuple[float, float] | None = None,
        fit_radius: tuple[float, float] | None = None,
        weights: NDArray[np.floating] | None = None,
    ) -> PBasex:
        """Factorize the prepared basis into an independent ``PBasex`` model.

        Parameters
        ----------
        legendre_orders:
            Subset of the basis orders, or ``None`` for all.
        radial_center_range:
            Closed physical-pixel interval *(R_min, R_max)* for radial
            center columns, or ``None`` for all.
        fit_radius:
            Closed physical-pixel interval *(r_min, r_max)* for detector
            solver rows, or ``None`` for all.
        weights:
            Full-grid residual weights validated before masking, or
            ``None`` for uniform ones.
        """
        if self._state is not _BasisState.READY:
            raise PBasexBasisNotPreparedError(
                "call prepare() before factorize()"
            )
        if self._projected is None or self._grid is None:
            raise RuntimeError("ready basis missing internal state")

        grid = self._grid
        resolved_dtype = self.dtype

        # --- resolve selected orders ---
        if legendre_orders is None:
            selected_orders = list(self.legendre_orders)
        else:
            canonical = canonicalize_legendre_orders(legendre_orders)
            for o in canonical:
                if o not in self.legendre_orders:
                    raise ValueError(
                        f"legendre_orders {o} not in basis orders "
                        f"{list(self.legendre_orders)}"
                    )
            selected_orders = [int(o) for o in canonical]

        # --- resolve center column mask ---
        if radial_center_range is None:
            center_mask = np.ones(self.radial_centers.size, dtype=bool)
            selected_centers = np.array(self.radial_centers, copy=True)
        else:
            r_min, r_max = radial_center_range
            center_mask = (self.radial_centers >= r_min) & (
                self.radial_centers <= r_max
            )
            if not np.any(center_mask):
                raise ValueError(
                    f"radial_center_range ({r_min}, {r_max}) selects no centers; "
                    f"available range is [{self.radial_centers[0]}, "
                    f"{self.radial_centers[-1]}]"
                )
            selected_centers = self.radial_centers[center_mask]

        # --- resolve solver row mask ---
        if isinstance(grid, PolarSamplingGrid):
            full_shape = (self.n_theta, self.geometry.rmax + 1)
            radii_2d = np.broadcast_to(
                grid.radii[np.newaxis, :], (self.n_theta, grid.radii.size)
            )
            if fit_radius is None:
                row_mask_2d = np.ones(full_shape, dtype=bool)
            else:
                r_min, r_max = fit_radius
                row_mask_2d = (radii_2d >= r_min) & (radii_2d <= r_max)
            solver_weights_2d = _make_weights(
                weights, shape=full_shape, valid=None, dtype=resolved_dtype
            )
            solver_weights = solver_weights_2d[row_mask_2d]
            if solver_weights.size == 0 or not np.any(solver_weights > 0):
                raise ValueError(
                    "selection must retain at least one positive-weight solver row"
                )
            # Build design matrix: slice each CSR block by rows and columns
            design_blocks = []
            for order in selected_orders:
                csr = self._projected[order]
                sub = csr[row_mask_2d.ravel(), :][:, center_mask]
                design_blocks.append(sub.toarray().astype(resolved_dtype, copy=False))
            design = np.concatenate(design_blocks, axis=1)  # type: ignore[call-overload]
        else:
            # Cartesian
            cart_grid = grid
            assert isinstance(cart_grid, CartesianSamplingGrid)
            if fit_radius is None:
                row_mask = cart_grid.valid
            else:
                r_min, r_max = fit_radius
                row_mask = (
                    cart_grid.valid
                    & (cart_grid.radii >= r_min)
                    & (cart_grid.radii <= r_max)
                )
            solver_weights_2d = _make_weights(
                weights,
                shape=cart_grid.valid.shape,
                valid=cart_grid.valid,
                dtype=resolved_dtype,
            )
            solver_weights = solver_weights_2d[row_mask]
            if solver_weights.size == 0 or not np.any(solver_weights > 0):
                raise ValueError(
                    "selection must retain at least one positive-weight solver row"
                )
            n_valid = int(np.count_nonzero(cart_grid.valid))
            design_blocks = []
            for order in selected_orders:
                csr = self._projected[order]
                # CSR block has n_valid rows; we need to map row_mask to CSR rows
                valid_indices = np.flatnonzero(cart_grid.valid.ravel())
                row_selector = row_mask.ravel()[cart_grid.valid.ravel()]
                sub = csr[row_selector, :][:, center_mask]
                design_blocks.append(sub.toarray().astype(resolved_dtype, copy=False))
            design = np.concatenate(design_blocks, axis=1)  # type: ignore[call-overload]

        if design.shape[0] == 0 or design.shape[1] == 0:
            raise ValueError(
                "selection must retain at least one solver row and one basis column"
            )

        factors = factorize_weighted(design, solver_weights, dtype=resolved_dtype)

        # Build row mask for transform-time data selection
        if isinstance(grid, PolarSamplingGrid):
            flat_row_mask: NDArray[np.bool_] | None = (
                None if fit_radius is None else row_mask_2d.ravel()
            )
        else:
            flat_row_mask = None  # Cartesian: valid + fit_radius already baked into CSR

        selected_order_array = np.array(selected_orders, dtype=np.int64)
        selected_order_array.setflags(write=False)
        selected_centers.setflags(write=False)

        return PBasex(
            geometry=self.geometry,
            legendre_orders=selected_order_array,
            radial_centers=selected_centers,
            fwhm=self.fwhm,
            sampling=self.sampling,
            dtype=resolved_dtype,
            grid=grid,
            factors=factors,
            weights=solver_weights,
            row_mask=flat_row_mask,
        )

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
