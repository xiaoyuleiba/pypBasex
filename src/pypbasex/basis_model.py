"""PBasexBasis — explicit projected-basis lifecycle."""

from __future__ import annotations

import enum
import errno
import hashlib
import json
import os
import shutil
import tempfile
import threading
from concurrent.futures import Future
from numbers import Real
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array, load_npz, save_npz

from pypbasex.basis import canonicalize_legendre_orders, radial_centers
from pypbasex.errors import (
    PBasexArtifactFormatError,
    PBasexArtifactIntegrityError,
    PBasexArtifactVersionError,
    PBasexBasisNotPreparedError,
)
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


def _sha256_hex(file_path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _verify_digests(
    source_dir: Path,
    digests: dict[str, str],
) -> None:
    """Verify every file in *digests* matches its recorded SHA-256 hex digest.

    Raises ``PBasexArtifactIntegrityError`` on the first mismatch or missing
    file, and ``PBasexArtifactFormatError`` if the digest value is malformed.
    """
    for rel_path, expected_hex in digests.items():
        file_path = source_dir / rel_path
        if not file_path.is_file():
            raise PBasexArtifactIntegrityError(
                f"artifact file missing during digest verification: {rel_path}"
            )
        if not isinstance(expected_hex, str) or len(expected_hex) != 64:
            raise PBasexArtifactFormatError(
                f"malformed digest for {rel_path}: {expected_hex!r}"
            )
        actual = _sha256_hex(file_path)
        if actual != expected_hex:
            raise PBasexArtifactIntegrityError(
                f"digest mismatch for {rel_path}: expected {expected_hex}, got {actual}"
            )


def _write_basis_artifact(
    basis: PBasexBasis,
    target_dir: Path,
    *,
    schema_version: int,
) -> None:
    """Write all basis artifact files into *target_dir* (must be empty)."""
    from pypbasex import __version__

    projected = basis._projected
    grid = basis._grid
    assert projected is not None and grid is not None

    target_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}

    # --- radial_centers.npy ---
    centers_path = target_dir / "radial_centers.npy"
    np.save(str(centers_path), basis.radial_centers, allow_pickle=False)
    digests["radial_centers.npy"] = _sha256_hex(centers_path)

    # --- sampling_grid/ ---
    grid_dir = target_dir / "sampling_grid"
    grid_dir.mkdir()

    if isinstance(grid, PolarSamplingGrid):
        for name in ("radii", "theta", "rows", "columns_positive", "columns_negative"):
            fname = f"{name}.npy"
            fpath = grid_dir / fname
            np.save(str(fpath), getattr(grid, name), allow_pickle=False)
            digests[f"sampling_grid/{fname}"] = _sha256_hex(fpath)
    else:
        for name in (
            "rows",
            "columns",
            "reflected_columns",
            "radii",
            "detector_cosine",
            "valid",
        ):
            fname = f"{name}.npy"
            fpath = grid_dir / fname
            np.save(str(fpath), getattr(grid, name), allow_pickle=False)
            digests[f"sampling_grid/{fname}"] = _sha256_hex(fpath)

    # --- projected/ ---
    projected_dir = target_dir / "projected"
    projected_dir.mkdir()
    for order, csr in projected.items():
        fname = f"order_{order}.npz"
        fpath = projected_dir / fname
        save_npz(str(fpath), csr, compressed=True)
        digests[f"projected/{fname}"] = _sha256_hex(fpath)

    # --- metadata.json ---
    metadata: dict[str, object] = {
        "schema_version": schema_version,
        "package_version": __version__,
        "artifact_kind": "basis",
        "sampling": basis.sampling,
        "image_shape": list(basis.image_shape),
        "origin": list(basis.geometry.origin),
        "rmax": basis.geometry.rmax,
        "legendre_orders": [int(o) for o in basis.legendre_orders],
        "radial_centers": basis.radial_centers.tolist(),
        "fwhm": basis.fwhm,
        "radial_step": basis.radial_step,
        "n_theta": basis.n_theta,
        "projection_step": basis.projection_step,
        "projection_cutoff": basis.projection_cutoff,
        "dtype": str(basis.dtype),
        "axis_convention": "theta from +y; x=column-cx; y=cy-row",
        "digests": digests,
    }
    metadata_path = target_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)
        fh.write("\n")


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
        "_loaded_from",
        "_order_locks",
        "_prepare_inflight",
        "_prepare_lock",
        "_projected",
        "_projected_loaded",
        "_grid",
        "_save_lock",
        "_state",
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
        self._projected: dict[int, csr_array] | None = None
        self._projected_loaded: dict[int, csr_array] = {}
        self._grid: PolarSamplingGrid | CartesianSamplingGrid | None = None
        self._prepare_lock = threading.Lock()
        self._prepare_inflight: Future[PBasexBasis] | None = None
        self._save_lock = threading.Lock()
        self._loaded_from: str | None = None
        self._order_locks: dict[int, threading.Lock] = {}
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
        share one active preparation: the first creates an in-flight
        ``Future``, and subsequent callers block on ``future.result()``,
        receiving the identical success or failure.  A fresh call after a
        failed preparation may retry.
        """
        # Fast path: already ready (no lock needed for read).
        if self._state is _BasisState.READY:
            return self

        with self._prepare_lock:
            # Re-check under lock.
            if self._state is _BasisState.READY:
                return self

            if self._prepare_inflight is not None:
                # Another thread is (or was) the leader — wait on its result.
                fut = self._prepare_inflight
                leader = False
            else:
                # This thread is the leader.
                fut = Future()
                self._prepare_inflight = fut
                self._state = _BasisState.PREPARING
                leader = True

        # Waiter: block on the shared future outside the lock.
        if not leader:
            return fut.result()

        # --- Leader: compute everything outside the lock ---
        assert self._state is _BasisState.PREPARING
        projected: dict[int, csr_array]
        grid: PolarSamplingGrid | CartesianSamplingGrid
        try:
            resolved_dtype = self.dtype
            if self.sampling == "polar":
                grid = polar_sampling_grid(
                    self.geometry,
                    n_theta=self.n_theta,
                    dtype=resolved_dtype,
                )
                projected = {}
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
        except BaseException as exc:
            with self._prepare_lock:
                self._state = _BasisState.CONFIGURED
                self._projected = None
                self._grid = None
                self._prepare_inflight = None
                fut.set_exception(exc)
            raise

        # --- Leader: publish success under lock ---
        with self._prepare_lock:
            self._grid = grid
            self._projected = projected
            self._state = _BasisState.READY
            self._prepare_inflight = None
            fut.set_result(self)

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
            raise PBasexBasisNotPreparedError("call prepare() before factorize()")
        # Resolve projected source: in-memory or disk-lazy
        projected_source: dict[int, csr_array]
        if self._projected is not None:
            projected_source = self._projected
        elif self._loaded_from is not None:
            projected_source = self  # type: ignore[assignment]  # __getitem__ via _load_order
        else:
            raise RuntimeError("ready basis missing internal state")

        # Resolve grid: in-memory or reconstruct from loaded metadata
        if self._grid is not None:
            grid = self._grid
        elif self._loaded_from is not None:
            if self.sampling == "polar":
                grid = polar_sampling_grid(
                    self.geometry, n_theta=self.n_theta, dtype=self.dtype
                )
            else:
                grid = cartesian_sampling_grid(self.geometry, dtype=self.dtype)
        else:
            raise RuntimeError("ready basis missing internal state")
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
                if self._loaded_from is not None and order not in (
                    self._projected or {}
                ):
                    csr = self._load_order(order)
                else:
                    csr = projected_source[order]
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
            design_blocks = []
            for order in selected_orders:
                if self._loaded_from is not None and order not in (
                    self._projected or {}
                ):
                    csr = self._load_order(order)
                else:
                    csr = projected_source[order]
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
            # Cartesian: row_selector selects fit_radius rows from valid data
            cart_grid = grid
            assert isinstance(cart_grid, CartesianSamplingGrid)
            if fit_radius is None:
                flat_row_mask = None
            else:
                # Select fit_radius rows from the valid grid points.
                valid_flat = cart_grid.valid.ravel()
                flat_row_mask = row_mask.ravel()[valid_flat]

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

    _SCHEMA_VERSION = 1

    def save(self, path: str) -> None:
        """Persist the ready basis to *path* as a directory artifact.

        Writes atomically: builds in a private temporary sibling, then
        renames once all files, digests, and integrity checks pass.
        """
        if self._state is not _BasisState.READY:
            raise PBasexBasisNotPreparedError("call prepare() before save()")
        if self._projected is None or self._grid is None:
            raise RuntimeError("ready basis missing internal state")

        target = Path(path)
        parent = target.parent
        if not parent.is_dir():
            raise FileNotFoundError(f"parent directory does not exist: {parent}")

        with self._save_lock:
            # Explicitly reject an existing target (spec rule 4).
            if target.exists():
                raise FileExistsError(f"target already exists: {target}")

            # Build in a private temp directory in the same parent so
            # os.rename() is atomic (same filesystem).
            tmp_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{target.name}.tmp.",
                    dir=str(parent),
                )
            )
            try:
                _write_basis_artifact(
                    self,
                    tmp_dir,
                    schema_version=self._SCHEMA_VERSION,
                )
                # Atomic publish.  Observers see either nothing or the
                # complete artifact directory — never an empty directory.
                os.rename(str(tmp_dir), str(target))
            except OSError as e:
                if e.errno in (errno.EEXIST, errno.ENOTEMPTY):
                    if tmp_dir.exists():
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                    raise FileExistsError(f"target already exists: {target}")
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
            except BaseException:
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

    @classmethod
    def load(cls, path: str) -> PBasexBasis:
        """Load a basis artifact from *path*.

        Returns a disk-supported ready basis without immediately
        decompressing projected orders.  Orders are loaded on first
        ``factorize()`` call that selects them.
        """
        source = Path(path)
        if not source.is_dir():
            raise FileNotFoundError(f"basis artifact not found: {path}")

        metadata_path = source / "metadata.json"
        if not metadata_path.is_file():
            raise RuntimeError(f"basis artifact missing metadata.json: {path}")

        with open(metadata_path, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)

        if metadata.get("schema_version") != cls._SCHEMA_VERSION:
            raise PBasexArtifactVersionError(
                f"unsupported schema version {metadata.get('schema_version')}"
            )

        # Validate required metadata fields
        for key in (
            "artifact_kind",
            "sampling",
            "image_shape",
            "legendre_orders",
            "dtype",
        ):
            if key not in metadata:
                raise PBasexArtifactFormatError(f"metadata missing required key: {key}")

        if metadata["artifact_kind"] != "basis":
            raise PBasexArtifactFormatError("artifact_kind is not 'basis'")

        # Verify file digests against metadata
        stored_digests = metadata.get("digests", {})
        _verify_digests(source, stored_digests)

        # Build basis from metadata (reconstruct config without prepare)
        instance = cls.__new__(cls)
        object.__setattr__(instance, "_initialized", False)

        from pypbasex.geometry import DetectorGeometry

        image_shape = tuple(metadata["image_shape"])
        raw_origin = metadata.get("origin")
        origin = tuple(raw_origin) if raw_origin is not None else None
        geometry = DetectorGeometry.create(
            image_shape,
            origin=origin,
            rmax=metadata["rmax"],
        )
        resolved_dtype = _floating_dtype(np.dtype(metadata["dtype"]))
        orders = np.array(metadata["legendre_orders"], dtype=np.int64)
        orders.setflags(write=False)
        centers = np.array(metadata["radial_centers"], dtype=resolved_dtype)
        centers.setflags(write=False)

        object.__setattr__(instance, "image_shape", image_shape)
        object.__setattr__(instance, "geometry", geometry)
        object.__setattr__(instance, "legendre_orders", orders)
        object.__setattr__(instance, "radial_centers", centers)
        object.__setattr__(instance, "sampling", metadata["sampling"])
        object.__setattr__(instance, "dtype", resolved_dtype)
        object.__setattr__(instance, "fwhm", metadata["fwhm"])
        object.__setattr__(instance, "radial_step", metadata["radial_step"])
        object.__setattr__(instance, "n_theta", metadata.get("n_theta", 180))
        object.__setattr__(instance, "projection_step", metadata["projection_step"])
        object.__setattr__(instance, "projection_cutoff", metadata["projection_cutoff"])
        object.__setattr__(instance, "_state", _BasisState.READY)
        object.__setattr__(instance, "_projected", None)
        object.__setattr__(instance, "_projected_loaded", {})
        object.__setattr__(instance, "_grid", None)
        object.__setattr__(instance, "_prepare_lock", threading.Lock())
        object.__setattr__(instance, "_prepare_inflight", None)
        object.__setattr__(instance, "_save_lock", threading.Lock())
        object.__setattr__(instance, "_loaded_from", str(source))
        object.__setattr__(instance, "_order_locks", {})
        object.__setattr__(instance, "_initialized", True)

        return instance

    def _load_order(self, order: int) -> csr_array:
        """Load one projected order from the saved artifact (thread-safe)."""
        if self._loaded_from is None:
            raise RuntimeError("basis was not loaded from disk")

        lock = self._order_locks.setdefault(order, threading.Lock())
        with lock:
            if order in self._projected_loaded:
                return self._projected_loaded[order]

            npz_path = Path(self._loaded_from) / "projected" / f"order_{order}.npz"
            if not npz_path.is_file():
                raise PBasexArtifactIntegrityError(
                    f"projected order file missing: {npz_path}"
                )

            arr = load_npz(str(npz_path))
            self._projected_loaded[order] = arr
            return arr
