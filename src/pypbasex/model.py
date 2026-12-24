"""PBasex — an already-factorized pBasex model."""

from __future__ import annotations

import os
from _thread import LockType
from pathlib import Path
from typing import Literal, cast
from weakref import ref

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_array

from pypbasex._artifact_io import (
    ModelMetadata,
    atomic_publish,
    freeze_grid_arrays,
    load_angular,
    load_metadata_json,
    sha256_hex,
    strict_load_cartesian_grid,
    strict_load_npy,
    strict_load_polar_grid,
    validate_artifact_metadata,
    validate_canonical_legendre_orders,
    verify_digests,
    write_angular,
    write_cartesian_grid_files,
    write_metadata_json,
    write_polar_grid_files,
)
from pypbasex._progress import (
    ProgressSetting,
    _make_progress_reporter,
    _validate_progress,
)
from pypbasex._validation import RealScalar, validate_n_jobs
from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex.errors import PBasexArtifactFormatError
from pypbasex.forward import (
    _project_fitted_input,
    build_calc_projection,
    build_fitted_input,
)
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid, _FloatCoordinate
from pypbasex.result import PBasexResult, _readonly, build_result
from pypbasex.sampling import (
    CartesianSamplingGrid,
    _sample_cached,
    sample_cartesian_image,
    sample_polar_image,
)
from pypbasex.solver import SVDFactors, solve_weighted, validate_rcond
from pypbasex.uncertainty import Uncertainty, _OperatorCache, pixel_variance, propagate


def _validate_projected_csr_block(
    *,
    order: int,
    block: object,
    full_rows: int,
    n_centers: int,
    dtype: np.dtype[np.float64],
) -> None:
    """Validate one projected CSR block and freeze its data, indices, indptr.

    Used for both in-memory (factorized) and disk-loaded (lazy) model blocks.
    """
    import numpy as np

    if not isinstance(block, csr_array):
        raise PBasexArtifactFormatError(f"projected order {order} must be a csr_array")
    if block.shape != (full_rows, n_centers):
        raise PBasexArtifactFormatError(
            f"projected order {order} has shape {block.shape}, "
            f"expected {(full_rows, n_centers)}"
        )
    if block.dtype != dtype:
        raise PBasexArtifactFormatError(
            f"projected order {order} dtype {block.dtype} != configured {dtype}"
        )
    if not np.all(np.isfinite(block.data)):
        raise PBasexArtifactFormatError(
            f"projected order {order} contains non-finite values"
        )
    if np.any(block.data == 0.0):
        raise PBasexArtifactFormatError(
            f"projected order {order} contains explicit zeros"
        )
    if not block.has_canonical_format:
        raise PBasexArtifactFormatError(f"projected order {order} is not canonical CSR")
    block.data.setflags(write=False)
    block.indices.setflags(write=False)
    block.indptr.setflags(write=False)


class _ConstructionToken:
    """Mark the internal construction path for a PBasex model.

    The constructor tests the identity of the module's singleton instance.
    Callers obtain models through PBasexBasis.factorize() or PBasex.load().
    """

    __slots__ = ()

    def __repr__(self) -> str:
        """Return the fixed diagnostic representation of the construction sentinel."""
        return "<_ConstructionToken>"


_CONSTRUCTION_TOKEN = _ConstructionToken()


class PBasex:
    """Apply a reusable weighted pBasex inversion with fixed detector geometry.

    Obtain an instance via ``PBasexBasis.factorize()`` or ``PBasex.load()``.
    The constructor is not public. A model is immutable after creation.

    Attributes
    ----------
    geometry : DetectorGeometry
        Fixed detector geometry in pixels.
    legendre_orders : ndarray of int64
        Selected Legendre orders, in coefficient row order.
    radial_centers : ndarray
        Selected Gaussian centers, in coefficient column order, in pixels.
    dtype : numpy.dtype
        Computation and storage precision.
    sampling : str
        Polar or Cartesian native solver grid.
    fwhm, projection_step, projection_cutoff : float
        Gaussian width and projection quadrature settings of the basis.
    weights : ndarray
        One-dimensional residual multipliers for the selected solver rows.
    factors : SVDFactors
        Economy SVD factors for the selected, residual-weighted design.
    """

    __slots__ = (
        "__weakref__",
        "_arrays_meta_at_load",
        "_digests_at_load",
        "_cache",
        "_grid",
        "_initialized",
        "_loaded_from",
        "_order_locks",
        "_projected",
        "_row_mask",
        "dtype",
        "factors",
        "fwhm",
        "geometry",
        "legendre_orders",
        "projection_cutoff",
        "projection_step",
        "radial_centers",
        "sampling",
        "weights",
    )

    def __init__(
        self,
        *,
        _token: _ConstructionToken | None = None,
        geometry: DetectorGeometry,
        legendre_orders: NDArray[np.int64],
        radial_centers: NDArray[np.float64],
        fwhm: float,
        sampling: str,
        dtype: np.dtype[np.float64],
        grid: PolarSamplingGrid | CartesianSamplingGrid,
        factors: SVDFactors,
        weights: NDArray[np.float64],
        projection_step: float,
        projection_cutoff: float,
        row_mask: NDArray[np.bool_] | None = None,
        projected: dict[int, csr_array] | None = None,
        loaded_from: str | None = None,
        arrays_meta_at_load: dict[str, dict[str, object]] | None = None,
        digests_at_load: dict[str, str] | None = None,
    ) -> None:
        """Initialize a model from validated geometry, factors and projection data.

        The private construction token is required. The grid and optional row mask
        identify solver rows, and projected blocks can be provided in memory or
        loaded from an artifact on demand. Use factorize() or load() to obtain a model.
        """
        if _token is not _CONSTRUCTION_TOKEN:
            raise TypeError(
                "PBasex must be created via PBasexBasis.factorize() or PBasex.load(), "
                "not constructed directly by user code."
            )
        self.geometry = geometry
        self.legendre_orders = legendre_orders
        self.radial_centers = radial_centers
        self.fwhm = fwhm
        self.sampling = sampling
        self.dtype = dtype
        self.projection_step = projection_step
        self.projection_cutoff = projection_cutoff
        self._cache = _OperatorCache()
        self._grid = grid
        self.factors = factors
        self.weights = weights
        self.weights.setflags(write=False)
        if row_mask is not None:
            row_mask.setflags(write=False)
        self._row_mask = row_mask
        self._projected = projected if projected is not None else {}
        self._loaded_from = loaded_from
        self._arrays_meta_at_load = (
            arrays_meta_at_load if arrays_meta_at_load is not None else {}
        )
        self._digests_at_load = digests_at_load if digests_at_load is not None else {}
        import threading

        self._order_locks: dict[int, LockType] = {
            int(order): threading.Lock() for order in legendre_orders
        }
        self._initialized = True

    def __setattr__(self, name: str, value: object) -> None:
        """Assign an attribute while initialization is in progress.

        Raise AttributeError after construction, when the model is immutable.
        """
        if getattr(self, "_initialized", False):
            raise AttributeError("PBasex configuration is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Delete an attribute while initialization is in progress.

        Raise AttributeError after construction, when the model is immutable.
        """
        if getattr(self, "_initialized", False):
            raise AttributeError("PBasex configuration is immutable")
        object.__delattr__(self, name)

    def transform(
        self,
        image: ArrayLike,
        *,
        rcond: RealScalar = 0.0,
        progress: ProgressSetting = "auto",
    ) -> PBasexResult:
        """Invert a detector image using this model's fixed sampling and weighting.

        Parameters
        ----------
        image : array-like
            Finite two-dimensional detector image matching the configured shape
            (rows, columns). No centering or rotation is estimated here.
        rcond : float, optional
            Finite nonnegative relative singular-value cutoff (default 0.0).
            The effective cutoff is at least machine epsilon for the model
            dtype times the larger dimension of the solver matrix.
        progress : {"auto", True, False}, optional
            Show interactive progress automatically, force it or suppress it.


        Returns
        -------
        PBasexResult
            Fitted coefficients, native samples, radial quantities
            and optional inverse slices. Coefficients and harmonics are
            Legendre-order-first.

        Raises
        ------
        TypeError
            An execution option has the wrong type.
        ValueError
            Image dimensions, shape, values or the cutoff are invalid.

        Examples
        --------
        >>> import numpy as np
        >>> from pypbasex import PBasexBasis
        >>> basis = PBasexBasis((21, 21), n_theta=12).prepare(progress=False)
        >>> model = basis.factorize(progress=False)
        >>> result = model.transform(np.ones((21, 21)), progress=False)
        >>> model.project(result, mode="polared").shape
        (12, 11)
        >>> model.project(result, progress=False).shape
        (21, 21)
        """
        resolved_progress = _validate_progress(progress)
        resolved_rcond = validate_rcond(rcond)
        source = np.asarray(image)
        if source.ndim != 2:
            raise ValueError("image must be two-dimensional")
        if source.shape != self.geometry.image_shape:
            raise ValueError(f"image must have shape {self.geometry.image_shape}")

        reporter = _make_progress_reporter(
            "transform",
            resolved_progress,
            total=1,
        )

        with reporter:
            # --- Sample and solve ---
            # A masked stencil only covers the fit interval. Sample the whole
            # native grid before selecting rows for the weighted solve.
            if self._row_mask is None:
                scatter = self._cache.stencil(self._grid, None, source.shape)
                sampled = _sample_cached(source, scatter)
                if isinstance(self._grid, PolarSamplingGrid):
                    sampled_input = sampled.reshape(self._grid.rows.shape)
                else:
                    sampled_input = np.zeros(self._grid.valid.shape, dtype=self.dtype)
                    sampled_input[self._grid.valid] = sampled
            elif isinstance(self._grid, PolarSamplingGrid):
                sampled_input = sample_polar_image(source, self._grid, dtype=self.dtype)
                sampled = sampled_input.ravel()
            else:
                sampled_input = sample_cartesian_image(
                    source, self._grid, dtype=self.dtype
                )
                sampled_input[~self._grid.valid] = 0.0
                sampled = sampled_input[self._grid.valid]

            if self._row_mask is not None:
                sampled = sampled[self._row_mask]

            coefficient_vector = solve_weighted(
                self.factors,
                sampled,
                rcond=resolved_rcond,
            )
            coefficients = coefficient_vector.reshape(
                self.legendre_orders.size,
                self.radial_centers.size,
            )

            reporter.advance(1)
            result = build_result(
                geometry=self.geometry,
                radial_centers=self.radial_centers,
                legendre_orders=self.legendre_orders,
                coefficients=coefficients,
                fwhm=self.fwhm,
                sampled_input=sampled_input,
                sampling=self.sampling,
                dtype=self.dtype,
            )

        # Preserve the inversion context without materializing deferred images.
        object.__setattr__(result, "original", _readonly(source))
        object.__setattr__(result, "_model_ref", ref(self))
        object.__setattr__(result, "_rcond", resolved_rcond)
        return result

    def _propagate(
        self,
        result: PBasexResult,
        counts: NDArray,
        block: int | np.integer,
        progress: ProgressSetting,
    ) -> Uncertainty:
        if isinstance(block, bool) or not isinstance(block, (int, np.integer)):
            raise TypeError("block_size must be an integer")
        if block < 1:
            raise ValueError("block_size must be positive")
        noise = pixel_variance(cast(NDArray, result.original), counts)
        with _make_progress_reporter(
            "uncertainty", _validate_progress(progress), total=result.radii.size
        ) as reporter:
            return propagate(
                result,
                self._grid,
                self._row_mask,
                self.factors,
                self.fwhm,
                result._rcond,
                noise,
                int(block),
                cache=self._cache,
                advance=reporter.advance,
            )

    def _get_projected_order(self, order: int) -> csr_array:
        """Return the read-only CSR projection block for one Legendre order.

        On the first access to an artifact-backed block, check its digest and array
        metadata under the per-order lock, freeze it and cache it for this model.
        """
        if order in self._projected:
            return self._projected[order]
        if self._loaded_from is None:
            raise RuntimeError(f"projected order {order} is unavailable")

        from scipy.sparse import load_npz

        lock = self._order_locks[order]
        with lock:
            if order in self._projected:
                return self._projected[order]
            rel = f"projected/order_{order}.npz"
            path = Path(self._loaded_from) / rel
            expected = self._digests_at_load[rel]
            actual = sha256_hex(path)
            if actual != expected:
                from pypbasex.errors import PBasexArtifactIntegrityError

                raise PBasexArtifactIntegrityError(
                    f"digest mismatch for {rel} at lazy load: "
                    f"expected {expected}, got {actual}"
                )
            block = load_npz(str(path))
            entry = self._arrays_meta_at_load[rel]
            if list(cast(tuple[int, int], block.shape)) != entry["shape"]:
                raise PBasexArtifactFormatError(
                    f"{rel}: shape {block.shape} does not match arrays metadata"
                )
            if block.dtype.str != entry["dtype"]:
                raise PBasexArtifactFormatError(
                    f"{rel}: dtype {block.dtype.str} does not match arrays metadata"
                )
            if int(block.nnz) != entry["nnz"]:
                raise PBasexArtifactFormatError(
                    f"{rel}: nnz {block.nnz} does not match arrays metadata"
                )
            full_rows = (
                self._grid.theta.size * self._grid.radii.size
                if isinstance(self._grid, PolarSamplingGrid)
                else int(np.count_nonzero(self._grid.valid))
            )
            if self.factors.angular is not None:
                full_rows = self.factors.angular.shape[1] * self._grid.radii.size
            _validate_projected_csr_block(
                order=order,
                block=block,
                full_rows=full_rows,
                n_centers=self.radial_centers.size,
                dtype=self.dtype,
            )
            self._projected[order] = block
            return block

    def _validate_project_result(self, result: object) -> PBasexResult:
        """Return a result whose geometry and coefficient layout match this model.

        Check image shape, origin, rmax, sampling, basis order and centers, and the
        dtype and shape of coefficients and native samples. Raise TypeError for another
        result type and ValueError for incompatible data.
        """
        if not isinstance(result, PBasexResult):
            raise TypeError("result must be a PBasexResult")
        expected_sample_shape = (
            self._grid.valid.shape
            if isinstance(self._grid, CartesianSamplingGrid)
            else (self._grid.theta.size, self._grid.radii.size)
        )
        samples = result.sampled_input
        compatible = (
            result.image_shape == self.geometry.image_shape
            and result.origin == self.geometry.origin
            and result.rmax == self.geometry.rmax
            and result.sampling == self.sampling
            and np.array_equal(result.legendre_orders, self.legendre_orders)
            and np.array_equal(result.radial_centers, self.radial_centers)
            and result.coefficients.shape
            == (self.legendre_orders.size, self.radial_centers.size)
            and result.coefficients.dtype == self.dtype
            and samples is not None
            and samples.dtype == self.dtype
            and samples.shape == expected_sample_shape
        )
        if not compatible:
            raise ValueError("result is incompatible with this PBasex model")
        return result

    def _native_fit(self, result: PBasexResult) -> NDArray[np.float64]:
        """Evaluate unweighted native rows, including radii outside the fit."""
        projected = {
            int(degree): self._get_projected_order(int(degree))
            for degree in self.legendre_orders
        }
        q = self.factors.angular
        if q is not None:
            flat = sum(
                projected[int(degree)] @ c
                for degree, c in zip(
                    self.legendre_orders, result.coefficients, strict=True
                )
            )
            return q @ cast(NDArray[np.float64], flat).reshape(q.shape[1], -1)
        return build_fitted_input(
            grid=self._grid,
            projected=projected,
            legendre_orders=self.legendre_orders,
            coefficients=result.coefficients,
            dtype=self.dtype,
        )

    def project(
        self,
        result: PBasexResult,
        *,
        mode: Literal["cartesian", "polared"] = "cartesian",
        use_fitting: bool = False,
        n_jobs: int | None = None,
        progress: ProgressSetting = "auto",
    ) -> NDArray[np.float64]:
        """Project coefficients or resample the native fit.

        Cartesian output uses detector rows and columns. Polared output has
        shape (n_theta, rmax + 1), angle i*pi/n_theta from +y, radius in px.
        Cartesian models use 180 angles. True selects interpolation from
        native fitted samples. Matching grids reuse the native matrix.
        """
        if type(use_fitting) is not bool:
            raise TypeError("use_fitting must be a bool")
        if mode == "cartesian":
            exact_mirror = (
                isinstance(self._grid, CartesianSamplingGrid)
                and cast(_FloatCoordinate, 2 * self.geometry.origin[1]).is_integer()
            )
            return self._project_detector(
                result, use_fitting or exact_mirror, n_jobs, progress
            )
        if mode != "polared":
            raise ValueError("mode must be 'cartesian' or 'polared'")
        validate_n_jobs(n_jobs)
        self._validate_project_result(result)
        with _make_progress_reporter(
            "project", _validate_progress(progress), total=1
        ) as reporter:
            if isinstance(self._grid, PolarSamplingGrid):
                value = self._native_fit(result)
            else:
                from pypbasex.forward import _polar_from_cartesian

                value = _polar_from_cartesian(
                    self, result, self._native_fit(result) if use_fitting else None
                )
            reporter.advance(1)
        value.setflags(write=False)
        return value

    def _project_detector(
        self,
        result: PBasexResult,
        reuse: bool,
        n_jobs: int | None,
        progress: ProgressSetting,
    ) -> NDArray[np.float64]:
        resolved_progress = _validate_progress(progress)
        resolved_n_jobs = validate_n_jobs(n_jobs)
        resolved_result = self._validate_project_result(result)
        rows, columns = np.indices(
            self.geometry.image_shape, dtype=self.dtype, sparse=True
        )
        radius = np.hypot(
            columns - self.geometry.origin[1],
            self.geometry.origin[0] - rows,
        )
        inside_count = int(np.count_nonzero(radius <= self.geometry.rmax))

        if reuse:
            reporter = _make_progress_reporter(
                "project", resolved_progress, total=inside_count
            )
            with reporter:
                projected = _project_fitted_input(
                    self._grid,
                    self._native_fit(resolved_result),
                    self.legendre_orders,
                    self.geometry,
                    radius,
                    resolved_n_jobs,
                    reporter.advance,
                )
            projected.setflags(write=False)
            return projected

        total = self.legendre_orders.size * inside_count
        reporter = _make_progress_reporter("project", resolved_progress, total=total)
        with reporter:
            projected = build_calc_projection(
                geometry=self.geometry,
                radial_centers=self.radial_centers,
                legendre_orders=self.legendre_orders,
                coefficients=resolved_result.coefficients,
                fwhm=self.fwhm,
                projection_step=self.projection_step,
                projection_cutoff=self.projection_cutoff,
                dtype=self.dtype,
                n_jobs=resolved_n_jobs,
                advance=reporter.advance,
            )
        projected = np.array(projected, dtype=self.dtype, copy=True)
        projected.setflags(write=False)
        return projected

    _SCHEMA_VERSION = 4

    def save(
        self, path: str | os.PathLike[str], *, compression: str = "uncompressed"
    ) -> None:
        """Atomically save a reusable factorized model as a directory artifact.

        Parameters
        ----------
        path : str or path-like
            A new destination path under an existing parent directory.
        compression : {"uncompressed", "compressed"}, optional
            The default stores standalone, memory-mappable NPY factors.
            "compressed" stores one NPZ archive per factor instead.

        Raises
        ------
        ValueError
            The compression setting is not supported.
        FileNotFoundError
            The parent directory does not exist.
        FileExistsError
            The destination already exists, including directories and symlinks.
        """
        if compression not in ("compressed", "uncompressed"):
            raise ValueError("compression must be 'compressed' or 'uncompressed'")

        target = Path(path)
        atomic_publish(
            _write_model_artifact,
            target,
            build_args=(self, compression, self._SCHEMA_VERSION),
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> PBasex:
        """Load a saved factorized model for repeated transforms.

        Parameters
        ----------
        path : str or path-like
            Existing model artifact directory.

        Returns
        -------
        PBasex
            Validated factorized model; no preparation or refactorization needed.
            Uncompressed factor arrays are memory-mappable.

        Raises
        ------
        FileNotFoundError
            The artifact directory is missing.
        PBasexArtifactError
            The saved artifact fails schema, format or integrity checks.
        """

        source = Path(path)
        if not source.is_dir():
            raise FileNotFoundError(f"model artifact not found: {path}")

        raw_metadata = load_metadata_json(source / "metadata.json")
        validate_artifact_metadata(
            raw_metadata,
            expected_kind="model",
            required_keys=(
                "schema_version",
                "artifact_kind",
                "image_shape",
                "legendre_orders",
                "radial_centers",
                "dtype",
                "sampling",
                "rmax",
                "fwhm",
                "projection_step",
                "projection_cutoff",
                "compression",
                "digests",
            ),
            schema_version=(cls._SCHEMA_VERSION, cls._SCHEMA_VERSION + 1),
        )
        metadata = cast(ModelMetadata, raw_metadata)

        # --- Validate metadata field values ---
        _sampling = metadata.get("sampling")
        if _sampling not in ("polar", "cartesian"):
            raise PBasexArtifactFormatError(
                f"invalid sampling {_sampling!r}, expected 'polar' or 'cartesian'"
            )
        _compression = metadata.get("compression")
        if _compression not in ("compressed", "uncompressed"):
            raise PBasexArtifactFormatError(
                f"invalid compression {_compression!r}, expected 'compressed' or 'uncompressed'"
            )

        # --- Validate fwhm before constructing object ---
        from pypbasex._validation import positive_real as _positive_real

        try:
            _fwhm = _positive_real(metadata.get("fwhm"), name="fwhm")
        except (TypeError, ValueError) as exc:
            raise PBasexArtifactFormatError(f"invalid fwhm in metadata: {exc}") from exc

        # --- Validate projection_step and projection_cutoff ---
        try:
            _projection_step = _positive_real(
                metadata.get("projection_step"), name="projection_step"
            )
        except (TypeError, ValueError) as exc:
            raise PBasexArtifactFormatError(
                f"invalid projection_step in metadata: {exc}"
            ) from exc
        try:
            _projection_cutoff = _positive_real(
                metadata.get("projection_cutoff"), name="projection_cutoff"
            )
        except (TypeError, ValueError) as exc:
            raise PBasexArtifactFormatError(
                f"invalid projection_cutoff in metadata: {exc}"
            ) from exc

        # --- Validate digest manifest ---
        stored_digests_raw = metadata.get("digests", {})
        if not isinstance(stored_digests_raw, dict) or len(stored_digests_raw) == 0:
            raise PBasexArtifactFormatError(
                "metadata must contain a nonempty 'digests' object"
            )
        from pypbasex._artifact_io import (
            model_required_files,
            validate_digest_manifest,
        )

        has_row_mask = metadata.get("row_mask") is not None
        expected_orders = validate_canonical_legendre_orders(
            metadata["legendre_orders"]
        ).tolist()
        required_files = model_required_files(
            metadata["sampling"],
            metadata["compression"],
            has_row_mask,
            expected_orders,
        )
        if metadata["schema_version"] == cls._SCHEMA_VERSION + 1:
            required_files.add("angular.npy")
        validate_digest_manifest(stored_digests_raw, required_files)
        verify_digests(source, stored_digests_raw)

        # --- Validate arrays schema ---
        arrays_meta = metadata.get("arrays")
        if not isinstance(arrays_meta, dict):
            raise PBasexArtifactFormatError("metadata must contain an 'arrays' object")
        # Require exact match with required file set
        actual_array_keys = set(arrays_meta.keys())
        if actual_array_keys != required_files:
            missing = required_files - actual_array_keys
            extra = actual_array_keys - required_files
            parts = []
            if missing:
                parts.append(f"missing: {sorted(missing)!r}")
            if extra:
                parts.append(f"extra: {sorted(extra)!r}")
            raise PBasexArtifactFormatError(
                f"arrays manifest mismatch — {', '.join(parts)}"
            )
        # Eagerly validate every entry structure
        for key, entry in arrays_meta.items():
            from pypbasex._artifact_io import _validate_arrays_entry_structure

            _validate_arrays_entry_structure(entry)

        from pypbasex.errors import PBasexArtifactIntegrityError

        resolved_dtype = _floating_dtype(np.dtype(metadata["dtype"]))
        raw_origin = metadata.get("origin")
        origin = tuple(raw_origin) if raw_origin is not None else None
        geometry = DetectorGeometry.create(
            tuple(metadata["image_shape"]),
            origin=origin,
            rmax=metadata["rmax"],
        )
        orders = validate_canonical_legendre_orders(metadata["legendre_orders"])

        # Load radial_centers.npy with strict validation
        centers = strict_load_npy(
            source / "radial_centers.npy",
            arrays_meta=arrays_meta,
            rel_name="radial_centers.npy",
        )

        comp = metadata["compression"]

        def _load_factor(name: str) -> NDArray[np.float64]:
            """Load one named factor or weight file using the saved array metadata.

            Open uncompressed NPY files as read-only memory maps and load compressed
            factors in memory. Raise PBasexArtifactIntegrityError for a missing file.
            """
            fpath = source / name
            if not fpath.is_file():
                raise PBasexArtifactIntegrityError(f"missing factor file: {fpath}")
            mmap = None
            if comp == "uncompressed" and name.endswith(".npy"):
                mmap = "r"
            return strict_load_npy(
                fpath,
                arrays_meta=arrays_meta,
                rel_name=name,
                mmap_mode=mmap,
            )

        u = _load_factor("svd_u.npz" if comp == "compressed" else "svd_u.npy")
        s = _load_factor("svd_s.npz" if comp == "compressed" else "svd_s.npy")
        vh = _load_factor("svd_vh.npz" if comp == "compressed" else "svd_vh.npy")
        w = _load_factor("weights.npy")

        # Validate SVD factor shape consistency: U[m,k], s[k], Vh[k,n], weights[m]
        m_u, k_u = u.shape
        k_s = s.shape[0]
        k_vh, n_vh = vh.shape
        m_w = w.shape[0]
        n_orders = orders.size
        n_centers = centers.shape[0]
        if k_u != k_s or k_vh != k_s:
            raise PBasexArtifactFormatError(
                f"SVD factor shape mismatch: U.shape={u.shape}, s.shape={s.shape}, Vh.shape={vh.shape}"
            )
        if m_u != m_w and "angular.npy" not in arrays_meta:
            raise PBasexArtifactFormatError(
                f"U rows ({m_u}) must match weights length ({m_w})"
            )
        if n_vh != n_orders * n_centers:
            raise PBasexArtifactFormatError(
                f"Vh cols ({n_vh}) must equal n_orders*n_centers ({n_orders}*{n_centers}={n_orders * n_centers})"
            )
        if not np.all(np.isfinite(s)):
            raise PBasexArtifactFormatError("svd_s contains non-finite values")
        if not np.all(np.isfinite(w)):
            raise PBasexArtifactFormatError("weights.npy contains non-finite values")

        sampling = metadata["sampling"]
        grid_dir = source / "sampling_grid"
        if sampling == "polar":
            grid = strict_load_polar_grid(
                grid_dir,
                arrays_meta=arrays_meta,
                rmax=metadata["rmax"],
                dtype=resolved_dtype,
            )
        else:
            grid = strict_load_cartesian_grid(
                grid_dir,
                arrays_meta=arrays_meta,
                image_shape=geometry.image_shape,
                origin_column=geometry.origin[1],
                dtype=resolved_dtype,
            )
        freeze_grid_arrays(grid)
        # Cross-validate coordinates against canonical grid
        from pypbasex._artifact_io import (
            cross_validate_cartesian_coordinates,
            cross_validate_polar_coordinates,
        )

        if sampling == "polar":
            n_theta_grid = cast(PolarSamplingGrid, grid).theta.shape[0]
            cross_validate_polar_coordinates(
                grid,
                geometry,
                n_theta=n_theta_grid,
                dtype=resolved_dtype,
            )
        else:
            cross_validate_cartesian_coordinates(
                grid,
                geometry,
                dtype=resolved_dtype,
            )

        q = load_angular(source, arrays_meta, grid, orders)
        factors = SVDFactors(u=u, s=s, vh=vh, weights=w, angular=q)
        row_mask = None
        if has_row_mask:
            mask_path = source / "row_mask.npy"
            if mask_path.is_file():
                row_mask = strict_load_npy(
                    mask_path,
                    arrays_meta=arrays_meta,
                    rel_name="row_mask.npy",
                )
                if row_mask.dtype != np.bool_:
                    raise PBasexArtifactFormatError(
                        f"row_mask.npy must be bool, got {row_mask.dtype}"
                    )

        # Cross-check centers — count AND values
        exp_centers_list = metadata.get("radial_centers", [])
        exp_centers_count = len(exp_centers_list)
        if centers.shape[0] != exp_centers_count:
            raise PBasexArtifactFormatError(
                f"radial_centers file has {centers.shape[0]} entries "
                f"but metadata has {exp_centers_count}"
            )
        if not np.allclose(
            centers, np.array(exp_centers_list, dtype=resolved_dtype), rtol=0, atol=0
        ):
            raise PBasexArtifactFormatError(
                "radial_centers.npy values do not match metadata radial_centers"
            )
        # Must be within [0, rmax]
        if np.any(centers < 0) or np.any(centers > metadata["rmax"]):
            raise PBasexArtifactFormatError(
                "radial_centers.npy has values outside [0, rmax]"
            )

        return cls._create_validated(
            geometry=geometry,
            legendre_orders=orders,
            radial_centers=centers,
            fwhm=_fwhm,
            sampling=sampling,
            dtype=resolved_dtype,
            grid=grid,
            factors=factors,
            weights=w,
            projection_step=_projection_step,
            projection_cutoff=_projection_cutoff,
            row_mask=row_mask,
            projected={},
            loaded_from=str(source),
            arrays_meta_at_load=arrays_meta,
            digests_at_load=dict(stored_digests_raw),
        )

    @classmethod
    def _create_validated(
        cls,
        *,
        geometry: DetectorGeometry,
        legendre_orders: NDArray[np.int64],
        radial_centers: NDArray[np.float64],
        fwhm: float,
        sampling: str,
        dtype: np.dtype[np.float64],
        grid: PolarSamplingGrid | CartesianSamplingGrid,
        factors: SVDFactors,
        weights: NDArray[np.float64],
        projection_step: float,
        projection_cutoff: float,
        row_mask: NDArray[np.bool_] | None = None,
        projected: dict[int, csr_array] | None = None,
        loaded_from: str | None = None,
        arrays_meta_at_load: dict[str, dict[str, object]] | None = None,
        digests_at_load: dict[str, str] | None = None,
    ) -> PBasex:
        """Create a model after validating its numerical and persistence inputs.

        Check the grid, residual weights, SVD dimensions, dtypes and projected CSR
        blocks against the selected orders, centers and optional fit-row mask.
        Retain artifact metadata and order locks for any lazily loaded blocks.
        """
        from pypbasex._validation import floating_dtype, positive_real

        resolved_dtype = floating_dtype(dtype)
        if sampling not in ("polar", "cartesian"):
            raise ValueError(f"invalid sampling: {sampling!r}")

        # Validate projection_step and projection_cutoff
        positive_real(projection_step, name="projection_step")
        positive_real(projection_cutoff, name="projection_cutoff")

        # Validate all dense arrays have correct dtype
        for arr_name, arr in [
            ("legendre_orders", legendre_orders),
            ("radial_centers", radial_centers),
            ("U", factors.u),
            ("s", factors.s),
            ("Vh", factors.vh),
            ("weights", weights),
        ]:
            if arr.dtype != resolved_dtype and arr_name != "legendre_orders":
                raise PBasexArtifactFormatError(
                    f"{arr_name} dtype {arr.dtype} != configured {resolved_dtype}"
                )
        # legendre_orders must be int64
        if legendre_orders.dtype != np.int64:
            raise PBasexArtifactFormatError(
                f"legendre_orders dtype {legendre_orders.dtype} != int64"
            )
        # Rank checks
        if legendre_orders.ndim != 1:
            raise PBasexArtifactFormatError("legendre_orders must be 1-d")
        if radial_centers.ndim != 1:
            raise PBasexArtifactFormatError("radial_centers must be 1-d")
        if weights.ndim != 1:
            raise PBasexArtifactFormatError("weights must be 1-d")

        n_orders = legendre_orders.size
        n_centers = radial_centers.shape[0]

        # Factor shape consistency
        m_u, k_u = factors.u.shape
        q = factors.angular
        if q is not None:
            if (
                not isinstance(grid, PolarSamplingGrid)
                or q.shape[0] != grid.theta.size
                or m_u % q.shape[1]
            ):
                raise PBasexArtifactFormatError("invalid angular compression")
            m_u = m_u // q.shape[1] * q.shape[0]
        k_s = factors.s.shape[0]
        k_vh, n_vh = factors.vh.shape
        m_w = weights.shape[0]
        if k_u != k_s or k_vh != k_s:
            raise PBasexArtifactFormatError(
                f"SVD factor k mismatch: U k={k_u}, s k={k_s}, Vh k={k_vh}"
            )
        if m_u != m_w:
            raise PBasexArtifactFormatError(
                f"U rows ({m_u}) must match weights length ({m_w})"
            )
        if n_vh != n_orders * n_centers:
            raise PBasexArtifactFormatError(
                f"Vh cols ({n_vh}) != n_orders*n_centers ({n_orders}*{n_centers})"
            )

        # Finiteness
        for name, arr in [
            ("U", factors.u),
            ("s", factors.s),
            ("Vh", factors.vh),
            ("weights", weights),
            ("radial_centers", radial_centers),
            ("factors.weights", factors.weights),
        ]:
            if arr.dtype.kind in ("f", "c") and not np.all(np.isfinite(arr)):
                raise PBasexArtifactFormatError(f"{name} contains non-finite values")

        # Independently validate factors.weights
        if factors.weights.ndim != 1:
            raise PBasexArtifactFormatError("factors.weights must be 1-d")
        if factors.weights.dtype != resolved_dtype:
            raise PBasexArtifactFormatError(
                f"factors.weights dtype {factors.weights.dtype} "
                f"!= configured {resolved_dtype}"
            )
        if factors.weights.shape[0] != m_u:
            raise PBasexArtifactFormatError(
                f"factors.weights length {factors.weights.shape[0]} != m_u ({m_u})"
            )
        if not np.array_equal(factors.weights, weights):
            raise PBasexArtifactFormatError(
                "factors.weights must equal weights parameter"
            )

        # Grid type check (before accessing grid-specific attributes)
        if sampling == "polar" and not isinstance(grid, PolarSamplingGrid):
            raise PBasexArtifactFormatError(
                "sampling='polar' requires PolarSamplingGrid"
            )
        if sampling == "cartesian" and not isinstance(grid, CartesianSamplingGrid):
            raise PBasexArtifactFormatError(
                "sampling='cartesian' requires CartesianSamplingGrid"
            )

        # row_mask validation
        # Determine full sampled row count from grid
        if sampling == "polar":
            full_rows = cast(PolarSamplingGrid, grid).theta.shape[0] * (
                geometry.rmax + 1
            )
        else:
            full_rows = int(np.count_nonzero(cast(CartesianSamplingGrid, grid).valid))
        if row_mask is not None:
            if row_mask.dtype != np.bool_:
                raise PBasexArtifactFormatError(
                    f"row_mask must be bool, got {row_mask.dtype}"
                )
            if row_mask.ndim != 1:
                raise PBasexArtifactFormatError(
                    f"row_mask must be 1-d, got shape {row_mask.shape}"
                )
            if row_mask.size != full_rows:
                raise PBasexArtifactFormatError(
                    f"row_mask size {row_mask.size} != full sampled rows {full_rows}"
                )
            if np.count_nonzero(row_mask) != m_u:
                raise PBasexArtifactFormatError(
                    f"row_mask true count {np.count_nonzero(row_mask)} != m_u ({m_u})"
                )
        elif m_u != full_rows:
            raise PBasexArtifactFormatError(
                f"U rows ({m_u}) != full sampled rows ({full_rows})"
            )

        if q is not None:
            if row_mask is not None:
                mask_by_angle = row_mask.reshape(q.shape[0], -1)
                if not np.all(mask_by_angle == mask_by_angle[:1]):
                    raise PBasexArtifactFormatError("angular QR requires a radial mask")
            weight_by_angle = weights.reshape(q.shape[0], -1)
            if not np.all(weight_by_angle == weight_by_angle[:1]):
                raise PBasexArtifactFormatError("angular QR requires radial weights")

        # Validate canonical grid coordinates
        from pypbasex._artifact_io import (
            cross_validate_cartesian_coordinates,
            cross_validate_polar_coordinates,
        )

        if sampling == "polar":
            n_theta_g = cast(PolarSamplingGrid, grid).theta.shape[0]
            cross_validate_polar_coordinates(
                grid,
                geometry,
                n_theta=n_theta_g,
                dtype=resolved_dtype,
            )
        else:
            cross_validate_cartesian_coordinates(
                grid,
                geometry,
                dtype=resolved_dtype,
            )

        # Freeze grid arrays inside _create_validated
        freeze_grid_arrays(grid)

        # Validate projected CSR blocks using shared validator
        resolved_projected: dict[int, csr_array]
        if loaded_from is None:
            # In-memory model: must have exactly all selected orders
            if projected is None or len(projected) == 0:
                raise PBasexArtifactFormatError(
                    "in-memory model must provide projected CSR blocks"
                )
            if set(projected) != {int(order) for order in legendre_orders}:
                raise PBasexArtifactFormatError(
                    "projected orders must match legendre_orders"
                )
            for order, block in projected.items():
                _validate_projected_csr_block(
                    order=order,
                    block=block,
                    full_rows=full_rows if q is None else q.shape[1] * grid.radii.size,
                    n_centers=n_centers,
                    dtype=resolved_dtype,
                )
            resolved_projected = projected
        elif projected and len(projected) > 0:
            raise PBasexArtifactFormatError(
                "disk-loaded model must start with no decompressed projected orders"
            )
        else:
            resolved_projected = {}

        # Freeze all owned arrays
        legendre_orders.setflags(write=False)
        radial_centers.setflags(write=False)
        weights.setflags(write=False)
        factors.u.setflags(write=False)
        factors.s.setflags(write=False)
        factors.vh.setflags(write=False)
        factors.weights.setflags(write=False)
        if row_mask is not None:
            row_mask.setflags(write=False)

        instance = cls.__new__(cls)
        object.__setattr__(instance, "_initialized", False)
        object.__setattr__(instance, "geometry", geometry)
        object.__setattr__(instance, "legendre_orders", legendre_orders)
        object.__setattr__(instance, "radial_centers", radial_centers)
        object.__setattr__(instance, "fwhm", fwhm)
        object.__setattr__(instance, "sampling", sampling)
        object.__setattr__(instance, "dtype", resolved_dtype)
        object.__setattr__(instance, "projection_step", projection_step)
        object.__setattr__(instance, "projection_cutoff", projection_cutoff)
        object.__setattr__(instance, "_cache", _OperatorCache())
        object.__setattr__(instance, "_grid", grid)
        object.__setattr__(instance, "factors", factors)
        object.__setattr__(instance, "weights", weights)
        object.__setattr__(instance, "_row_mask", row_mask)
        object.__setattr__(instance, "_projected", resolved_projected)
        object.__setattr__(instance, "_loaded_from", loaded_from)
        object.__setattr__(
            instance,
            "_arrays_meta_at_load",
            arrays_meta_at_load if arrays_meta_at_load is not None else {},
        )
        object.__setattr__(
            instance,
            "_digests_at_load",
            digests_at_load if digests_at_load is not None else {},
        )
        import threading

        object.__setattr__(
            instance,
            "_order_locks",
            {int(order): threading.Lock() for order in legendre_orders},
        )
        object.__setattr__(instance, "_initialized", True)
        return instance


def _write_model_artifact(
    target_dir: Path,
    model: PBasex,
    compression: str,
    schema_version: int,
) -> None:
    """Write a self-contained model into an empty staging directory.

    Store the radial centers, native grid, weights, optional row mask, projected
    CSR blocks and SVD factors. Compress the factors when requested and write
    schema metadata with array descriptors and SHA-256 digests.
    """
    from pypbasex import __version__

    target_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}

    def _write_and_digest(fname: str, arr: NDArray[np.generic]) -> None:
        """Save an uncompressed NPY array relative to the staging directory.

        Add its SHA-256 digest to the manifest after writing finishes.
        """
        fpath = target_dir / fname
        np.save(str(fpath), arr, allow_pickle=False)
        digests[fname] = sha256_hex(fpath)

    _write_and_digest("radial_centers.npy", model.radial_centers)
    _write_and_digest("weights.npy", model.weights)

    if compression == "compressed":
        for name, arr in [
            ("svd_u", model.factors.u),
            ("svd_s", model.factors.s),
            ("svd_vh", model.factors.vh),
        ]:
            fpath = target_dir / f"{name}.npz"
            np.savez_compressed(str(fpath), data=arr)
            digests[f"{name}.npz"] = sha256_hex(fpath)
    else:
        _write_and_digest("svd_u.npy", model.factors.u)
        _write_and_digest("svd_s.npy", model.factors.s)
        _write_and_digest("svd_vh.npy", model.factors.vh)

    # sampling_grid/
    grid_dir = target_dir / "sampling_grid"
    grid_dir.mkdir()
    grid = model._grid
    if isinstance(grid, PolarSamplingGrid):
        write_polar_grid_files(grid_dir, grid, digests)
    else:
        write_cartesian_grid_files(grid_dir, grid, digests)

    # row_mask
    if model._row_mask is not None:
        _write_and_digest("row_mask.npy", model._row_mask)

    # projected/
    projected_dir = target_dir / "projected"
    projected_dir.mkdir()
    for order in model.legendre_orders:
        order_int = int(order)
        block = model._get_projected_order(order_int)
        rel = f"projected/order_{order_int}.npz"
        from scipy.sparse import save_npz

        fpath = target_dir / rel
        save_npz(str(fpath), block, compressed=True)
        digests[rel] = sha256_hex(fpath)

    from pypbasex._artifact_io import _build_arrays_entry

    arrays: dict[str, object] = {}
    write_angular(target_dir, model.factors.angular, digests, arrays)
    arrays["radial_centers.npy"] = _build_arrays_entry("vector", model.radial_centers)
    arrays["weights.npy"] = _build_arrays_entry("vector", model.weights)
    if isinstance(grid, PolarSamplingGrid):
        for name in ("radii", "theta", "rows", "columns_positive", "columns_negative"):
            rel = f"sampling_grid/{name}.npy"
            arrays[rel] = _build_arrays_entry(
                "matrix" if getattr(grid, name).ndim == 2 else "vector",
                getattr(grid, name),
            )
    else:
        for name in (
            "rows",
            "columns",
            "reflected_columns",
            "radii",
            "detector_cosine",
            "valid",
        ):
            rel = f"sampling_grid/{name}.npy"
            arr = getattr(grid, name)
            arrays[rel] = _build_arrays_entry(
                "matrix" if arr.ndim == 2 else "vector",
                arr,
                finite=(name != "valid"),
            )

    if compression == "compressed":
        arrays["svd_u.npz"] = _build_arrays_entry("matrix", model.factors.u)
        arrays["svd_s.npz"] = _build_arrays_entry("vector", model.factors.s)
        arrays["svd_vh.npz"] = _build_arrays_entry("matrix", model.factors.vh)
    else:
        arrays["svd_u.npy"] = _build_arrays_entry("matrix", model.factors.u)
        arrays["svd_s.npy"] = _build_arrays_entry("vector", model.factors.s)
        arrays["svd_vh.npy"] = _build_arrays_entry("matrix", model.factors.vh)
    if model._row_mask is not None:
        arrays["row_mask.npy"] = _build_arrays_entry(
            "vector",
            model._row_mask,
            finite=True,
        )
    for order in model.legendre_orders:
        order_int = int(order)
        block = model._get_projected_order(order_int)
        rel = f"projected/order_{order_int}.npz"
        arrays[rel] = {
            "layout": "csr",
            "shape": list(cast(tuple[int, int], block.shape)),
            "dtype": block.dtype.str,
            "finite": True,
            "nnz": int(block.nnz),
        }

    metadata: dict[str, object] = {
        "schema_version": schema_version + int(model.factors.angular is not None),
        "package_version": __version__,
        "artifact_kind": "model",
        "sampling": model.sampling,
        "image_shape": list(model.geometry.image_shape),
        "origin": list(model.geometry.origin),
        "rmax": model.geometry.rmax,
        "legendre_orders": [int(o) for o in model.legendre_orders],
        "radial_centers": model.radial_centers.tolist(),
        "fwhm": model.fwhm,
        "projection_step": model.projection_step,
        "projection_cutoff": model.projection_cutoff,
        "dtype": str(model.dtype),
        "compression": compression,
        "digests": digests,
        "arrays": arrays,
    }
    if model._row_mask is not None:
        metadata["row_mask"] = True

    write_metadata_json(target_dir / "metadata.json", metadata)
