"""PBasexBasis — explicit projected-basis lifecycle."""

from __future__ import annotations

import enum
import os
import shutil
import threading
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Literal, Protocol, Sequence, cast

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.sparse import csr_array, load_npz, save_npz

from pypbasex._artifact_io import (
    BasisMetadata,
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
from pypbasex._validation import (
    finite_real as _finite_real,
)
from pypbasex._validation import (
    floating_dtype as _floating_dtype,
)
from pypbasex._validation import (
    positive_real as _positive_real,
)
from pypbasex.basis import canonicalize_legendre_orders, radial_centers
from pypbasex.errors import (
    PBasexArtifactFormatError,
    PBasexArtifactIntegrityError,
    PBasexBasisNotPreparedError,
)
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid, polar_sampling_grid
from pypbasex.model import PBasex
from pypbasex.projection import (
    _moment_coefficients,
    _polar_moments,
    project_cartesian_block,
    project_polar_block,
)
from pypbasex.sampling import CartesianSamplingGrid, cartesian_sampling_grid
from pypbasex.solver import SVDFactors, factorize_weighted

if TYPE_CHECKING:
    from joblib import Parallel


class _ParallelFactory(Protocol):
    """Joblib accepts integer batch sizes in addition to its string default."""

    def __call__(self, *, n_jobs: int, return_as: str, batch_size: int) -> Parallel: ...


def _write_basis_artifact(
    target_dir: Path,
    basis: "PBasexBasis",
    schema_version: int,
) -> None:
    """Write a prepared in-memory basis into an empty staging directory.

    Serialize grid arrays, radial centers and one projected CSR block per
    Legendre order. Write metadata with the supplied schema version, array
    descriptors and SHA-256 digests for all payload files.
    """
    from pypbasex import __version__

    projected = basis._projected
    grid = basis._grid
    assert projected is not None and grid is not None
    target_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}

    # --- radial_centers.npy ---
    centers_path = target_dir / "radial_centers.npy"
    np.save(str(centers_path), basis.radial_centers, allow_pickle=False)
    digests["radial_centers.npy"] = sha256_hex(centers_path)

    # --- sampling_grid/ ---
    grid_dir = target_dir / "sampling_grid"
    grid_dir.mkdir()
    if isinstance(grid, PolarSamplingGrid):
        write_polar_grid_files(grid_dir, grid, digests)
    else:
        write_cartesian_grid_files(grid_dir, grid, digests)

    # --- projected/ ---
    projected_dir = target_dir / "projected"
    projected_dir.mkdir()
    for order, csr in projected.items():
        fname = f"order_{order}.npz"
        fpath = projected_dir / fname
        save_npz(str(fpath), csr, compressed=True)
        digests[f"projected/{fname}"] = sha256_hex(fpath)

    # --- metadata.json ---
    from pypbasex._artifact_io import _build_arrays_entry

    arrays: dict[str, object] = {}
    write_angular(target_dir, basis._angular, digests, arrays)
    arrays["radial_centers.npy"] = _build_arrays_entry("vector", basis.radial_centers)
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
    for order, csr in projected.items():
        rel = f"projected/order_{order}.npz"
        arrays[rel] = {
            "layout": "csr",
            "shape": list(cast(tuple[int, int], csr.shape)),
            "dtype": csr.dtype.str,
            "finite": True,
            "nnz": int(csr.nnz),
        }

    metadata: dict[str, object] = {
        "schema_version": schema_version + int(basis._angular is not None),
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
        "arrays": arrays,
    }
    write_metadata_json(target_dir / "metadata.json", metadata)


def _write_basis_artifact_from_disk(
    target_dir: Path,
    basis: "PBasexBasis",
    schema_version: int,
) -> None:
    """Write a disk-loaded basis artifact without eager _projected population.

    Copies each required projected order file from the source artifact,
    validates shape/dtype/finiteness after load, then writes metadata.
    """
    from pypbasex import __version__
    from pypbasex._artifact_io import (
        _build_arrays_entry,
    )

    loaded_from = basis._loaded_from
    assert loaded_from is not None
    grid = basis._grid
    assert grid is not None

    target_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    arrays: dict[str, object] = {}
    write_angular(target_dir, basis._angular, digests, arrays)

    # Write radial_centers.npy from in-memory validated array
    centers_path = target_dir / "radial_centers.npy"
    np.save(str(centers_path), basis.radial_centers, allow_pickle=False)
    digests["radial_centers.npy"] = sha256_hex(centers_path)
    arrays["radial_centers.npy"] = _build_arrays_entry("vector", basis.radial_centers)

    # Write sampling_grid/ from in-memory validated arrays
    grid_dir = target_dir / "sampling_grid"
    grid_dir.mkdir()
    if isinstance(grid, PolarSamplingGrid):
        write_polar_grid_files(grid_dir, grid, digests)
        for name in ("radii", "theta", "rows", "columns_positive", "columns_negative"):
            rel = f"sampling_grid/{name}.npy"
            arrays[rel] = _build_arrays_entry(
                "matrix" if getattr(grid, name).ndim == 2 else "vector",
                getattr(grid, name),
            )
    else:
        write_cartesian_grid_files(grid_dir, grid, digests)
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

    # Copy and validate each projected order
    projected_dir = target_dir / "projected"
    projected_dir.mkdir()
    for order in basis.legendre_orders:
        order_int = int(order)
        rel = f"projected/order_{order_int}.npz"
        src_path = Path(loaded_from) / rel
        dst_path = projected_dir / f"order_{order_int}.npz"
        expected_digest = basis._digests_at_load.get(rel)
        actual_digest = sha256_hex(src_path)
        if expected_digest is None or actual_digest != expected_digest:
            raise PBasexArtifactIntegrityError(
                f"digest mismatch for {rel} before republication"
            )
        shutil.copy2(str(src_path), str(dst_path))
        digests[rel] = sha256_hex(dst_path)
        csr = load_npz(str(dst_path))
        basis._validate_order_array(order_int, csr)
        arrays[rel] = {
            "layout": "csr",
            "shape": list(cast(tuple[int, int], csr.shape)),
            "dtype": csr.dtype.str,
            "finite": True,
            "nnz": int(csr.nnz),
        }

    metadata: dict[str, object] = {
        "schema_version": schema_version + int(basis._angular is not None),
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
        "arrays": arrays,
    }
    write_metadata_json(target_dir / "metadata.json", metadata)


_PARALLEL_TASKS_PER_WORKER = 4
_PARALLEL_MAX_CENTERS_PER_TASK = 64


def _effective_n_jobs(n_jobs: int) -> int:
    """Return the effective number of workers using ``joblib.effective_n_jobs``.

    The serial path returns directly without importing joblib. Negative values
    follow joblib semantics.
    """
    if n_jobs == 1:
        return 1
    from joblib import effective_n_jobs

    return effective_n_jobs(n_jobs)


def _radial_work_prefix(stop: int) -> int:
    """Estimate cumulative quadrature work before center index ``stop``.

    Use the sum of squared one-based indices in the prefix as a scheduling
    weight. A zero-length prefix costs zero.
    """
    return stop * (stop + 1) * (2 * stop + 1) // 6


def _cost_balanced_center_ranges(
    n_centers: int,
    preferred_task_count: int,
) -> list[tuple[int, int]]:
    """Split ``n_centers`` into adjacent half-open index ranges.

    Choose the interior boundaries nearest equally spaced cumulative work
    targets for ``preferred_task_count`` nonempty partitions. Subdivide oversized
    partitions to respect the maximum columns per worker task.
    """
    total_cost = _radial_work_prefix(n_centers)
    boundaries = [0]
    for task_index in range(1, preferred_task_count):
        minimum = boundaries[-1] + 1
        maximum = n_centers - (preferred_task_count - task_index)
        target = task_index * total_cost

        lower = minimum
        upper = maximum
        while lower < upper:
            middle = (lower + upper) // 2
            if preferred_task_count * _radial_work_prefix(middle) < target:
                lower = middle + 1
            else:
                upper = middle

        candidates = {lower, max(minimum, lower - 1)}
        boundary = min(
            candidates,
            key=lambda candidate: (
                abs(preferred_task_count * _radial_work_prefix(candidate) - target),
                candidate,
            ),
        )
        boundaries.append(boundary)
    boundaries.append(n_centers)

    return [
        (chunk_start, min(chunk_start + _PARALLEL_MAX_CENTERS_PER_TASK, stop))
        for start, stop in zip(boundaries, boundaries[1:], strict=False)
        for chunk_start in range(start, stop, _PARALLEL_MAX_CENTERS_PER_TASK)
    ]


def _build_parallel_tasks(
    legendre_orders: NDArray[np.integer] | Sequence[int],
    n_centers: int,
    n_jobs: int,
) -> list[tuple[int, int, int]]:
    """Build global ``(order, col_start, col_stop)`` task descriptors.

    Each descriptor owns the half-open radial-center column range
    ``[col_start, col_stop)`` for one Legendre order. The ranges cover every
    center exactly once per order. Boundaries balance the radial work estimate
    ``sum((center_index + 1) ** 2)`` and keep every range at most 64 centers.
    Tasks are ordered by decreasing estimated work, then increasing order and
    ``col_start``.
    """
    n_workers = _effective_n_jobs(n_jobs)
    preferred_task_count = min(
        n_centers,
        max(
            _PARALLEL_TASKS_PER_WORKER * n_workers,
            (n_centers + _PARALLEL_MAX_CENTERS_PER_TASK - 1)
            // _PARALLEL_MAX_CENTERS_PER_TASK,
        ),
    )
    ranges = _cost_balanced_center_ranges(n_centers, preferred_task_count)
    tasks = [
        (int(order), start, stop) for order in legendre_orders for start, stop in ranges
    ]
    return sorted(
        tasks,
        key=lambda task: (
            -(_radial_work_prefix(task[2]) - _radial_work_prefix(task[1])),
            task[0],
            task[1],
        ),
    )


def _polar_interpolation_tasks(
    legendre_orders: NDArray[np.integer] | Sequence[int],
    n_centers: int,
    n_jobs: int,
) -> list[tuple[int, int, int]]:
    """Reuse serial quadrature blocks across the global low-order polar queue.

    Keep the 64-center blocks when they supply at least two tasks per worker
    across all orders. Otherwise split by radial cost to limit idle workers.
    Each order interpolates from order // 2 + 1 angular quadratures.
    """
    workers = _effective_n_jobs(n_jobs)
    count = len(legendre_orders)
    target = min(n_centers, (2 * workers + count - 1) // count)
    width = _PARALLEL_MAX_CENTERS_PER_TASK
    if (n_centers + width - 1) // width >= target:
        ranges = [
            (start, min(start + width, n_centers))
            for start in range(0, n_centers, width)
        ]
    else:
        ranges = _cost_balanced_center_ranges(n_centers, target)

    def priority(task: tuple[int, int, int]) -> tuple[int, int, int]:
        order, start, stop = task
        cost = _radial_work_prefix(stop) - _radial_work_prefix(start)
        return (-(order // 2 + 1) * cost, order, start)

    return sorted(
        (
            (int(order), start, stop)
            for order in legendre_orders
            for start, stop in ranges
        ),
        key=priority,
    )


def _parallel_worker(
    *,
    task_order: int,
    col_start: int,
    col_stop: int,
    fpath: str,
    sampling: str,
    grid: PolarSamplingGrid | CartesianSamplingGrid,
    centers: NDArray[np.float64],
    fwhm: float,
    projection_step: float,
    projection_cutoff: float,
    dtype: DTypeLike,
) -> int:
    """Joblib worker: compute projection columns [col_start:col_stop) for one order.

    Writes the result into the preallocated memmap at *fpath*.
    Returns the completed column count.
    """
    import numpy as np

    from pypbasex._validation import floating_dtype as _floating_dtype
    from pypbasex.geometry import PolarSamplingGrid
    from pypbasex.projection import project_cartesian_block, project_polar_block
    from pypbasex.sampling import CartesianSamplingGrid

    resolved_dtype = _floating_dtype(dtype)
    center_subset = centers[col_start:col_stop]

    if sampling == "polar":
        assert isinstance(grid, PolarSamplingGrid)
        dense = project_polar_block(
            grid.radii,
            np.cos(grid.theta),
            center_subset,
            task_order,
            fwhm=fwhm,
            projection_step=projection_step,
            projection_cutoff=projection_cutoff,
            dtype=resolved_dtype,
        )
        n_theta, n_radius, _ = dense.shape
        dense_2d = dense.reshape(n_theta * n_radius, col_stop - col_start)
    else:
        assert isinstance(grid, CartesianSamplingGrid)
        dense = project_cartesian_block(
            grid.radii[grid.valid],
            grid.detector_cosine[grid.valid],
            center_subset,
            task_order,
            fwhm=fwhm,
            projection_step=projection_step,
            projection_cutoff=projection_cutoff,
            dtype=resolved_dtype,
        )
        dense_2d = dense  # already (n_valid, n_centers_subset)

    # Open memmap and write into the assigned column slice
    arr = np.lib.format.open_memmap(fpath, mode="r+", dtype=resolved_dtype)
    arr[:, col_start:col_stop] = dense_2d
    arr.flush()
    return col_stop - col_start


def expand_block(block: csr_array, q: NDArray) -> csr_array:
    """Expand a compressed block for legacy artifacts or angle-dependent weights."""
    return csr_array(
        (q @ block.toarray().reshape(q.shape[1], -1)).reshape(
            -1, cast(tuple[int, int], block.shape)[1]
        )
    )


def _polar_moment_csr(
    order: int, radial: dict[int, NDArray[np.float64]], cosine: NDArray[np.float64]
) -> csr_array:
    """Expand shifted radial moments in angle-major CSR row order."""
    coefficients = _moment_coefficients(order, cosine)
    # Higher powers cannot extend the support of the lowest moment.
    lowest = radial[order % 2]
    rows, cols = np.nonzero(lowest)
    shape = (cosine.size * lowest.shape[0], lowest.shape[1])
    size = cosine.size * cols.size
    index_dtype = np.int32 if max(size, *shape) <= np.iinfo(np.int32).max else np.int64
    indices = np.tile(cols.astype(index_dtype), cosine.size)
    indptr = np.empty(shape[0] + 1, dtype=index_dtype)
    indptr[0] = 0
    counts = np.bincount(rows, minlength=lowest.shape[0])
    np.cumsum(np.tile(counts, cosine.size), out=indptr[1:])
    values = np.stack([radial[n][rows, cols] for n in range(order % 2, order + 1, 2)])
    data = np.einsum("na,nk->ak", coefficients, values)
    block = csr_array((data.ravel(), indices, indptr), shape=shape)
    block.eliminate_zeros()
    return block


def _make_weights(
    weights: ArrayLike | None,
    *,
    shape: tuple[int, int],
    valid: NDArray[np.bool_] | None,
    dtype: np.dtype[np.float64],
) -> NDArray[np.float64]:
    """Construct a validated weight array in native grid order.

    Create unit weights when ``weights`` is None, otherwise copy a finite,
    nonnegative array of ``shape`` in the chosen dtype. With a Cartesian
    ``valid`` mask, zero entries outside it. Require a positive active weight.
    """
    if weights is None:
        result = np.ones(shape, dtype=dtype)
    else:
        result = np.array(weights, dtype=dtype, copy=True)
        if result.shape != shape:
            raise ValueError(f"weights must have shape {shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError("weights must contain only finite values")
    if np.any(result < 0.0):
        raise ValueError("weights must be nonnegative")
    active = result if valid is None else result[valid]
    if not np.any(active > 0.0):
        raise ValueError("active weights must contain at least one positive value")
    if valid is not None:
        result[~valid] = 0.0
    return result


class _BasisState(enum.Enum):
    """Represent the lifecycle state of a reusable projected basis.

    CONFIGURED holds validated geometry. PREPARING owns an in-flight projection.
    READY exposes usable projected blocks, including lazily loaded artifacts.
    """

    CONFIGURED = "configured"
    PREPARING = "preparing"
    READY = "ready"


class PBasexBasis:
    """Configure and prepare a projected pBasex basis for one detector geometry.

    Construction validates and freezes the configuration without performing
    numerical projection. Call ``prepare()`` before ``factorize()`` or ``save()``.
    One prepared basis can produce multiple independent models.

    Attributes
    ----------
    geometry : DetectorGeometry
        Detector shape, origin and inscribed fit radius, in pixels.
    image_shape : tuple of int
        Square detector shape in array order (rows, columns).
    legendre_orders : ndarray of int64
        Sorted, distinct Legendre orders used to prepare basis blocks.
    radial_centers : ndarray
        Read-only Gaussian centers, in pixels, including 0 and rmax.
    sampling : str
        Polar or Cartesian solver backend.
    dtype : numpy.dtype
        Precision used for projection and stored arrays.
    fwhm, projection_step, projection_cutoff : float
        Validated Gaussian and line-of-sight settings from the constructor.
    radial_step, n_theta : int
        Radial center spacing and polar angular sample count.
    """

    __slots__ = (
        "_arrays_meta_at_load",
        "_digests_at_load",
        "_initialized",
        "_loaded_from",
        "_order_locks",
        "_prepare_inflight",
        "_prepare_lock",
        "_angular",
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
        dtype: DTypeLike = np.float64,
        fwhm: RealScalar = 2.0,
        radial_step: int = 2,
        n_theta: int = 180,
        projection_step: RealScalar = 0.1,
        projection_cutoff: RealScalar = 10.0,
        origin: Sequence[RealScalar] | None = None,
        rmax: int | None = None,
    ) -> None:
        """Validate geometry and basis settings without computing the projection.

        Parameters
        ----------
        image_shape : sequence of int
            Positive square detector dimensions in array order (rows, columns).
        legendre_orders : sequence of int or None, optional
            Nonempty sequence of nonnegative built-in integers. Orders are
            sorted and deduplicated; None selects 0 and 2.
        sampling : {"polar", "cartesian"}, optional
            Native solver grid. Both backends fold left and right detector sides,
            not the forward and backward halves along the symmetry axis.
        dtype : dtype-like, optional
            Computation dtype. Only float64 is supported.
        fwhm : float, optional
            Gaussian radial full width at half maximum in pixels (default 2.0).
        radial_step : int, optional
            Positive center spacing in pixels (default 2). The final center is
            rmax, even when the regular grid would not include it.
        n_theta : int, optional
            Number of angular samples for polar sampling (default 180), over
            [0, pi) from physical detector +y. Unused by Cartesian sampling.
        projection_step : float, optional
            Positive line-of-sight quadrature step in pixels (default 0.1).
        projection_cutoff : float, optional
            Positive Gaussian exponent magnitude for the outer truncation
            radius (default 10.0), not a distance in pixels.
        origin : sequence of float or None, optional
            Subpixel detector origin as zero-based (row, column). None uses the
            geometric center.
        rmax : int or None, optional
            Nonnegative radial limit in pixels. None uses the floor of the
            shortest distance from the origin to a detector edge.

        Raises
        ------
        TypeError
            An integer or real parameter has the wrong type or dtype is unsupported.
        ValueError
            The geometry, sampling backend, orders or numerical bounds are invalid.

        Examples
        --------
        >>> from pypbasex import PBasexBasis
        >>> basis = PBasexBasis((21, 21), legendre_orders=[0, 2], n_theta=12)
        >>> basis = basis.prepare(progress=False)
        >>> model = basis.factorize(progress=False)
        >>> model.geometry.origin
        (10.0, 10.0)
        """
        resolved_dtype = _floating_dtype(dtype)
        if sampling not in ("polar", "cartesian"):
            raise ValueError("sampling must be 'polar' or 'cartesian'")
        # --- validate other params ---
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
        self._angular: NDArray[np.float64] | None = None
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
        """Set an attribute during construction or update private runtime state.

        Raise AttributeError for public attribute assignment after initialization.
        """
        if getattr(self, "_initialized", False) and not name.startswith("_"):
            raise AttributeError("PBasexBasis configuration is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Delete an attribute during construction or clear private runtime state.

        Raise AttributeError for public attribute deletion after initialization.
        """
        if getattr(self, "_initialized", False) and not name.startswith("_"):
            raise AttributeError("PBasexBasis configuration is immutable")
        object.__delattr__(self, name)

    def _prepare_polar_moments(
        self, n_jobs: int, advance: Callable[[int], None], compressed: bool = False
    ) -> tuple[dict[int, csr_array], PolarSamplingGrid]:
        """Share radial moments across orders and expand only supported CSR entries."""
        grid = polar_sampling_grid(
            self.geometry, n_theta=self.n_theta, dtype=self.dtype
        )
        orders = tuple(map(int, self.legendre_orders))
        powers = tuple(sorted({n for order in orders for n in range(order, -1, -2)}))
        count = self.radial_centers.size
        moments = np.empty((len(powers), grid.radii.size, count))

        centers = self.radial_centers
        width, step, cutoff = self.fwhm, self.projection_step, self.projection_cutoff

        def integrate(start: int, stop: int) -> tuple[int, int, NDArray[np.float64]]:
            return (
                start,
                stop,
                _polar_moments(
                    grid.radii, centers[start:stop], powers, width, step, cutoff
                ),
            )

        if n_jobs == 1:
            chunk = _PARALLEL_MAX_CENTERS_PER_TASK
            for start in range(0, count, chunk):
                _, stop, block = integrate(start, min(start + chunk, count))
                moments[:, :, start:stop] = block
                advance((stop - start) * len(orders))
        else:
            from joblib import Parallel, delayed, parallel_config

            ranges = _cost_balanced_center_ranges(
                count, min(count, 2 * _effective_n_jobs(n_jobs))
            )
            with parallel_config(backend="loky", inner_max_num_threads=1):
                with cast(_ParallelFactory, Parallel)(
                    n_jobs=n_jobs, return_as="generator_unordered", batch_size=1
                ) as parallel:
                    for start, stop, block in cast(
                        Iterable[tuple[int, int, NDArray[np.float64]]],
                        parallel(delayed(integrate)(a, b) for a, b in ranges),
                    ):
                        moments[:, :, start:stop] = block
                        advance((stop - start) * len(orders))

        cosine = np.cos(grid.theta)
        radial = dict(zip(powers, moments, strict=True))
        if compressed:
            # Include every lower power of the same parity even for sparse orders.
            q, _ = np.linalg.qr(cosine[:, None] ** np.asarray(powers))
            q.setflags(write=False)
            blocks = {}
            for order in orders:
                angular = q.T @ np.stack(_moment_coefficients(order, cosine), axis=1)
                values = np.stack(
                    [radial[j].ravel() for j in range(order % 2, order + 1, 2)]
                )
                blocks[order] = csr_array((angular @ values).reshape(-1, count))
            self._angular = q
            return blocks, grid
        return {
            order: _polar_moment_csr(order, radial, cosine) for order in orders
        }, grid

    def _prepare_serial(
        self,
        *,
        on_columns_completed: Callable[[int], None],
    ) -> tuple[dict[int, csr_array], PolarSamplingGrid | CartesianSamplingGrid]:
        """Generate all projected Legendre blocks in the current process.

        Return the native grid and its per-order CSR blocks as (blocks, grid).
        Rows follow angle-major polar flattening or the valid Cartesian mask,
        and columns follow radial-center order. Report each completed column chunk.
        """
        resolved_dtype = self.dtype
        if self.sampling == "polar":
            grid = polar_sampling_grid(
                self.geometry,
                n_theta=self.n_theta,
                dtype=resolved_dtype,
            )
            projected: dict[int, csr_array] = {}
            n_centers = self.radial_centers.size
            for order in self.legendre_orders:
                order_int = int(order)
                n_rows = self.n_theta * (self.geometry.rmax + 1)
                dense_2d = np.empty((n_rows, n_centers), dtype=resolved_dtype)
                for start in range(0, n_centers, 64):
                    stop = min(start + 64, n_centers)
                    dense_chunk = project_polar_block(
                        grid.radii,
                        np.cos(grid.theta),
                        self.radial_centers[start:stop],
                        order_int,
                        fwhm=self.fwhm,
                        projection_step=self.projection_step,
                        projection_cutoff=self.projection_cutoff,
                        dtype=resolved_dtype,
                    )
                    n_theta, n_radius, _ = dense_chunk.shape
                    dense_2d[:, start:stop] = dense_chunk.reshape(n_rows, stop - start)
                    on_columns_completed(stop - start)
                projected[order_int] = csr_array(dense_2d)
            return projected, grid
        else:
            grid = cartesian_sampling_grid(
                self.geometry,
                dtype=resolved_dtype,
            )
            projected = {}
            n_centers = self.radial_centers.size
            n_rows = int(np.count_nonzero(grid.valid))
            for order in self.legendre_orders:
                order_int = int(order)
                dense_2d = np.empty((n_rows, n_centers), dtype=resolved_dtype)
                for start in range(0, n_centers, 64):
                    stop = min(start + 64, n_centers)
                    dense_chunk = project_cartesian_block(
                        grid.radii[grid.valid],
                        grid.detector_cosine[grid.valid],
                        self.radial_centers[start:stop],
                        order_int,
                        fwhm=self.fwhm,
                        projection_step=self.projection_step,
                        projection_cutoff=self.projection_cutoff,
                        dtype=resolved_dtype,
                    )
                    dense_2d[:, start:stop] = dense_chunk
                    on_columns_completed(stop - start)
                projected[order_int] = csr_array(dense_2d)
            return projected, grid

    def _prepare_parallel(
        self,
        *,
        n_jobs: int,
        accelerated: bool = False,
        on_columns_completed: Callable[[int], None],
    ) -> tuple[dict[int, csr_array], PolarSamplingGrid | CartesianSamplingGrid]:
        """Generate projected basis using joblib parallel workers.

        All Legendre orders are dispatched through one global queue of
        disjoint center-column tasks.  Each worker writes exclusively owned
        columns into a preallocated per-order memmap.  The coordinator
        converts finished memmaps to CSR in canonical Legendre order and
        cleans up.
        """
        import tempfile

        resolved_dtype = self.dtype
        n_centers = len(self.radial_centers)

        # Build grid once (same for all workers)
        if self.sampling == "polar":
            grid: PolarSamplingGrid | CartesianSamplingGrid = polar_sampling_grid(
                self.geometry,
                n_theta=self.n_theta,
                dtype=resolved_dtype,
            )
            n_rows = self.n_theta * (self.geometry.rmax + 1)
        else:
            grid = cartesian_sampling_grid(
                self.geometry,
                dtype=resolved_dtype,
            )
            n_rows = int(np.count_nonzero(grid.valid))

        tmp_dir = tempfile.mkdtemp(prefix=".pbasex_parallel.")
        try:
            from joblib import Parallel, delayed, parallel_config

            # Create one memmap per Legendre order before any worker starts.
            order_paths: dict[int, str] = {}
            for order in self.legendre_orders:
                order_int = int(order)
                fpath = os.path.join(tmp_dir, f"block_order_{order_int}.npy")
                arr = np.lib.format.open_memmap(
                    fpath,
                    mode="w+",
                    dtype=resolved_dtype,
                    shape=(n_rows, n_centers),
                )
                arr.flush()
                del arr
                order_paths[order_int] = fpath

            # Build one global task list spanning all Legendre orders.
            build_tasks = (
                _polar_interpolation_tasks if accelerated else _build_parallel_tasks
            )
            tasks = build_tasks(
                self.legendre_orders,
                n_centers,
                n_jobs,
            )

            projected: dict[int, csr_array] = {}
            with parallel_config(backend="loky", inner_max_num_threads=1):
                with cast(_ParallelFactory, Parallel)(
                    n_jobs=n_jobs,
                    return_as="generator_unordered",
                    batch_size=1,
                ) as parallel:
                    completed_chunks = parallel(
                        delayed(_parallel_worker)(
                            task_order=task_order,
                            col_start=start,
                            col_stop=stop,
                            fpath=order_paths[task_order],
                            sampling=self.sampling,
                            grid=grid,
                            centers=self.radial_centers,
                            fwhm=self.fwhm,
                            projection_step=self.projection_step,
                            projection_cutoff=self.projection_cutoff,
                            dtype=resolved_dtype,
                        )
                        for task_order, start, stop in tasks
                    )
                    # Consume the unordered generator immediately so each
                    # finished task advances progress before the queue ends.
                    for completed in cast(Iterable[int], completed_chunks):
                        on_columns_completed(completed)

            # Assemble CSR arrays in canonical Legendre order.
            for order in self.legendre_orders:
                order_int = int(order)
                fpath = order_paths[order_int]
                dense = np.load(fpath, mmap_mode="r", allow_pickle=False)
                try:
                    projected[order_int] = csr_array(np.asarray(dense))
                finally:
                    mmap_handle = getattr(dense, "_mmap", None)
                    if mmap_handle is not None:
                        mmap_handle.close()
                    del dense
                os.unlink(fpath)
        finally:
            # Clean up private temp directory
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)

        return projected, grid

    def prepare(
        self,
        *,
        n_jobs: int | None = None,
        acceleration: bool = True,
        compressed: bool | Literal["auto"] = "auto",
        progress: ProgressSetting = "auto",
    ) -> PBasexBasis:
        """Compute the projected basis and return this instance in the ready state.

        Parameters
        ----------
        n_jobs : int or None, optional
            None and 1 run serially. Other nonzero built-in integers use
            Joblib worker semantics, including negative values.
        compressed : {"auto", True, False}, optional
            On first preparation, "auto" uses angular QR compression for
            accelerated polar sampling with at least 16 angles and orders
            through four. True requires those conditions. False keeps native
            rows. Angle-dependent weights expand to native rows. Saving preserves QR.
        acceleration : bool, optional
            By default, optimize float64 polar preparation for at least 16 angles
            and orders 0 through 4. Multiple orders share shifted radial
            moments. Other configurations use the standard implementation.
            Floating-point rounding may differ. This option does not set n_jobs.
        progress : {"auto", True, False}, optional
            Auto displays progress for interactive output. True forces progress
            output and False suppresses it.

        Returns
        -------
        PBasexBasis
            The same instance, now ready to factorize or save.

        Notes
        -----
        Calling this method on a ready basis validates settings and returns
        without recomputing. Concurrent calls share one preparation with the
        leader's execution settings. A failed preparation can be retried.
        """
        if type(acceleration) is not bool:
            raise TypeError("acceleration must be a bool")
        accelerated = (
            acceleration
            and self.sampling == "polar"
            and self.n_theta >= 16
            and int(self.legendre_orders[-1]) <= 4
        )
        if isinstance(compressed, str) and compressed == "auto":
            compressed = accelerated
        elif type(compressed) is not bool:
            raise TypeError("compressed must be a bool or 'auto'")
        if compressed and not accelerated:
            raise ValueError(
                "compressed preparation requires accelerated polar sampling, "
                "n_theta >= 16 and orders <= 4"
            )
        resolved_progress = _validate_progress(progress)
        resolved_n_jobs = validate_n_jobs(n_jobs)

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
        reporter = _make_progress_reporter(
            "prepare",
            resolved_progress,
            total=self.legendre_orders.size * self.radial_centers.size,
        )
        try:
            with reporter:
                if compressed:
                    projected, grid = self._prepare_polar_moments(
                        resolved_n_jobs, reporter.advance, True
                    )
                elif accelerated and self.legendre_orders.size > 1:
                    projected, grid = self._prepare_polar_moments(
                        resolved_n_jobs, reporter.advance
                    )
                elif resolved_n_jobs == 1:
                    projected, grid = self._prepare_serial(
                        on_columns_completed=reporter.advance,
                    )
                else:
                    projected, grid = self._prepare_parallel(
                        n_jobs=resolved_n_jobs,
                        accelerated=accelerated,
                        on_columns_completed=reporter.advance,
                    )
        except BaseException as exc:
            with self._prepare_lock:
                self._angular = None
                self._state = _BasisState.CONFIGURED
                self._projected = None
                self._grid = None
                self._prepare_inflight = None
                fut.set_exception(exc)
            raise

        # --- Leader: freeze all arrays, then publish success under lock ---
        for csr in projected.values():
            csr.data.setflags(write=False)
            csr.indices.setflags(write=False)
            csr.indptr.setflags(write=False)
        freeze_grid_arrays(grid)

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
        weights: ArrayLike | None = None,
        *,
        progress: ProgressSetting = "auto",
    ) -> PBasex:
        """Build an independent reusable model from a ready projected basis.

        Parameters
        ----------
        legendre_orders : sequence of int or None, optional
            Subset of the prepared basis orders, or None to include all orders.
        radial_center_range : tuple of float or None, optional
            Closed interval in pixels selecting Gaussian basis columns by center
            radius. None selects all available centers.
        fit_radius : tuple of float or None, optional
            Closed interval in pixels selecting valid detector solver rows by
            radius. None retains the entire valid grid.
        weights : ndarray or None, optional
            Finite nonnegative residual multipliers on the full native grid
            before masking: (n_theta, rmax + 1) in polar mode, or the right-half
            Cartesian rectangle shape. None gives unit weights on valid
            positions. At least one retained row must have positive weight.
        progress : {"auto", True, False}, optional
            Show interactive progress automatically, force it or suppress it.

        Returns
        -------
        PBasex
            Factorized model for repeated inversion with fixed geometry and weights.

        Raises
        ------
        PBasexBasisNotPreparedError
            The basis is not ready.
        ValueError
            The selection, weights, or their shapes are invalid.

        Notes
        -----
        The objective uses squared weighted residuals, so a weight of zero
        excludes a sample from fitting. Masking selects rows for the solve,
        not the domain of the returned fitted image. The SVD materializes a
        dense design matrix.
        """
        resolved_progress = _validate_progress(progress)
        if self._state is not _BasisState.READY:
            raise PBasexBasisNotPreparedError("call prepare() before factorize()")
        # Resolve projected source: in-memory or disk-lazy
        projected_source: dict[int, csr_array] | PBasexBasis
        if self._projected is not None:
            projected_source = self._projected
        elif self._loaded_from is not None:
            projected_source = self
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

        # --- validate closed-interval parameters ---
        def _validate_closed_interval(
            value: object,
            name: str,
        ) -> tuple[float, float]:
            """Validate an inclusive radius interval in pixels and return float bounds.

            Require a two-tuple of finite nonnegative real numbers with lower bound no
            larger than upper bound. Use ``name`` to identify the parameter in errors.
            """
            if not isinstance(value, tuple) or len(value) != 2:
                raise TypeError(f"{name} must be a 2-tuple of real numbers")
            a, b = value
            a_f = _finite_real(a, name=f"{name}[0]")
            b_f = _finite_real(b, name=f"{name}[1]")
            if a_f < 0 or b_f < 0:
                raise ValueError(f"{name} values must be nonnegative")
            if a_f > b_f:
                raise ValueError(
                    f"{name} lower bound ({a_f}) must not exceed upper bound ({b_f})"
                )
            return a_f, b_f

        if radial_center_range is not None:
            _validate_closed_interval(radial_center_range, "radial_center_range")
        if fit_radius is not None:
            _validate_closed_interval(fit_radius, "fit_radius")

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

        # --- resolve solver row mask and row selector ---
        flat_row_mask_final: NDArray[np.bool_] | None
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
            row_selector = row_mask_2d.ravel()
            flat_row_mask_final = None if fit_radius is None else row_selector
        else:
            # Cartesian
            cart_grid = grid
            assert isinstance(cart_grid, CartesianSamplingGrid)
            if fit_radius is None:
                row_mask_2d = cart_grid.valid
            else:
                r_min, r_max = fit_radius
                row_mask_2d = (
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
            solver_weights = solver_weights_2d[row_mask_2d]
            if solver_weights.size == 0 or not np.any(solver_weights > 0):
                raise ValueError(
                    "selection must retain at least one positive-weight solver row"
                )
            valid_flat = cart_grid.valid.ravel()
            row_selector = row_mask_2d.ravel()[valid_flat]
            flat_row_mask_final = None if fit_radius is None else row_selector

        # --- expensive: load CSR orders, assemble design, SVD ---
        reporter = _make_progress_reporter(
            "factorize",
            resolved_progress,
            total=None,
        )
        with reporter:
            q = self._angular
            fit_weights = solver_weights
            if q is not None:
                native = solver_weights.reshape(self.n_theta, -1)
                if np.all(native == native[:1]):
                    fit_weights = np.tile(native[0], q.shape[1])
                    row_selector = np.tile(row_mask_2d[0], q.shape[1])
                else:
                    q = None
            design_blocks = []
            model_projected: dict[int, csr_array] = {}
            for order in cast(Iterable[int], selected_orders):
                if self._loaded_from is not None and order not in (
                    self._projected or {}
                ):
                    source_csr = self._load_order(order)
                else:
                    source_csr = cast(dict[int, csr_array], projected_source)[order]
                # Independent full-native CSR copy for the model
                selected_csr = source_csr[:, center_mask].copy()
                if self._angular is not None and q is None:
                    selected_csr = expand_block(selected_csr, self._angular)
                selected_csr.eliminate_zeros()
                selected_csr.sort_indices()
                selected_csr.data.setflags(write=False)
                selected_csr.indices.setflags(write=False)
                selected_csr.indptr.setflags(write=False)
                model_projected[order] = selected_csr
                # Solver subset for the dense design matrix
                solver_csr = selected_csr[row_selector, :]
                design_blocks.append(
                    solver_csr.toarray().astype(resolved_dtype, copy=False)
                )
            design = np.concatenate(design_blocks, axis=1)

            if design.shape[0] == 0 or design.shape[1] == 0:
                raise ValueError(
                    "selection must retain at least one solver row and one basis column"
                )

            factors = factorize_weighted(design, fit_weights, dtype=resolved_dtype)
            if q is not None:
                factors = SVDFactors(
                    factors.u, factors.s, factors.vh, solver_weights, q
                )

            selected_order_array = np.array(selected_orders, dtype=np.int64)
            selected_order_array.setflags(write=False)
            selected_centers.setflags(write=False)

            return PBasex._create_validated(
                geometry=self.geometry,
                legendre_orders=selected_order_array,
                radial_centers=selected_centers,
                fwhm=self.fwhm,
                sampling=self.sampling,
                dtype=resolved_dtype,
                grid=grid,
                factors=factors,
                weights=solver_weights,
                projection_step=self.projection_step,
                projection_cutoff=self.projection_cutoff,
                row_mask=flat_row_mask_final,
                projected=model_projected,
            )

    _SCHEMA_VERSION = 2

    def save(self, path: str | os.PathLike[str]) -> None:
        """Atomically save a ready basis as a directory artifact.

        Parameters
        ----------
        path : str or path-like
            A new destination path under an existing parent directory.

        Raises
        ------
        PBasexBasisNotPreparedError
            The basis is not ready.
        FileNotFoundError
            The parent directory does not exist.
        FileExistsError
            The destination already exists, including directories and symlinks.
        """
        if self._state is not _BasisState.READY:
            raise PBasexBasisNotPreparedError("call prepare() before save()")
        if self._grid is None:
            raise RuntimeError("ready basis missing internal state")

        target = Path(path)

        with self._save_lock:
            # For disk-loaded bases, build the artifact directly from loaded
            # projected files without eagerly assigning _projected.
            if self._projected is None and self._loaded_from is not None:
                atomic_publish(
                    _write_basis_artifact_from_disk,
                    target,
                    build_args=(self, self._SCHEMA_VERSION),
                )
            else:
                atomic_publish(
                    _write_basis_artifact,
                    target,
                    build_args=(self, self._SCHEMA_VERSION),
                )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> PBasexBasis:
        """Open a validated, disk-supported basis artifact in the ready state.

        Parameters
        ----------
        path : str or path-like
            Existing basis artifact directory.

        Returns
        -------
        PBasexBasis
            Ready basis. Projected blocks are decoded when selected by
            factorization rather than all at once during load.

        Raises
        ------
        FileNotFoundError
            The artifact directory is missing.
        PBasexArtifactError
            The saved artifact fails schema, format or integrity checks.
        """
        source = Path(path)
        if not source.is_dir():
            raise FileNotFoundError(f"basis artifact not found: {path}")

        raw_metadata = load_metadata_json(source / "metadata.json")
        validate_artifact_metadata(
            raw_metadata,
            expected_kind="basis",
            required_keys=(
                "schema_version",
                "artifact_kind",
                "sampling",
                "image_shape",
                "legendre_orders",
                "dtype",
                "rmax",
                "radial_centers",
                "fwhm",
                "radial_step",
                "projection_step",
                "projection_cutoff",
                "digests",
            ),
            schema_version=(cls._SCHEMA_VERSION, cls._SCHEMA_VERSION + 1),
        )
        metadata = cast(BasisMetadata, raw_metadata)

        # --- Validate sampling before deriving file manifests ---
        _sampling = metadata.get("sampling")
        if _sampling not in ("polar", "cartesian"):
            raise PBasexArtifactFormatError(
                f"invalid sampling {_sampling!r}, expected 'polar' or 'cartesian'"
            )

        # --- Validate fwhm before constructing object ---
        try:
            _fwhm = _positive_real(metadata.get("fwhm"), name="fwhm")
        except (TypeError, ValueError) as exc:
            raise PBasexArtifactFormatError(f"invalid fwhm in metadata: {exc}") from exc

        # --- Validate digest manifest ---
        stored_digests_raw = metadata.get("digests", {})
        if not isinstance(stored_digests_raw, dict) or len(stored_digests_raw) == 0:
            raise PBasexArtifactFormatError(
                "metadata must contain a nonempty 'digests' object"
            )
        # Validate manifest before trusting digests
        from pypbasex._artifact_io import (
            basis_required_files,
            validate_digest_manifest,
        )

        required_files = basis_required_files(_sampling, metadata["legendre_orders"])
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

        # --- Load and validate radial_centers.npy from disk ---
        resolved_dtype = _floating_dtype(np.dtype(metadata["dtype"]))
        centers = strict_load_npy(
            source / "radial_centers.npy",
            arrays_meta=arrays_meta,
            rel_name="radial_centers.npy",
        )
        # Cross-check centers against canonical derivation + metadata
        rmax_val = metadata["rmax"]
        radial_step_val = metadata["radial_step"]
        canonical = radial_centers(
            rmax_val, radial_step=radial_step_val, dtype=resolved_dtype
        )
        exp_centers_list = metadata.get("radial_centers", [])
        if not np.allclose(
            centers, np.array(exp_centers_list, dtype=resolved_dtype), rtol=0, atol=0
        ):
            raise PBasexArtifactFormatError(
                "radial_centers.npy values do not match metadata radial_centers"
            )
        if len(centers) != len(canonical) or not np.allclose(
            centers, canonical, rtol=0, atol=0
        ):
            raise PBasexArtifactFormatError(
                "radial_centers.npy does not match canonical centers from rmax/radial_step"
            )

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
        orders = validate_canonical_legendre_orders(metadata["legendre_orders"])

        object.__setattr__(instance, "image_shape", image_shape)
        object.__setattr__(instance, "geometry", geometry)
        object.__setattr__(instance, "legendre_orders", orders)
        object.__setattr__(instance, "radial_centers", centers)
        object.__setattr__(instance, "sampling", _sampling)
        object.__setattr__(instance, "dtype", resolved_dtype)
        object.__setattr__(instance, "fwhm", _fwhm)
        object.__setattr__(instance, "radial_step", metadata["radial_step"])
        object.__setattr__(instance, "n_theta", metadata.get("n_theta", 180))
        object.__setattr__(instance, "projection_step", metadata["projection_step"])
        object.__setattr__(instance, "projection_cutoff", metadata["projection_cutoff"])
        object.__setattr__(instance, "_state", _BasisState.READY)
        # --- Load grid from disk using strict loaders ---
        sampling = _sampling
        grid_dir = source / "sampling_grid"
        rmax = instance.geometry.rmax
        if sampling == "polar":
            grid = strict_load_polar_grid(
                grid_dir,
                arrays_meta=arrays_meta,
                rmax=rmax,
                dtype=resolved_dtype,
            )
        else:
            grid = strict_load_cartesian_grid(
                grid_dir,
                arrays_meta=arrays_meta,
                image_shape=instance.image_shape,
                origin_column=instance.geometry.origin[1],
                dtype=resolved_dtype,
            )
        freeze_grid_arrays(grid)
        # Cross-validate coordinates against canonical grid
        from pypbasex._artifact_io import (
            cross_validate_cartesian_coordinates,
            cross_validate_polar_coordinates,
        )

        if sampling == "polar":
            cross_validate_polar_coordinates(
                grid,
                geometry,
                n_theta=instance.n_theta,
                dtype=resolved_dtype,
            )
        else:
            cross_validate_cartesian_coordinates(
                grid,
                geometry,
                dtype=resolved_dtype,
            )

        object.__setattr__(
            instance, "_angular", load_angular(source, arrays_meta, grid, orders)
        )
        object.__setattr__(instance, "_projected", None)
        object.__setattr__(instance, "_projected_loaded", {})
        object.__setattr__(instance, "_grid", grid)
        object.__setattr__(instance, "_prepare_lock", threading.Lock())
        object.__setattr__(instance, "_prepare_inflight", None)
        object.__setattr__(instance, "_save_lock", threading.Lock())
        object.__setattr__(instance, "_loaded_from", str(source))
        object.__setattr__(instance, "_order_locks", {})
        # Store digest map + arrays meta for TOCTOU checks in _load_order
        object.__setattr__(instance, "_digests_at_load", dict(stored_digests_raw))
        object.__setattr__(instance, "_arrays_meta_at_load", dict(arrays_meta))
        object.__setattr__(instance, "_initialized", True)

        return instance

    def _validate_order_array(self, order: int, arr: csr_array) -> None:
        """Validate a loaded projected CSR block and freeze its storage in place.

        Derive its expected row count from the native grid and column count from
        the basis centers. Require the configured dtype, manifest nnz, finite data,
        integer indices and canonical CSR structure.
        """
        rel = f"projected/order_{order}.npz"
        if not isinstance(arr, csr_array):
            raise PBasexArtifactFormatError(f"{rel} is not a CSR sparse matrix")

        expected_cols = len(self.radial_centers)
        if self.sampling == "polar":
            expected_rows = (
                self.n_theta if self._angular is None else self._angular.shape[1]
            ) * (self.geometry.rmax + 1)
        else:
            expected_rows = int(
                np.count_nonzero(cast(CartesianSamplingGrid, self._grid).valid)
            )
            if expected_rows == 0:
                raise PBasexArtifactFormatError("grid has no valid Cartesian rows")
        expected_shape = (expected_rows, expected_cols)
        if arr.shape != expected_shape:
            raise PBasexArtifactFormatError(
                f"{rel}: CSR shape {arr.shape} != expected {expected_shape}"
            )
        if arr.dtype.str != self.dtype.str:
            raise PBasexArtifactFormatError(
                f"{rel}: CSR dtype {arr.dtype.str!r} != expected {self.dtype.str!r}"
            )

        arrays_meta = getattr(self, "_arrays_meta_at_load", None)
        if not isinstance(arrays_meta, dict) or rel not in arrays_meta:
            raise PBasexArtifactFormatError(
                f"{rel}: missing arrays entry — not in artifact manifest"
            )
        exp_nnz = arrays_meta[rel].get("nnz")
        if exp_nnz is not None and arr.nnz != exp_nnz:
            raise PBasexArtifactFormatError(
                f"{rel}: expected nnz {exp_nnz}, got {arr.nnz}"
            )
        if not np.all(np.isfinite(arr.data)):
            raise PBasexArtifactFormatError(
                f"{rel}: CSR data contains non-finite values"
            )
        if arr.indices.dtype.kind not in ("i", "u"):
            raise PBasexArtifactFormatError(
                f"{rel}: CSR indices dtype {arr.indices.dtype} is not integer"
            )
        if arr.indptr.dtype.kind not in ("i", "u"):
            raise PBasexArtifactFormatError(
                f"{rel}: CSR indptr dtype {arr.indptr.dtype} is not integer"
            )
        if not arr.has_canonical_format:
            raise PBasexArtifactFormatError(
                f"{rel}: CSR indices are not in canonical (sorted) format"
            )

        arr.data.setflags(write=False)
        arr.indices.setflags(write=False)
        arr.indptr.setflags(write=False)

    def _load_order(self, order: int) -> csr_array:
        """Load one projected order from the saved artifact (thread-safe).

        Validates CSR format, shape, dtype, finiteness, indices/indptr
        structure, and nnz against the stored arrays metadata.
        """
        if self._loaded_from is None:
            raise RuntimeError("basis was not loaded from disk")

        lock = self._order_locks.setdefault(order, threading.Lock())
        with lock:
            if order in self._projected_loaded:
                return self._projected_loaded[order]

            rel = f"projected/order_{order}.npz"
            npz_path = Path(self._loaded_from) / rel
            # Reject symlinks before opening
            from pypbasex._artifact_io import _path_is_symlink

            if npz_path.exists() and _path_is_symlink(npz_path):
                raise PBasexArtifactIntegrityError(
                    f"symlink not allowed in artifact: {rel}"
                )
            if not npz_path.is_file():
                raise PBasexArtifactIntegrityError(
                    f"projected order file missing: {npz_path}"
                )

            # TOCTOU: recheck digest against the map captured at load time
            digests_at_load = getattr(self, "_digests_at_load", None)
            if isinstance(digests_at_load, dict) and rel in digests_at_load:
                actual = sha256_hex(npz_path)
                expected = digests_at_load[rel]
                if actual != expected:
                    raise PBasexArtifactIntegrityError(
                        f"digest mismatch for {rel} at lazy load: "
                        f"expected {expected}, got {actual}"
                    )

            arr = load_npz(str(npz_path))
            self._validate_order_array(order, arr)

            self._projected_loaded[order] = arr
            return arr
