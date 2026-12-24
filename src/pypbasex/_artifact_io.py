"""Internal helpers for artifact persistence: digests, JSON, path safety, atomic
publication, and shared grid-file I/O."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, cast

import numpy as np

from pypbasex._validation import floating_dtype
from pypbasex.errors import (
    PBasexArtifactFormatError,
    PBasexArtifactIntegrityError,
    PBasexArtifactVersionError,
)

# ---------------------------------------------------------------------------
# SHA-256 digests
# ---------------------------------------------------------------------------


def _path_is_symlink(p: Path) -> bool:
    """Check whether an artifact path is a symbolic link, including dangling links.

    Treat an OSError during inspection as a link so callers reject the path.
    """
    try:
        return p.is_symlink()
    except OSError:
        return True


def sha256_hex(file_path: Path) -> str:
    """Return the lowercase, 64-character SHA-256 digest of a file.

    Read the byte contents in 1 MiB chunks. File open and read errors propagate
    to the caller.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_digests(
    source_dir: Path,
    expected_digests: dict[str, str],
) -> None:
    """Verify every file named in *expected_digests* matches its stored digest.

    In addition to checking content, this function validates that:

    * every path in *expected_digests* is a safe normalized **relative** path
      confined to *source_dir* (no ``..`` traversal, no absolute paths);
    * every required parent directory and file is not a symbolic link;
    * every digest string is a 64-character hex string.

    Unrelated entries in *source_dir* are not enumerated or inspected.

    Raises
    ------
    PBasexArtifactIntegrityError
        A required path is missing, is a symbolic link, or has mismatched content.
    PBasexArtifactFormatError
        A digest value is malformed or a path is unsafe.
    """
    seen: set[str] = set()
    normalized_paths: dict[str, str] = {}
    for rel_path, expected_hex in expected_digests.items():
        normalized = _validate_relative_path(rel_path)
        if normalized in seen:
            raise PBasexArtifactFormatError(
                f"duplicate normalized artifact path: {normalized!r} "
                f"(from {rel_path!r})"
            )
        seen.add(normalized)
        normalized_paths[rel_path] = normalized
        if not isinstance(expected_hex, str) or len(expected_hex) != 64:
            raise PBasexArtifactFormatError(
                f"malformed digest for {rel_path!r}: {expected_hex!r}"
            )
        try:
            int(expected_hex, 16)
        except ValueError:
            raise PBasexArtifactFormatError(
                f"non-hex digest for {rel_path!r}: {expected_hex!r}"
            )

    for rel_path, expected_hex in expected_digests.items():
        normalized = normalized_paths[rel_path]
        relative = Path(normalized)
        parent = source_dir
        for part in relative.parts[:-1]:
            parent = parent / part
            if _path_is_symlink(parent):
                raise PBasexArtifactIntegrityError(
                    f"symlink directory not allowed in artifact: "
                    f"{parent.relative_to(source_dir)}"
                )
            if not parent.is_dir():
                raise PBasexArtifactIntegrityError(
                    f"artifact file missing during digest verification: {rel_path}"
                )

        file_path = source_dir / relative
        if _path_is_symlink(file_path):
            raise PBasexArtifactIntegrityError(
                f"symlink not allowed in artifact: {rel_path}"
            )
        if not file_path.is_file():
            raise PBasexArtifactIntegrityError(
                f"artifact file missing during digest verification: {rel_path}"
            )
        actual = sha256_hex(file_path)
        if actual != expected_hex:
            raise PBasexArtifactIntegrityError(
                f"digest mismatch for {rel_path}: expected {expected_hex}, got {actual}"
            )


# ---------------------------------------------------------------------------
# Path validation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Exact required-file manifest
# ---------------------------------------------------------------------------

_POLAR_GRID_FILES = (
    "sampling_grid/radii.npy",
    "sampling_grid/theta.npy",
    "sampling_grid/rows.npy",
    "sampling_grid/columns_positive.npy",
    "sampling_grid/columns_negative.npy",
)

_CARTESIAN_GRID_FILES = (
    "sampling_grid/rows.npy",
    "sampling_grid/columns.npy",
    "sampling_grid/reflected_columns.npy",
    "sampling_grid/radii.npy",
    "sampling_grid/detector_cosine.npy",
    "sampling_grid/valid.npy",
)

_MODEL_FACTOR_UNCOMPRESSED = (
    "svd_u.npy",
    "svd_s.npy",
    "svd_vh.npy",
)

_MODEL_FACTOR_COMPRESSED = (
    "svd_u.npz",
    "svd_s.npz",
    "svd_vh.npz",
)


def basis_required_files(
    sampling: str,
    legendre_orders: list[int],
) -> set[str]:
    """Return the artifact-relative paths required by the basis digest manifest.

    Include the radial centers, arrays for the selected ``sampling`` grid and
    one projected CSR archive per Legendre order.
    """
    files = {"radial_centers.npy"}
    if sampling == "polar":
        files.update(_POLAR_GRID_FILES)
    else:
        files.update(_CARTESIAN_GRID_FILES)
    for order in legendre_orders:
        files.add(f"projected/order_{order}.npz")
    return files


def model_required_files(
    sampling: str,
    compression: str,
    has_row_mask: bool,
    legendre_orders: list[int],
) -> set[str]:
    """Return the artifact-relative paths required by the model digest manifest.

    Include the basis and grid payload, weights, the factor trio in the selected
    compression format, and the optional fit-row mask.
    """
    files = {"radial_centers.npy", "weights.npy"}
    if compression == "compressed":
        files.update(_MODEL_FACTOR_COMPRESSED)
    else:
        files.update(_MODEL_FACTOR_UNCOMPRESSED)
    if sampling == "polar":
        files.update(_POLAR_GRID_FILES)
    else:
        files.update(_CARTESIAN_GRID_FILES)
    if has_row_mask:
        files.add("row_mask.npy")
    for order in legendre_orders:
        files.add(f"projected/order_{order}.npz")
    return files


def validate_digest_manifest(
    stored_digests: Mapping[str, object],
    required: set[str],
) -> None:
    """Raise if *stored_digests* keys don't equal *required* exactly.

    Paths are validated first, so bad paths raise ``PBasexArtifactFormatError``
    before mismatched keys raise ``PBasexArtifactIntegrityError``.
    """
    # Validate all paths first — catches dots, dotdots, absolute, backslash.
    for key in stored_digests:
        if not isinstance(key, str):
            raise PBasexArtifactFormatError(f"digest key must be a string: {key!r}")
        _validate_relative_path(key)

    actual_keys = set(stored_digests.keys())
    missing = required - actual_keys
    extra = actual_keys - required
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing keys: {sorted(missing)!r}")
        if extra:
            parts.append(f"extra keys: {sorted(extra)!r}")
        raise PBasexArtifactIntegrityError(
            f"digest manifest mismatch — {', '.join(parts)}"
        )


# ---------------------------------------------------------------------------
# Path validation
# ---------------------------------------------------------------------------


def _validate_relative_path(rel_path: str) -> str:
    """Raise ``PBasexArtifactFormatError`` if *rel_path* is unsafe or not
    a simple relative path inside an artifact root.

    Returns the normalized form of *rel_path*.
    """
    if not rel_path or not isinstance(rel_path, str):
        raise PBasexArtifactFormatError(f"invalid artifact path: {rel_path!r}")
    if (
        os.path.isabs(rel_path)
        or rel_path.startswith("/")
        or os.path.splitdrive(rel_path)[0]
    ):
        raise PBasexArtifactFormatError(f"artifact path must be relative: {rel_path!r}")
    # Reject backslash on all platforms for portability.
    if "\\" in rel_path:
        raise PBasexArtifactFormatError(
            f"artifact path must use forward slashes: {rel_path!r}"
        )
    # Reject '.' and '..' as path segments — check raw string because
    # Path.parts normalises '.' away.
    raw_segments = rel_path.replace("\\", "/").split("/")
    if not raw_segments or raw_segments[0] == "":
        raise PBasexArtifactFormatError(f"artifact path is empty: {rel_path!r}")
    if raw_segments[0] == "..":
        raise PBasexArtifactFormatError(f"artifact path escapes root: {rel_path!r}")
    for seg in raw_segments:
        if seg in (".", ".."):
            raise PBasexArtifactFormatError(
                f"artifact path must not contain '.' or '..' segments: {rel_path!r}"
            )
    normalized = os.path.normpath(rel_path)
    if normalized.startswith("..") or os.path.isabs(normalized):
        raise PBasexArtifactFormatError(
            f"artifact path escapes root after normalization: {rel_path!r}"
        )
    return normalized


# ---------------------------------------------------------------------------
# Canonical JSON
# ---------------------------------------------------------------------------


def write_metadata_json(metadata_path: Path, metadata: dict[str, object]) -> None:
    """Write UTF-8 metadata with sorted keys, two-space indentation and a final newline.

    Open ``metadata_path`` for writing. Values must be JSON-serializable and
    all floating-point entries must be finite.
    """
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")


def _reject_non_finite_json_constants(obj: object) -> object:
    """Check decoded JSON metadata and return the original object.

    Visit mapping values and sequence elements at every depth. Raise
    PBasexArtifactFormatError if any float is NaN or infinite.
    """

    def _check(value: object) -> None:
        """Reject non-finite floats anywhere in this value's
        nested dicts or sequences.
        """
        if isinstance(value, float) and not np.isfinite(value):
            raise PBasexArtifactFormatError(
                f"metadata contains non-finite JSON constant: {value!r}"
            )
        if isinstance(value, dict):
            for v in value.values():
                _check(v)
        elif isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
            for item in value:
                _check(item)

    _check(obj)
    return obj


if TYPE_CHECKING:
    from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid
    from pypbasex.sampling import CartesianSamplingGrid


class _ArtifactOptions(TypedDict, total=False):
    """Fields specific to one artifact kind or an optional row mask."""

    origin: list[float] | None
    n_theta: int
    row_mask: bool


class _ArtifactMetadata(_ArtifactOptions):
    """Expected on-disk fields. Loaders validate untrusted values at runtime."""

    schema_version: int
    artifact_kind: str
    sampling: str
    dtype: str
    image_shape: list[int]
    rmax: int
    radial_centers: list[float]
    legendre_orders: list[int]
    projection_step: float
    projection_cutoff: float
    fwhm: float
    arrays: dict[str, dict[str, object]]
    digests: dict[str, str]


class BasisMetadata(_ArtifactMetadata):
    radial_step: int


class ModelMetadata(_ArtifactMetadata):
    compression: str


def load_metadata_json(metadata_path: Path) -> dict[str, object]:
    """Load and return *metadata_path* as a ``dict``.

    Non-finite JSON constants (NaN, Infinity, -Infinity) are rejected
    with ``PBasexArtifactFormatError``.

    File-system errors such as ``FileNotFoundError`` propagate as
    ``OSError`` and are not wrapped.
    """
    try:
        with open(metadata_path, "r", encoding="utf-8") as fh:
            raw_text = fh.read()
        obj = json.loads(raw_text)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PBasexArtifactFormatError(
            f"malformed metadata JSON in {metadata_path}: {exc}"
        ) from exc
    if not isinstance(obj, dict):
        raise PBasexArtifactFormatError(
            f"metadata must be a JSON object, got {type(obj).__name__}"
        )
    _reject_non_finite_json_constants(obj)
    return obj


# ---------------------------------------------------------------------------
# Metadata validation
# ---------------------------------------------------------------------------


def validate_artifact_metadata(
    metadata: Mapping[str, object],
    *,
    expected_kind: str,
    required_keys: tuple[str, ...],
    schema_version: int | tuple[int, ...],
) -> None:
    """Shared metadata validation for basis and model artifacts.

    Check schema version, artifact kind, required keys and working precision.
    Raises the appropriate ``PBasexArtifact*Error`` subclass on failure.
    """
    # Schema version
    stored_version = metadata.get("schema_version")
    supported = (schema_version,) if isinstance(schema_version, int) else schema_version
    if type(stored_version) is not int or stored_version not in supported:
        raise PBasexArtifactVersionError(
            f"unsupported schema version {stored_version} (expected {schema_version})"
        )

    # Artifact kind
    kind = metadata.get("artifact_kind")
    if kind != expected_kind:
        raise PBasexArtifactFormatError(
            f"artifact_kind is {kind!r}, expected {expected_kind!r}"
        )

    # Required keys
    for key in required_keys:
        if key not in metadata:
            raise PBasexArtifactFormatError(f"metadata missing required key: {key}")

    try:
        if not isinstance(metadata["dtype"], str):
            raise TypeError
        floating_dtype(metadata["dtype"])
    except (ValueError, TypeError) as exc:
        raise PBasexArtifactFormatError(
            "Only float64 artifacts are supported. Regenerate the basis or model "
            "with dtype=numpy.float64."
        ) from exc


def validate_canonical_legendre_orders(value: object) -> np.ndarray:
    """Validate the stored JSON array of Legendre degrees and return it as int64.

    Require a nonempty list of nonnegative integers in strictly increasing
    order. Malformed or noncanonical lists raise PBasexArtifactFormatError.
    """
    from pypbasex.basis import canonicalize_legendre_orders

    if not isinstance(value, list):
        raise PBasexArtifactFormatError("legendre_orders metadata must be a JSON array")
    try:
        orders = canonicalize_legendre_orders(value)
    except (TypeError, ValueError) as exc:
        raise PBasexArtifactFormatError(
            f"invalid legendre_orders metadata: {exc}"
        ) from exc
    if orders.tolist() != value:
        raise PBasexArtifactFormatError(
            "legendre_orders metadata must be unique and strictly increasing"
        )
    return orders


# ---------------------------------------------------------------------------
# Atomic directory publication
# ---------------------------------------------------------------------------


def _rename_noreplace(src: str, dst: str) -> None:
    """Atomically rename *src* to *dst*; raise ``FileExistsError`` if *dst*
    exists.

    Uses platform-specific no-clobber rename syscalls so that a
    fully-populated directory becomes visible in a single atomic step
    (no intermediate empty-directory window):

    * macOS: ``renamex_np(2)`` with ``RENAME_EXCL``
    * Linux: ``renameat2(2)`` with ``RENAME_NOREPLACE``
    * Windows: ``MoveFileW`` whose destination must not already exist

    This function is a narrow public seam for monkeypatching in
    concurrency tests.
    """
    import ctypes

    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        encoded_src = os.fsencode(src)
        encoded_dst = os.fsencode(dst)
        RENAME_EXCL = 0x00000004
        rename = libc.renamex_np
        rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        rename.restype = ctypes.c_int
        ret = rename(
            encoded_src,
            encoded_dst,
            RENAME_EXCL,
        )
        if ret != 0:
            err = ctypes.get_errno()
            if err in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError(err, "target already exists", dst)
            raise OSError(err, os.strerror(err), dst)
    elif sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        encoded_src = os.fsencode(src)
        encoded_dst = os.fsencode(dst)
        AT_FDCWD = -100
        RENAME_NOREPLACE = 1  # RENAME_NOREPLACE = (1 << 0)
        try:
            rename = libc.renameat2
        except AttributeError as exc:
            raise OSError(
                errno.ENOSYS,
                "renameat2 is unavailable on this Linux runtime",
            ) from exc
        rename.argtypes = (
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        rename.restype = ctypes.c_int
        ret = rename(
            AT_FDCWD,
            encoded_src,
            AT_FDCWD,
            encoded_dst,
            RENAME_NOREPLACE,
        )
        if ret != 0:
            err = ctypes.get_errno()
            if err in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError(err, "target already exists", dst)
            raise OSError(err, os.strerror(err), dst)
    elif sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        move = kernel32.MoveFileW
        move.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
        move.restype = ctypes.c_int
        if not move(src, dst):
            err = ctypes.get_last_error()
            if err in (80, 183):  # ERROR_FILE_EXISTS, ERROR_ALREADY_EXISTS
                raise FileExistsError(errno.EEXIST, "target already exists", dst)
            raise ctypes.WinError(err)
    else:
        raise OSError(
            errno.ENOSYS,
            "atomic rename no-clobber not supported on this platform",
        )


def atomic_publish(
    build_fn: Callable[..., None],
    target: Path,
    *,
    build_args: tuple[object, ...] = (),
) -> None:
    """Build into a private temp sibling, then atomically publish to *target*.

    *build_fn* is called as ``build_fn(temp_dir, *build_args)`` and must
    populate *temp_dir* with all artifact files.  If *target* already exists
    as a file, directory (empty or not), or symlink, ``FileExistsError`` is
    raised.  On failure the temp directory is removed.

    The publication is a single atomic rename operation, so observers never
    see an incomplete or empty target.
    """
    parent = target.parent
    if not parent.is_dir():
        raise FileNotFoundError(f"parent directory does not exist: {parent}")

    # Fast early check avoids wasted build work when target exists.
    # The real atomic guard is _rename_noreplace below.
    if os.path.lexists(str(target)):
        raise FileExistsError(f"target already exists: {target}")

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp.", dir=str(parent)))
    try:
        build_fn(tmp_dir, *build_args)

        # --- Atomic no-clobber rename ---
        # Uses platform-specific syscalls so the fully-populated temp
        # directory atomically replaces the (nonexistent) target.  If
        # target already exists the call fails with FileExistsError.
        _rename_noreplace(str(tmp_dir), str(target))
    except BaseException:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------
# Grid-file I/O (shared between basis and model persistence)
# ---------------------------------------------------------------------------


def cross_validate_polar_coordinates(
    loaded_grid: object,
    geometry: DetectorGeometry,
    n_theta: int,
    dtype: np.dtype[np.float64],
) -> None:
    """Compare loaded polar-grid arrays to the canonical geometry-derived coordinates.

    Build the grid with ``n_theta`` angles and the configured dtype. Require exact
    agreement for radii, angles, rows and both sets of column coordinates.
    """
    from pypbasex.geometry import PolarSamplingGrid, polar_sampling_grid

    assert isinstance(loaded_grid, PolarSamplingGrid)
    canonical = polar_sampling_grid(geometry, n_theta=n_theta, dtype=dtype)
    for name in ("radii", "theta", "rows", "columns_positive", "columns_negative"):
        loaded_arr = getattr(loaded_grid, name)
        canonical_arr = getattr(canonical, name)
        if not np.allclose(loaded_arr, canonical_arr, rtol=0, atol=0):
            raise PBasexArtifactFormatError(
                f"polar {name} does not match canonical grid coordinates"
            )


def cross_validate_cartesian_coordinates(
    loaded_grid: object,
    geometry: DetectorGeometry,
    dtype: np.dtype[np.float64],
) -> None:
    """Compare loaded right-half Cartesian grid arrays to canonical coordinates.

    Rebuild the grid at the configured geometry and dtype. Require exact
    agreement for coordinates, reflected columns, radii, cosines and validity.
    """
    from pypbasex.sampling import CartesianSamplingGrid, cartesian_sampling_grid

    assert isinstance(loaded_grid, CartesianSamplingGrid)
    canonical = cartesian_sampling_grid(geometry, dtype=dtype)
    for name in (
        "rows",
        "columns",
        "reflected_columns",
        "radii",
        "detector_cosine",
        "valid",
    ):
        loaded_arr = getattr(loaded_grid, name)
        canonical_arr = getattr(canonical, name)
        if not np.allclose(loaded_arr, canonical_arr, rtol=0, atol=0):
            raise PBasexArtifactFormatError(
                f"cartesian {name} does not match canonical grid coordinates"
            )


def freeze_grid_arrays(grid: object) -> None:
    """Mark the NumPy arrays of a polar or Cartesian grid as read-only in place.

    Use when publishing a validated grid. Objects of other types are ignored.
    """
    from pypbasex.geometry import PolarSamplingGrid
    from pypbasex.sampling import CartesianSamplingGrid

    if isinstance(grid, PolarSamplingGrid):
        names = (
            "radii",
            "theta",
            "rows",
            "columns_positive",
            "columns_negative",
        )
    elif isinstance(grid, CartesianSamplingGrid):
        names = (
            "rows",
            "columns",
            "reflected_columns",
            "radii",
            "detector_cosine",
            "valid",
        )
    else:
        return
    for name in names:
        getattr(grid, name).setflags(write=False)


def write_polar_grid_files(
    grid_dir: Path,
    grid: PolarSamplingGrid,
    digests: dict[str, str],
) -> None:
    """Write one pickle-free NPY file for each array in a polar sampling grid.

    Use the existing ``grid_dir`` directory and add SHA-256 entries keyed by
    ``sampling_grid/<filename>`` to ``digests`` as files are written.
    """
    from pypbasex.geometry import PolarSamplingGrid

    assert isinstance(grid, PolarSamplingGrid)
    for name in ("radii", "theta", "rows", "columns_positive", "columns_negative"):
        fname = f"{name}.npy"
        rel = f"sampling_grid/{fname}"
        fpath = grid_dir / fname
        np.save(str(fpath), getattr(grid, name), allow_pickle=False)
        digests[rel] = sha256_hex(fpath)


def write_cartesian_grid_files(
    grid_dir: Path,
    grid: CartesianSamplingGrid,
    digests: dict[str, str],
) -> None:
    """Write one pickle-free NPY file for each array in a Cartesian sampling grid.

    Include the valid-pixel mask and reflected columns. Add SHA-256 entries
    keyed by ``sampling_grid/<filename>`` to the supplied digest mapping.
    """
    from pypbasex.sampling import CartesianSamplingGrid

    assert isinstance(grid, CartesianSamplingGrid)
    for name in (
        "rows",
        "columns",
        "reflected_columns",
        "radii",
        "detector_cosine",
        "valid",
    ):
        fname = f"{name}.npy"
        rel = f"sampling_grid/{fname}"
        fpath = grid_dir / fname
        np.save(str(fpath), getattr(grid, name), allow_pickle=False)
        digests[rel] = sha256_hex(fpath)


# ---------------------------------------------------------------------------
# Strict .npy / .npz loading
# ---------------------------------------------------------------------------


def _build_arrays_entry(
    layout: str,
    arr: np.ndarray,
    *,
    finite: bool = True,
) -> dict[str, object]:
    """Describe an array in the artifact's arrays manifest.

    Return its logical layout, shape as a list, dtype string including byte
    order and caller-supplied finiteness declaration.
    """
    return {
        "layout": layout,
        "shape": list(arr.shape),
        "dtype": arr.dtype.str,  # includes byte-order character
        "finite": finite,
    }


def _check_array_metadata(
    actual: np.ndarray,
    fname: str,
    expected: dict[str, object],
) -> None:
    """Validate a loaded array against its manifest entry.

    Check descriptor structure, shape, dtype and finiteness where required by
    the layout. Raise PBasexArtifactFormatError using ``fname`` as the label.
    """
    # Always validate field types in expected
    _validate_arrays_entry_structure(expected)

    exp_layout = expected.get("layout")
    exp_shape = expected.get("shape")
    exp_dtype_str = expected.get("dtype")
    # Critical numeric arrays must be finite regardless of metadata
    if exp_layout in ("vector", "matrix") and actual.dtype.kind in ("f", "c"):
        if not np.all(np.isfinite(actual)):
            raise PBasexArtifactFormatError(f"{fname}: contains non-finite values")

    if exp_shape is not None:
        actual_shape = list(actual.shape)
        if actual_shape != exp_shape:
            raise PBasexArtifactFormatError(
                f"{fname}: expected shape {exp_shape}, got {actual_shape}"
            )
    if exp_dtype_str is not None:
        actual_dtype_str = actual.dtype.str
        if actual_dtype_str != exp_dtype_str:
            raise PBasexArtifactFormatError(
                f"{fname}: expected dtype {exp_dtype_str!r}, got {actual_dtype_str!r}"
            )
    if actual.dtype == object:
        raise PBasexArtifactFormatError(f"{fname}: object dtype not allowed")


def _validate_arrays_entry_structure(entry: dict[str, object]) -> None:
    """Validate that an arrays metadata entry has the required structure.

    Dense entries: layout, shape, dtype, finite.
    CSR entries: layout=csr, rank-2 shape, dtype, finite, nnz (int >= 0).
    Rejects unsupported extra keys.
    """
    layout = entry.get("layout")
    if layout not in ("vector", "matrix", "csr"):
        raise PBasexArtifactFormatError(
            f"arrays entry has unsupported layout {layout!r}"
        )

    if layout == "csr":
        allowed_keys = {"layout", "shape", "dtype", "finite", "nnz"}
    else:
        allowed_keys = {"layout", "shape", "dtype", "finite"}
    extra = set(entry.keys()) - allowed_keys
    if extra:
        raise PBasexArtifactFormatError(
            f"arrays entry has unsupported keys: {sorted(extra)!r}"
        )
    missing = allowed_keys - set(entry.keys())
    if missing:
        raise PBasexArtifactFormatError(
            f"arrays entry missing keys: {sorted(missing)!r}"
        )

    shape = entry.get("shape")
    if not isinstance(shape, list) or not all(
        isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in shape
    ):
        raise PBasexArtifactFormatError(
            f"arrays entry shape must be list of nonnegative ints: {shape!r}"
        )

    dtype_str = entry.get("dtype")
    if not isinstance(dtype_str, str):
        raise PBasexArtifactFormatError(
            f"arrays entry dtype must be a string: {dtype_str!r}"
        )
    try:
        dt = np.dtype(dtype_str)
    except TypeError:
        raise PBasexArtifactFormatError(f"invalid dtype string: {dtype_str!r}")
    if dt is np.dtype(object):
        raise PBasexArtifactFormatError(f"object dtype not allowed: {dtype_str!r}")

    finite = entry.get("finite")
    if not isinstance(finite, bool):
        raise PBasexArtifactFormatError(
            f"arrays entry finite must be bool, got {type(finite).__name__}"
        )

    if layout == "csr":
        if len(shape) != 2:
            raise PBasexArtifactFormatError(
                f"CSR arrays entry must have rank-2 shape, got {shape!r}"
            )
        nnz = entry.get("nnz")
        if not isinstance(nnz, int) or isinstance(nnz, bool) or nnz < 0:
            raise PBasexArtifactFormatError(
                f"CSR arrays entry nnz must be nonnegative built-in int, got {nnz!r}"
            )


def strict_load_npy(
    fpath: Path,
    *,
    arrays_meta: dict[str, dict[str, object]],
    rel_name: str,
    allow_pickle: bool = False,
    mmap_mode: Literal["r+", "r", "w+", "c"] | None = None,
) -> np.ndarray:
    """Load *fpath* and validate against *arrays_meta[rel_name]*.

    *arrays_meta[rel_name]* MUST exist — a missing entry raises
    ``PBasexArtifactFormatError``.
    """
    if rel_name not in arrays_meta:
        raise PBasexArtifactFormatError(f"missing arrays entry for {rel_name!r}")
    try:
        loaded = np.load(str(fpath), allow_pickle=allow_pickle, mmap_mode=mmap_mode)
    except (ValueError, OSError) as exc:
        raise PBasexArtifactFormatError(f"cannot load {rel_name}: {exc}") from exc
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            if loaded.files != ["data"]:
                raise PBasexArtifactFormatError(
                    f"{rel_name}: compressed array must contain exactly "
                    "the 'data' member"
                )
            try:
                arr = loaded["data"]
            except (KeyError, OSError, ValueError) as exc:
                raise PBasexArtifactFormatError(
                    f"cannot load {rel_name} data member: {exc}"
                ) from exc
        finally:
            loaded.close()
    else:
        arr = loaded
    expected = arrays_meta[rel_name]
    _check_array_metadata(arr, rel_name, expected)
    arr.setflags(write=False)
    return arr


def strict_load_polar_grid(
    grid_dir: Path,
    *,
    arrays_meta: dict[str, dict[str, object]],
    rmax: int,
    dtype: np.dtype[np.float64],
) -> PolarSamplingGrid:
    """Load a ``PolarSamplingGrid`` using strict validation.

    Derives ``n_theta`` from the loaded data, not from a parameter,
    so the grid is self-describing.
    """
    from pypbasex.geometry import PolarSamplingGrid

    radii = strict_load_npy(
        grid_dir / "radii.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/radii.npy",
    )
    theta = strict_load_npy(
        grid_dir / "theta.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/theta.npy",
    )
    rows = strict_load_npy(
        grid_dir / "rows.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/rows.npy",
    )
    cp = strict_load_npy(
        grid_dir / "columns_positive.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/columns_positive.npy",
    )
    cn = strict_load_npy(
        grid_dir / "columns_negative.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/columns_negative.npy",
    )
    # Cross-validate shapes — derive n_theta from data
    n_theta = theta.shape[0]
    exp_r = rmax + 1
    if radii.shape != (exp_r,):
        raise PBasexArtifactFormatError(
            f"polar radii shape mismatch: expected ({exp_r},), got {radii.shape}"
        )
    exp_2d = (n_theta, exp_r)
    for name, arr in [
        ("rows", rows),
        ("columns_positive", cp),
        ("columns_negative", cn),
    ]:
        if arr.shape != exp_2d:
            raise PBasexArtifactFormatError(
                f"polar {name} shape mismatch: expected {exp_2d}, got {arr.shape}"
            )
    return PolarSamplingGrid(
        radii=radii, theta=theta, rows=rows, columns_positive=cp, columns_negative=cn
    )


def strict_load_cartesian_grid(
    grid_dir: Path,
    *,
    arrays_meta: dict[str, dict[str, object]],
    image_shape: tuple[int, int],
    origin_column: float,
    dtype: np.dtype[np.float64],
) -> CartesianSamplingGrid:
    """Load the right-half Cartesian sampling grid from validated array entries.

    Derive expected shape as ``(n_rows, n_cols - ceil(origin_column))``. Require
    five floating-point coordinate arrays of the configured dtype and a
    Boolean validity mask of that shape. Invalid metadata or arrays raise
    PBasexArtifactFormatError.
    """
    from math import ceil

    from pypbasex.sampling import CartesianSamplingGrid

    n_rows, n_cols = image_shape
    first_col = ceil(origin_column)
    exp_cols = n_cols - first_col
    exp_shape = (n_rows, exp_cols)

    rows = strict_load_npy(
        grid_dir / "rows.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/rows.npy",
    )
    cols = strict_load_npy(
        grid_dir / "columns.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/columns.npy",
    )
    rc = strict_load_npy(
        grid_dir / "reflected_columns.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/reflected_columns.npy",
    )
    radii = strict_load_npy(
        grid_dir / "radii.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/radii.npy",
    )
    dc = strict_load_npy(
        grid_dir / "detector_cosine.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/detector_cosine.npy",
    )
    valid = strict_load_npy(
        grid_dir / "valid.npy",
        arrays_meta=arrays_meta,
        rel_name="sampling_grid/valid.npy",
    )
    # Validate shapes
    for name, arr in [
        ("rows", rows),
        ("columns", cols),
        ("reflected_columns", rc),
        ("radii", radii),
        ("detector_cosine", dc),
        ("valid", valid),
    ]:
        if arr.shape != exp_shape:
            raise PBasexArtifactFormatError(
                f"cartesian {name} shape mismatch: expected {exp_shape}, got {arr.shape}"
            )
    if valid.dtype != np.bool_:
        raise PBasexArtifactFormatError(
            f"cartesian valid must be bool, got {valid.dtype}"
        )
    return CartesianSamplingGrid(
        rows=rows,
        columns=cols,
        reflected_columns=rc,
        radii=radii,
        detector_cosine=dc,
        valid=valid,
    )


def write_angular(
    directory: Path,
    angular: np.ndarray | None,
    digests: dict[str, str],
    arrays: dict[str, object],
) -> None:
    """Store the exact QR frame, including column signs, in the manifest."""
    if angular is not None:
        name = "angular.npy"
        np.save(directory / name, angular, allow_pickle=False)
        digests[name] = sha256_hex(directory / name)
        arrays[name] = _build_arrays_entry("matrix", angular)


def load_angular(
    source: Path,
    arrays: dict[str, dict[str, object]],
    grid: PolarSamplingGrid | CartesianSamplingGrid,
    orders: np.ndarray,
) -> np.ndarray | None:
    """Validate orthonormality and coverage of the selected angular span."""
    if "angular.npy" not in arrays:
        return None
    q = strict_load_npy(
        source / "angular.npy", arrays_meta=arrays, rel_name="angular.npy"
    )
    if (
        not hasattr(grid, "theta")
        or q.ndim != 2
        or q.dtype != np.float64
        or q.shape[0] != cast("PolarSamplingGrid", grid).theta.size
        or not 1 <= q.shape[1] <= 5
        or orders[-1] > 4
        or not np.allclose(q.T @ q, np.eye(q.shape[1]), rtol=0, atol=1e-12)
    ):
        raise PBasexArtifactFormatError("invalid angular QR frame")
    powers = sorted({n for degree in orders for n in range(int(degree), -1, -2)})
    poly = np.cos(cast("PolarSamplingGrid", grid).theta[:, None]) ** np.array(powers)
    if not np.allclose(q @ (q.T @ poly), poly, rtol=0, atol=1e-12):
        raise PBasexArtifactFormatError("angular QR frame omits fitted orders")
    q.setflags(write=False)
    return q
