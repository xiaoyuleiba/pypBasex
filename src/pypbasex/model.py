"""PBasex — an already-factorized pBasex model."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import tempfile
from numbers import Real
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid
from pypbasex.result import PBasexResult, build_result
from pypbasex.sampling import (
    CartesianSamplingGrid,
    sample_cartesian_image,
    sample_polar_image,
)
from pypbasex.solver import SVDFactors, solve_weighted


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
    from pypbasex.errors import PBasexArtifactFormatError, PBasexArtifactIntegrityError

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
        self.weights.setflags(write=False)
        if row_mask is not None:
            row_mask.setflags(write=False)
        self._row_mask = row_mask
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

    _SCHEMA_VERSION = 1

    def save(self, path: str, *, compression: str = "compressed") -> None:
        """Persist the model to *path* as a directory artifact.

        ``compression`` may be ``"compressed"`` (one ``.npz`` per factor) or
        ``"uncompressed"`` (standalone ``.npy`` files, memory-mappable).
        """
        if compression not in ("compressed", "uncompressed"):
            raise ValueError("compression must be 'compressed' or 'uncompressed'")

        target = Path(path)
        parent = target.parent
        if not parent.is_dir():
            raise FileNotFoundError(f"parent directory does not exist: {parent}")

        # Explicitly reject an existing target (spec rule 4).
        if target.exists():
            raise FileExistsError(f"target already exists: {target}")

        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp.", dir=str(parent)))
        try:
            _write_model_artifact(
                self,
                tmp_dir,
                compression=compression,
                schema_version=self._SCHEMA_VERSION,
            )
            # Atomic publish — observers see nothing or the complete artifact.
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
    def load(cls, path: str) -> PBasex:
        """Load a model artifact from *path*."""

        source = Path(path)
        if not source.is_dir():
            raise FileNotFoundError(f"model artifact not found: {path}")

        metadata_path = source / "metadata.json"
        if not metadata_path.is_file():
            raise RuntimeError(f"model artifact missing metadata.json: {path}")

        with open(metadata_path, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)

        from pypbasex.errors import (
            PBasexArtifactFormatError,
            PBasexArtifactIntegrityError,
            PBasexArtifactVersionError,
        )

        if metadata.get("schema_version") != cls._SCHEMA_VERSION:
            raise PBasexArtifactVersionError(
                f"unsupported schema version {metadata.get('schema_version')}"
            )
        if metadata.get("artifact_kind") != "model":
            raise PBasexArtifactFormatError("artifact_kind is not 'model'")

        # Validate required metadata fields
        for key in (
            "schema_version",
            "artifact_kind",
            "image_shape",
            "legendre_orders",
            "radial_centers",
            "dtype",
            "sampling",
        ):
            if key not in metadata:
                raise PBasexArtifactFormatError(f"metadata missing required key: {key}")

        # Verify file digests against metadata
        stored_digests = metadata.get("digests", {})
        _verify_digests(source, stored_digests)

        resolved_dtype = np.dtype(metadata["dtype"])
        raw_origin = metadata.get("origin")
        origin = tuple(raw_origin) if raw_origin is not None else None
        geometry = DetectorGeometry.create(
            tuple(metadata["image_shape"]),
            origin=origin,
            rmax=metadata["rmax"],
        )
        orders = np.array(metadata["legendre_orders"], dtype=np.int64)
        orders.setflags(write=False)
        centers = np.array(metadata["radial_centers"], dtype=resolved_dtype)
        centers.setflags(write=False)

        comp = metadata.get("compression", "compressed")

        def _load_factor(name: str) -> NDArray[np.floating]:
            fpath = source / name
            if not fpath.is_file():
                raise PBasexArtifactIntegrityError(f"missing factor file: {fpath}")
            loaded = np.load(str(fpath), allow_pickle=False)
            if hasattr(loaded, "files"):
                # .npz file — extract the first (and only) array
                arr = loaded[loaded.files[0]]  # type: ignore[index]
            else:
                arr = loaded  # type: ignore[assignment]
            result = np.asarray(arr)
            result.setflags(write=False)
            return result

        u = _load_factor("svd_u.npz" if comp == "compressed" else "svd_u.npy")
        s = _load_factor("svd_s.npz" if comp == "compressed" else "svd_s.npy")
        vh = _load_factor("svd_vh.npz" if comp == "compressed" else "svd_vh.npy")
        w = _load_factor("weights.npy")
        factors = SVDFactors(u=u, s=s, vh=vh, weights=w)

        sampling = metadata["sampling"]
        if sampling == "polar":
            grid_dir = source / "sampling_grid"
            grid = _load_polar_grid_from_dir(grid_dir, dtype=resolved_dtype)
        else:
            grid_dir = source / "sampling_grid"
            grid = _load_cartesian_grid_from_dir(grid_dir, dtype=resolved_dtype)

        row_mask = None
        if "row_mask" in metadata:
            mask_path = source / "row_mask.npy"
            if mask_path.is_file():
                row_mask = np.load(str(mask_path), allow_pickle=False)
                row_mask.setflags(write=False)

        instance = cls.__new__(cls)
        object.__setattr__(instance, "_initialized", False)
        object.__setattr__(instance, "geometry", geometry)
        object.__setattr__(instance, "legendre_orders", orders)
        object.__setattr__(instance, "radial_centers", centers)
        object.__setattr__(instance, "fwhm", metadata["fwhm"])
        object.__setattr__(instance, "sampling", sampling)
        object.__setattr__(instance, "dtype", resolved_dtype)
        object.__setattr__(instance, "_grid", grid)
        object.__setattr__(instance, "factors", factors)
        object.__setattr__(instance, "weights", w)
        object.__setattr__(instance, "_row_mask", row_mask)
        object.__setattr__(instance, "_initialized", True)
        return instance


def _load_polar_grid_from_dir(
    grid_dir: Path,
    *,
    dtype: np.dtype[np.float32] | np.dtype[np.float64],
) -> PolarSamplingGrid:
    radii = np.load(str(grid_dir / "radii.npy"), allow_pickle=False)
    theta = np.load(str(grid_dir / "theta.npy"), allow_pickle=False)
    rows = np.load(str(grid_dir / "rows.npy"), allow_pickle=False)
    cp = np.load(str(grid_dir / "columns_positive.npy"), allow_pickle=False)
    cn = np.load(str(grid_dir / "columns_negative.npy"), allow_pickle=False)
    return PolarSamplingGrid(
        radii=radii.astype(dtype, copy=False),
        theta=theta.astype(dtype, copy=False),
        rows=rows.astype(dtype, copy=False),
        columns_positive=cp.astype(dtype, copy=False),
        columns_negative=cn.astype(dtype, copy=False),
    )


def _load_cartesian_grid_from_dir(
    grid_dir: Path,
    *,
    dtype: np.dtype[np.float32] | np.dtype[np.float64],
) -> CartesianSamplingGrid:
    rows = np.load(str(grid_dir / "rows.npy"), allow_pickle=False)
    cols = np.load(str(grid_dir / "columns.npy"), allow_pickle=False)
    rc = np.load(str(grid_dir / "reflected_columns.npy"), allow_pickle=False)
    radii = np.load(str(grid_dir / "radii.npy"), allow_pickle=False)
    dc = np.load(str(grid_dir / "detector_cosine.npy"), allow_pickle=False)
    valid = np.load(str(grid_dir / "valid.npy"), allow_pickle=False)
    return CartesianSamplingGrid(
        rows=rows.astype(dtype, copy=False),
        columns=cols.astype(dtype, copy=False),
        reflected_columns=rc.astype(dtype, copy=False),
        radii=radii.astype(dtype, copy=False),
        detector_cosine=dc.astype(dtype, copy=False),
        valid=valid.astype(bool, copy=False),
    )


def _write_model_artifact(
    model: PBasex,
    target_dir: Path,
    *,
    compression: str,
    schema_version: int,
) -> None:
    """Write all model artifact files into *target_dir* (must be empty)."""
    from pypbasex import __version__

    target_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}

    def _write_and_digest(fname: str, arr: NDArray[np.generic]) -> None:
        fpath = target_dir / fname
        np.save(str(fpath), arr, allow_pickle=False)
        h = hashlib.sha256()
        with open(fpath, "rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        digests[fname] = h.hexdigest()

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
            h = hashlib.sha256()
            with open(fpath, "rb") as fh:
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
            digests[f"{name}.npz"] = h.hexdigest()
    else:
        _write_and_digest("svd_u.npy", model.factors.u)
        _write_and_digest("svd_s.npy", model.factors.s)
        _write_and_digest("svd_vh.npy", model.factors.vh)

    # sampling_grid/
    grid_dir = target_dir / "sampling_grid"
    grid_dir.mkdir()
    grid = model._grid
    if isinstance(grid, PolarSamplingGrid):
        for name in (
            "radii",
            "theta",
            "rows",
            "columns_positive",
            "columns_negative",
        ):
            fname = f"sampling_grid/{name}.npy"
            fpath = grid_dir / f"{name}.npy"
            np.save(str(fpath), getattr(grid, name), allow_pickle=False)
            h = hashlib.sha256()
            with open(fpath, "rb") as fh:
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
            digests[fname] = h.hexdigest()
    else:
        for name in (
            "rows",
            "columns",
            "reflected_columns",
            "radii",
            "detector_cosine",
            "valid",
        ):
            fname = f"sampling_grid/{name}.npy"
            fpath = grid_dir / f"{name}.npy"
            np.save(str(fpath), getattr(grid, name), allow_pickle=False)
            h = hashlib.sha256()
            with open(fpath, "rb") as fh:
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
            digests[fname] = h.hexdigest()

    # row_mask
    if model._row_mask is not None:
        _write_and_digest("row_mask.npy", model._row_mask)

    metadata: dict[str, object] = {
        "schema_version": schema_version,
        "package_version": __version__,
        "artifact_kind": "model",
        "sampling": model.sampling,
        "image_shape": list(model.geometry.image_shape),
        "origin": list(model.geometry.origin),
        "rmax": model.geometry.rmax,
        "legendre_orders": [int(o) for o in model.legendre_orders],
        "radial_centers": model.radial_centers.tolist(),
        "fwhm": model.fwhm,
        "dtype": str(model.dtype),
        "compression": compression,
        "digests": digests,
    }
    if model._row_mask is not None:
        metadata["row_mask"] = True

    metadata_path = target_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)
        fh.write("\n")
