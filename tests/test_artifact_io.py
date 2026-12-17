"""Tests for strict artifact file loading."""

import numpy as np
import pytest

from pypbasex._artifact_io import (
    load_metadata_json,
    sha256_hex,
    strict_load_npy,
    verify_digests,
)
from pypbasex.errors import PBasexArtifactFormatError


def test_load_metadata_json_rejects_nan(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """JSON with NaN must raise PBasexArtifactFormatError."""
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text('{"fwhm": NaN}\n', encoding="utf-8")
    with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
        load_metadata_json(meta_path)


def test_load_metadata_json_rejects_infinity(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """JSON with Infinity must raise PBasexArtifactFormatError."""
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text('{"fwhm": Infinity}\n', encoding="utf-8")
    with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
        load_metadata_json(meta_path)


def test_load_metadata_json_rejects_negative_infinity(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """JSON with -Infinity must raise PBasexArtifactFormatError."""
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text('{"fwhm": -Infinity}\n', encoding="utf-8")
    with pytest.raises(PBasexArtifactFormatError, match="non-finite"):
        load_metadata_json(meta_path)


def test_load_metadata_json_accepts_valid_numbers(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Valid finite JSON numbers must parse correctly."""
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text('{"fwhm": 2.0, "count": 3}\n', encoding="utf-8")
    result = load_metadata_json(meta_path)
    assert result["fwhm"] == 2.0
    assert result["count"] == 3


def test_load_metadata_json_wraps_invalid_utf8(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Invalid UTF-8 is an artifact format error, not a decoder leak."""
    meta_path = tmp_path / "metadata.json"
    meta_path.write_bytes(b'{"fwhm": "\xff"}\n')
    with pytest.raises(PBasexArtifactFormatError, match="malformed metadata JSON"):
        load_metadata_json(meta_path)


def test_strict_load_npz_rejects_hidden_object_member(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Compressed factors may contain exactly one numeric ``data`` member."""
    factor_path = tmp_path / "svd_u.npz"
    np.savez_compressed(
        factor_path,
        data=np.ones((2, 2), dtype=np.float64),
        hidden=np.array([object()], dtype=object),
    )
    arrays_meta = {
        "svd_u.npz": {
            "layout": "matrix",
            "shape": [2, 2],
            "dtype": "<f8",
            "finite": True,
        }
    }

    with pytest.raises(PBasexArtifactFormatError, match="member"):
        strict_load_npy(
            factor_path,
            arrays_meta=arrays_meta,
            rel_name="svd_u.npz",
        )


def test_verify_digests_does_not_walk_artifact_directory(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Digest verification must access only manifest-named paths."""
    required = tmp_path / "required.bin"
    required.write_bytes(b"required")
    (tmp_path / ".DS_Store").write_bytes(b"unrelated")

    def fail_walk(*args, **kwargs):  # type: ignore[no-untyped-def]
        """Fail if manifest verification tries to walk the artifact directory."""
        raise AssertionError("artifact directory must not be walked")

    monkeypatch.setattr("pypbasex._artifact_io.os.walk", fail_walk)

    verify_digests(tmp_path, {"required.bin": sha256_hex(required)})
