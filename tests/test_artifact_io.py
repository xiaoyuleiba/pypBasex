"""Tests for strict artifact file loading."""

import ctypes

import numpy as np
import pytest

from pypbasex._artifact_io import (
    _rename_noreplace,
    _validate_relative_path,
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


def test_rename_noreplace_moves_directory_and_rejects_existing_target(
    tmp_path,  # type: ignore[no-untyped-def]
) -> None:
    """_rename_noreplace moves a populated dir and raises FileExistsError on clash."""
    src = tmp_path / "src_dir"
    src.mkdir()
    (src / "payload.txt").write_text("ok", encoding="utf-8")
    dst = tmp_path / "dst_dir"

    _rename_noreplace(str(src), str(dst))
    assert not src.exists()
    assert (dst / "payload.txt").read_text(encoding="utf-8") == "ok"

    src2 = tmp_path / "src_dir_2"
    src2.mkdir()
    (src2 / "payload.txt").write_text("new", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _rename_noreplace(str(src2), str(dst))
    assert (dst / "payload.txt").read_text(encoding="utf-8") == "ok"
    assert src2.exists()

    existing_file = tmp_path / "existing_file"
    existing_file.write_text("file", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _rename_noreplace(str(src2), str(existing_file))
    assert existing_file.read_text(encoding="utf-8") == "file"


def test_rename_noreplace_win32_does_not_call_cdll_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows rename must use kernel32.MoveFileW without calling ctypes.CDLL(None)."""
    calls: list[tuple[str, str]] = []
    state = {"ret": 1, "last_error": 0}

    def fail_cdll(*args: object, **kwargs: object) -> object:
        raise AssertionError("ctypes.CDLL must not be called on win32")

    class FakeMoveFileW:
        argtypes: object = None
        restype: object = None

        def __call__(self, src: str, dst: str) -> int:
            calls.append((src, dst))
            return state["ret"]

    class FakeKernel32:
        def __init__(self, name: str, use_last_error: bool = False) -> None:
            assert name == "kernel32"
            assert use_last_error is True
            self.MoveFileW = FakeMoveFileW()

    def fake_get_last_error() -> int:
        return state["last_error"]

    def fake_win_error(code: int) -> OSError:
        return PermissionError(code, "access denied")

    monkeypatch.setattr("pypbasex._artifact_io.sys.platform", "win32")
    monkeypatch.setattr(ctypes, "CDLL", fail_cdll)
    monkeypatch.setattr(ctypes, "WinDLL", FakeKernel32, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", fake_get_last_error, raising=False)
    monkeypatch.setattr(ctypes, "WinError", fake_win_error, raising=False)

    _rename_noreplace("C:/tmp/src", "C:/tmp/dst")
    assert calls == [("C:/tmp/src", "C:/tmp/dst")]

    state["ret"] = 0
    for code in (80, 183):
        state["last_error"] = code
        with pytest.raises(FileExistsError):
            _rename_noreplace("C:/tmp/src", "C:/tmp/dst")

    state["last_error"] = 5
    with pytest.raises(PermissionError):
        _rename_noreplace("C:/tmp/src", "C:/tmp/dst")


def test_validate_relative_path_rejects_rooted_posix_path() -> None:
    """Leading '/' must be rejected as non-relative on every platform."""
    with pytest.raises(PBasexArtifactFormatError, match="relative"):
        _validate_relative_path("/etc/passwd")
