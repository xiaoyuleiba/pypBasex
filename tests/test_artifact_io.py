"""Tests for strict artifact file loading."""

import numpy as np
import pytest

from pypbasex._artifact_io import strict_load_npy
from pypbasex.errors import PBasexArtifactFormatError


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
