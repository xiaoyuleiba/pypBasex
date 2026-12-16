"""Tests for the public package surface."""

from pathlib import Path

import pytest

import pypbasex


def test_package_version() -> None:
    assert pypbasex.__version__ == "1.0.1"


def test_package_version_matches_pyproject() -> None:
    pyproject = Path("pyproject.toml").read_text()

    assert f'version = "{pypbasex.__version__}"' in pyproject


def test_mit_license_is_declared_and_shipped() -> None:
    pyproject = Path("pyproject.toml").read_text()
    license_text = Path("LICENSE").read_text()

    assert 'license = "MIT"' in pyproject
    assert 'license-files = ["LICENSE"]' in pyproject
    assert license_text.startswith("MIT License")
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in license_text


def test_citation_metadata_matches_package() -> None:
    citation = Path("CITATION.cff").read_text()

    assert f"version: {pypbasex.__version__}" in citation
    assert "license: MIT" in citation
    assert "doi: 10.1063/1.1807578" in citation


def test_public_exports() -> None:
    assert pypbasex.__all__ == [
        "PBasexBasis",
        "PBasex",
        "PBasexResult",
        "__version__",
    ]
    from pypbasex import PBasex, PBasexBasis, PBasexResult

    assert PBasexBasis is not None
    assert PBasex is not None
    assert PBasexResult is not None


def test_no_pbasex_transform() -> None:
    with pytest.raises(AttributeError):
        pypbasex.pbasex_transform  # type: ignore[attr-defined]


def test_no_cache_functions() -> None:
    for name in (
        "set_memory_cache_size",
        "memory_cache_info",
        "clear_memory_cache",
    ):
        with pytest.raises(AttributeError):
            getattr(pypbasex, name)


def test_no_old_pbasex_constructor_export() -> None:
    """The old direct-PBasex constructor workflow is removed."""
    # Verify PBasex exists but is the new one (from model.py, not transform.py)
    from pypbasex.model import PBasex as ModelPBasex

    assert pypbasex.PBasex is ModelPBasex


def test_core_dependencies_do_not_include_tqdm() -> None:
    pyproject = Path("pyproject.toml").read_text()

    assert '"tqdm' not in pyproject


def test_python_compatibility_metadata_is_declared() -> None:
    pyproject = Path("pyproject.toml").read_text()

    assert 'requires-python = ">=3.10"' in pyproject
    for minor in range(10, 16):
        assert f'"Programming Language :: Python :: 3.{minor}"' in pyproject
