"""Tests for the public package surface."""

from pathlib import Path

import pytest

import pypbasex


def test_package_version() -> None:
    """Check that pypbasex publishes the expected release version."""
    assert pypbasex.__version__ == "4.0.0"


def test_package_version_matches_pyproject() -> None:
    """Compare the public version string with the distribution
    metadata in pyproject.toml.
    """
    pyproject = Path("pyproject.toml").read_text()

    assert f'version = "{pypbasex.__version__}"' in pyproject


def test_mit_license_is_declared_and_shipped() -> None:
    """Check the MIT license declaration and the presence of
    the repository license text.
    """
    pyproject = Path("pyproject.toml").read_text()
    license_text = Path("LICENSE").read_text()

    assert 'license = "MIT"' in pyproject
    assert 'license-files = ["LICENSE"]' in pyproject
    assert license_text.startswith("MIT License")
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in license_text


def test_citation_metadata_matches_package() -> None:
    """Check that the citation metadata agrees with the package version."""
    citation = Path("CITATION.cff").read_text()

    assert f"version: {pypbasex.__version__}" in citation
    assert "license: MIT" in citation
    assert "doi: 10.1063/1.1807578" in citation


def test_public_exports() -> None:
    """Verify the supported symbols exposed by the package's public import surface."""
    assert pypbasex.__all__ == [
        "PBasexBasis",
        "PBasex",
        "PBasexResult",
        "tools",
        "__version__",
    ]
    from pypbasex import PBasex, PBasexBasis, PBasexResult

    assert PBasexBasis is not None
    assert PBasex is not None
    assert PBasexResult is not None


def test_spectrum_exports_are_scoped_to_tools() -> None:
    for name in ("energy_spectrum", "EnergySpectrum", "EnergySpectrumWithStd"):
        assert name in pypbasex.tools.__all__
        assert not hasattr(pypbasex, name)


def test_no_pbasex_transform() -> None:
    """Guard against restoring the retired PBasexTransform name at package scope."""
    with pytest.raises(AttributeError):
        pypbasex.pbasex_transform  # type: ignore[attr-defined]


def test_no_cache_functions() -> None:
    """Guard against restoring retired cache helpers to the public package API."""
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
    """Check that tqdm is absent from the required runtime dependencies."""
    pyproject = Path("pyproject.toml").read_text()

    assert '"tqdm' not in pyproject


def test_python_compatibility_metadata_is_declared() -> None:
    """Verify the minimum Python version and classifiers through Python 3.15.

    Read pyproject.toml and require classifiers for each supported minor
    version from 3.10 to 3.15.
    """
    pyproject = Path("pyproject.toml").read_text()

    assert 'requires-python = ">=3.10"' in pyproject
    assert '"Typing :: Typed"' in pyproject
    for minor in range(10, 16):
        assert f'"Programming Language :: Python :: 3.{minor}"' in pyproject


def test_runtime_dependency_floors():
    """Keep manual installations aligned with the tested runtime minimums."""
    project = Path("pyproject.toml").read_text()
    manual = Path("docs/manual/requirements.txt").read_text().splitlines()
    for requirement in ("numpy>=2.0", "scipy>=1.13", "joblib>=1.4"):
        assert f'"{requirement}"' in project
        assert requirement in manual


def test_pecd_exports_are_scoped_to_tools() -> None:
    tools = pypbasex.tools
    assert {"pecd", "PECDResult"} <= set(tools.__all__)
    assert tools.PECDResult is tools.pecd.PECDResult
    assert tools.pecd.LPECDResult._fields == ("lpecd", "calc_order")
    assert tools.pecd.LPECDResultWithStd._fields == ("lpecd", "lpecd_std", "calc_order")
    assert tools.PECDResultWithStd is tools.pecd.PECDResultWithStd
    assert not hasattr(pypbasex, "PECDResult")


def test_release_companions_match():
    """Keep the lockfile, citation example and three manuals on the package version."""
    version = pypbasex.__version__
    lock = Path("uv.lock").read_text()
    assert f'name = "pypbasex"\nversion = "{version}"' in lock
    assert f"## {version} (" in Path("CHANGELOG.md").read_text()
    assert f"version   = {{v{version}}}" in Path("README.md").read_text()
    manual = Path("docs/manual")
    assert f'release = "{version}"' in (manual / "conf.py").read_text()
    for lang in ("en", "zh", "ja"):
        assert f"pypBasex {version}" in (manual / lang / "index.rst").read_text()
