"""Tests for the public error hierarchy (PBasexBasisNotPreparedError, artifact errors)."""

import pytest

from pypbasex.errors import (
    PBasexArtifactError,
    PBasexArtifactFormatError,
    PBasexArtifactIntegrityError,
    PBasexArtifactVersionError,
    PBasexBasisNotPreparedError,
)


class TestImportable:
    """Each exception class is importable from pypbasex.errors."""

    def test_pbasex_basis_not_prepared_error_is_importable(self) -> None:
        assert PBasexBasisNotPreparedError is not None

    def test_pbasex_artifact_error_is_importable(self) -> None:
        assert PBasexArtifactError is not None

    def test_pbasex_artifact_format_error_is_importable(self) -> None:
        assert PBasexArtifactFormatError is not None

    def test_pbasex_artifact_integrity_error_is_importable(self) -> None:
        assert PBasexArtifactIntegrityError is not None

    def test_pbasex_artifact_version_error_is_importable(self) -> None:
        assert PBasexArtifactVersionError is not None


class TestRuntimeErrorSubclass:
    """Every exception inherits from RuntimeError (not just Exception)."""

    def test_basis_not_prepared_is_runtime_error(self) -> None:
        assert issubclass(PBasexBasisNotPreparedError, RuntimeError)

    def test_artifact_error_is_runtime_error(self) -> None:
        assert issubclass(PBasexArtifactError, RuntimeError)

    def test_artifact_format_error_is_runtime_error(self) -> None:
        assert issubclass(PBasexArtifactFormatError, RuntimeError)

    def test_artifact_integrity_error_is_runtime_error(self) -> None:
        assert issubclass(PBasexArtifactIntegrityError, RuntimeError)

    def test_artifact_version_error_is_runtime_error(self) -> None:
        assert issubclass(PBasexArtifactVersionError, RuntimeError)


class TestMRO:
    """Hierarchy assertions: artifact-specific errors inherit from PBasexArtifactError."""

    def test_artifact_format_error_is_artifact_error(self) -> None:
        assert issubclass(PBasexArtifactFormatError, PBasexArtifactError)

    def test_artifact_integrity_error_is_artifact_error(self) -> None:
        assert issubclass(PBasexArtifactIntegrityError, PBasexArtifactError)

    def test_artifact_version_error_is_artifact_error(self) -> None:
        assert issubclass(PBasexArtifactVersionError, PBasexArtifactError)

    def test_basis_not_prepared_is_not_artifact_error(self) -> None:
        assert not issubclass(PBasexBasisNotPreparedError, PBasexArtifactError)

    def test_artifact_error_is_not_basis_not_prepared(self) -> None:
        assert not issubclass(PBasexArtifactError, PBasexBasisNotPreparedError)


class TestIsInstance:
    """isinstance checks reflect the inheritance hierarchy."""

    def test_basis_not_prepared_instance(self) -> None:
        exc = PBasexBasisNotPreparedError()
        assert isinstance(exc, PBasexBasisNotPreparedError)
        assert isinstance(exc, RuntimeError)
        assert isinstance(exc, Exception)
        assert not isinstance(exc, PBasexArtifactError)

    def test_artifact_error_instance(self) -> None:
        exc = PBasexArtifactError()
        assert isinstance(exc, PBasexArtifactError)
        assert isinstance(exc, RuntimeError)
        assert isinstance(exc, Exception)
        assert not isinstance(exc, PBasexBasisNotPreparedError)

    def test_artifact_format_error_instance(self) -> None:
        exc = PBasexArtifactFormatError()
        assert isinstance(exc, PBasexArtifactFormatError)
        assert isinstance(exc, PBasexArtifactError)
        assert isinstance(exc, RuntimeError)
        assert isinstance(exc, Exception)

    def test_artifact_integrity_error_instance(self) -> None:
        exc = PBasexArtifactIntegrityError()
        assert isinstance(exc, PBasexArtifactIntegrityError)
        assert isinstance(exc, PBasexArtifactError)
        assert isinstance(exc, RuntimeError)
        assert isinstance(exc, Exception)

    def test_artifact_version_error_instance(self) -> None:
        exc = PBasexArtifactVersionError()
        assert isinstance(exc, PBasexArtifactVersionError)
        assert isinstance(exc, PBasexArtifactError)
        assert isinstance(exc, RuntimeError)
        assert isinstance(exc, Exception)


class TestExceptionMessage:
    """Each exception preserves its message string."""

    @pytest.mark.parametrize(
        ("exception_type", "message"),
        [
            (PBasexBasisNotPreparedError, "call prepare() before factorize()"),
            (PBasexArtifactError, "artifact validation failed"),
            (PBasexArtifactFormatError, "malformed metadata: missing 'version'"),
            (PBasexArtifactIntegrityError, "digest mismatch for projected/order_0.npz"),
            (PBasexArtifactVersionError, "unsupported schema version 3"),
        ],
    )
    def test_message_is_preserved(
        self,
        exception_type: type[Exception],
        message: str,
    ) -> None:
        exc = exception_type(message)
        assert str(exc) == message
        assert exc.args == (message,)
