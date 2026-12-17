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
        """Check that the package exposes the unprepared-basis exception."""
        assert PBasexBasisNotPreparedError is not None

    def test_pbasex_artifact_error_is_importable(self) -> None:
        """Check that the package exposes the base artifact exception."""
        assert PBasexArtifactError is not None

    def test_pbasex_artifact_format_error_is_importable(self) -> None:
        """Check that the package exposes the artifact format exception."""
        assert PBasexArtifactFormatError is not None

    def test_pbasex_artifact_integrity_error_is_importable(self) -> None:
        """Check that the package exposes the artifact integrity exception."""
        assert PBasexArtifactIntegrityError is not None

    def test_pbasex_artifact_version_error_is_importable(self) -> None:
        """Check that the package exposes the artifact version exception."""
        assert PBasexArtifactVersionError is not None


class TestRuntimeErrorSubclass:
    """Every exception inherits from RuntimeError (not just Exception)."""

    def test_basis_not_prepared_is_runtime_error(self) -> None:
        """Verify that unprepared-basis failures can be caught as RuntimeError."""
        assert issubclass(PBasexBasisNotPreparedError, RuntimeError)

    def test_artifact_error_is_runtime_error(self) -> None:
        """Verify that the base artifact exception can be caught as RuntimeError."""
        assert issubclass(PBasexArtifactError, RuntimeError)

    def test_artifact_format_error_is_runtime_error(self) -> None:
        """Verify that artifact format failures can be caught as RuntimeError."""
        assert issubclass(PBasexArtifactFormatError, RuntimeError)

    def test_artifact_integrity_error_is_runtime_error(self) -> None:
        """Verify that artifact integrity failures can be caught as RuntimeError."""
        assert issubclass(PBasexArtifactIntegrityError, RuntimeError)

    def test_artifact_version_error_is_runtime_error(self) -> None:
        """Verify that unsupported artifact versions can be caught as RuntimeError."""
        assert issubclass(PBasexArtifactVersionError, RuntimeError)


class TestMRO:
    """Hierarchy assertions: artifact-specific errors inherit from PBasexArtifactError."""

    def test_artifact_format_error_is_artifact_error(self) -> None:
        """Verify that format errors reach a handler for the
        common artifact base class.
        """
        assert issubclass(PBasexArtifactFormatError, PBasexArtifactError)

    def test_artifact_integrity_error_is_artifact_error(self) -> None:
        """Verify that integrity errors reach a handler for the
        common artifact base class.
        """
        assert issubclass(PBasexArtifactIntegrityError, PBasexArtifactError)

    def test_artifact_version_error_is_artifact_error(self) -> None:
        """Verify that version errors reach a handler for the
        common artifact base class.
        """
        assert issubclass(PBasexArtifactVersionError, PBasexArtifactError)

    def test_basis_not_prepared_is_not_artifact_error(self) -> None:
        """Verify that an unprepared basis belongs to a separate RuntimeError branch."""
        assert not issubclass(PBasexBasisNotPreparedError, PBasexArtifactError)

    def test_artifact_error_is_not_basis_not_prepared(self) -> None:
        """Verify that a generic artifact failure belongs to a
        separate RuntimeError branch.
        """
        assert not issubclass(PBasexArtifactError, PBasexBasisNotPreparedError)


class TestIsInstance:
    """isinstance checks reflect the inheritance hierarchy."""

    def test_basis_not_prepared_instance(self) -> None:
        """Check the concrete type and RuntimeError ancestry of
        an unprepared-basis instance.
        """
        exc = PBasexBasisNotPreparedError()
        assert isinstance(exc, PBasexBasisNotPreparedError)
        assert isinstance(exc, RuntimeError)
        assert isinstance(exc, Exception)
        assert not isinstance(exc, PBasexArtifactError)

    def test_artifact_error_instance(self) -> None:
        """Check the concrete type and RuntimeError ancestry of a
        base artifact error instance.
        """
        exc = PBasexArtifactError()
        assert isinstance(exc, PBasexArtifactError)
        assert isinstance(exc, RuntimeError)
        assert isinstance(exc, Exception)
        assert not isinstance(exc, PBasexBasisNotPreparedError)

    def test_artifact_format_error_instance(self) -> None:
        """Check the artifact and runtime ancestry of a format error instance."""
        exc = PBasexArtifactFormatError()
        assert isinstance(exc, PBasexArtifactFormatError)
        assert isinstance(exc, PBasexArtifactError)
        assert isinstance(exc, RuntimeError)
        assert isinstance(exc, Exception)

    def test_artifact_integrity_error_instance(self) -> None:
        """Check the artifact and runtime ancestry of an integrity error instance."""
        exc = PBasexArtifactIntegrityError()
        assert isinstance(exc, PBasexArtifactIntegrityError)
        assert isinstance(exc, PBasexArtifactError)
        assert isinstance(exc, RuntimeError)
        assert isinstance(exc, Exception)

    def test_artifact_version_error_instance(self) -> None:
        """Check the artifact and runtime ancestry of a version error instance."""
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
        """Verify that the selected exception exposes the
        original diagnostic text via str().
        """
        exc = exception_type(message)
        assert str(exc) == message
        assert exc.args == (message,)
