"""Public exception hierarchy for basis and artifact lifecycle."""


class PBasexBasisNotPreparedError(RuntimeError):
    """The basis is not ready for factorization or saving.

    Call prepare() first, or load a saved ready basis.
    """


class PBasexArtifactError(RuntimeError):
    """Base exception for failures validating saved basis or model artifacts."""


class PBasexArtifactFormatError(PBasexArtifactError):
    """Artifact metadata or required file structure is malformed."""


class PBasexArtifactIntegrityError(PBasexArtifactError):
    """A required file or array fails integrity checks.

    Examples include missing files and digest or array metadata mismatches.
    """


class PBasexArtifactVersionError(PBasexArtifactError):
    """The artifact schema is not supported by this package version."""
