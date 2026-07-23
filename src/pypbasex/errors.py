"""Public exception hierarchy for basis and artifact lifecycle."""


class PBasexBasisNotPreparedError(RuntimeError):
    """Raised when factorize() or save() is called on a CONFIGURED basis."""


class PBasexArtifactError(RuntimeError):
    """Base for all artifact validation failures."""


class PBasexArtifactFormatError(PBasexArtifactError):
    """Malformed metadata or unexpected file structure."""


class PBasexArtifactIntegrityError(PBasexArtifactError):
    """Missing files, wrong shape/dtype, digest mismatch."""


class PBasexArtifactVersionError(PBasexArtifactError):
    """Incompatible schema version."""
