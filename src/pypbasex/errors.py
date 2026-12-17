"""Public exception hierarchy for basis and artifact lifecycle."""


class PBasexBasisNotPreparedError(RuntimeError):
    """The basis is not ready for factorization or saving.

    Call prepare() first, or load a saved ready basis.
    """


class PBasexArtifactError(RuntimeError):
    """Base exception for failures validating saved basis or model artifacts.

    Catch this type to handle malformed contents, integrity failures and
    unsupported schema versions through one handler.
    """


class PBasexArtifactFormatError(PBasexArtifactError):
    """Artifact metadata, file layout or array contents violate the schema.

    Typical causes include malformed JSON, an invalid dtype or shape, and
    persisted sampling coordinates that disagree with the detector geometry.
    """


class PBasexArtifactIntegrityError(PBasexArtifactError):
    """An artifact fails file integrity checks.

    Examples include missing required files, symbolic links at required paths,
    and files whose SHA-256 digests differ from the manifest.
    """


class PBasexArtifactVersionError(PBasexArtifactError):
    """The artifact schema version is unsupported by the current package.

    Loading stops before interpreting the payload under a different schema.
    Use a package version that supports the stored schema or regenerate the
    artifact with the current package.
    """
