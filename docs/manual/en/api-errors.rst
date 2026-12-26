Exceptions
==========

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   Raised when attempting to factorize or save a basis that has not been prepared or loaded. Subclass of ``RuntimeError``.

.. py:exception:: pypbasex.errors.PBasexArtifactError

   Base class for saved basis and model validation failures (subclass of ``RuntimeError``). Catch this exception to handle all three concrete validation errors below.

.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   Raised when saved metadata, directory structure, array shapes, or dtypes do not match the expected format. Subclass of :py:exc:`PBasexArtifactError`.

.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   Raised when a saved artifact is incomplete, corrupted, or fails integrity verification. Subclass of :py:exc:`PBasexArtifactError`.

.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   Raised when a saved artifact uses a storage version incompatible with the installed version of pypBasex. Subclass of :py:exc:`PBasexArtifactError`.
