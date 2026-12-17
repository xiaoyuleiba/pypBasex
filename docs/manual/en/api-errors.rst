Exceptions
==========

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   Raised when attempting to factorize or save a basis that has not yet been prepared or loaded. Subclass of ``RuntimeError``.

.. py:exception:: pypbasex.errors.PBasexArtifactError

   Base class for saved basis and model validation failures (subclass of ``RuntimeError``). Catch this class to handle all three specific validation errors below.

.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   Raised when the saved metadata, directory structure, or array layout
   violates the format. Examples include an unexpected array shape or dtype.
   Subclass of :py:exc:`PBasexArtifactError`.

.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   Raised when a required file is missing or fails its SHA-256 digest check,
   or a required path is a symbolic link. Subclass of
   :py:exc:`PBasexArtifactError`.

.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   Raised when a saved artifact uses a schema version incompatible with the installed version of pypBasex. Subclass of :py:exc:`PBasexArtifactError`.
