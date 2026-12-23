Exceptions
==========

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   Raised when attempting to factorize or save a basis that has not been prepared or loaded. Subclass of ``RuntimeError``.

.. py:exception:: pypbasex.errors.PBasexArtifactError

   Base class for saved basis and model validation failures (subclass of ``RuntimeError``). Catch this class to handle all three concrete validation errors below.

.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   Raised when saved metadata, directory structure, array shapes, or dtypes violate the artifact format. Subclass of :py:exc:`PBasexArtifactError`.

.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   Raised when a required file is missing, fails its SHA-256 digest check, or is a symbolic link. Subclass of :py:exc:`PBasexArtifactError`.

.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   Raised when a saved artifact uses a storage schema version incompatible with the installed version of pypBasex. Subclass of :py:exc:`PBasexArtifactError`.
