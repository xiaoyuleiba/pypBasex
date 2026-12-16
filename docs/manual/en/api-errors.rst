Exceptions
====================

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   A basis must be prepared or loaded before factorization or saving. Subclass of ``RuntimeError``.


.. py:exception:: pypbasex.errors.PBasexArtifactError

   Base class for artifact validation failures. Subclass of ``RuntimeError``; catch it to handle any of the three artifact validation errors below.


.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   Metadata is malformed or required file structure is invalid. Subclass of :py:exc:`PBasexArtifactError`.


.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   A required file is missing, fails its digest check, or contains arrays with unexpected shape or dtype. Subclass of :py:exc:`PBasexArtifactError`.


.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   The artifact schema is incompatible with this package version. Subclass of :py:exc:`PBasexArtifactError`.
