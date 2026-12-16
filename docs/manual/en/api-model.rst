PBasex
==================

.. py:class:: pypbasex.PBasex

   Immutable factorized model. Obtain it through :py:meth:`pypbasex.PBasexBasis.factorize` or :py:meth:`load`; do not instantiate the internal constructor.

Methods
----------------------------------------

.. automethod:: pypbasex.PBasex.transform

   Invert one detector image without altering the model.

   :param image: Finite real-valued two-dimensional array-like input matching ``geometry.image_shape``, converted to the model dtype.
   :param rcond: Finite nonnegative relative cutoff. Singular values at or below ``max(rcond, eps(dtype) * max(m, n)) * s_max`` are discarded, where ``m, n`` are the masked design dimensions.
   :param reconstruct: Boolean; ``False`` skips the inverse Cartesian central slice. Radial outputs and ``fitted_input`` are still produced.
   :param progress: ``"auto"``, ``True`` or ``False``.
   :return: :py:class:`pypbasex.PBasexResult`.
   :raises TypeError: Invalid argument types.
   :raises ValueError: Wrong image shape, nonfinite data, or invalid cutoff or progress setting.

.. automethod:: pypbasex.PBasex.project

   Calculate the fitted forward projection on the full Cartesian detector, not the inverse slice. Output is zero outside ``rmax``.

   :param result: A :py:class:`pypbasex.PBasexResult` with compatible geometry, sampling, basis orders, center radii, dimensions and dtype.
   :param n_jobs: As in :py:meth:`pypbasex.PBasexBasis.prepare`; the Cartesian integer-reflection fast path may not need parallel execution.
   :param progress: ``"auto"``, ``True`` or ``False``.
   :return: Floating array shaped like the detector image.
   :raises TypeError: Invalid argument type.
   :raises ValueError: Incompatible result, worker count or progress value.

.. automethod:: pypbasex.PBasex.save

   Write the model as an atomic directory artifact. Does not save the last image or result.

   :param path: Destination directory with an existing parent and no existing destination.
   :param compression: ``"uncompressed"`` for memory-mappable ``.npy`` factors or ``"compressed"`` for ``.npz``.
   :returns: ``None``.
   :raises ValueError: Unsupported compression value.
   :raises FileExistsError: Destination already exists.
   :raises FileNotFoundError: Destination parent is absent.

.. automethod:: pypbasex.PBasex.load

   Restore a reusable model and its factors; no refactorization is needed.

   :param path: Existing model artifact directory.
   :return: A ready-to-use model.
   :raises FileNotFoundError: Artifact directory is absent.
   :raises pypbasex.errors.PBasexArtifactError: Validation detects a format, integrity or version problem.

Attributes
----------------------------------------

.. py:attribute:: pypbasex.PBasex.geometry

   Validated detector geometry.

.. py:attribute:: pypbasex.PBasex.legendre_orders

   Selected Legendre orders, sorted.

.. py:attribute:: pypbasex.PBasex.radial_centers

   Selected radial center radii, in pixels.

.. py:attribute:: pypbasex.PBasex.sampling

   Native solver grid name.

.. py:attribute:: pypbasex.PBasex.dtype

   Floating calculation dtype.

.. py:attribute:: pypbasex.PBasex.fwhm

   Radial Gaussian FWHM in pixels.

.. py:attribute:: pypbasex.PBasex.projection_step

   Projection quadrature step in pixels.

.. py:attribute:: pypbasex.PBasex.projection_cutoff

   Dimensionless Gaussian exponent cutoff.

.. py:attribute:: pypbasex.PBasex.weights

   One-dimensional residual multipliers for the selected solver rows.

.. py:attribute:: pypbasex.PBasex.factors

   Weighted SVD factors. See :py:class:`pypbasex.solver.SVDFactors`.
