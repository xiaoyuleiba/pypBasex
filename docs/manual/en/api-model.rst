PBasex
======

.. py:class:: pypbasex.PBasex

   Immutable factorized inversion model. Create instances with
   :py:meth:`pypbasex.PBasexBasis.factorize` or :py:meth:`load` rather than
   calling the internal constructor directly.

Methods
-------

.. automethod:: pypbasex.PBasex.transform

   Invert a single detector image without modifying the model. When
   ``variance`` is provided, independent detector variances are propagated
   into ``result.uncertainty`` without altering the fitted harmonics.

   :param image: Finite real-valued two-dimensional array-like input matching ``geometry.image_shape``, converted to ``float64``.
   :param variance: Independent per-pixel variances in squared image units, or ``"poisson"`` to use nonnegative observed counts directly as variances (without checking for integer values; supply explicit variances for gain-scaled or background-subtracted data). Default ``None`` skips uncertainty propagation.
   :param uncertainty_block_size: Positive integer specifying how many output radii are processed per batch during uncertainty propagation (default ``1``).
   :param rcond: Finite nonnegative relative singular-value cutoff. Singular values at or below ``max(rcond, eps(dtype) * max(m, n)) * s_max`` are discarded, where ``(m, n)`` is the shape of the masked design matrix.
   :param reconstruct: Boolean controlling whether to compute the reconstructed Cartesian central slice. Setting ``False`` skips ``sliced`` while still returning radial outputs and ``fitted_input``.
   :param progress: ``"auto"``, ``True``, or ``False``.
   :return: :py:class:`pypbasex.PBasexResult`.
   :raises TypeError: If an argument has an invalid type.
   :raises ValueError: If the image shape mismatches, contains nonfinite values, or if ``variance``, ``uncertainty_block_size``, ``rcond``, or ``progress`` is invalid.

.. automethod:: pypbasex.PBasex.project

   Evaluate the fitted forward projection on the full Cartesian detector grid. Pixels outside ``rmax`` are zero. When direct projection is used with orders in 0 through 4, pixels at identical ``float64`` radii share radial integrals before angular weighting; results agree with direct per-pixel integration to floating-point roundoff (see :ref:`opt-project-radii`).

   :param result: A :py:class:`pypbasex.PBasexResult` with matching geometry, sampling, Legendre orders, radial centers, dimensions, and dtype.
   :param n_jobs: Worker setting, as in :py:meth:`pypbasex.PBasexBasis.prepare`.
   :param progress: ``"auto"``, ``True``, or ``False``.
   :return: Floating-point array matching the detector image shape.
   :raises TypeError: If an argument has an invalid type.
   :raises ValueError: If ``result`` is incompatible or if ``n_jobs`` or ``progress`` is invalid.

.. automethod:: pypbasex.PBasex.save

   Write the factorized model atomically to a new directory. Input images and transform results are not stored.

   :param path: Destination directory whose parent exists and which does not yet exist.
   :param compression: ``"uncompressed"`` writes memory-mappable ``.npy`` factors; ``"compressed"`` writes ``.npz`` archives.
   :returns: ``None``.
   :raises ValueError: If ``compression`` is unsupported.
   :raises FileExistsError: If ``path`` already exists.
   :raises FileNotFoundError: If the parent directory does not exist.

.. automethod:: pypbasex.PBasex.load

   Restore a saved ``float64`` model and its SVD factors without refactorizing.

   :param path: Path to an existing saved model directory.
   :return: A ready-to-use :py:class:`PBasex` model.
   :raises FileNotFoundError: If ``path`` does not exist.
   :raises pypbasex.errors.PBasexArtifactError: If format, integrity, or schema-version validation fails.

Attributes
----------

.. py:attribute:: pypbasex.PBasex.geometry

   Validated detector geometry.

.. py:attribute:: pypbasex.PBasex.legendre_orders

   Sorted array of selected Legendre orders.

.. py:attribute:: pypbasex.PBasex.radial_centers

   Selected radial basis-center positions, in pixels.

.. py:attribute:: pypbasex.PBasex.sampling

   Native solver grid name.

.. py:attribute:: pypbasex.PBasex.dtype

   Floating-point calculation dtype.

.. py:attribute:: pypbasex.PBasex.fwhm

   Radial Gaussian FWHM, in pixels.

.. py:attribute:: pypbasex.PBasex.projection_step

   Line-of-sight quadrature step, in pixels.

.. py:attribute:: pypbasex.PBasex.projection_cutoff

   Dimensionless Gaussian exponent cutoff.

.. py:attribute:: pypbasex.PBasex.weights

   One-dimensional array of residual multipliers for the selected solver rows.

.. py:attribute:: pypbasex.PBasex.factors

   Weighted SVD factors; see :py:class:`pypbasex.solver.SVDFactors`.
