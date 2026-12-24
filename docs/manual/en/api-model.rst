PBasex
======

.. py:class:: pypbasex.PBasex

   Immutable factorized inversion model. Obtain instances via
   :py:meth:`pypbasex.PBasexBasis.factorize` or :py:meth:`load` rather than
   calling the internal constructor directly.

Methods
-------

.. automethod:: pypbasex.PBasex.transform

   Inversion solves the coefficients. Radial profiles and requested slices are evaluated once on first access. Call ``u = result.compute_uncertainty(block_size=1)`` for independent nonnegative Poisson counts. The block size gives the number of radii per batch. The report is separate from the fit.

   :param image: Finite real-valued two-dimensional array-like input matching ``geometry.image_shape``; converted internally to ``float64``.
   :param rcond: Finite nonnegative relative singular-value cutoff. Singular values at or below ``max(rcond, eps(dtype) * max(m, n)) * s_max`` are discarded, where ``(m, n)`` is the shape of the masked native design matrix.
   :param progress: ``"auto"``, ``True``, or ``False``.
   :return: :py:class:`pypbasex.PBasexResult`.
   :raises TypeError: If an argument has an invalid type.
   :raises ValueError: If the image shape mismatches, contains nonfinite values, or if ``rcond``, or ``progress`` is invalid.


.. automethod:: pypbasex.PBasex.project

   Use ``mode="cartesian"`` for detector pixels or ``mode="polared"`` for angles by integer radii (180 angles for Cartesian models). The default evaluates the projected basis. ``use_fitting=True`` resamples the native fit with radial cubic splines from polar data or bilinear interpolation from Cartesian data to polar points. Matching polar grids reuse the same matrix.

   For Cartesian output, use direct projection for quantitative residuals. Fractional mirror positions use linear interpolation only with ``use_fitting=True``. Outside the fitted disk the output is zero.

.. automethod:: pypbasex.PBasex.save

   Saving preserves QR factors and the angular matrix. Loading also supports earlier native rows.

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
