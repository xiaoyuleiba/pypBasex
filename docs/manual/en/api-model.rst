PBasex
======

.. py:class:: pypbasex.PBasex

   Immutable factorized inversion model. Create instances via
   :py:meth:`pypbasex.PBasexBasis.factorize` or :py:meth:`load` rather
   than instantiating the class directly.

Methods
-------

.. automethod:: pypbasex.PBasex.transform

   Invert a detector image into basis coefficients and return an
   immutable :py:class:`pypbasex.PBasexResult`. Radial profiles and
   central slices are evaluated on first access and cached on the result.
   To propagate independent Poisson counting uncertainties, call
   :py:meth:`pypbasex.PBasexResult.compute_uncertainty` on the returned
   result while this model remains alive.

   :param image: Finite real-valued two-dimensional array matching ``geometry.image_shape``; converted internally to ``float64``.
   :param rcond: Finite nonnegative relative singular-value cutoff. Singular values at or below ``max(rcond, eps(dtype) * max(m, n)) * s_max`` are truncated, where ``(m, n)`` is the shape of the masked native design matrix.
   :param progress: ``"auto"``, ``True``, or ``False``.
   :return: :py:class:`pypbasex.PBasexResult`.
   :raises TypeError: If an argument has an invalid type.
   :raises ValueError: If the image shape mismatches, contains nonfinite values, or if ``rcond`` or ``progress`` is invalid.

.. automethod:: pypbasex.PBasex.project

   Evaluate the forward line-of-sight projection of a fitted
   :py:class:`pypbasex.PBasexResult` on either the Cartesian detector
   grid or a polar angle-by-radius grid. Pixels outside ``rmax`` are zero.

   :param result: Inversion result produced by a compatible model.
   :param mode: ``"cartesian"`` (default) returns an array matching the detector image shape; ``"polared"`` returns an angle-by-integer-radius array (using 180 angles for Cartesian models).
   :param use_fitting: When ``False`` (default), evaluates the projected basis directly—recommended for quantitative residual checks. When ``True``, resamples the native fit for faster visual previews (radial cubic splines from polar data, linear interpolation at fractional Cartesian mirror positions, or bilinear interpolation from Cartesian data to polar points).
   :param n_jobs: Number of parallel workers (``None`` or ``1`` for serial execution, ``-1`` for all available CPUs).
   :param progress: ``"auto"``, ``True``, or ``False``.
   :return: Projected ``float64`` array on the requested grid.

.. automethod:: pypbasex.PBasex.save

   Save the factorized model (including its angular QR representation
   when used) to a new directory without overwriting existing paths.

   :param path: Destination directory whose parent must already exist.
   :param compression: ``"uncompressed"`` writes ``.npy`` factor arrays; ``"compressed"`` writes ``.npz`` archives.
   :returns: ``None``.
   :raises ValueError: If ``compression`` is unsupported.
   :raises FileExistsError: If ``path`` already exists.
   :raises FileNotFoundError: If the parent directory does not exist.

.. automethod:: pypbasex.PBasex.load

   Restore a saved ``float64`` model and its SVD factors from disk
   without refactorizing.

   :param path: Path to an existing saved model directory.
   :return: A ready-to-use :py:class:`PBasex` model.
   :raises FileNotFoundError: If ``path`` does not exist.
   :raises pypbasex.errors.PBasexArtifactError: If format, integrity, or version validation fails.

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
