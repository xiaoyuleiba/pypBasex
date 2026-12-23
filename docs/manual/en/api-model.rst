PBasex
======

.. py:class:: pypbasex.PBasex

   Immutable factorized inversion model. Obtain instances via
   :py:meth:`pypbasex.PBasexBasis.factorize` or :py:meth:`load` rather than
   calling the internal constructor directly.

Methods
-------

.. automethod:: pypbasex.PBasex.transform

   Invert a single detector image without mutating the model. Passing
   ``variance=True`` propagates independent nonnegative raw pixel counts
   as Poisson variances into ``result.uncertainty`` without altering the
   fitted harmonic coefficients.

   :param image: Finite real-valued two-dimensional array-like input matching ``geometry.image_shape``; converted internally to ``float64``.
   :param output: Default ``"full"`` computes all image outputs immediately; ``"spectra"`` defers image attributes until first access.
   :param variance_cache_bytes: Nonnegative integer memory budget in bytes for the packed covariance kernel; zero uses streaming evaluation.
   :param variance: Set ``True`` to propagate independent Poisson noise from nonnegative raw counts; default ``False`` skips propagation.
   :param uncertainty_block_size: Positive integer specifying how many output radii are processed per batch during uncertainty propagation (default ``1``).
   :param rcond: Finite nonnegative relative singular-value cutoff. Singular values at or below ``max(rcond, eps(dtype) * max(m, n)) * s_max`` are discarded, where ``(m, n)`` is the shape of the masked native design matrix.
   :param reconstruct: Whether to reconstruct the Cartesian and polar central slices. Setting ``False`` skips ``sliced`` and ``sliced_polar`` while retaining all radial outputs, ``sampled_input``, and ``fitted_input``.
   :param progress: ``"auto"``, ``True``, or ``False``.
   :return: :py:class:`pypbasex.PBasexResult`.
   :raises TypeError: If an argument has an invalid type.
   :raises ValueError: If the image shape mismatches, contains nonfinite values, or if ``uncertainty_block_size``, ``rcond``, or ``progress`` is invalid.

.. automethod:: pypbasex.PBasex.clear_variance_cache

   Release the cached covariance kernel while retaining the reusable sampling operator.

.. automethod:: pypbasex.PBasex.project

   Evaluate the direct forward projection from the fitted coefficients across the full Cartesian detector grid. Accepts the same arguments as :py:meth:`project_cartesian` without ``use_fitting``, using direct line-of-sight integration for polar models and for fractional reflection columns in Cartesian models.

.. automethod:: pypbasex.PBasex.project_cartesian

   Evaluate the fitted forward projection on the full Cartesian detector grid, setting pixels outside ``rmax`` to zero. Under direct polar projection with orders in 0 through 4, pixels at identical ``float64`` radii share radial integrals before angular weighting, agreeing with per-pixel integration to floating-point roundoff (see :ref:`opt-project-radii`).

   Polar models use direct line-of-sight integration by default. Setting ``use_fitting=True`` extracts the Legendre expansion of ``result.fitted_input`` at integer radii and interpolates radially with cubic splines for a fast preview; this mode is approximate between integer radii and raises ``ValueError`` if the angular matrix is rank-deficient. Use the default direct integration for quantitative residual checks.

   Cartesian models always reuse the fitted right-half image and reflect column :math:`j` to :math:`2j_0 - j`, linearly interpolating fractional mirror positions (clamped to valid row endpoints) and filling empty rows from the nearest populated row. Use :py:meth:`project` when direct integration at fractional reflections is required.

   :param result: A :py:class:`pypbasex.PBasexResult` with matching geometry, sampling, Legendre orders, radial centers, dimensions, and dtype.
   :param use_fitting: Reuse the polar fit for a spline-interpolated preview (default ``False``). Cartesian models always reuse the native fit.
   :param n_jobs: Joblib worker count. Direct integration uses processes, spline interpolation uses threads, and exact integer reflection copies values directly.
   :param progress: ``"auto"``, ``True``, or ``False``.
   :return: ``float64`` array matching the detector image shape.
   :raises TypeError: If an argument has an invalid type.
   :raises ValueError: If ``result`` is incompatible or if ``n_jobs`` or ``progress`` is invalid.

.. automethod:: pypbasex.PBasex.save

   Write the factorized model atomically to a new directory without storing input images or inversion results. If angular QR compression was used, saving expands the factors to native sampling rows for persistent storage, and reloading uses those expanded rows. On-disk ``.npz`` compression is independent of angular compression.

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
