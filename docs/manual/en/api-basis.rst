PBasexBasis
======================

Configure a projected basis, then prepare it once. A prepared or loaded basis can produce multiple independent models.

.. autoclass:: pypbasex.PBasexBasis

   The constructor only validates configuration. None of the projected columns are computed until :py:meth:`prepare`.

   :param image_shape: Square detector image dimensions ``(rows, columns)`` as positive Python integers.
   :param legendre_orders: Nonempty nonnegative Python integer orders; sorted and deduplicated. ``None`` selects ``[0, 2]``. Supply odd orders explicitly for PECD.
   :param sampling: Native solver grid: ``"polar"`` or ``"cartesian"``. Both average left/right reflections across the vertical axis, not top/bottom.
   :param dtype: NumPy ``float64`` or ``float32`` calculation dtype; default is double precision.
   :param fwhm: Positive finite width of radial Gaussian basis functions, in pixels.
   :param radial_step: Positive integer spacing between basis centers in pixels. The last center includes ``rmax`` even if the spacing does not divide it.
   :param n_theta: Positive integer number of polar angles, spanning ``[0, π)`` from detector ``+y``. It does not control Cartesian sampling.
   :param projection_step: Positive finite line-of-sight quadrature step in pixel units.
   :param projection_cutoff: Positive finite threshold on the dimensionless Gaussian exponent.
   :param origin: Finite zero-based ``(row, column)`` in pixels, possibly fractional and inside the image. ``None`` uses the geometric center.
   :param rmax: Nonnegative integer radius in pixels. Defaults to the largest integer radius for a disk centered at ``origin`` and contained in the image.
   :raises TypeError: Invalid types for configuration values.
   :raises ValueError: Invalid value, range, geometry, order list or sampling mode.

Methods
----------------------------------------

.. automethod:: pypbasex.PBasexBasis.prepare

   Compute projected columns and return this same basis in the ready state. Repeated calls validate arguments and reuse the existing result. Concurrent calls share one preparation.

   :param n_jobs: ``None`` or ``1`` is serial. Other nonzero Python integers follow Joblib's worker convention; ``-1`` uses available CPUs.
   :param progress: ``"auto"`` shows progress in interactive output, ``True`` forces it, ``False`` disables it.
   :return: This instance. Failed preparation does not leave a partially ready basis.
   :raises TypeError: Invalid argument type.
   :raises ValueError: Invalid worker count or progress value.

.. automethod:: pypbasex.PBasexBasis.factorize

   Assemble the selected projected columns and factorize a weighted design matrix with SVD.

   :param legendre_orders: Subset of the prepared orders; ``None`` uses all.
   :param radial_center_range: Inclusive bounds on selected basis center columns, in pixels; ``None`` uses all.
   :param fit_radius: Inclusive bounds on detector sampling rows, in pixels; ``None`` uses all geometrically valid rows.
   :param weights: Finite nonnegative residual multipliers on the full native grid before the fit-radius mask. Shape is ``(n_theta, rmax + 1)`` for polar or ``(n_rows, n_right_columns)`` for Cartesian. ``None`` uses unit weights on valid rows. Zero excludes a row from the objective; at least one selected weight must be positive.
   :param progress: Progress display, as in :py:meth:`prepare`.
   :return: Independent :py:class:`pypbasex.PBasex` model.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: Basis is not ready.
   :raises ValueError: Empty selections, incompatible shapes, invalid order subset, intervals or weights.

.. automethod:: pypbasex.PBasexBasis.save

   Write a prepared basis as an atomic directory artifact.

   :param path: Destination directory; its parent must exist. An existing destination is never overwritten.
   :returns: ``None``.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: Basis is not ready.
   :raises FileExistsError: The destination already exists.
   :raises FileNotFoundError: The parent directory does not exist.

.. automethod:: pypbasex.PBasexBasis.load

   Restore a ready basis without running the projection again. Projected order arrays are loaded lazily when a later operation needs them.

   :param path: Existing basis artifact directory.
   :return: An independent ready basis.
   :raises FileNotFoundError: The artifact directory is absent.
   :raises pypbasex.errors.PBasexArtifactError: Basis format, integrity or schema validation fails. A lazy load can also report a file error when an order is accessed later.

Attributes
----------------------------------------

.. py:attribute:: pypbasex.PBasexBasis.geometry

   Validated :py:class:`pypbasex.geometry.DetectorGeometry` (shape, origin and radius).

.. py:attribute:: pypbasex.PBasexBasis.image_shape

   Validated square image shape, as a pair.

.. py:attribute:: pypbasex.PBasexBasis.legendre_orders

   Sorted, read-only ``int64`` vector of angular orders.

.. py:attribute:: pypbasex.PBasexBasis.radial_centers

   Read-only basis center radii in pixels.

.. py:attribute:: pypbasex.PBasexBasis.sampling

   Native solver grid name: ``"polar"`` or ``"cartesian"``.

.. py:attribute:: pypbasex.PBasexBasis.dtype

   Resolved NumPy floating dtype.

.. py:attribute:: pypbasex.PBasexBasis.fwhm

   Radial Gaussian FWHM in pixels.

.. py:attribute:: pypbasex.PBasexBasis.radial_step

   Nominal center spacing in pixels.

.. py:attribute:: pypbasex.PBasexBasis.n_theta

   Number of angle samples for polar preparation.

.. py:attribute:: pypbasex.PBasexBasis.projection_step

   Line-of-sight quadrature step in pixels.

.. py:attribute:: pypbasex.PBasexBasis.projection_cutoff

   Dimensionless Gaussian exponent cutoff.
