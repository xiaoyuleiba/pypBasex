PBasexBasis
===========

Configure a projected basis and prepare it once. A prepared or loaded
basis can be factorized into any number of independent
:py:class:`pypbasex.PBasex` models.

.. autoclass:: pypbasex.PBasexBasis

   Validates configuration parameters without computing any projections.
   Call :py:meth:`prepare` to compute the projected basis columns.

   :param image_shape: Square detector image dimensions ``(rows, columns)`` as positive Python integers.
   :param legendre_orders: Nonempty sequence of nonnegative Python integer orders, sorted and deduplicated automatically. ``None`` selects ``[0, 2]``. Include odd orders explicitly for PECD.
   :param sampling: Native solver grid, either ``"polar"`` or ``"cartesian"``. Both modes average left–right reflections across the vertical axis while keeping upper and lower hemispheres separate.
   :param dtype: Floating-point precision; only ``float64`` is supported.
   :param fwhm: Positive finite full width at half maximum of the radial Gaussian basis functions, in pixels.
   :param radial_step: Positive integer spacing between radial basis centers, in pixels. The final center always includes ``rmax`` even if it is not a multiple of ``radial_step``.
   :param n_theta: Positive integer number of polar angles spanning ``[0, π)`` measured from detector ``+y``. Applies to ``"polar"`` sampling only.
   :param projection_step: Positive finite line-of-sight quadrature step, in pixels.
   :param projection_cutoff: Positive finite dimensionless cutoff on the Gaussian exponent magnitude.
   :param origin: Finite zero-based ``(row, column)`` coordinates inside the image, in pixels (may be fractional). ``None`` selects the geometric center.
   :param rmax: Nonnegative integer maximum radius, in pixels. Defaults to the largest integer radius of a disk centered at ``origin`` that fits inside the image.
   :raises TypeError: If a configuration argument has an invalid type.
   :raises ValueError: If a value, range, geometry, order list, or sampling mode is invalid.

Methods
-------

.. automethod:: pypbasex.PBasexBasis.prepare

   Compute the projected basis columns and return this instance in the ready state. Repeated calls validate arguments and reuse the existing basis; concurrent calls share a single preparation.

   :param compressed: Set ``True`` on initial preparation to enable polar angular QR compression (see :ref:`opt-polar-qr`). Requires accelerated polar sampling, at least 16 angles, and orders in 0 through 4; defaults to ``False``.
   :param acceleration: Enable accelerated polar projection when supported (default ``True``), sharing shifted radial moments for polar grids with at least 16 angles and orders in 0 through 4. Set ``False`` to use standard per-order quadrature; floating-point rounding may differ at machine precision (see :ref:`opt-polar-moments`).
   :param n_jobs: ``None`` or ``1`` runs serially. Other nonzero Python integers follow Joblib's worker convention; ``-1`` uses all available CPUs.
   :param progress: ``"auto"`` displays progress in interactive sessions, ``True`` forces display, and ``False`` disables it.
   :return: This instance. A failed call leaves the basis unprepared.
   :raises TypeError: If an argument has an invalid type.
   :raises ValueError: If ``n_jobs``, ``progress``, or compression requirements are invalid.

.. automethod:: pypbasex.PBasexBasis.factorize

   Assemble the selected projected columns into a weighted design matrix and factorize it with economy SVD.

   :param legendre_orders: Subset of prepared Legendre orders; ``None`` uses all prepared orders.
   :param radial_center_range: Inclusive bounds on selected basis-center columns, in pixels; ``None`` uses all centers.
   :param fit_radius: Inclusive bounds on detector sampling rows, in pixels; ``None`` uses all geometrically valid rows.
   :param weights: Finite nonnegative residual multipliers on the full native grid before applying ``fit_radius``. Shape is ``(n_theta, rmax + 1)`` for ``"polar"`` or ``(n_rows, n_right_columns)`` for ``"cartesian"``. ``None`` assigns unit weight to all valid rows. Zero excludes a row from the objective; at least one selected row must carry a positive weight.
   :param progress: Progress display setting, as in :py:meth:`prepare`.
   :return: An independent :py:class:`pypbasex.PBasex` model.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: If the basis has not been prepared.
   :raises ValueError: If the selection is empty or if shapes, orders, intervals, or weights are invalid.

.. automethod:: pypbasex.PBasexBasis.save

   Write a prepared basis atomically to a new directory. If angular QR compression was enabled, saving expands the basis blocks to native sampling rows for persistent storage, and reloading retains those expanded rows. On-disk archive compression is independent of angular compression.

   :param path: Destination directory. Its parent must exist, and an existing destination is never overwritten.
   :returns: ``None``.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: If the basis has not been prepared.
   :raises FileExistsError: If ``path`` already exists.
   :raises FileNotFoundError: If the parent directory does not exist.

.. automethod:: pypbasex.PBasexBasis.load

   Restore a saved ``float64`` basis without recomputing projections. Projected arrays for each order are loaded lazily on first access.

   :param path: Path to an existing saved basis directory.
   :return: An independent, ready basis instance.
   :raises FileNotFoundError: If ``path`` does not exist.
   :raises pypbasex.errors.PBasexArtifactError: If format, integrity, or schema-version validation fails. Lazy loading may also raise a file error when an order is accessed later.

Attributes
----------

.. py:attribute:: pypbasex.PBasexBasis.geometry

   Validated :py:class:`pypbasex.geometry.DetectorGeometry` holding shape, origin, and maximum radius.

.. py:attribute:: pypbasex.PBasexBasis.image_shape

   Validated square image shape as ``(rows, columns)``.

.. py:attribute:: pypbasex.PBasexBasis.legendre_orders

   Sorted, read-only ``int64`` array of Legendre orders.

.. py:attribute:: pypbasex.PBasexBasis.radial_centers

   Read-only array of radial basis-center positions, in pixels.

.. py:attribute:: pypbasex.PBasexBasis.sampling

   Native solver grid name (``"polar"`` or ``"cartesian"``).

.. py:attribute:: pypbasex.PBasexBasis.dtype

   Resolved NumPy floating-point dtype.

.. py:attribute:: pypbasex.PBasexBasis.fwhm

   Radial Gaussian FWHM, in pixels.

.. py:attribute:: pypbasex.PBasexBasis.radial_step

   Nominal spacing between radial basis centers, in pixels.

.. py:attribute:: pypbasex.PBasexBasis.n_theta

   Number of angular samples used for polar sampling.

.. py:attribute:: pypbasex.PBasexBasis.projection_step

   Line-of-sight quadrature step, in pixels.

.. py:attribute:: pypbasex.PBasexBasis.projection_cutoff

   Dimensionless Gaussian exponent cutoff.
