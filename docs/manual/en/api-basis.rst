PBasexBasis
===========

Configure and prepare a projected radial–angular basis once. A prepared
or loaded basis can be factorized into any number of independent
:py:class:`pypbasex.PBasex` models.

.. autoclass:: pypbasex.PBasexBasis

   Validate detector geometry and basis configuration without computing
   projections. Call :py:meth:`prepare` to generate the projected basis.

   :param image_shape: Square detector dimensions ``(rows, columns)`` as positive integers.
   :param legendre_orders: Nonempty sequence of nonnegative integer Legendre orders, automatically sorted and deduplicated. ``None`` selects ``[0, 2]``. Include odd orders explicitly for PECD.
   :param sampling: Native solver grid, either ``"polar"`` or ``"cartesian"``. Both modes average left–right reflections across the vertical axis while keeping upper and lower hemispheres separate.
   :param dtype: Floating-point precision; ``float64`` only.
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

   Compute the projected basis columns and return this instance ready for
   factorization. Subsequent calls validate arguments and reuse the
   prepared basis.

   :param n_jobs: Number of parallel workers. ``None`` or ``1`` runs serially; ``-1`` uses all available CPUs.
   :param acceleration: Enable shared shifted radial moments for polar grids with ``n_theta >= 16`` and orders in 0 through 4 (default ``True``; see :ref:`opt-polar-moments`). Set ``False`` for per-order quadrature.
   :param compressed: Controls polar angular QR compression on initial preparation (see :ref:`opt-polar-qr`). The default ``"auto"`` enables QR compression on accelerated polar grids with ``n_theta >= 16`` and orders in 0 through 4, and keeps native sampling rows otherwise. Set ``True`` to require QR compression or ``False`` to retain native rows.
   :param progress: ``"auto"`` displays progress in interactive sessions, ``True`` forces display, and ``False`` disables it.
   :return: This instance. A failed call leaves the basis unprepared.
   :raises TypeError: If an argument has an invalid type.
   :raises ValueError: If ``n_jobs``, ``progress``, or compression requirements are invalid.

.. automethod:: pypbasex.PBasexBasis.factorize

   Assemble the selected projected columns into a weighted design matrix
   and factorize it via economy SVD.

   :param legendre_orders: Subset of prepared Legendre orders; ``None`` uses all prepared orders.
   :param radial_center_range: Inclusive bounds on selected basis-center columns, in pixels; ``None`` uses all centers.
   :param fit_radius: Inclusive bounds on detector sampling rows, in pixels; ``None`` uses all geometrically valid rows.
   :param weights: Finite nonnegative residual multipliers on the full native grid before applying ``fit_radius``. Shape is ``(n_theta, rmax + 1)`` for ``"polar"`` or ``(n_rows, n_right_columns)`` for ``"cartesian"``. ``None`` assigns unit weight to all valid rows. Zero excludes a row from the objective; at least one selected row must carry a positive weight.
   :param progress: Progress display setting, as in :py:meth:`prepare`.
   :return: An independent :py:class:`pypbasex.PBasex` model.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: If the basis has not been prepared.
   :raises ValueError: If the selection is empty or if shapes, orders, intervals, or weights are invalid.

.. automethod:: pypbasex.PBasexBasis.save

   Save the prepared basis (retaining angular QR compression when used)
   to a new directory without overwriting existing paths.

   :param path: Destination directory whose parent must already exist.
   :returns: ``None``.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: If the basis has not been prepared.
   :raises FileExistsError: If ``path`` already exists.
   :raises FileNotFoundError: If the parent directory does not exist.

.. automethod:: pypbasex.PBasexBasis.load

   Restore a saved ``float64`` basis from disk without recomputing
   projections.

   :param path: Path to an existing saved basis directory.
   :return: An independent, prepared basis instance.
   :raises FileNotFoundError: If ``path`` does not exist.
   :raises pypbasex.errors.PBasexArtifactError: If format, integrity, or version validation fails.

Attributes
----------

.. py:attribute:: pypbasex.PBasexBasis.geometry

   Validated :py:class:`pypbasex.geometry.DetectorGeometry` holding image shape, origin, and maximum radius.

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
