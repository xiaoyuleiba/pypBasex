PBasexResult
========================

.. py:class:: pypbasex.PBasexResult

   Frozen result returned by :py:meth:`pypbasex.PBasex.transform`. Array fields produced by the model are read-only. The first axes of coefficients and harmonics index positions in the order vector, not the order integers themselves.

.. py:attribute:: pypbasex.PBasexResult.radii

   Sample radii ``0…rmax`` in pixels; shape ``(rmax + 1,)``.

.. py:attribute:: pypbasex.PBasexResult.radial_centers

   Selected basis center radii in pixels; shape ``(n_centers,)``.

.. py:attribute:: pypbasex.PBasexResult.legendre_orders

   Fitted Legendre orders; shape ``(n_orders,)``.

.. py:attribute:: pypbasex.PBasexResult.coefficients

   Fitted basis coefficients; shape ``(n_orders, n_centers)``.

.. py:attribute:: pypbasex.PBasexResult.harmonics

   Reconstructed radial harmonic values; shape ``(n_orders, rmax + 1)``.

.. py:attribute:: pypbasex.PBasexResult.intensity

   Radial yield :math:`4\pi r^2 H_0(r)`; ``None`` if order zero was not fitted.

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   Order vector for the rows of ``beta``, excluding zero; ``None`` if order zero was not fitted.

.. py:attribute:: pypbasex.PBasexResult.beta

   Ratios :math:`H_\ell/H_0` with shape ``(n_nonzero_orders, rmax + 1)``; ``None`` without order zero. Exactly zero denominators produce zero by implementation, not a measured zero anisotropy.

.. py:attribute:: pypbasex.PBasexResult.fitted_input

   Forward fit on the native grid, not the input image. Shape is ``(n_theta, rmax + 1)`` for polar, or the right-hand rectangle with a valid-radius mask for Cartesian.

.. py:attribute:: pypbasex.PBasexResult.sliced

   Inverse Cartesian central slice shaped like the input detector; zero outside ``rmax`` and ``None`` when reconstruction was disabled.

.. py:attribute:: pypbasex.PBasexResult.sampling

   Native solver grid name.

.. py:attribute:: pypbasex.PBasexResult.image_shape

   Original detector shape.

.. py:attribute:: pypbasex.PBasexResult.origin

   Detector center, zero-based ``(row, column)`` in pixels.

.. py:attribute:: pypbasex.PBasexResult.rmax

   Configured maximum radius in pixels.

.. py:attribute:: pypbasex.PBasexResult.axis_convention

   Identifier of the detector-axis convention: ``x`` increases rightward, ``y`` upward, with polar angle measured from ``+y``.
