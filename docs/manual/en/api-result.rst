PBasexResult
============

.. py:class:: pypbasex.PBasexResult

   Immutable result returned by :py:meth:`pypbasex.PBasex.transform`. All
   returned NumPy arrays are read-only. The first axis of ``coefficients``
   and ``harmonics`` indexes positions in ``legendre_orders`` rather than
   the Legendre order integers themselves.

.. py:attribute:: pypbasex.PBasexResult.radii

   Evaluation radii ``0...rmax`` in pixels; shape ``(rmax + 1,)``.

.. py:attribute:: pypbasex.PBasexResult.radial_centers

   Selected radial basis-center positions in pixels; shape ``(n_centers,)``.

.. py:attribute:: pypbasex.PBasexResult.legendre_orders

   Fitted Legendre orders; shape ``(n_orders,)``.

.. py:attribute:: pypbasex.PBasexResult.coefficients

   Fitted basis coefficients; shape ``(n_orders, n_centers)``.

.. py:attribute:: pypbasex.PBasexResult.harmonics

   Reconstructed radial harmonics; shape ``(n_orders, rmax + 1)``.

.. py:attribute:: pypbasex.PBasexResult.intensity

   Radial yield :math:`4\pi r^2 H_0(r)`, or ``None`` if order 0 was omitted.

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   Nonzero Legendre orders corresponding to the rows of ``beta``, or ``None`` if order 0 was omitted.

.. py:attribute:: pypbasex.PBasexResult.beta

   Ratios :math:`H_\ell / H_0` with shape ``(n_nonzero_orders, rmax + 1)``, or ``None`` if order 0 was omitted. Points with an exact zero denominator are filled with zero rather than raising a division error.

.. py:attribute:: pypbasex.PBasexResult.fitted_input

   Fitted forward signal on the native solver grid. Shape is ``(n_theta, rmax + 1)`` for ``"polar"`` sampling, or the right-half rectangle masked to valid radii for ``"cartesian"`` sampling.

.. py:attribute:: pypbasex.PBasexResult.sliced

   Reconstructed Cartesian central slice matching the input detector shape, zero outside ``rmax``, or ``None`` when ``reconstruct=False``.

.. py:attribute:: pypbasex.PBasexResult.sampling

   Native solver grid name.

.. py:attribute:: pypbasex.PBasexResult.image_shape

   Original detector image shape.

.. py:attribute:: pypbasex.PBasexResult.origin

   Detector origin as zero-based ``(row, column)`` in pixels.

.. py:attribute:: pypbasex.PBasexResult.rmax

   Configured maximum radius, in pixels.

.. py:attribute:: pypbasex.PBasexResult.axis_convention

   Identifier for the detector-axis convention: ``x`` increases rightward, ``y`` increases upward, and polar angle is measured from ``+y``.
