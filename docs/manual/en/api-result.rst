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


.. py:attribute:: pypbasex.PBasexResult.uncertainty

   ``None`` | ``pypbasex.uncertainty.Uncertainty``

.. py:method:: pypbasex.PBasexResult.normalized_combination(weights)

   :math:`Q = (\sum_l w_l H_l)/H_0`, :math:`\sigma_Q`

With variance enabled, ``result.uncertainty`` gives read-only float64
standard deviations ``harmonics_std`` (orders, radii) and same-radius
``harmonics_cov`` (orders, orders, radii). Order follows ``legendre_orders``.
SDs have the units of the corresponding result and covariances have squared
units. Without order zero, ``intensity_std``, ``beta_valid``, ``beta_std``
and ``beta_cov`` are None. Beta arrays use ``beta_orders``.

Fixed linear fits include shared detector pixels and spline prefiltering.
The first-order ratio approximation uses all cross-order terms. Outside
``beta_valid``, beta uncertainties and both normalized combination outputs
are NaN. The nominal beta convention is unchanged. Use independent event
counts for Poisson statistics. External smoothing or normalization can
correlate pixels. Bias and uncertain geometry require separate evaluation.

.. math::

   \mathrm{beta\_valid}(r) \iff |H_0(r)| >
   \max(5\sigma_0(r), \epsilon_{\rm dtype}\max_{l,s}|H_l(s)|)

.. literalinclude:: ../_shared/uncertainty.py
   :language: python
