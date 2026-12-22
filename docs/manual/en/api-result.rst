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

   Propagated :py:class:`pypbasex.uncertainty.Uncertainty` object when ``variance`` was supplied to :py:meth:`pypbasex.PBasex.transform`, or ``None`` otherwise.

.. py:method:: pypbasex.PBasexResult.normalized_combination(weights)

   Evaluate a normalized linear combination of fitted harmonics, :math:`Q(r) = \bigl(\sum_\ell w_\ell H_\ell(r)\bigr) / H_0(r)`, together with its first-order standard deviation at each radius.

   :param weights: Mapping from fitted Legendre orders to finite real weights. Requires ``uncertainty`` and order 0 in the fit.
   :return: Tuple ``(values, std)`` of read-only ``float64`` arrays with shape ``(rmax + 1,)``, containing ``NaN`` where ``uncertainty.beta_valid`` is ``False``.

Uncertainty
-----------

.. py:class:: pypbasex.uncertainty.Uncertainty

   Propagated counting or pixel-variance uncertainties attached to :py:attr:`PBasexResult.uncertainty`. All returned arrays are read-only ``float64`` arrays. Standard deviations carry the units of the corresponding output, and covariances carry squared units.

   .. py:attribute:: harmonics_std

      Pointwise standard deviations of ``harmonics``; shape ``(n_orders, rmax + 1)``, ordered by ``legendre_orders``.

   .. py:attribute:: harmonics_cov

      Same-radius order-to-order covariance matrices of ``harmonics``; shape ``(n_orders, n_orders, rmax + 1)``, ordered by ``legendre_orders``.

   .. py:attribute:: intensity_std

      Pointwise standard deviations of the radial yield ``intensity``, or ``None`` if order 0 was omitted.

   .. py:attribute:: beta_std

      First-order standard deviations of ``beta``; shape ``(n_nonzero_orders, rmax + 1)`` ordered by ``beta_orders``, or ``None`` if order 0 was omitted. Entries are ``NaN`` where ``beta_valid`` is ``False``.

   .. py:attribute:: beta_cov

      Same-radius first-order covariance matrices of ``beta``; shape ``(n_nonzero_orders, n_nonzero_orders, rmax + 1)``, or ``None`` if order 0 was omitted.

   .. py:attribute:: beta_valid

      Boolean mask of shape ``(rmax + 1,)`` marking radii with finite, nonzero :math:`H_0(r)`, or ``None`` if order 0 was omitted.

   .. py:attribute:: beta_snr

      Denominator signal-to-noise ratio :math:`|H_0(r)| / \sigma_0(r)` by radius, or ``None`` if order 0 was omitted. Where :math:`\sigma_0(r) = 0`, entries are ``+inf`` for nonzero :math:`H_0(r)` and ``NaN`` for zero :math:`H_0(r)`. Use this array to apply an analysis-specific threshold, such as ``keep = u.beta_valid & (u.beta_snr > 5)``.

   .. py:method:: adjoint(weights)

      Return the detector-space sensitivity map :math:`T^\mathsf{T}\operatorname{vec}(A)` for a weight array ``weights`` shaped like ``harmonics``.

   .. py:method:: linear_variance(weights)

      Return the propagated variance of :math:`\sum_{\ell,r} A_{\ell r} H_\ell(r)` as a float, including all cross-radius covariances.

   .. py:method:: linear_covariance(weights_a, weights_b)

      Return the propagated covariance between two linear functionals of ``harmonics`` as a float, including all cross-radius covariances.

   .. py:method:: normalized_combination(weights)

      Same as :py:meth:`pypbasex.PBasexResult.normalized_combination`.

Propagation assumes independent detector pixels and accounts for the fixed linear inversion only; external pixel-correlating smoothing, inversion bias, and centering uncertainty must be assessed separately. At low signal-to-noise ratios, the first-order ratio approximation can underestimate uncertainty, so verify interval coverage by simulating detector images from the count model and repeating the full inversion. For worked examples and cross-radius statistics, see :doc:`uncertainty`.
