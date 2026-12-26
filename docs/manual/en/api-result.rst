PBasexResult
============

.. py:class:: pypbasex.PBasexResult

   Immutable result returned by :py:meth:`pypbasex.PBasex.transform`. All
   returned NumPy arrays are read-only. Axis 0 of ``coefficients`` and
   ``harmonics`` indexes positions in ``legendre_orders`` rather than the
   Legendre degree integers themselves.

.. py:attribute:: pypbasex.PBasexResult.original

   Read-only ``float64`` copy of the input detector image prior to sampling, with shape ``image_shape``.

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

   Radial yield :math:`4\pi r^2 H_0(r)`. Access raises ``ValueError`` if order 0 was omitted.

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   Order labels for ``beta``, matching ``legendre_orders`` when order 0 is fitted. Order 0 has ratio 1 with zero variance and covariance. Access raises ``ValueError`` if order 0 was omitted.

.. py:attribute:: pypbasex.PBasexResult.beta

   Anisotropy ratios :math:`H_\ell / H_0` with shape ``(n_orders, rmax + 1)``. Access raises ``ValueError`` if order 0 was omitted. Nonzero orders where :math:`H_0(r) = 0` are set to zero without raising a division error.

.. py:attribute:: pypbasex.PBasexResult.sampled_input

   Unweighted mean of the symmetric detector samples at :math:`(x, y)` and :math:`(-x, y)` on the native grid, retaining points excluded by ``fit_radius``. Cartesian entries with :math:`r > \mathrm{rmax}` are zero.

.. py:attribute:: pypbasex.PBasexResult.sliced_polar

   Polar central slice with shape ``(n_theta, rmax + 1)``, evaluated directly across all integer radii including zero without Cartesian interpolation or radial weighting:

   .. math::

      S_{ij} = \sum_{\ell} H_\ell(j) P_\ell(\cos\theta_i),
      \qquad \theta_i = i\pi/n_\theta,\quad 0 \le i < n_\theta.

   Polar models use the configured sampling angles and Cartesian models use 180 angles.

.. py:attribute:: pypbasex.PBasexResult.sliced

   Reconstructed Cartesian central slice matching the input detector shape, zero outside ``rmax``.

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

.. automethod:: pypbasex.PBasexResult.adjoint

   Compute the detector-space sensitivity gradient of
   ``sum(weights * result.harmonics)`` for a weight array shaped like
   ``harmonics``. Supports signed data and external variance models;
   requires the parent model to remain alive.

.. automethod:: pypbasex.PBasexResult.compute_uncertainty

   Propagate independent nonnegative raw Poisson pixel counts into a
   separate :py:class:`pypbasex.uncertainty.Uncertainty` report. Requires
   the parent model to remain alive.

   :param block_size: Positive integer number of radii processed per batch.
   :param progress: ``"auto"``, ``True``, or ``False``.
   :return: :py:class:`pypbasex.uncertainty.Uncertainty`.

Uncertainty
-----------

.. py:class:: pypbasex.uncertainty.Uncertainty

   Separate uncertainty report returned by
   :py:meth:`pypbasex.PBasexResult.compute_uncertainty`.

   .. py:attribute:: harmonics_std

      Pointwise standard deviations of ``harmonics``; shape ``(n_orders, rmax + 1)``, ordered by ``legendre_orders``.

   .. py:attribute:: harmonics_cov

      Same-radius order-to-order covariance matrices of ``harmonics``; shape ``(n_orders, n_orders, rmax + 1)``, ordered by ``legendre_orders``.

   .. py:attribute:: intensity_std

      Pointwise standard deviations of the radial yield ``intensity``. Access raises ``ValueError`` if order 0 was omitted.

   .. py:attribute:: beta_std

      First-order standard deviations of ``beta``; shape ``(n_orders, rmax + 1)``, ordered by ``beta_orders``. Access raises ``ValueError`` if order 0 was omitted. Nonzero orders are ``NaN`` where ``beta_valid`` is ``False``.

   .. py:attribute:: beta_cov

      Same-radius first-order covariance matrices of ``beta``; shape ``(n_orders, n_orders, rmax + 1)``. Access raises ``ValueError`` if order 0 was omitted.

   .. py:attribute:: beta_valid

      Boolean mask of shape ``(rmax + 1,)`` marking radii with finite, nonzero :math:`H_0(r)`. Access raises ``ValueError`` if order 0 was omitted.

   .. py:attribute:: beta_snr

      Denominator signal-to-noise ratio :math:`|H_0(r)| / \sigma_0(r)` by radius. Access raises ``ValueError`` if order 0 was omitted. Where :math:`\sigma_0(r) = 0`, entries are ``+inf`` for nonzero :math:`H_0(r)` and ``NaN`` for zero :math:`H_0(r)`. Use this array to apply an analysis-specific threshold, such as ``keep = u.beta_valid & (u.beta_snr > 5)``.

   .. py:method:: adjoint(weights)

      Return the detector-space sensitivity map :math:`T^\mathsf{T}\operatorname{vec}(A)` for a weight array ``weights`` shaped like ``harmonics``.

   .. py:method:: linear_variance(weights)

      Return the propagated variance of :math:`\sum_{\ell,r} A_{\ell r} H_\ell(r)` as a float, including all cross-radius covariances.

   .. py:method:: linear_covariance(weights_a, weights_b)

      Return the propagated covariance between two linear functionals of ``harmonics`` as a float, including all cross-radius covariances.

   .. py:method:: normalized_combination(weights)

      Evaluate a normalized linear combination of fitted harmonics, :math:`Q(r) = \bigl(\sum_\ell w_\ell H_\ell(r)\bigr) / H_0(r)`, together with its first-order standard deviation at each radius.

Uncertainty propagation assumes statistically independent detector pixels
and reflects the fixed linear inversion only; pixel correlations from
external smoothing, basis-approximation bias, and centering errors must
be assessed separately. At low signal-to-noise ratios, the first-order
ratio approximation can underestimate uncertainty, so verify interval
coverage by simulating repeated exposures and repeating the full
inversion. See :doc:`uncertainty` for worked examples and cross-radius
statistics.

On-demand evaluation and model lifetime
---------------------------------------

Radial profiles and central slices are evaluated on first access and
cached on the result. Keep the parent :py:class:`pypbasex.PBasex` model
alive while calling :py:meth:`PBasexResult.compute_uncertainty`,
:py:meth:`PBasexResult.adjoint`, or paired PECD helpers. Once computed,
an :py:class:`~pypbasex.uncertainty.Uncertainty` report is self-contained
for its own adjoint and linear-variance queries. Access result and report
fields by attribute name, and unpack individual arrays along axis 0 in
fitted order:

.. code-block:: python

   u = result.compute_uncertainty()
   intensity_std = u.intensity_std
   beta_std = u.beta_std
   harmonics_std = u.harmonics_std
