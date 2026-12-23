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

   Radial yield :math:`4\pi r^2 H_0(r)`, or ``None`` if order 0 was omitted.

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   Nonzero Legendre orders corresponding to the rows of ``beta``, or ``None`` if order 0 was omitted.

.. py:attribute:: pypbasex.PBasexResult.beta

   Ratios :math:`H_\ell / H_0` with shape ``(n_nonzero_orders, rmax + 1)``, or ``None`` if order 0 was omitted. Points with an exact zero denominator are filled with zero without raising a division error.

.. py:attribute:: pypbasex.PBasexResult.sampled_input

   Unweighted mean of the symmetric detector samples at :math:`(x, y)` and :math:`(-x, y)` on the same grid as ``fitted_input``, retaining samples excluded by ``fit_radius``. Cartesian entries with :math:`r > \mathrm{rmax}` are zero.

.. py:attribute:: pypbasex.PBasexResult.fitted_input

   Fitted forward signal on the native solver grid. Shape is ``(n_theta, rmax + 1)`` for ``"polar"`` sampling, or the right-half rectangle masked to valid radii for ``"cartesian"`` sampling.

.. py:attribute:: pypbasex.PBasexResult.sliced_polar

   Polar central slice with shape ``(n_theta, rmax + 1)``, evaluated directly across all integer radii including zero without Cartesian interpolation or radial weighting:

   .. math::

      S_{ij} = \sum_{\ell} H_\ell(j) P_\ell(\cos\theta_i),
      \qquad \theta_i = i\pi/n_\theta,\quad 0 \le i < n_\theta.

   Polar models use the configured sampling angles and Cartesian models use 180 angles; ``None`` when ``reconstruct=False``.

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

   Propagated :py:class:`pypbasex.uncertainty.Uncertainty` object when ``variance=True`` was passed to :py:meth:`pypbasex.PBasex.transform`, or ``None`` otherwise.

.. py:method:: pypbasex.PBasexResult.normalized_combination(weights)

   Evaluate a normalized linear combination of fitted harmonics, :math:`Q(r) = \bigl(\sum_\ell w_\ell H_\ell(r)\bigr) / H_0(r)`, together with its first-order standard deviation at each radius.

   :param weights: Mapping from fitted Legendre orders to finite real weights. Requires ``uncertainty`` and order 0 in the fit.
   :return: Tuple ``(values, std)`` of read-only ``float64`` arrays with shape ``(rmax + 1,)``, containing ``NaN`` where ``uncertainty.beta_valid`` is ``False``.

.. py:method:: pypbasex.PBasexResult.adjoint(weights)

   Compute the detector-space sensitivity gradient of a linear observable. Given finite real ``weights`` matching the shape of ``harmonics`` (indexed by fitted order row and radius in pixels) and the fixed linear map :math:`H = Tx`, returns a read-only ``float64`` gradient :math:`g = T^\mathsf{T}w` of shape ``image_shape`` in detector ``(row, column)`` order satisfying :math:`\sum wH = \sum gx`. Works on signed images when ``variance=False`` (leaving ``uncertainty`` as ``None``), and reuses the stored operator when ``variance=True``.

Uncertainty
-----------

.. py:class:: pypbasex.uncertainty.Uncertainty

   Propagated counting-variance uncertainties attached to :py:attr:`PBasexResult.uncertainty`. All returned arrays are read-only ``float64`` arrays; standard deviations carry the units of the corresponding output, and covariances carry squared units.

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

Uncertainty propagation assumes statistically independent detector pixels
and reflects the fixed linear inversion only; pixel correlations from
external smoothing, basis-approximation bias, and centering errors must be
assessed separately. At low signal-to-noise ratios, the first-order ratio
approximation can underestimate uncertainty, so verify interval coverage
by simulating repeated exposures and repeating the full inversion. See
:doc:`uncertainty` for worked examples and cross-radius statistics.

Deferred evaluation and result lifetime
---------------------------------------

With ``output="spectra"``, image attributes are computed and cached on
first access; when ``reconstruct=False``, both central slice attributes
remain ``None``. A pending ``fitted_input`` holds a reference to its
parent model, so any lazily loaded disk artifacts must remain accessible
until evaluation completes. Once the fitted image is evaluated, the result
retains only a weak reference to the model; when uncertainty propagation
is enabled, ``uncertainty`` independently retains the SVD factors and
interpolation operator required for adjoint queries.

Keep the parent model alive when calling
:py:func:`pypbasex.tools.pecd.paired_process` or calling
:py:meth:`adjoint` on a result without propagated uncertainty; missing
models raise ``ValueError``. Pickling, deep copying, and
``dataclasses.asdict()`` trigger evaluation of any pending images first.
Deep copies preserve the weak model reference, whereas pickling stores
only the result data without the model or its cache—unpickled results must
be refitted before pairing and support ``adjoint()`` only when propagated
uncertainty is present.
