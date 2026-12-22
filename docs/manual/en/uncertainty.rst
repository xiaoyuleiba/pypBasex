Propagating pixel uncertainty
=============================

With the geometry, basis, residual weights, and singular-value cutoff fixed,
pBasex inversion is a linear operator mapping detector pixels to radial
harmonics. Supplying pixel variances to ``transform()`` leaves the fitted
harmonics unchanged and populates ``result.uncertainty``; omitting
``variance`` leaves ``result.uncertainty`` as ``None``.

For raw independent event counts, pass ``variance="poisson"`` to use each
pixel value as its variance estimate. When subtracting an independent
background exposure :math:`B` from a signal exposure :math:`S` with known
exposure-time ratio :math:`a`, form the background-subtracted image and
per-pixel variance array as

.. math::

   X_i = S_i - a B_i, \qquad v_i = S_i + a^2 B_i.

Provide ``variance`` as a finite, nonnegative array matching the detector
shape in squared image units. Scaling an image by a fixed gain :math:`g`
scales its pixel variances by :math:`g^2`. Note that ``variance`` specifies
the statistical noise model for error propagation, whereas ``weights`` in
``factorize()`` controls residual weighting in the least-squares objective.
Because the model assumes independent pixels, external image smoothing that
correlates neighboring pixels cannot be described by a variance array alone.
On centered odd-width detectors, pointwise covariance propagation folds
mirrored columns analytically, agreeing with full-detector propagation to
floating-point roundoff (see :ref:`opt-mirror-covariance`).

Integrating a radial band
-------------------------

The :download:`example script <../_shared/uncertainty.py>` constructs a
21 × 21 background-subtracted detector image centered at
``(row, column) = (10, 10)`` and fits Legendre orders 0 through 4. The slice
``4:9`` selects five unit-spaced radii from 4 through 8 px, with :math:`H_0`
in row 0 and :math:`H_1` in row 1 of ``result.harmonics``.

.. literalinclude:: ../_shared/uncertainty.py
   :language: python

Running the script produces the following reference output:

.. code-block:: text

   Yield [4, 8] px = 264066.8, SD = 650.5
   Q(6) = -0.03928, SD = 0.02429

Accounting for cross-radius covariance
--------------------------------------

Because many detector pixels contribute to multiple reconstructed radii,
summing squared ``intensity_std`` values across a radial band ignores
cross-radius covariance. For any weight array :math:`A` with the same shape
as ``result.harmonics``, let :math:`T` denote the fixed linear map from the
flattened detector image to the flattened harmonics. The corresponding
linear functional, its detector-space gradient, and its covariance with a
second functional :math:`Y_B` are

.. math::

   Y_A = \sum_{\ell,r} A_{\ell r} H_\ell(r), \qquad
   G_A = T^\mathsf{T}\operatorname{vec}(A), \qquad
   \operatorname{Cov}(Y_A, Y_B) = \sum_i v_i G_{A,i} G_{B,i}.

Calling ``u.adjoint(a)`` returns the sensitivity map :math:`G_A` in detector
coordinates, ``u.linear_variance(a)`` evaluates :math:`\operatorname{Var}(Y_A)`,
and ``u.linear_covariance(a, b)`` evaluates :math:`\operatorname{Cov}(Y_A, Y_B)`
(in the example above, between the band-integrated yield and the
identically weighted first harmonic). By contrast, ``harmonics_cov[:, :, r]``
stores only the order-to-order covariance at each individual radius :math:`r`.

Normalized harmonic combinations
--------------------------------

For single-image normalized combinations, ``result.normalized_combination()``
accepts a mapping from fitted Legendre degrees to real weights and evaluates
the ratio together with its first-order standard deviation. The example
computes

.. math::

   Q(r) = \frac{2 H_1(r) - H_3(r) / 2}{H_0(r)}.

Order 0 and every requested Legendre degree must be included in the fit.
At radii where ``beta_valid`` is ``False``, both the ratio and its standard
deviation are ``NaN``; use ``beta_snr`` to impose an analysis-specific
signal-to-noise cutoff. At low signal-to-noise ratios, the first-order ratio
approximation can underestimate uncertainty, so check interval coverage by
simulating repeated exposures and re-running the full inversion.

For paired :doc:`pecd` measurements, form the difference of unnormalized odd
harmonics and the sum of isotropic harmonics before dividing, rather than
combining single-image ratios. When two helicity exposures share a common
background measurement, resample paired acquisition blocks together and
repeat background subtraction in each replicate. See :doc:`api-result` for
the full specification of uncertainty arrays and validity masks.
