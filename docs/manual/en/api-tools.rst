pypbasex.tools
==============

Kinetic energy spectrum
-----------------------

.. py:function:: pypbasex.tools.energy_spectrum(result, k, variance=False, normalization=None)

   Convert a radial yield under zero-offset quadratic calibration to counts per unit kinetic energy. The fit must include Legendre order 0 and ``k`` must be a finite positive calibration constant in eV/px². Returned arrays are read-only and preserve the original integer radius grid on a nonuniform energy axis; at zero radius both the raw spectral density and its standard deviation are zero. Calibration uncertainty is not included.

   By default, returns :py:class:`pypbasex.tools.EnergySpectrum` even when the input carries propagated uncertainty. Passing ``variance=True`` returns :py:class:`pypbasex.tools.EnergySpectrumWithStd`, raising ``ValueError`` if the input lacks uncertainty.

   ``normalization=None`` returns the unnormalized density, ``"minmax"`` subtracts the minimum and divides by the range, and ``"area"`` divides by the trapezoidal integral over ``pKE`` (a zero or nonfinite divisor raises ``ValueError``). Normalization treats the shift :math:`b` and divisor :math:`D` as fixed constants and scales standard deviations by :math:`|D|`:

   .. math::

      Y_i = \frac{S_i - b}{D}, \qquad \sigma_{Y_i} = \frac{\sigma_{S_i}}{|D|}.

   Reported standard deviations exclude statistical fluctuations in the estimated minimum, range, or integral and their covariance with individual bins, so a peak mapped to 1 may still carry a nonzero standard deviation. Paired PECD propagates total-count fluctuations separately.

.. py:class:: pypbasex.tools.EnergySpectrum

   Holds ``pKE`` (:math:`k r^2`, in eV) and ``spectrum`` (:math:`2\pi r H_0(r) / k`, in counts/eV).

.. py:class:: pypbasex.tools.EnergySpectrumWithStd

   Holds ``pKE``, ``spectrum``, and pointwise standard deviations ``std`` (:math:`2\pi r \sigma_{H_0}(r) / k`, in counts/eV).

PECD
----

.. py:function:: pypbasex.tools.pecd.lpecd(result, calc_order=None, variance=False)

   Evaluate the linear PECD combination for a single inversion result. ``result`` must be a :py:class:`pypbasex.PBasexResult` containing order 0 and at least one odd Legendre order; passing a ``PECDResult`` raises ``TypeError``.

   Omit ``calc_order`` or pass ``None`` to include all fitted odd orders. When specified, ``calc_order`` must be a nonempty list or 1D NumPy integer array of distinct fitted odd degrees (gaps and arbitrary ordering are allowed), with each weight evaluated independently. Returns an :py:class:`LPECDResult` named tuple whose ``calc_order`` field is a read-only integer array recording the odd degrees used in the requested order (or fit order when omitted). By default ``lpecd_std`` is ``None``; ``variance=True`` propagates the covariance submatrix of the selected orders and raises ``ValueError`` if input uncertainty is missing.

.. py:function:: pypbasex.tools.pecd.paired_process(lcp_result, rcp_result, variance=False, calc_order=None)

   Normalize two independent circular-polarization exposures by their full-detector totals, invert their half-sum and half-difference, and extract paired PECD observables. Both inputs must come from the same live model with identical ``rcond`` and matching ``legendre_orders`` (including order 0); mismatched order arrays raise ``ValueError``, and unpickled results must be refitted before pairing.

   Each original image is divided by its finite positive pixel sum before constructing the half-sum and half-difference images. Passing ``variance=True`` requires uncertainties on both inputs and propagates total-count fluctuations together with the cross-covariance between half-sum and half-difference under independent exposures; ``variance=False`` (default) leaves all standard-deviation fields as ``None``.

.. py:class:: pypbasex.tools.PECDResult

   Container for paired PECD processing outputs, including normalized images, half-sum and half-difference inversions, and harmonics and ratios grouped by parity:

   * ``lcp_total``, ``rcp_total``: full-detector sums :math:`N_L = \sum_i L_i`, :math:`N_R = \sum_i R_i`.
   * ``lcp_normalized``, ``rcp_normalized``: total-normalized images :math:`P = L / N_L`, :math:`Q = R / N_R`.
   * ``averaged_image``, ``diff_image``: half-sum :math:`A = (P + Q) / 2` and half-difference :math:`D = (P - Q) / 2`.
   * ``averaged_result``, ``diff_result``: ``transform(A)`` and ``transform(D)``.

   Fitted orders may contain gaps; each degree array indexes the rows of its corresponding value and standard-deviation arrays, and an empty group has shape ``(0, rmax + 1)``:

   * ``even_orders``: :math:`E = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 0\}`.
   * ``odd_orders``: :math:`O = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 1\}`.
   * ``even_beta_orders``: :math:`B = E \setminus \{0\}`.
   * ``even_harmonics``, ``even_harmonics_std``: :math:`H_\ell^A` and :math:`\sigma(H_\ell^A)` for :math:`\ell \in E`.
   * ``odd_harmonics``, ``odd_harmonics_std``: :math:`H_\ell^D` and :math:`\sigma(H_\ell^D)` for :math:`\ell \in O`.
   * ``even_beta``, ``even_beta_std``: :math:`H_\ell^A / H_0^A` and :math:`\sigma(H_\ell^A / H_0^A)` for :math:`\ell \in B`.
   * ``odd_beta``, ``odd_beta_std``: :math:`H_\ell^D / H_0^A` and :math:`\sigma(H_\ell^D / H_0^A)` for :math:`\ell \in O`.

   ``lpecd_result`` is an :py:class:`LPECDResult` unpacking as ``values, sd, orders = pair.lpecd_result``, where both radial arrays have shape ``(rmax + 1,)`` (``sd`` is ``None`` when ``variance=False``). ``calc_order`` follows the selection rules of :py:func:`lpecd` with default :math:`S = O`; only the weighted sum and its propagated standard deviation use the selected subset :math:`S`, while all other fields retain the full fit. When no odd orders are fitted, the empty sum and its standard deviation are zero.

   .. math::

      w_\ell = (-1)^{(\ell - 1)/2}
        \frac{4\,\ell!!}{\ell(\ell + 1)(\ell - 1)!!}, \qquad
      \mathrm{LPECD}(r) = \sum_{\ell \in S} w_\ell \beta_\ell(r),

   .. math::

      \sigma_{\mathrm{LPECD}}(r) =
        \sqrt{\sum_{i,j \in S} w_i w_j
        \operatorname{Cov}\bigl(\beta_i(r), \beta_j(r)\bigr)}.

   For :math:`m` odd rows and :math:`R` output radii, ``odd_beta_cov[i, j, r]`` stores the covariance between ``odd_orders[i]`` and ``odd_orders[j]`` at radius :math:`r` with shape ``(m, m, R)`` (or ``(0, 0, R)`` when no odd orders are fitted), or ``None`` when propagation is disabled.

.. py:class:: pypbasex.tools.pecd.LPECDResult

   Named tuple ``(lpecd, lpecd_std, calc_order)`` holding dimensionless radial LPECD values, optional standard deviations, and the selected odd Legendre degrees.
