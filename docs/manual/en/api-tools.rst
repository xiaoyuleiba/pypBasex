pypbasex.tools
==============

Kinetic energy spectrum
-----------------------

.. py:function:: pypbasex.tools.energy_spectrum(result, k, *, uncertainty=None, normalization=None)

   Convert a radial yield under zero-offset quadratic calibration to
   counts per unit kinetic energy. The fit must include Legendre order 0
   and ``k`` must be a finite positive calibration constant in eV/px².
   Returned arrays are read-only and retain the integer radius grid on a
   nonuniform energy axis; at zero radius both the raw spectral density
   and its standard deviation are zero. Calibration uncertainty is not
   included.

   Without ``uncertainty``, this function returns
   :py:class:`EnergySpectrum` (unpacking as ``energy, density``). Passing
   the :py:class:`~pypbasex.uncertainty.Uncertainty` report ``u`` from
   the same fit returns :py:class:`EnergySpectrumWithStd` (unpacking as
   ``energy, density, sd``).

   ``normalization=None`` returns the unnormalized density, ``"minmax"``
   subtracts the minimum and divides by the range, and ``"area"`` divides
   by the trapezoidal integral over ``pKE`` (a zero or nonfinite divisor
   raises ``ValueError``). Normalization treats the shift :math:`b` and
   divisor :math:`D` as fixed constants and scales standard deviations by
   :math:`|D|`:

   .. math::

      Y_i = \frac{S_i - b}{D}, \qquad \sigma_{Y_i} = \frac{\sigma_{S_i}}{|D|}.

   Reported standard deviations therefore exclude statistical fluctuations
   in the estimated minimum, range, or integral and their covariance with
   individual bins, so a peak mapped to 1 may still carry a nonzero
   standard deviation.

.. py:class:: pypbasex.tools.EnergySpectrum

   Holds ``pKE`` (:math:`k r^2`, in eV) and ``spectrum`` (:math:`2\pi r H_0(r) / k`, in counts/eV).

.. py:class:: pypbasex.tools.EnergySpectrumWithStd

   Holds ``pKE``, ``spectrum``, and pointwise standard deviations ``std`` (:math:`2\pi r \sigma_{H_0}(r) / k`, in counts/eV).

PECD
----

.. py:function:: pypbasex.tools.pecd.lpecd(result, calc_order=None, *, uncertainty=None)

   Evaluate the linear PECD combination for a single inversion result.
   ``result`` must be a :py:class:`pypbasex.PBasexResult` containing
   order 0 and at least one odd Legendre order; passing a
   :py:class:`PECDResult` raises ``TypeError``.

   Omit ``calc_order`` (or pass ``None``) to include every fitted odd
   order, or pass a nonempty sequence of distinct fitted odd orders in
   any desired order. Without ``uncertainty``, returns
   :py:class:`~pypbasex.tools.pecd.LPECDResult`, unpacking as
   ``values, orders``. Passing ``uncertainty=u`` from the same fit
   propagates the selected covariance submatrix and returns
   :py:class:`~pypbasex.tools.pecd.LPECDResultWithStd`, unpacking as
   ``values, sd, orders``.

.. py:function:: pypbasex.tools.pecd.paired_process(lcp_result, rcp_result, *, uncertainty=None, calc_order=None)

   Normalize two independent circular-polarization exposures by their
   full-detector totals, invert their half-sum and half-difference, and
   extract paired PECD observables. Both inputs must come from the same
   active model with identical ``rcond`` and matching ``legendre_orders``
   (including order 0); mismatched order arrays raise ``ValueError``.

   Omit ``uncertainty`` to return :py:class:`PECDResult` without error
   propagation. Pass ``uncertainty=(left_u, right_u)`` in ``(LCP, RCP)``
   order—using the reports belonging to the two fits—to return
   :py:class:`PECDResultWithStd`, propagating total-count fluctuations
   and half-sum/half-difference cross-covariance and exposing the derived
   reports in ``averaged_uncertainty`` and ``diff_uncertainty``.

.. py:class:: pypbasex.tools.PECDResult

   Container for paired PECD processing outputs without uncertainty
   propagation, holding normalized images, half-sum and half-difference
   inversions, and harmonics and ratios grouped by parity:

   * ``lcp_total``, ``rcp_total``: full-detector sums :math:`N_L = \sum_i L_i`, :math:`N_R = \sum_i R_i`.
   * ``lcp_normalized``, ``rcp_normalized``: total-normalized images :math:`P = L / N_L`, :math:`Q = R / N_R`.
   * ``averaged_image``, ``diff_image``: half-sum :math:`A = (P + Q) / 2` and half-difference :math:`D = (P - Q) / 2`.
   * ``averaged_result``, ``diff_result``: ``transform(A)`` and ``transform(D)``.

   Fitted orders may contain gaps; each degree array indexes the rows of
   its corresponding value array, and an empty group has shape
   ``(0, rmax + 1)``:

   * ``even_orders``: :math:`E = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 0\}`.
   * ``odd_orders``: :math:`O = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 1\}`.
   * ``even_beta_orders``: :math:`B = E \setminus \{0\}`.
   * ``even_harmonics``: :math:`H_\ell^A` for :math:`\ell \in E`.
   * ``odd_harmonics``: :math:`H_\ell^D` for :math:`\ell \in O`.
   * ``even_beta``: :math:`H_\ell^A / H_0^A` for :math:`\ell \in B`.
   * ``odd_beta``: :math:`H_\ell^D / H_0^A` for :math:`\ell \in O`.
   * ``lpecd_result``: :py:class:`~pypbasex.tools.pecd.LPECDResult` holding the weighted sum over ``calc_order`` (default :math:`S = O`).

   ``calc_order`` follows the selection rules of :py:func:`lpecd` with
   default :math:`S = O`; only the weighted sum (and its standard
   deviation when propagated) uses the selected subset :math:`S`, while
   all other fields retain the full fit. When no odd orders are fitted,
   the empty sum is zero.

   .. math::

      w_\ell = (-1)^{(\ell - 1)/2}
        \frac{4\,\ell!!}{\ell(\ell + 1)(\ell - 1)!!}, \qquad
      \mathrm{LPECD}(r) = \sum_{\ell \in S} w_\ell \beta_\ell(r).

.. py:class:: pypbasex.tools.PECDResultWithStd

   Returned by :py:func:`paired_process` when
   ``uncertainty=(left_u, right_u)`` is supplied. Includes every field of
   :py:class:`PECDResult` (with ``lpecd_result`` as
   :py:class:`~pypbasex.tools.pecd.LPECDResultWithStd`), plus the
   following propagated fields:

   * ``even_harmonics_std``: :math:`\sigma(H_\ell^A)` for :math:`\ell \in E`.
   * ``odd_harmonics_std``: :math:`\sigma(H_\ell^D)` for :math:`\ell \in O`.
   * ``even_beta_std``: :math:`\sigma(H_\ell^A / H_0^A)` for :math:`\ell \in B`.
   * ``odd_beta_std``: :math:`\sigma(H_\ell^D / H_0^A)` for :math:`\ell \in O`.
   * ``odd_beta_cov``: for :math:`m` odd rows and :math:`R` output radii, ``odd_beta_cov[i, j, r]`` stores the covariance between ``odd_orders[i]`` and ``odd_orders[j]`` at radius :math:`r` with shape ``(m, m, R)`` (or ``(0, 0, R)`` when no odd orders are fitted).
   * ``averaged_uncertainty``, ``diff_uncertainty``: :py:class:`~pypbasex.uncertainty.Uncertainty` reports for ``averaged_result`` and ``diff_result``.

   .. math::

      \sigma_{\mathrm{LPECD}}(r) =
        \sqrt{\sum_{i,j \in S} w_i w_j
        \operatorname{Cov}\bigl(\beta_i(r), \beta_j(r)\bigr)}.

   When no odd orders are fitted, the propagated ``lpecd_std`` is zero.

.. py:class:: pypbasex.tools.pecd.LPECDResult

   Named tuple ``(lpecd, calc_order)``.

.. py:class:: pypbasex.tools.pecd.LPECDResultWithStd

   Named tuple ``(lpecd, lpecd_std, calc_order)``.
