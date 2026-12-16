PECD VMI: preserve and recover the odd signal
=============================================

Analyzing paired helicity measurements requires a basis containing both
even and odd Legendre orders. In this synthetic example, the two inputs
share equal exposure and the same even-order structure, labeled
:math:`h = +1` and :math:`h = -1`. These labels are arbitrary markers and
do not assign physical LCP or RCP states; always record the signed
symmetry axis and actual polarization convention for experimental data.
Under ideal helicity reversal, the three-dimensional distribution is

.. math::

   F_h(r, u) = H_0(r) + H_2(r) P_2(u)
       + h\left[H_1(r) P_1(u) + H_3(r) P_3(u)\right].

Invert both images with the same factorized model, subtract their odd
harmonics, and sum their isotropic harmonics. Denoting the individual fits
by :math:`H_\ell^{(\pm)}`, the paired odd-order coefficients are

.. math::

   b_\ell(r) =
   \frac{H_\ell^{(+)}(r) - H_\ell^{(-)}(r)}
        {H_0^{(+)}(r) + H_0^{(-)}(r)}, \qquad \ell = 1, 3.

Compute this from the **difference of unnormalized harmonics** rather than
by averaging per-image ratios. Over a finite radial band, integrate the
numerator and denominator separately with the shell weight
:math:`r^2\,\mathrm{d}r` before taking the ratio, using consistent
background subtraction and exposure handling for both helicities. For
display, the curve below is masked where the isotropic density drops below
5% of its peak; this threshold is chosen for illustration only.

For this ideal full-acceptance distribution, the normalized single-helicity
forward-minus-backward hemisphere imbalance for :math:`h = +1` is
:math:`b_1 / 2 - b_3 / 8`. Because definitions of percentage PECD vary
across the literature, always state the observable, normalization, sign
convention, and integration window explicitly.

.. figure:: ../figures/pecd.svg
   :alt: Six panels show two helicity images, sampled and fitted signed traces, an odd reconstructed slice, and signed b1 and b3 curves.

   **1–2** Detector images for the two helicity labels on a shared color
   scale; **3** sampled polar half-difference; **4** signed radial traces
   (solid) and fits (dashed) along the marked rays; **5** reconstructed
   half-difference central slice (red positive, blue negative); **6**
   recovered :math:`b_1` and :math:`b_3` (solid) with analytic references
   (dashed). Near 45 and 80 px, the recovered :math:`(b_1, b_3)` pairs are
   approximately :math:`(+0.120, -0.050)` and :math:`(-0.080, +0.070)`.

Practical checks for experimental data
--------------------------------------

- Retain raw images and paired acquisition time blocks for both helicities.
  Use a common center determined from a calibration reference or a
  well-justified helicity sum; centering each helicity separately by its
  intensity centroid can remove genuine odd moments.
- Keep upper and lower hemispheres separate and include odd Legendre orders
  in the model.
- Inspect the even-order patterns, detector acceptance, polarization state,
  and background, and check against matched achiral or racemic references
  when available. Swapping helicity labels verifies sign conventions only
  and does not establish molecular chirality by itself.
- Estimate uncertainties by resampling paired acquisition blocks where
  possible, since interpolated polar samples are correlated.
- Before assigning separate signs to overlapping spectral bands, inject
  independent odd-symmetric test shells to check for crosstalk between
  integration windows.

:doc:`Run this workflow and download the script <run-examples>`.
