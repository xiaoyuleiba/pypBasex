PECD VMI: preserve and recover the odd signal
=============================================

For paired helicities, prepare a basis with both even and odd orders.
The synthetic pair has equal exposure and the same even part. Assign
a label :math:`h=+1` or :math:`-1` to each input; the toy labels are not
an assignment of physical LCP/RCP. Define the signed axis and actual
polarization labels for each experiment. Under ideal reversal our model is

.. math::

   F_h(r,u)=H_0(r)+H_2(r)P_2(u)
       +h[H_1(r)P_1(u)+H_3(r)P_3(u)].

Invert both images with the same model, subtract their odd harmonics and
add their isotropic harmonics. Write :math:`H_\ell^{(\pm)}` for the
two individual fits; the odd coefficient of the paired convention here is

.. math::

   b_\ell(r)=
   \frac{H_\ell^{(+)}(r)-H_\ell^{(-)}(r)}
        {H_0^{(+)}(r)+H_0^{(-)}(r)},\qquad \ell=1,3.

This uses the **difference of unnormalized harmonics**, not an average
of per-image ratios. In a finite band pool the numerator and denominator
with consistent shell weights :math:`r^2\,\mathrm{d}r` before dividing,
and handle background and exposures the same way in both. In the toy
use a 5% isotropic-density floor for display, not a universal cutoff.
For this ideal full-acceptance angular distribution, the normalized
single-helicity forward-minus-backward hemisphere imbalance for
:math:`h=+1` is :math:`b_1/2-b_3/8`. This is not a universally
defined percentage PECD; report your observable, normalization, sign and
integration window explicitly.

.. figure:: ../figures/pecd.svg
   :alt: Six panels show two helicity images, sampled and fitted signed traces, an odd inverse slice and signed b1 and b3 curves.

   **1–2** detector images for the two helicity labels on a common color
   scale; **3** sampled half-difference; **4** signed radial traces (solid)
   and fits (dashed) at the marked angles; **5** inverse half-difference
   slice (red positive and blue negative); **6** reconstructed :math:`b_1`
   and :math:`b_3` (solid) and input references (dashed). The recovered
   pairs :math:`(b_1,b_3)` near 45 and 80 px are about
   :math:`(+0.120,-0.050)` and :math:`(-0.080,+0.070)`, respectively.

Real-data checks: retain the two raw helicity images and time blocks;
use a common center from a reference or well-justified helicity sum, not
separate per-helicity intensity centroids that may remove a true odd
moment. Never top–bottom average or include only even orders when
recovering PECD. Check even maps, detector support, polarization and
background, and use matched achiral or racemic reference data if available.
Helicity relabeling is a convention check, not on its own a proof of
molecular chirality. Resample paired acquisition blocks for uncertainty
where possible; interpolated polar samples are correlated. Before
assigning separate signs to overlapping bands, inject independent odd
shells and check how signal leaks between the chosen windows.

:doc:`Run this workflow and download the script <run-examples>`.
