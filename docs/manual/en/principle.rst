From a 3D distribution to detector traces
=========================================

1. Projection: what VMI measures
--------------------------------

Let :math:`w` point along the detector line of sight. The particle speed
coordinate is represented by :math:`r=\sqrt{x^2+y^2+w^2}` in pixel-equivalent
units, whereas the detector radius is :math:`\rho=\sqrt{x^2+y^2}`.
An ideal VMI records the integral of the density :math:`F` along :math:`w`:

.. math::

   I(x,y)=\int_{-\infty}^{\infty}F(x,y,w)\,\mathrm{d}w.

This is a projection, not the central slice :math:`F(x,y,0)`. Even a thin
3D shell contributes to many detector radii below the shell radius. In the
isotropic case, substitution :math:`w=\sqrt{r^2-\rho^2}` on the positive
half-line gives the familiar Abel projection,

.. math::

   I(\rho)=2\int_{\rho}^{\infty}
   \frac{rF(r)}{\sqrt{r^2-\rho^2}}\,\mathrm{d}r.

A single view cannot recover an arbitrary 3D distribution. Cylindrical
symmetry about the in-plane :math:`y` axis reduces the unknown to
:math:`F(r,u)`, with :math:`u=y/r=\cos\vartheta`. This symmetry allows
an asymmetry between :math:`+y` and :math:`-y`; it does not imply that
the two hemispheres are identical.

2. Sampling: turn pixels into curves
------------------------------------

Imagine a ray on the detector at angle :math:`\theta` measured from
:math:`+y`. At each detector radius :math:`\rho`, visit the two array
coordinates

.. math::

   (\mathrm{row},\mathrm{column}) =
   (c_y-\rho\cos\theta,\ c_x\pm\rho\sin\theta).

pypBasex interpolates the two pixel values with cubic splines and averages
them. Each ray then gives one curve :math:`d_\theta(\rho)`; stack those
curves as rows of an angle-by-radius array. For instance, at center
:math:`(40,40)`, radius 20 px and angle 60°, the row is 30 and
the columns are about 57.32 and 22.68. This mirror is **left–right about
the vertical axis**, not top–bottom. The 60° and 120° rays have opposite
vertical components and are not averaged together. More angles create
more interpolated samples, not more independent measurements.

In the polar backend the angular samples are :math:`j\pi/n_\theta`,
:math:`j=0,\ldots,n_\theta-1`; radii are the integers from 0 through
``rmax``. In the Cartesian backend the solver instead samples the right
half of the original Cartesian grid and averages its mirror, fitting
points in the radial mask. The same physical axis and parity apply.

3. Fit projected basis functions, then reconstruct
--------------------------------------------------

Use :math:`P_0(u)=1`, :math:`P_1(u)=u`,
:math:`P_2(u)=(3u^2-1)/2`, and :math:`P_3(u)=(5u^3-3u)/2`.
Even orders are unchanged by :math:`u\mapsto-u`; odd orders change
sign. pBasex writes each harmonic as a sum of overlapping radial
Gaussians with centers :math:`R_k` and full width at half maximum
:math:`\Gamma`:

.. math::

   G_k(r)=\exp[-4\ln 2\, (r-R_k)^2/\Gamma^2],\qquad
   H_\ell(r)=\sum_k c_{\ell k}G_k(r),\qquad
   F(r,u)=\sum_\ell H_\ell(r)P_\ell(u).

For each basis function, integrate **forward** along :math:`w`, and
evaluate the result on the same sampling grid as the data. Its column in
the design matrix is the flattened array of those traces:

.. math::

   Q_{\ell k}(\rho,\theta)=
   2\int_0^\infty G_k\!\left(\sqrt{\rho^2+w^2}\right)
   P_\ell\!\left(\frac{\rho\cos\theta}{\sqrt{\rho^2+w^2}}\right)
   \,\mathrm{d}w,\qquad A_{:,\ell k}=\operatorname{vec}(Q_{\ell k}).

The implementation uses numerical quadrature with finite support settings.
With measured traces flattened to :math:`d`, solve
:math:`\min_c\|W(Ac-d)\|_2^2`, where :math:`W` is the diagonal matrix
of residual multipliers (unity by default). A weighted singular-value
decomposition (SVD) of :math:`WA=U\Sigma V^\mathsf{T}` separates the
directions in coefficient space by how strongly they affect the data.
The solution multiplies :math:`U^\mathsf{T}Wd` by retained inverse
singular values and maps back with :math:`V`. Very small singular values
would amplify noise and are truncated. Finally evaluate the **unprojected**
basis with these coefficients to produce the slice and radial harmonics.
A small residual does not prove that nearby components are individually
identifiable.

:doc:`matrix-walkthrough` follows a specific subpixel sample into a
design-matrix row and checks the reconstruction numerically for both
ordinary and PECD images.
