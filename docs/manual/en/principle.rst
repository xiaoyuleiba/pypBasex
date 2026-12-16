From a 3D distribution to detector traces
=========================================

Projection: what VMI records
-------------------------------

Let :math:`w` run along the detector line of sight. In pixel-equivalent
units, the three-dimensional radial coordinate (proportional to particle
speed) is :math:`r = \sqrt{x^2 + y^2 + w^2}`, while the projected radius on
the detector plane is :math:`\rho = \sqrt{x^2 + y^2}`. An ideal VMI
detector records the line-of-sight integral of the three-dimensional
density :math:`F`:

.. math::

   I(x, y) = \int_{-\infty}^{\infty} F(x, y, w)\,\mathrm{d}w.

Because the signal is integrated over :math:`w`, even a thin spherical
shell contributes across all detector radii :math:`\rho \le r`, rather than
appearing only as the central slice :math:`F(x, y, 0)`. For an isotropic
distribution, substituting :math:`w = \sqrt{r^2 - \rho^2}` on the positive
half-line recovers the standard Abel projection:

.. math::

   I(\rho) = 2 \int_{\rho}^{\infty}
   \frac{r F(r)}{\sqrt{r^2 - \rho^2}}\,\mathrm{d}r.

A single projection cannot uniquely determine an arbitrary
three-dimensional distribution. Assuming cylindrical symmetry about the
in-plane :math:`y` axis reduces the density to :math:`F(r, u)`, where
:math:`u = y / r = \cos\vartheta`. This symmetry allows :math:`+y` and
:math:`-y` to differ; forward and backward hemispheres need not be equal.

Sampling: from pixels to radial curves
-----------------------------------------

Consider a ray leaving the detector origin at angle :math:`\theta` from
:math:`+y`. At each detector radius :math:`\rho`, pypBasex evaluates the
image at the symmetric left–right pair

.. math::

   (\mathrm{row}, \mathrm{column}) =
   (c_y - \rho\cos\theta,\ c_x \pm \rho\sin\theta),

interpolating both locations with cubic splines and averaging the two
values. Repeating over :math:`\rho` produces one radial curve
:math:`d_\theta(\rho)` per angle; stacking these curves as rows forms an
angle-by-radius array. For example, with origin :math:`(40, 40)`,
:math:`\rho = 20\,\mathrm{px}`, and :math:`\theta = 60^\circ`, the two
sample positions lie on row 30 at columns 57.32 and 22.68.

Crucially, this averaging mirrors pixels **left–right across the vertical
axis**, leaving top and bottom separate. The :math:`60^\circ` and
:math:`120^\circ` rays have opposite signs of :math:`y` and remain distinct
rows, preserving forward–backward asymmetry. Increasing the number of
sampled angles produces finer interpolation without adding independent
detector measurements.

In ``"polar"`` sampling, angles are :math:`\theta_j = j\pi / n_\theta` for
:math:`j = 0, \ldots, n_\theta - 1`, and radii are the integers from 0
through ``rmax``. In ``"cartesian"`` sampling, the solver samples the right
half of the original pixel grid, averages each point with its horizontal
mirror across the vertical axis, and fits all points inside the valid
radial mask. Both modes share the same physical axes and parity convention.

Basis expansion, fitting, and reconstruction
-----------------------------------------------

Expanding the angular dependence in Legendre polynomials uses
:math:`P_0(u) = 1`, :math:`P_1(u) = u`, :math:`P_2(u) = (3u^2 - 1)/2`, and
:math:`P_3(u) = (5u^3 - 3u)/2`. Under :math:`u \mapsto -u`, even orders
keep their sign and odd orders flip sign. In pBasex, each radial harmonic
is represented as a sum of overlapping radial Gaussians centered at
:math:`R_k` with full width at half maximum :math:`\Gamma`:

.. math::

   G_k(r) = \exp\!\left[-4\ln 2\,(r - R_k)^2 / \Gamma^2\right], \qquad
   H_\ell(r) = \sum_k c_{\ell k} G_k(r), \qquad
   F(r, u) = \sum_\ell H_\ell(r) P_\ell(u).

Each basis function is projected **forward** along :math:`w` and evaluated
on the same sampling grid as the data. Flattening each projected function
gives one column of the design matrix :math:`A`:

.. math::

   Q_{\ell k}(\rho, \theta) =
   2 \int_0^\infty G_k\!\left(\sqrt{\rho^2 + w^2}\right)
   P_\ell\!\left(\frac{\rho\cos\theta}{\sqrt{\rho^2 + w^2}}\right)
   \,\mathrm{d}w, \qquad A_{:,\ell k} = \operatorname{vec}(Q_{\ell k}),

evaluated numerically with finite-support quadrature. With the sampled data
flattened into :math:`d`, pypBasex solves the weighted least-squares
problem

.. math::

   \min_c \|W(Ac - d)\|_2^2,

where :math:`W` is the diagonal matrix of residual multipliers (the
identity by default). Computing the weighted singular-value decomposition
(SVD) :math:`WA = U\Sigma V^\mathsf{T}` orders directions in coefficient
space by how strongly they influence the projected signal. pypBasex scales
:math:`U^\mathsf{T}Wd` by the reciprocals of the retained singular values,
truncating very small values that would amplify noise, and maps back with
:math:`V`. Evaluating the **unprojected** basis with the resulting
coefficients yields the central slice and the radial harmonics
:math:`H_\ell(r)`. Because overlapping radial functions are correlated, a
small data residual alone does not guarantee that closely spaced components
are independently resolved.

The next chapter, :doc:`matrix-walkthrough`, traces a single subpixel
sample through a design-matrix row and verifies the reconstruction
numerically for both ordinary VMI and PECD.
