Physical principle and inversion model
======================================

Line-of-sight projection and cylindrical symmetry
-------------------------------------------------

Let :math:`w` denote the coordinate along the detector line of sight. In
pixel-equivalent units, the three-dimensional speed radius is
:math:`r = \sqrt{x^2 + y^2 + w^2}`, whereas the projected radius on the
detector plane is :math:`\rho = \sqrt{x^2 + y^2}`. An ideal VMI detector
records the line-of-sight integral of the three-dimensional particle
density :math:`F`:

.. math::

   I(x, y) = \int_{-\infty}^{\infty} F(x, y, w)\,\mathrm{d}w.

Because signal is integrated along :math:`w`, even an infinitesimally
thin spherical shell illuminates all detector radii :math:`\rho \le r`
rather than appearing only on the central slice :math:`F(x, y, 0)`. For
an isotropic distribution, substituting :math:`w = \sqrt{r^2 - \rho^2}`
yields the standard Abel projection:

.. math::

   I(\rho) = 2 \int_{\rho}^{\infty}
   \frac{r F(r)}{\sqrt{r^2 - \rho^2}}\,\mathrm{d}r.

A single two-dimensional projection cannot determine an arbitrary
three-dimensional distribution uniquely. Imposing cylindrical symmetry
about the in-plane vertical :math:`y` axis reduces the density to
:math:`F(r, u)`, where :math:`u = y / r = \cos\vartheta`. Because this
symmetry allows :math:`+y` and :math:`-y` to differ, forward–backward
hemisphere asymmetry is preserved.

Mirrored sampling and native grids
----------------------------------

Consider a ray leaving the detector origin at polar angle :math:`\theta`
measured from :math:`+y`. At each detector radius :math:`\rho`, pypBasex
evaluates the image at the left–right symmetric pair

.. math::

   (\mathrm{row}, \mathrm{column}) =
   (c_y - \rho\cos\theta,\ c_x \pm \rho\sin\theta),

interpolating both positions with cubic splines and taking their mean.
Sweeping over :math:`\rho` yields one radial profile :math:`d_\theta(\rho)`
per angle; stacking these profiles row by row produces an angle-by-radius
array. For example, with origin :math:`(40, 40)`, :math:`\rho = 20\,\mathrm{px}`,
and :math:`\theta = 60^\circ`, the paired sample points lie on row 30 at
columns 57.32 and 22.68.

This averaging folds pixels **left–right across the vertical axis** while
keeping the upper and lower hemispheres distinct. Rays at :math:`60^\circ`
and :math:`120^\circ` carry opposite signs of :math:`y` and remain on
separate rows, preserving odd-order forward–backward signals. Increasing
the angular sampling density refines interpolation without creating
additional independent detector measurements.

Under ``"polar"`` sampling, angles are :math:`\theta_j = j\pi / n_\theta`
(:math:`j = 0, \ldots, n_\theta - 1`) and radii are the integers from 0
through ``rmax``. Under ``"cartesian"`` sampling, the solver samples the
right half of the pixel grid, averages each pixel with its horizontal
reflection across the vertical axis, and fits all points inside the valid
radial mask. Both modes follow the same coordinate axes and parity
conventions.

Basis expansion, least-squares fitting, and reconstruction
----------------------------------------------------------

Expanding the angular dependence in Legendre polynomials uses
:math:`P_0(u) = 1`, :math:`P_1(u) = u`, :math:`P_2(u) = (3u^2 - 1)/2`,
and :math:`P_3(u) = (5u^3 - 3u)/2`. Under vertical reflection
:math:`u \mapsto -u`, even orders keep their sign while odd orders change
sign. pBasex represents each radial harmonic as a linear combination of
overlapping radial Gaussians centered at :math:`R_k` with full width at
half maximum :math:`\Gamma`:

.. math::

   G_k(r) = \exp\!\left[-4\ln 2\,(r - R_k)^2 / \Gamma^2\right], \qquad
   H_\ell(r) = \sum_k c_{\ell k} G_k(r), \qquad
   F(r, u) = \sum_\ell H_\ell(r) P_\ell(u).

Each basis function is projected forward along :math:`w` and evaluated on
the same sampling grid as the measurement. Flattening each projected
function forms one column of the design matrix :math:`A`:

.. math::

   Q_{\ell k}(\rho, \theta) =
   2 \int_0^\infty G_k\!\left(\sqrt{\rho^2 + w^2}\right)
   P_\ell\!\left(\frac{\rho\cos\theta}{\sqrt{\rho^2 + w^2}}\right)
   \,\mathrm{d}w, \qquad A_{:,\ell k} = \operatorname{vec}(Q_{\ell k}),

evaluated numerically over a finite support cutoff. With the sampled
image flattened into :math:`d`, pypBasex solves the weighted
least-squares problem

.. math::

   \min_c \|W(Ac - d)\|_2^2,

where :math:`W` is the diagonal matrix of residual multipliers (the
identity by default). Taking the economy singular-value decomposition
(SVD) :math:`WA = U\Sigma V^\mathsf{T}` orders coefficient-space
directions by their contribution to the projected signal. The solver
scales :math:`U^\mathsf{T}Wd` by the reciprocals of the retained singular
values—truncating small modes that amplify noise—and maps back through
:math:`V`. Evaluating the unprojected basis with the recovered
coefficients yields the central slice and the radial harmonics
:math:`H_\ell(r)`. Because neighboring radial Gaussians overlap, a small
fitting residual alone does not imply that closely spaced radial features
are independently resolved.

See :doc:`analyze-data` for the practical analysis workflow and
:ref:`matrix-walkthrough` for a step-by-step linear-algebra walkthrough.
