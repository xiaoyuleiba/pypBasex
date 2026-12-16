Numerical walkthrough: pixels, matrices, and curves
===================================================

This chapter traces one subpixel detector sample all the way to a row of
the least-squares system, then applies the same linear construction to two
synthetic cases: a forward–backward symmetric VMI image and a paired PECD
measurement containing odd Legendre terms. Both the hand-worked entry and
the full inversion use a 199 × 199 detector containing two shells at nominal
radii of 45 and 80 px (outer ring diameter about 160 px). To keep every
matrix entry easy to check by hand, this chapter uses a minimal standalone
implementation rather than calling pypBasex directly; see :doc:`vmi` and
:doc:`pecd` for the corresponding library workflows.

Define two shells and project them
----------------------------------

Following the coordinate convention in :doc:`principle`, let :math:`x`
point right, :math:`y` point up, and :math:`w` point along the line of
sight. Pixel :math:`(a, b)` in the zero-based array corresponds to
:math:`x = b - 99` and :math:`y = 99 - a`. With
:math:`r = \sqrt{x^2 + y^2 + w^2}` and :math:`u = y / r`, define two model
shells:

.. math::

   A(r) = \exp\!\left[-((r - 45) / 7.5)^2\right], \qquad
   B(r) = 0.8 \exp\!\left[-((r - 80) / 10)^2\right].

Set the reference radial harmonics to :math:`H_0 = A + B`,
:math:`H_2 = 0.30A - 0.15B`, and

.. math::

   H_1^{(h)} = h(0.20A - 0.14B), \qquad H_3^{(h)} = h(-0.06A + 0.10B).

Here :math:`h = 0` yields the ordinary VMI case and :math:`h = \pm 1`
labels the two synthetic PECD helicity states (without fixing an LCP/RCP
assignment). In :math:`F_h = \sum_\ell H_\ell^{(h)} P_\ell(u)`, the
angular factors are :math:`1`, :math:`u`, :math:`(3u^2 - 1)/2`, and
:math:`(5u^3 - 3u)/2`. Reflecting :math:`x` leaves every term unchanged,
whereas reflecting :math:`y` reverses only the odd terms. To form each
input detector image, we integrate :math:`F_h` along :math:`w` using 192
Gauss–Legendre nodes on :math:`[-180, 180]\,\mathrm{px}` with no added
noise or peak rescaling, independent of the inversion basis defined below.

Sample four pixels into one radial value
----------------------------------------

Choose 50 detector radii from 0 to 98 px (step 2 px) and 41 angles from
0° to 180° (step 4.5°), including both endpoints. At index
:math:`(j, i) = (12, 22)`, the ray angle is 54° and the radius is 44 px,
giving right-side coordinates

.. math::

   x = \rho_i \sin\theta_j = 35.5967, \qquad
   y = \rho_i \cos\theta_j = 25.8626, \qquad
   (a, b) = (73.1374, 134.5967).

In the ordinary VMI image, the four surrounding pixels (rows 73 and 74,
columns 134 and 135) are

.. math::

   \begin{bmatrix} 89.18721 & 86.81011 \\ 89.96084 & 88.08016 \end{bmatrix}.

With fractional offsets :math:`f = a - 73` and :math:`g = b - 134`,
weighting these four values in row order by
:math:`(1 - f)(1 - g)`, :math:`(1 - f)g`, :math:`f(1 - g)`, and
:math:`fg` and summing gives the right-side sample. The left-side mirror at
:math:`(73.1374, 63.4033)` matches exactly in this symmetric, noiseless
case, so their average is :math:`S_{12,22} = 87.91573`.

Sweeping over radii yields the row curve :math:`S_{12,:}`, and sweeping
over angles yields :math:`S \in \mathbb{R}^{41 \times 50}`. In row-major
(C) order, the flat index is :math:`q = 50j + i`, placing
:math:`S_{12,22}` at :math:`p_{622}`. The 126° ray sits at row
:math:`j = 28` and stays separate from the 54° row, keeping the odd PECD
component intact. Bilinear interpolation is used here so the arithmetic is
transparent; pypBasex's polar sampler uses cubic-spline interpolation with
its own angular and radial grids.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-sample
   :end-before: # end-sample

.. figure:: ../figures/matrix-sampling.svg
   :alt: Detector pixels become a sample array and four radial curves for ordinary VMI and PECD.

   Top: ordinary VMI signal. Bottom: signed PECD half-difference. Matching
   colors trace each ray from the detector image to its radial curve. The
   horizontal axis of the curves is detector radius :math:`\rho`, distinct
   from reconstructed speed radius :math:`r`.

Build the design matrix column by column
----------------------------------------

Place 20 Gaussian centers at :math:`R_k = 5k\,\mathrm{px}`
(:math:`k = 0, \ldots, 19`) with :math:`G_k(r) = \exp[-((r - R_k)/7)^2]`.
Here 7 px is the :math:`1/e` half-width, corresponding to a full width at
half maximum of :math:`2\sqrt{\ln 2}\,(7\,\mathrm{px}) \simeq 11.66\,\mathrm{px}`
in pypBasex's ``fwhm`` convention.

First project each basis function :math:`G_k(r) P_\ell(u)` onto the
detector pixel grid. At pixel :math:`(a, b)`, set
:math:`r_{ab}(w) = \sqrt{x_b^2 + y_a^2 + w^2}` and integrate with 128
Gauss–Legendre nodes :math:`w = 180 t_n` and weights :math:`\omega_n`. Then
apply the same bilinear sampling and left–right averaging operator
:math:`S` used for the input image:

.. math::

   B_{ab,m} = 180 \sum_n \omega_n G_k(r_{ab}(180 t_n))
       P_\ell(y_a / r_{ab}(180 t_n)), \qquad m = Lk + a_\ell,

.. math::

   \mathcal{G}_{:,m} = \operatorname{vec}_C(S B_{:,:,m}), \qquad
   p = \operatorname{vec}_C(S I).

Applying :math:`S` to both :math:`I` and every projected basis image keeps
the interpolation consistent on both sides of the fit.

Here :math:`L` is the number of selected orders and :math:`a_\ell` is the
zero-based position of :math:`\ell` in the order list. Selecting
:math:`[0, 2]` gives :math:`\mathcal{G}_{2050 \times 40}` for ordinary VMI;
selecting :math:`[0, 1, 2, 3]` gives :math:`\mathcal{G}_{2050 \times 80}`,
shared by both PECD images. At sample :math:`q = 622`, the projected
:math:`(R_k, \ell) = (45, 0)` basis evaluates to 50.87515, occupying entry
:math:`(622, 18)` in the ordinary matrix and :math:`(622, 36)` in the
paired matrix. Reshaping any column to 41 × 50 displays it in the same
layout as the sampled data array.

.. figure:: ../figures/matrix-operators.svg
   :alt: Projected basis columns, full design matrix, normal matrix, and singular spectra.

   **1–3** Three projected columns centered at 45 px; the middle panel
   (:math:`\ell = 1`) is odd under vertical reflection. **4** Full paired
   design matrix. **5** Corresponding normal matrix. **6** Singular-value
   spectra normalized to their largest value; the dotted line marks the
   cutoff used below.

Solve the least-squares problem
-------------------------------

With unit weights, fitting minimizes :math:`\|\mathcal{G}c - p\|_2^2`. The
corresponding normal equations are :math:`N\hat{c} = b`, where
:math:`N = \mathcal{G}^\mathsf{T}\mathcal{G}` and
:math:`b = \mathcal{G}^\mathsf{T}p`. Forming and inverting :math:`N`
directly is numerically undesirable because it squares the condition number
in exact arithmetic: for the full-rank ordinary matrix here, the 2-norm
condition numbers of :math:`\mathcal{G}` and :math:`N` are approximately
2,062 and 4.25 million, respectively. When nonuniform residual multipliers
:math:`W` are supplied, replace :math:`\mathcal{G}` and :math:`p` by
:math:`W\mathcal{G}` and :math:`Wp` prior to factorization; in this
example, :math:`W = I`.

Instead, take the thin SVD
:math:`\mathcal{G} = U\Sigma V^\mathsf{T}`. For :math:`n = 40` or
:math:`80`, the factors have shapes :math:`U_{2050 \times n}`,
:math:`\Sigma_{n \times n}`, and :math:`V^\mathsf{T}_{n \times n}`. Compute
the :math:`n`-vector :math:`U^\mathsf{T}p`, divide retained entries by
their singular values (setting truncated entries to zero), and multiply by
:math:`V` to obtain :math:`\hat{c}`. Equivalently, with the
:math:`n \times 2050` pseudoinverse
:math:`\mathcal{G}^+ = V\Sigma^+ U^\mathsf{T}`, the solution is
:math:`\hat{c} = \mathcal{G}^+ p`.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-solve
   :end-before: # end-solve

Using a relative cutoff of :math:`10^{-8}` (alongside the dtype-dependent
machine-precision floor), all 40 and 80 singular directions are retained.
Numerically, :math:`U\Sigma V^\mathsf{T} \simeq \mathcal{G}`,
:math:`\mathcal{G}\mathcal{G}^+\mathcal{G} \simeq \mathcal{G}`, and
:math:`\mathcal{G}^+\mathcal{G} \simeq I` (when directions are truncated,
:math:`\mathcal{G}^+\mathcal{G}` becomes the projector onto the retained
subspace). Raising the cutoff to 0.01 reduces the retained counts to 27 and
52, and the relative sample residual rises from about 0.0036% in both cases
to 0.280% (ordinary VMI) and 0.292% (:math:`h = +1`). For noisy
measurements, a smaller residual does not automatically imply a more
accurate reconstruction.

To check the fit, form :math:`\hat{p} = \mathcal{G}\hat{c}` and
:math:`e = p - \hat{p}` and reshape both to 41 × 50. In the ordinary case,
:math:`\hat{p}_{622} = 87.91959` and :math:`e_{622} = -0.00385`, and
:math:`\mathcal{G}^\mathsf{T}e` vanishes to numerical precision, as
expected for an untruncated least-squares solution.

Reconstruct the slice, projection, and radial curves
----------------------------------------------------

Reshape :math:`\hat{c}` to :math:`C_{20 \times L}`. On 199 radii from 0 to
99 px, assemble the 199 × 20 matrix :math:`D_{ik} = G_k(r_i)` so that
:math:`(DC)_{i, a_\ell} = H_\ell(r_i)`. The reconstructed three-dimensional
density and radial yield are

.. math::

   \hat{F}(r, u) = \sum_\ell H_\ell(r) P_\ell(u), \qquad
   \frac{\mathrm{d}N}{\mathrm{d}r} = 4\pi r^2 H_0(r),

where the second relation follows from integrating over all solid angles
(every :math:`P_{\ell > 0}` integrates to zero). Evaluating :math:`\hat{F}`
at :math:`w = 0` yields the central slice, whereas integrating
:math:`\hat{F}` over :math:`w` predicts the full 199 × 199 detector image.
Compare the predicted projection against the input pixel by pixel in the
same units, without rescaling either image separately. For ordinary VMI,
the relative sample residual is 0.0036%, the full-detector residual is
0.0049%, and the relative error in :math:`H_0(r)` on the 199-point grid is
0.033%.

.. figure:: ../figures/matrix-vmi.svg
   :alt: Ordinary VMI sample and fitted maps, residuals, slices, and spectra.

   Ordinary VMI. Compare **(c)** the residual on the fitted sampling grid
   with **(f)** the residual over all detector pixels. In **(h–i)**, solid
   curves show the reconstruction and dashed curves show the reference on
   the same scale.

For the PECD pair, invert both images with the same sampling grid and
pseudoinverse. Because the fixed linear operator distributes over
subtraction, the detector half-difference :math:`(p_+ - p_-)/2` satisfies
:math:`\mathcal{G}^+(p_+ - p_-)/2 = (\hat{c}_+ - \hat{c}_-)/2`. Averaging
upper and lower rows would cancel this signal. Normalize the recovered odd
half-difference by the isotropic mean:

.. math::

   b_\ell = \frac{H_\ell^{(+)} - H_\ell^{(-)}}{H_0^{(+)} + H_0^{(-)}},
   \qquad \ell = 1, 3.

In the plot below, ratios are displayed where the isotropic mean exceeds 5%
of its maximum. At :math:`r = 45` and :math:`80\,\mathrm{px}`, the
recovered :math:`(b_1, b_3)` pairs are :math:`(+0.2000, -0.0600)` and
:math:`(-0.1400, +0.1000)`, matching the reference values of approximately
:math:`(+0.20, -0.06)` and :math:`(-0.14, +0.10)` in both sign and
magnitude. See :doc:`pecd` for band integration, experimental axis
conventions, and validation checks on measured data.

.. figure:: ../figures/matrix-pecd.svg
   :alt: Signed PECD maps, residuals, odd slices, harmonics, and ratios.

   PECD. Panels **(a–h)** show half-differences; **(i)** shows the odd
   coefficients normalized by the isotropic mean. Solid curves are
   reconstructed values and dashed curves are the reference.

Verify the reprojected detector images
--------------------------------------

Across the full 199 × 199 detector, the relative L2 error is **0.0049%**
for ordinary VMI and **0.0069%** for the PECD half-difference (normalized
by the signed half-difference itself rather than the brighter helicity
sum). Varying the number of sampled angles from 11 to 161 while holding all
other settings fixed leaves both errors essentially unchanged, reflecting
the distinction between detector resolution and sampling density.

.. figure:: ../figures/matrix-projection.svg
   :alt: 199-by-199 input, reprojected, and residual images for ordinary VMI and the PECD half-difference.

   Within each row, the input and reprojection share a common color scale.
   Residuals span a fixed ±0.05% of that row's input peak magnitude,
   matching panels (c) and (f) in the ordinary VMI and PECD figures above.
   These small residuals apply to this noiseless synthetic example and do
   not indicate experimental accuracy.

Reproduce and inspect the full arrays
-------------------------------------

This chapter lists representative entries; to run the standalone
calculation and inspect the complete matrices, download
:download:`matrix_walkthrough.py <../examples/matrix_walkthrough.py>`. It
requires only NumPy, SciPy, and Matplotlib (not ``pypbasex``) and writes
the five figures above together with two compressed NumPy archives
containing the pixel images, sample coordinates, design and normal
matrices, SVD factors, pseudoinverse, residuals, harmonics, and
reprojections. Pass ``--angle-sweep`` to also export ``angle-sweep.csv``.

.. code-block:: bash

   python -m pip install numpy scipy matplotlib
   python matrix_walkthrough.py --angle-sweep --output matrix-walkthrough

.. code-block:: python

   import numpy as np

   np.set_printoptions(threshold=np.inf)
   with np.load("matrix-walkthrough/vmi-arrays.npz") as a:
       print(a.files)
       print(a["G"].shape, a["p_0"][622], a["G"][622, 18])
       print(a["G"])
   with np.load("matrix-walkthrough/pecd-arrays.npz") as a:
       print(a["p_1"].reshape(41, 50))
       print(a["beta"][[90, 160]])
