Uncertainty propagation and exact numerical formulations
========================================================

Once the sampling geometry, basis, radial mask, residual weights, and
singular-value cutoff are fixed, pBasex inversion is a fixed linear map
from detector pixels to radial harmonics. That linearity serves two
purposes: it enables analytical propagation of independent pixel
variances to any linear or ratio observable, and it permits algebraically
exact reformulations that reduce computational cost without changing the
discrete inverse problem. The first half of this chapter covers
analytical uncertainty propagation; the second half documents the four
exact numerical formulations and the parameter correspondence with the
original pBasex method.

Pixel uncertainty propagation
-----------------------------

For independent raw Poisson counts, call
``u = result.compute_uncertainty(block_size=1)`` while the parent
``model`` remains alive; ``block_size`` sets the number of radii processed
per batch and returns a separate :py:class:`~pypbasex.uncertainty.Uncertainty`
report without altering the nominal fit or the least-squares residual
weights. On odd-width detectors whose origin column lies at the center,
pointwise covariance propagation folds mirrored columns analytically (see
:ref:`opt-mirror-covariance`).

Integrating a radial band and cross-radius covariance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because each detector pixel contributes to multiple reconstructed radii,
summing squared ``intensity_std`` values across a radial interval omits
cross-radius covariance. For any weight array :math:`A` shaped like
``result.harmonics``, let :math:`T` be the fixed linear operator mapping
the flattened detector image to the flattened harmonics. The linear
observable, its detector-space sensitivity gradient, and its covariance
with a second linear observable :math:`Y_B` are

.. math::

   Y_A = \sum_{\ell,r} A_{\ell r} H_\ell(r), \qquad
   G_A = T^\mathsf{T}\operatorname{vec}(A), \qquad
   \operatorname{Cov}(Y_A, Y_B) = \sum_i v_i G_{A,i} G_{B,i}.

On the report ``u``, ``u.adjoint(a)`` returns the detector-space
sensitivity map :math:`G_A`, ``u.linear_variance(a)`` evaluates
:math:`\operatorname{Var}(Y_A)` including all cross-radius covariances,
and ``u.linear_covariance(a, b)`` evaluates :math:`\operatorname{Cov}(Y_A, Y_B)`.
By contrast, ``harmonics_cov[:, :, r]`` stores only the order-to-order
covariance at a single radius :math:`r`.

The example below simulates a 21 × 21 raw counting image centered at
``(10, 10)``, fits Legendre orders 0 through 4, integrates the radial
yield across radii 4 through 8 px (slice ``4:9``) with full cross-radius
variance propagation, and evaluates a normalized harmonic combination at
radius 6 px:

.. literalinclude:: ../_shared/uncertainty.py
   :language: python

Output:

.. code-block:: text

   Yield [4, 8] px = 266246.1, SD = 648.8
   Q(6) = -0.03759, SD = 0.02406

Signed data and external variances (background subtraction)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``result.compute_uncertainty()`` applies exclusively to independent
nonnegative raw Poisson counts. For background-subtracted, normalized,
difference, or Gaussian-noise images that may contain negative entries,
compute the nominal fit with ``model.transform(image)``, obtain the
detector-space gradient :math:`g = T^\mathsf{T}w` of any linear
observable via :py:meth:`pypbasex.PBasexResult.adjoint` (keeping the
parent ``model`` alive), and propagate an arbitrary detector covariance
:math:`C_x` externally:

.. math::

   \operatorname{Var}(g^\mathsf{T}x) = g^\mathsf{T} C_x g, \qquad
   C_{S - aB} = C_S + a^2 C_B \quad (S \perp B,\ a = \mathrm{const}).

For independent paired helicity exposures, prefer
:py:func:`pypbasex.tools.pecd.paired_process` rather than subtracting
images directly prior to inversion.

In the background-subtraction example below, a signed difference image
:math:`S - aB` with fixed exposure ratio :math:`a = 0.5` is inverted, and
the radial yield is summed over radii 2 through 5 px. Assuming
independent exposures and independent pixels, the pixel-space sum
captures all correlations across reconstructed radii; for a different
diagonal variance model, replace ``pixel_variance`` with the
corresponding detector-shaped variance array:

.. literalinclude:: ../examples/background.py
   :language: python

Output:

.. code-block:: text

   Yield [2, 5] px = 227.595300, SD = 74.157782

Normalized harmonic combinations and low-SNR behavior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For single-image normalized combinations, ``u.normalized_combination()``
accepts a mapping from fitted Legendre orders to real weights and returns
the ratio together with its first-order standard deviation at each
radius. In the counting example above, this evaluates

.. math::

   Q(r) = \frac{2 H_1(r) - H_3(r) / 2}{H_0(r)}.

Order 0 and every requested Legendre degree must be included in the fit.
Where ``beta_valid`` is ``False``, both the ratio and its standard
deviation are ``NaN``; use ``beta_snr`` to apply an analysis-specific
signal-to-noise threshold. At low signal-to-noise ratios, the first-order
ratio approximation can underestimate uncertainty, so verify interval
coverage by simulating repeated exposures and repeating the full
inversion.

For paired PECD measurements, form the difference of unnormalized odd
harmonics and the sum of isotropic harmonics before dividing rather than
combining single-image ratios (see :ref:`example-pecd`). When two
helicity exposures share a common background measurement, resample paired
acquisition blocks together and repeat background subtraction in each
replicate. See :doc:`api-result` for full details of uncertainty arrays
and validity masks.

Exact numerical formulations
----------------------------

To avoid redundant quadrature, factorization, and sensitivity work on
large detectors, pypBasex uses four algebraically exact reformulations in
``float64``: shared shifted radial moments in polar basis preparation,
polar angular QR compression, radius grouping in direct forward
projection, and mirrored-column covariance folding. Each reformulation
solves the same discrete problem on the same grid without introducing
radial approximations or altering quadrature nodes or cutoffs.

.. _opt-polar-moments:

Shared shifted radial moments in polar projection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Evaluating Legendre orders 0 through 4 independently repeats identical
three-dimensional radii and Gaussian evaluations along the line of sight.
Under the default ``prepare(acceleration=True)``, pypBasex shares radial
moments whenever ``sampling="polar"``, ``n_theta >= 16``, and every
requested order lies in 0 through 4; Cartesian sampling, fewer than 16
angles, orders above 4, or ``acceleration=False`` use per-order
quadrature. To compare both paths, prepare separate basis instances:

.. code-block:: python

   from pypbasex import PBasexBasis

   options = dict(
       image_shape=(101, 101),
       sampling="polar",
       n_theta=180,
       legendre_orders=[0, 1, 2, 3, 4],
   )
   accelerated = PBasexBasis(**options).prepare(acceleration=True)
   standard = PBasexBasis(**options).prepare(acceleration=False)

Following :doc:`principle`, let :math:`w` be the line-of-sight
coordinate, :math:`c = \cos\theta` the detector direction cosine, and
:math:`W_k` the finite line-of-sight cutoff for radial center :math:`R_k`
at detector radius :math:`\rho`:

.. math::

   r = \sqrt{\rho^2 + w^2}, \qquad a = \rho / r, \qquad
   Q_{\ell k}(\rho, \theta) = 2 \int_0^{W_k} G_k(r)\, P_\ell(a c)\,\mathrm{d}w,

with :math:`a = 0` at :math:`r = 0`. An axial integral cannot simply be
multiplied by :math:`P_\ell(c)` because :math:`a` decreases along the
line of sight: at :math:`c = 1/\sqrt{3}`, for example,
:math:`P_2(c) = 0`, yet :math:`P_2(a c) = (a^2 - 1)/2 < 0` for all
:math:`w > 0`, making the true second-order projection strictly negative.

Writing :math:`t = c^2` and :math:`q = a^2 - 1` (integrating :math:`q`
directly preserves accuracy near :math:`a \approx 1`), define five
angle-independent shifted radial moments (suppressing indices
:math:`\rho, k`):

.. math::

   \begin{pmatrix} S_0 \\ S_1 \\ S_2 \\ S_3 \\ S_4 \end{pmatrix}
   = 2 \int_0^{W_k} G_k(r)
   \begin{pmatrix} 1 \\ a \\ q \\ a q \\ q^2 \end{pmatrix}\,\mathrm{d}w.

Substituting :math:`a^2 = 1 + q` into each Legendre polynomial and
integrating term by term recovers all five projected orders at every
polar angle from the same radial moments:

.. math::

   \begin{aligned}
   Q_0 &= S_0, \qquad Q_1 = c S_1, \\
   Q_2 &= P_2(c) S_0 + \tfrac{3}{2} t S_2, \\
   Q_3 &= P_3(c) S_1 + \tfrac{5}{2} c t S_3, \\
   Q_4 &= P_4(c) S_0 + \frac{35 t^2 - 15 t}{4} S_2 + \frac{35}{8} t^2 S_4.
   \end{aligned}

By linearity of the composite trapezoidal rule, these identities hold
exactly for the discrete quadrature sum on identical nodes, cutoff
:math:`W_k`, and final partial interval. Even-order subsets evaluate only
:math:`S_0, S_2, S_4`, and odd-order subsets evaluate only
:math:`S_1, S_3`.

.. _opt-polar-qr:

Polar angular QR compression
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the shifted-moment expansion above, the dependence of orders 0 through
4 on :math:`c = \cos\theta` lies inside a low-dimensional polynomial
subspace. Under the default ``prepare(compressed="auto")``, accelerated
polar bases with ``n_theta >= 16`` and orders in 0 through 4
orthonormalize this angular basis via thin QR decomposition, reducing the
row count of the design matrix and its SVD.

Let :math:`R` be the number of fitted radii, :math:`T` the number of
polar angles, :math:`q` the number of independent angular modes, and
:math:`C` the number of basis coefficients. With angle as the outer
index, thin QR of the angular polynomial matrix yields
:math:`Q \in \mathbb{R}^{T \times q}` satisfying
:math:`Q^\mathsf{T}Q = I_q`. Setting :math:`U = Q \otimes I_R`, the
design matrix factors as :math:`A_{TR \times C} = U\widetilde{A}_{qR \times C}`,
and orthogonality yields

.. math::

   \|Ax - y\|_2^2 = \|\widetilde{A}x - U^\mathsf{T}y\|_2^2
   + \|(I - UU^\mathsf{T})y\|_2^2.

Because the second term is independent of :math:`x`, the compressed
least-squares problem preserves the exact solution set and minimum-norm
solution. Purely radial residual weights commute with angular projection
and stay compressed; angle-dependent weights expand to native sampling
rows during factorization. Singular-value truncation retains the
uncompressed matrix dimensions in its rank cutoff so the same modes are
kept. Saved polar bases and models preserve this compressed
representation.

.. _opt-project-radii:

Radius reuse in direct forward projection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When :py:meth:`pypbasex.PBasex.project` evaluates a fitted distribution
across the Cartesian detector (``mode="cartesian"``), the basis
coefficients :math:`C_{\ell k}` are already fixed. Cartesian models with
an exact horizontal mirror (where ``2 * origin[1]`` is an integer)
reflect the fitted right-half image directly; at fractional mirror
columns, the default ``use_fitting=False`` performs direct integration
while ``use_fitting=True`` interpolates linearly from the native fit. For
polar models using direct integration (``use_fitting=False``), whenever
at least 64 pixels lie inside ``rmax`` and all fitted orders lie in 0
through 4, ``project()`` groups pixels sharing the exact same radius and
sums over radial centers before applying angular weights.

For pixel indices :math:`(i, j)` and origin :math:`(i_0, j_0)`, the
detector coordinates are :math:`x = j - j_0`, :math:`y = i_0 - i`,
:math:`\rho = \sqrt{x^2 + y^2}`, and :math:`c = y / \rho` (with
:math:`c = 0` at :math:`\rho = 0`). Distinct pixels such as
:math:`(3, 4)`, :math:`(4, 3)`, and :math:`(3, -4)` share the exact
radius :math:`\rho = 5` while carrying signed direction cosines
:math:`4/5`, :math:`3/5`, and :math:`-4/5`; keeping the sign of :math:`c`
preserves odd-order parity. Grouping pixels by exact radius yields
distinct radii :math:`u_s` with :math:`\rho_p = u_{s(p)}`.

Denoting the angular coefficient of shifted moment :math:`S_{nk}` in
:math:`Q_{\ell k}` by :math:`A_{\ell n}(c)` (independent of center
:math:`k`), reordering the finite sums gives

.. math::

   \begin{aligned}
   I_p &= \sum_\ell \sum_k C_{\ell k}
          \sum_{n \in N_\ell} A_{\ell n}(c_p)\, S_{nk}(\rho_p)
        = \sum_\ell \sum_{n \in N_\ell}
          A_{\ell n}(c_p)\, D_{\ell n}\bigl(u_{s(p)}\bigr), \\
   D_{\ell n}(u_s) &= \sum_k C_{\ell k}\, S_{nk}(u_s),
   \end{aligned}

where :math:`N_\ell = \{\ell - 2j \mid j = 0, \ldots, \lfloor \ell / 2 \rfloor\}`.
Each radial center keeps its exact quadrature nodes, cutoff, and final
partial interval. Orders above 4 or smaller pixel counts use direct
per-pixel integration, and pixels outside ``rmax`` are zero.

Polar models also support a fast preview mode via ``use_fitting=True``,
which recovers the Legendre expansion of the native fit at integer radii
and interpolates radially with cubic splines. Because this mode
interpolates between integer radii, use the default direct integration
when evaluating quantitative residuals.

.. _opt-mirror-covariance:

Mirrored-column covariance folding
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With the sampling geometry, basis, mask, weights, and singular-value
cutoff fixed, the map from the flattened detector image :math:`X` to the
harmonics :math:`H(r)` at radius :math:`r` is a linear operator
:math:`T_r`. With pixel unit vector :math:`e_p`, sensitivity vector
:math:`g_p(r) = T_r e_p`, and independent pixel variances :math:`v_p`,
the same-radius covariance is

.. math::

   H(r) = T_r X, \qquad
   C(r) = T_r \operatorname{diag}(v) T_r^{\mathsf{T}}
        = \sum_p v_p\, g_p(r) g_p(r)^{\mathsf{T}}.

When the detector has an odd column count :math:`2m + 1` (:math:`m \ge 1`)
and the origin column equals :math:`m` exactly (the origin row may be
fractional), left–right averaging enforces reflection invariance under
:math:`(RX)_{i,j} = X_{i, 2m - j}`. Writing :math:`B_r` for sampling and
fitting the left–right averaged image and using :math:`R^2 = I`,

.. math::

   T_r = B_r \frac{I + R}{2}, \qquad T_r R = T_r, \qquad
   g_{i, m - d}(r) = g_{i, m + d}(r).

Because horizontal reflection preserves row indices, this identity holds
for both even and odd Legendre orders. Setting
:math:`u_{id} = g_{i, m + d}(r)`, the same-radius covariance folds onto
the right half of the detector even when left and right pixel counts or
variances differ:

.. math::

   C(r) = \sum_i \left[
      v_{i, m}\, u_{i0} u_{i0}^{\mathsf{T}}
      + \sum_{d=1}^{m} (v_{i, m - d} + v_{i, m + d})\, u_{id} u_{id}^{\mathsf{T}}
   \right].

Because the averaging factor of :math:`1/2` is already absorbed into
:math:`u_{id}`, independent variances of mirrored pixels add directly
while the center column enters once.

To preserve exact equivalence in the adjoint of the cubic B-spline row
prefilter :math:`F`, note that its inverse :math:`A = F^{-1}` has
interior stencil :math:`(1, 4, 1)/6` and mirror-boundary endpoint stencil
:math:`(4, 2)/6`. Halving both endpoint rows symmetrizes :math:`A`, so
with :math:`D = \operatorname{diag}(1/2, 1, \ldots, 1, 1/2)`,

.. math::

   A^{\mathsf{T}} D = D A \quad \Longrightarrow \quad F^{\mathsf{T}} = D F D^{-1}.

On horizontally symmetrized rows, the neighbors of column :math:`m` are
equal, reducing its interior stencil to the mirror-boundary stencil on
columns :math:`m, \ldots, 2m`. Applying the transpose filter to the
folded half-row introduces an input factor of 2 from :math:`D^{-1}` and
an output factor of :math:`1/2` from :math:`D` at column :math:`m`, which
pypBasex cancels analytically before and after filtering. Even-width
detectors, single-column detectors, off-center origin columns, and
full-detector linear queries (``adjoint()``, ``linear_variance()``, and
``linear_covariance()``) evaluate the unfolded full-detector operator.

Parameter correspondence with the original pBasex formulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Relative to the radial Gaussian parameterization
:math:`\exp[-(r - R_k)^2 / \sigma]` in García, Nahon, and Powis (2004),
pypBasex specifies width via full width at half maximum ``fwhm``:

.. math::

   \mathrm{FWHM} = 2\sqrt{\sigma \ln 2}.

With matched sampling grids, finite projection cutoffs, quadrature steps,
and singular-value truncation rules, the polar path solves the same
discrete inverse problem. Because ``result.intensity`` includes the full
:math:`4\pi r^2` solid-angle factor, compare radial yields under a
consistent normalization.
