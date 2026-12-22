Numerical optimizations and floating-point equivalence
======================================================

To avoid redundant quadrature and sensitivity calculations on large detectors,
pypBasex applies three algebraically exact reformulations in ``float64``:
shared shifted radial moments in polar basis preparation, radius grouping in
direct forward projection, and mirrored-column folding in pointwise
covariance propagation.

Each reformulation is identical to the direct computation in exact arithmetic
on the same discrete grid, without adding radial interpolation or changing
quadrature nodes or cutoffs. Because finite sums and interpolation
coordinates are evaluated in a different order, results can differ from the
unoptimized path at floating-point roundoff level (typically
:math:`10^{-14}` to :math:`10^{-12}` in ``float64``). This chapter records
the mathematical identities, applicability conditions, and roundoff behavior
of all three paths.

.. _opt-polar-moments:

Shared radial moments in polar projection
-----------------------------------------

For Legendre orders 0 through 4, evaluating each projected basis order
independently repeats the same radial radii and Gaussian values along the
line of sight. With the default ``prepare(acceleration=True)``, pypBasex
enables an accelerated path whenever ``sampling="polar"``, ``n_theta >= 16``,
and every requested order lies in 0 through 4. Other configurations—such as
Cartesian sampling, fewer than 16 angles, orders above 4, or
``acceleration=False``—use the standard per-order path. Because a prepared
basis caches its result, compare ``acceleration=True`` and
``acceleration=False`` on separate instances:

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

Following :doc:`principle`, let :math:`w` be the line-of-sight coordinate,
:math:`c = \cos\theta` the detector direction cosine, and :math:`W_k` the
finite line-of-sight cutoff for radial center :math:`R_k` at detector radius
:math:`\rho`:

.. math::

   r = \sqrt{\rho^2 + w^2}, \qquad a = \rho / r, \qquad
   Q_{\ell k}(\rho, \theta) = 2 \int_0^{W_k} G_k(r)\, P_\ell(a c)\,\mathrm{d}w,

with :math:`a = 0` at :math:`r = 0`. A single axial projection cannot simply
be multiplied by :math:`P_\ell(c)` because :math:`a` decreases along the line
of sight: for instance, at :math:`c = 1/\sqrt{3}`, :math:`P_2(c) = 0`, yet
:math:`P_2(a c) = (a^2 - 1)/2 < 0` for all :math:`w > 0`, making the true
projection strictly negative.

Instead, writing :math:`t = c^2` and :math:`q = a^2 - 1` (which avoids
catastrophic cancellation when :math:`a \approx 1`), define five
angle-independent shifted radial moments (suppressing indices :math:`\rho, k`):

.. math::

   \begin{pmatrix} S_0 \\ S_1 \\ S_2 \\ S_3 \\ S_4 \end{pmatrix}
   = 2 \int_0^{W_k} G_k(r)
   \begin{pmatrix} 1 \\ a \\ q \\ a q \\ q^2 \end{pmatrix}\,\mathrm{d}w.

Expanding :math:`P_\ell(a c)` with :math:`a^2 = 1 + q` and integrating term
by term recovers all five projected orders at every polar angle from the same
radial moments:

.. math::

   \begin{aligned}
   Q_0 &= S_0, \qquad Q_1 = c S_1, \\
   Q_2 &= P_2(c) S_0 + \tfrac{3}{2} t S_2, \\
   Q_3 &= P_3(c) S_1 + \tfrac{5}{2} c t S_3, \\
   Q_4 &= P_4(c) S_0 + \frac{35 t^2 - 15 t}{4} S_2 + \frac{35}{8} t^2 S_4.
   \end{aligned}

Because the composite trapezoidal rule is linear, these polynomial identities
hold exactly for the discrete quadrature sum on the same regular nodes,
cutoff :math:`W_k`, and final partial interval. Even subsets require only
:math:`S_0, S_2, S_4`, and odd subsets require only :math:`S_1, S_3`.
Differences relative to ``acceleration=False`` come solely from
floating-point summation order (and parallel reduction order under
``n_jobs``), typically at the :math:`10^{-14}`–:math:`10^{-13}` level, and
do not alter the discretization error set by ``projection_step`` or
``projection_cutoff``.

.. _opt-project-radii:

Radius reuse in forward projection
----------------------------------

When :py:meth:`pypbasex.PBasex.project` evaluates a fitted distribution on
the full Cartesian detector grid, the basis coefficients :math:`C_{\ell k}`
are already known. For Cartesian sampling with exact integer horizontal
reflections, ``project()`` reuses ``fitted_input`` directly. Otherwise,
whenever direct projection evaluates at least 64 pixels inside ``rmax`` and
all fitted orders lie in 0 through 4, ``project()`` avoids integrating each
pixel separately by grouping pixels with identical radii and summing over
radial centers before applying angular weights.

For pixel indices :math:`(i, j)` and origin :math:`(i_0, j_0)`, the detector
coordinates are :math:`x = j - j_0`, :math:`y = i_0 - i`,
:math:`\rho = \sqrt{x^2 + y^2}`, and :math:`c = y / \rho` (with :math:`c = 0`
at :math:`\rho = 0`). Distinct pixels such as :math:`(3, 4)`, :math:`(4, 3)`,
and :math:`(3, -4)` share the exact radius :math:`\rho = 5` while carrying
distinct signed direction cosines :math:`4/5`, :math:`3/5`, and :math:`-4/5`;
retaining the sign of :math:`c` preserves odd-order parity. Pixels inside
``rmax`` are grouped by exact ``float64`` equality of :math:`\rho` without
radial rounding or interpolation, yielding distinct radii :math:`u_s` with
:math:`\rho_p = u_{s(p)}`.

Writing the angular coefficient of shifted moment :math:`S_{nk}` in the
expansion of :math:`Q_{\ell k}` as :math:`A_{\ell n}(c)` (which is
independent of radial center :math:`k`), reordering the finite sums gives

.. math::

   \begin{aligned}
   I_p &= \sum_\ell \sum_k C_{\ell k}
          \sum_{n \in N_\ell} A_{\ell n}(c_p)\, S_{nk}(\rho_p)
        = \sum_\ell \sum_{n \in N_\ell}
          A_{\ell n}(c_p)\, D_{\ell n}\bigl(u_{s(p)}\bigr), \\
   D_{\ell n}(u_s) &= \sum_k C_{\ell k}\, S_{nk}(u_s),
   \end{aligned}

where :math:`N_\ell = \{\ell - 2j \mid j = 0, \ldots, \lfloor \ell / 2 \rfloor\}`.
Each radial center retains its exact trapezoidal nodes, cutoff, and partial
end interval. Higher orders outside 0 through 4 or small pixel counts fall
back to direct per-pixel integration, and pixels outside ``rmax`` are zero.
Reordering the sums over :math:`k` and :math:`n` preserves exact equivalence
while allowing floating-point roundoff differences (typically
:math:`\lesssim 10^{-12}` relative to per-pixel integration).

.. _opt-mirror-covariance:

Mirrored-column covariance folding
----------------------------------

In :doc:`uncertainty`, holding the sampling geometry, basis, mask, weights,
and singular-value cutoff fixed makes the mapping from the flattened detector
image :math:`X` to the harmonics :math:`H(r)` at radius :math:`r` linear.
With pixel unit vector :math:`e_p`, sensitivity vector :math:`g_p(r) = T_r e_p`,
and independent pixel variances :math:`v_p`, the same-radius covariance is

.. math::

   H(r) = T_r X, \qquad
   C(r) = T_r \operatorname{diag}(v) T_r^{\mathsf{T}}
        = \sum_p v_p\, g_p(r) g_p(r)^{\mathsf{T}}.

When the detector has an odd column count :math:`2m + 1` (:math:`m \ge 1`)
and the origin column is exactly :math:`m` (the origin row may be
fractional), left–right averaging implies reflection invariance under
:math:`(RX)_{i,j} = X_{i, 2m - j}`. Writing :math:`B_r` for sampling and
fitting the left–right averaged image and using :math:`R^2 = I`,

.. math::

   T_r = B_r \frac{I + R}{2}, \qquad T_r R = T_r, \qquad
   g_{i, m - d}(r) = g_{i, m + d}(r).

Because horizontal reflection leaves the row coordinate unchanged, this
equality holds for both even and odd Legendre orders. Setting
:math:`u_{id} = g_{i, m + d}(r)`, the covariance folds onto the right half of
the detector even when left and right pixel counts or variances differ:

.. math::

   C(r) = \sum_i \left[
      v_{i, m}\, u_{i0} u_{i0}^{\mathsf{T}}
      + \sum_{d=1}^{m} (v_{i, m - d} + v_{i, m + d})\, u_{id} u_{id}^{\mathsf{T}}
   \right].

Because the averaging factor of :math:`1/2` is already embedded in
:math:`u_{id}`, the independent variances of each mirrored pair add directly
while the center column contributes once.

To preserve exact equivalence in the adjoint of the cubic B-spline row
prefilter :math:`F`, note that its inverse :math:`A = F^{-1}` has interior
stencil :math:`(1, 4, 1)/6` and mirror-boundary endpoint stencil
:math:`(4, 2)/6`. Halving both endpoint rows symmetrizes :math:`A`, so with
:math:`D = \operatorname{diag}(1/2, 1, \ldots, 1, 1/2)`,

.. math::

   A^{\mathsf{T}} D = D A \quad \Longrightarrow \quad F^{\mathsf{T}} = D F D^{-1}.

On horizontally symmetrized rows, the two neighbors of the center column
:math:`m` are equal, so its interior stencil reduces to the mirror-boundary
stencil on columns :math:`m, \ldots, 2m`. When applying the transpose filter
to the folded half-row, the new endpoint at column :math:`m` introduces an
extra input factor of 2 from :math:`D^{-1}` and an output factor of
:math:`1/2` from :math:`D`, which pypBasex cancels analytically before and
after filtering.

Even-width detectors, single-column detectors, off-center origin columns,
and all full-detector queries (``adjoint()``, ``linear_variance()``, and
``linear_covariance()``) use the unfolded full-detector operator. Because
mirrored interpolation coordinates can round slightly differently in
``float64``, folded and full-detector covariances can differ at machine
precision (normalized differences around :math:`10^{-14}`), well below
counting uncertainty.
