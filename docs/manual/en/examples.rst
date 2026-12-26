Worked examples and numerical walkthrough
=========================================

If you are using pBasex for the first time, the clearest way to build
intuition is to watch a two-dimensional detector image travel through
every stage of the inversion—from raw pixels, to polar sampling, to
reconstructed central slices and radial spectra. This chapter walks
through four progressive examples:

1. **Ordinary VMI**: reading a six-panel inversion overview and adding
   counting-uncertainty error bars.
2. **PECD**: isolating subtle forward–backward asymmetry from paired
   helicity images using diverging color maps and error propagation.
3. **Kinetic energy spectra and unequal exposures**: combining paired
   PECD normalization with quadratic energy calibration.
4. **Numerical walkthrough**: following one subpixel detector point all
   the way through the design matrix, SVD solve, coefficient map, and
   full-detector reprojection.

.. _example-vmi:

Ordinary VMI: reading the inversion step by step
------------------------------------------------

Consider a 199 × 199 synthetic detector image containing two concentric
three-dimensional spherical shells centered at radii :math:`r = 45\,\mathrm{px}`
and :math:`r = 80\,\mathrm{px}`. Both shells carry a :math:`P_2` angular
anisotropy: the inner shell peaks along the vertical symmetry axis
(:math:`\beta_2 = +0.45`), while the outer shell peaks slightly toward
the horizontal equator (:math:`\beta_2 = -0.20`).

How to read the six-panel VMI overview
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../figures/vmi.svg
   :alt: Six panels tracing a VMI detector image and four rays through a polar map, fitted radial traces, reconstructed central slice, and radial yield spectrum.

   **1** Detector image :math:`I(x, y)` with four radial sampling rays;
   **2** sampled polar map :math:`d_\theta(\rho)` (one horizontal row per
   angle); **3** radial traces along the four marked rays (solid) and
   basis fits (dashed); **4** fitted polar map; **5** reconstructed
   central slice :math:`F(x, y, 0)`; **6** recovered radial yield
   :math:`\mathrm{d}N / \mathrm{d}r` (solid) and analytic reference
   (dashed).

Read the figure left to right, top to bottom, following how the data
change shape at each step:

- **Panel 1 (detector image).** This two-dimensional color map displays
  the projected detector intensity :math:`I(x, y)` on physical axes
  centered at :math:`(0, 0)`, with :math:`x` pointing right and :math:`y`
  pointing up. Notice that the center of the image is bright rather than
  hollow: because a VMI detector integrates particle density along the
  line of sight, the outer shell casts signal across all interior radii
  :math:`\rho \le 80\,\mathrm{px}`, and the inner shell adds another
  filled disk inside :math:`\rho \le 45\,\mathrm{px}`. Four colored rays
  leave the origin at :math:`\theta = 0^\circ` (straight up along
  :math:`+y`), :math:`60^\circ`, :math:`120^\circ`, and :math:`165^\circ`.
- **Panel 2 (sampled polar map).** Sampling the image along every angle
  from :math:`0^\circ` to :math:`180^\circ` unwraps the circular detector
  into a rectangular angle-by-radius grid: projected radius :math:`\rho`
  runs horizontally from 0 to 98 px, and polar angle :math:`\theta` runs
  vertically from :math:`0^\circ` at the top to :math:`180^\circ` at the
  bottom. Circular features in Panel 1 become vertical bands near
  :math:`\rho = 45` and :math:`80\,\mathrm{px}`, and each colored ray
  from Panel 1 becomes a single horizontal slice marked by the matching
  dashed line.
- **Panels 3 and 4 (radial curves and fitted polar map).** Panel 3 lifts
  those four horizontal rows out of Panel 2 as one-dimensional curves
  (solid) and overlays the pBasex fit (dashed). Panel 4 displays the full
  fitted polar map on the same :math:`(\rho, \theta)` axes as Panel 2 so
  you can visually compare data and model across all angles at once.
- **Panel 5 (reconstructed central slice).** Compare Panel 5 directly
  with Panel 1. Both plots share the same :math:`(x, y)` plane and
  unsigned color scale, yet the interior haze has vanished: inversion
  removes the line-of-sight overlap and resolves the two shells into
  clean, well-separated rings. Looking around each ring confirms the
  angular anisotropy—the inner ring is brightest at the top and bottom
  (:math:`+y` and :math:`-y`), whereas the outer ring is brighter on the
  left and right.
- **Panel 6 (radial yield spectrum).** Pay attention to the horizontal
  axis: Panel 3 plots projected detector radius :math:`\rho`, whereas
  Panel 6 plots the reconstructed three-dimensional speed radius
  :math:`r`. Integrating over solid angle gives
  :math:`\mathrm{d}N / \mathrm{d}r = 4\pi r^2 H_0(r)`, which isolates two
  clean peaks at 45 and 80 px matching the analytic reference to about
  0.004% relative L2 error.

When the physical system has forward–backward symmetry, begin with
``legendre_orders=[0, 2]`` and add higher even orders only when supported
by the data and fit residuals.

Core inversion workflow
~~~~~~~~~~~~~~~~~~~~~~~

In practice, you prepare a basis once for a given detector geometry and
then factorize it into separate models for different order subsets—here,
an even-only model for ordinary VMI and a full even-plus-odd model for
PECD:

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-analysis
   :end-before: # end-analysis

Counting uncertainty in yield and anisotropy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now treat the synthetic detector image as expected pixel counts, draw a
single Poisson realization, invert it with ``model.transform()``, and
call ``result.compute_uncertainty()``. The pointwise standard deviations
for radial yield and second-order anisotropy appear directly in
``u.intensity_std`` and ``u.beta_std[1]`` (row 1 corresponds to order 2
because ``beta_orders`` is ``[0, 2]``).

.. figure:: ../figures/vmi-errors.svg
   :alt: Counting uncertainty in radial yield and second-order anisotropy across both shells.
   :width: 100%

   Zoomed views spanning :math:`\pm 8\,\mathrm{px}` around the 45 px
   (left column) and 80 px (right column) shell centers. Markers show a
   single noisy inversion with :math:`\pm 1\sigma` error bars, dashed
   curves show the analytic profiles, and gray horizontal lines mark zero
   in the anisotropy panels. In the top row, the yield error bars are
   smaller than the markers.

At :math:`r = 45\,\mathrm{px}`, this realization recovers a radial yield
of :math:`509819 \pm 1570` and :math:`\beta_2 = 0.453 \pm 0.006`
(analytic value :math:`0.450`). Pointwise error bars reflect independent
counting statistics only; when integrating across multiple radii, include
cross-radius covariance as shown in :doc:`uncertainty`.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-poisson
   :end-before: # end-poisson

.. _example-pecd:

PECD: paired helicity inversion and diverging maps
--------------------------------------------------

Photoelectron circular dichroism produces a forward–backward asymmetry
along the light propagation axis that reverses sign when circular
polarization helicity is switched. Capturing this effect requires both
even and odd Legendre orders in the basis.

In this example, two exposures with equal total exposure and identical
even-order structure are labeled :math:`h = +1` and :math:`h = -1`
(arbitrary labels; always record your physical polarization convention
and light propagation direction relative to :math:`+y` in experiments).
Under ideal helicity reversal, the three-dimensional distribution is

.. math::

   F_h(r, u) = H_0(r) + H_2(r) P_2(u)
       + h\left[H_1(r) P_1(u) + H_3(r) P_3(u)\right].

Invert both images with the same factorized model, subtract their odd
harmonics, and sum their isotropic harmonics to obtain the paired odd
coefficients:

.. math::

   b_\ell(r) =
   \frac{H_\ell^{(+)}(r) - H_\ell^{(-)}(r)}
        {H_0^{(+)}(r) + H_0^{(-)}(r)}, \qquad \ell = 1, 3.

Always compute this ratio from the **difference of unnormalized
harmonics** rather than averaging single-image ratios. Over a finite
radial band, integrate numerator and denominator separately with the
spherical shell weight :math:`r^2\,\mathrm{d}r` before dividing. For an
ideal full-acceptance distribution, the normalized forward-minus-backward
hemisphere imbalance for :math:`h = +1` equals :math:`b_1 / 2 - b_3 / 8`;
since percentage PECD definitions vary in the literature, state your
observable, normalization, sign convention, and integration window
explicitly.

How to read the six-panel PECD overview
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../figures/pecd.svg
   :alt: Six panels showing two helicity images, polar half-difference, signed traces and fits, reconstructed odd slice, and recovered b1 and b3 curves.

   **1–2** Detector images for :math:`h = +1` and :math:`h = -1` on a
   shared unsigned color scale; **3** sampled polar half-difference on a
   diverging red–blue scale; **4** signed radial traces (solid) and fits
   (dashed) along the four rays; **5** reconstructed half-difference
   central slice; **6** recovered :math:`b_1` and :math:`b_3` (solid,
   masked where :math:`H_0` drops below 5% of its peak) with analytic
   references (dashed).

Notice why switching from an unsigned colormap to a symmetric diverging
colormap is essential when visualizing PECD:

- **Panels 1 and 2 (raw helicity images).** Both images are plotted on
  the exact same unsigned color range. Because the symmetric even-order
  signal dominates the total intensity, the two panels look nearly
  identical at a glance—only close comparison reveals that the upper
  hemisphere (:math:`y > 0`) is slightly brighter in Panel 1 and slightly
  dimmer in Panel 2.
- **Panel 3 (polar half-difference map).** Taking the half-difference
  :math:`(I_+ - I_-) / 2` cancels the large symmetric background. On the
  zero-centered diverging colormap (red = positive, white = zero,
  blue = negative), the odd-order asymmetry stands out immediately: the
  upper half of the map (:math:`\theta < 90^\circ`) and the lower half
  (:math:`\theta > 90^\circ`) appear with opposite colors, crossing white
  along the horizontal equator :math:`\theta = 90^\circ`.
- **Panel 4 (signed radial traces).** Extracting the four marked rows
  shows the antisymmetry quantitatively: the :math:`60^\circ` and
  :math:`120^\circ` curves (equally spaced above and below the equator)
  are exact sign reflections of one another.
- **Panel 5 (reconstructed half-difference central slice).** After
  inversion, the two overlapping projected disks separate into two
  distinct red/blue rings on the :math:`(x, y)` plane. Notice that the
  inner ring (45 px) is red on top and blue on the bottom, whereas the
  outer ring (80 px) reverses polarity (blue on top, red on the bottom),
  reflecting the opposite signs of :math:`b_1` in the two shells.
- **Panel 6 (normalized odd coefficients).** Plotting :math:`b_1(r)` and
  :math:`b_3(r)` against reconstructed speed radius :math:`r` recovers
  :math:`(b_1, b_3) \approx (+0.120, -0.050)` near 45 px and
  :math:`(-0.080, +0.070)` near 80 px. Regions where :math:`H_0(r)`
  falls below 5% of its peak are masked so division by near-zero signal
  does not obscure the physical peaks.

Uncertainty for paired helicity exposures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Drawing independent Poisson counts for the :math:`h = +1` and
:math:`h = -1` exposures, let :math:`D = H_0^{(+)} + H_0^{(-)}` and let
:math:`C^{(s)}` denote ``harmonics_cov`` at radius :math:`r` for helicity
:math:`s \in \{+1, -1\}`. First-order propagation gives

.. math::

   \sigma^2(b_\ell) \simeq \frac{1}{D^2}
   \sum_{s=\pm 1}\left(C^{(s)}_{\ell\ell}
   + b_\ell^2 C^{(s)}_{00} - 2s\, b_\ell C^{(s)}_{\ell 0}\right).

.. figure:: ../figures/pecd-errors.svg
   :alt: Counting uncertainty in b1 and b3 for paired helicity exposures.
   :width: 100%

   Zoomed views spanning :math:`\pm 8\,\mathrm{px}` around the 45 px and
   80 px shell centers. Markers show one paired noisy inversion with
   :math:`\pm 1\sigma` error bars, dashed curves show the analytic
   values, and gray lines mark zero. Each row shares a vertical scale so
   the sign reversal between inner and outer shells is immediately clear.

At :math:`r = 45\,\mathrm{px}`, this realization gives
:math:`b_1 = 0.119 \pm 0.004` and :math:`b_3 = -0.055 \pm 0.005`. The
cross term retains the within-fit covariance between odd and isotropic
harmonics; if both exposures share a common background frame, account for
the resulting cross-exposure covariance separately.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-paired-error
   :end-before: # end-paired-error

Normalization for unequal exposures and LPECD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In real experiments, left- and right-handed exposures rarely accumulate
identical total counts. :py:func:`pypbasex.tools.pecd.paired_process`
divides each independent detector image by its full-detector total
:math:`N_L` or :math:`N_R` before inverting their half-sum and
half-difference, yielding the normalized odd coefficients and linear PECD
(LPECD) combination:

.. math::

   \beta_\ell = \frac{H_\ell^L / N_L - H_\ell^R / N_R}{H_0^L / N_L + H_0^R / N_R}, \qquad
   \mathrm{LPECD}_{1,3} = 2\beta_1 - \frac{1}{2}\beta_3.

For equal total counts these ratios coincide with the unnormalized
definition, and swapping left and right inputs reverses the sign of every
odd component. Denoting normalized pixels by :math:`p`, total counts by
:math:`N`, and normalized harmonic covariances by :math:`C`, first-order
propagation includes both total-count fluctuations and the
cross-covariance between half-sum :math:`A` and half-difference :math:`D`:

.. math::

   C_p = \frac{\operatorname{diag}(p) - p p^\mathsf{T}}{N}, \qquad
   C_{AD} = \frac{C_L - C_R}{4}.

Practical checks for experimental data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Archive raw acquisition images and paired time blocks for both
  helicities, and determine a common center from a calibration reference
  or a justified helicity sum; centering each helicity separately by its
  intensity centroid can cancel genuine odd moments.
- Keep upper and lower hemispheres separate and include odd Legendre
  orders in the model.
- Check even-order angular patterns, detector acceptance, polarization
  purity, and background stability, comparing against achiral or racemic
  references when available; swapping helicity labels verifies sign
  conventions but does not independently establish chirality.
- When possible, estimate experimental uncertainties by resampling paired
  acquisition blocks, because interpolated polar samples are correlated.
- Before assigning opposite signs to overlapping spectral bands, test for
  crosstalk between integration windows with synthetic odd-symmetric
  shells.

.. _example-spectra:

Kinetic energy spectrum and paired PECD workflow
------------------------------------------------

This example ties together polar angular QR compression
(``compressed=True``), unequal-exposure PECD pairing
(``paired_process``), and zero-offset kinetic-energy conversion
(``energy_spectrum``) in one concise pipeline.

On a 25 × 25 detector, we synthesize a single shell centered at
:math:`r = 6\,\mathrm{px}` with a 2:1 exposure ratio between LCP and RCP
and draw independent Poisson counts for each helicity. After inverting
both frames and computing separate uncertainty reports, we pass them to
``paired_process()`` to recover :math:`b_1`, :math:`b_3`, and
:math:`\mathrm{LPECD}_{1,3}` (analytic value :math:`0.44`; this
realization yields :math:`0.4384 \pm 0.0056`).

Next, we convert the radial yield to kinetic energy using
:math:`k = 0.01\,\mathrm{eV/px}^2`, placing the 6 px shell at
:math:`E = 0.36\,\mathrm{eV}`, and inspect all three normalization modes
(``None``, ``"area"``, and ``"minmax"``). On a unit radial grid, the
trapezoidal integral of the unnormalized energy spectrum :math:`T_E[S]`
relates to the radial yield trapezoid :math:`T_r[Y]` through the exact
endpoint identity

.. math::

   T_E[S] + \frac{k}{2} S(E_{\max}) = T_r[Y].

Always inspect :math:`H_0` and its uncertainty before interpreting
anisotropy ratios where the isotropic signal is weak.

.. literalinclude:: ../examples/spectra.py
   :language: python

.. _matrix-walkthrough:

Numerical walkthrough: from detector pixels to matrices and curves
------------------------------------------------------------------

To see what happens *inside* pBasex without treating the solver as a
black box, this walkthrough traces a single subpixel sample on a
199 × 199 detector step by step: from four neighboring pixels, into a
polar sampling matrix, into one row of the design matrix :math:`\mathcal{G}`,
through the economy SVD solve, and back out to reconstructed slices and
full-detector residuals.

Step 1: Define a two-shell test distribution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Using the coordinate convention from :doc:`principle`, pixel :math:`(a, b)`
maps to :math:`x = b - 99` and :math:`y = 99 - a`. With
:math:`r = \sqrt{x^2 + y^2 + w^2}` and :math:`u = y / r`, define two
radial shells at 45 and 80 px:

.. math::

   A(r) = \exp\!\left[-((r - 45) / 7.5)^2\right], \qquad
   B(r) = 0.8 \exp\!\left[-((r - 80) / 10)^2\right].

Combine them into reference radial harmonics :math:`H_0 = A + B`,
:math:`H_2 = 0.30A - 0.15B`, and

.. math::

   H_1^{(h)} = h(0.20A - 0.14B), \qquad H_3^{(h)} = h(-0.06A + 0.10B),

where :math:`h = 0` gives an ordinary symmetric VMI distribution and
:math:`h = \pm 1` gives a paired PECD distribution. Reflecting :math:`x`
leaves every term in :math:`F_h = \sum_\ell H_\ell^{(h)} P_\ell(u)`
unchanged, whereas reflecting :math:`y` reverses only the odd terms.
Integrating :math:`F_h` along the line of sight :math:`w` over
:math:`[-180, 180]\,\mathrm{px}` with 192 Gauss–Legendre nodes produces
the input detector images.

Step 2: Sample one subpixel point and unwrap the detector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Choose 50 detector radii from 0 to 98 px (step 2 px) and 41 angles from
:math:`0^\circ` to :math:`180^\circ` (step :math:`4.5^\circ`), inclusive.
Let us trace one specific grid point, index :math:`(j, i) = (12, 22)`,
which corresponds to polar angle :math:`\theta_{12} = 54^\circ` and
detector radius :math:`\rho_{22} = 44\,\mathrm{px}`:

1. **Convert polar coordinates to pixel indices.** On the right half of
   the detector,

   .. math::

      x = \rho_i \sin\theta_j = 35.5967, \qquad
      y = \rho_i \cos\theta_j = 25.8626, \qquad
      (a, b) = (99 - y,\ 99 + x) = (73.1374,\ 134.5967).

2. **Interpolate the four enclosing pixels.** In the ordinary VMI image,
   the :math:`2 \times 2` neighborhood at rows 73–74 and columns 134–135
   holds

   .. math::

      \begin{bmatrix} 89.18721 & 86.81011 \\ 89.96084 & 88.08016 \end{bmatrix}.

   To keep this hand calculation transparent, we use bilinear
   interpolation (pypBasex itself uses cubic spline interpolation in its
   polar sampler). With fractional offsets :math:`f = a - 73 = 0.1374`
   and :math:`g = b - 134 = 0.5967`, weighting the four entries by
   :math:`(1 - f)(1 - g)`, :math:`(1 - f)g`, :math:`f(1 - g)`, and
   :math:`fg` yields the right-side sample.
3. **Average with the horizontal mirror.** The left-side mirror at
   :math:`(73.1374,\ 63.4033)` has the same value in this symmetric
   image, so their mean gives :math:`S_{12,22} = 87.91573`.
4. **Flatten into the measurement vector.** Sweeping over all 41 angles
   and 50 radii forms :math:`S \in \mathbb{R}^{41 \times 50}`. Flattening
   in row-major order assigns flat index :math:`q = 50j + i`, placing
   :math:`S_{12,22}` at entry :math:`p_{622}`. Meanwhile, the lower-half
   ray at :math:`126^\circ` occupies row :math:`j = 28`—completely
   separate from row 12 (:math:`54^\circ`), so odd PECD signals remain
   intact.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-sample
   :end-before: # end-sample

.. figure:: ../figures/matrix-sampling.svg
   :alt: Detector pixels mapped to a sample array and four radial curves for ordinary VMI and PECD.

   Top row **(a–c)**: ordinary VMI signal on an unsigned color scale.
   Bottom row **(d–f)**: signed PECD half-difference on a diverging
   red–blue scale. Matching colors connect each detector ray to its
   corresponding horizontal row in the sample array and 1D radial curve.

**How to read this visualization:**

- **Panels (a) and (d)** show the 199 × 199 detector arrays directly in
  pixel index coordinates (``Row`` increasing downward, ``Column``
  increasing rightward), just as ``imshow`` plots a NumPy matrix by
  default. Four colored dotted rays leave the center pixel ``(99, 99)``
  at :math:`0^\circ`, :math:`54^\circ`, :math:`126^\circ`, and
  :math:`180^\circ`.
- **Panels (b) and (e)** display the resulting :math:`41 \times 50`
  sample matrix :math:`S` as an ``imshow`` map with radius index
  :math:`i` (0–49) across the horizontal axis and angle index :math:`j`
  (0–40) down the vertical axis. Every horizontal line in **(b)** or
  **(e)** is one radial profile from the detector; in **(e)**, red in the
  upper half (:math:`j < 20`) mirrors blue in the lower half
  (:math:`j > 20`).
- **Panels (c) and (f)** plot the four colored rows as one-dimensional
  curves against detector radius :math:`\rho`.

Step 3: Build and visualize the design matrix column by column
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Place 20 radial Gaussian centers at :math:`R_k = 5k\,\mathrm{px}`
(:math:`k = 0, \ldots, 19`) with
:math:`G_k(r) = \exp[-((r - R_k) / 7)^2]` (corresponding to
``fwhm`` :math:`\simeq 2\sqrt{\ln 2}\,(7\,\mathrm{px}) \simeq 11.66\,\mathrm{px}`).
Project each basis function :math:`G_k(r)P_\ell(u)` onto the 199 × 199
detector grid with 128 Gauss–Legendre nodes :math:`w = 180 t_n` and
weights :math:`\omega_n`, then apply the exact same sampling and
left–right averaging operator :math:`S` used on the image:

.. math::

   B_{ab,m} = 180 \sum_n \omega_n G_k(r_{ab}(180 t_n))
       P_\ell(y_a / r_{ab}(180 t_n)), \qquad m = Lk + a_\ell,

.. math::

   \mathcal{G}_{:,m} = \operatorname{vec}_C(S B_{:,:,m}), \qquad
   p = \operatorname{vec}_C(S I).

Applying the identical operator :math:`S` to both :math:`I` and every
projected basis image guarantees that interpolation acts consistently on
both sides of the linear system. Here :math:`L` is the number of
selected orders and :math:`a_\ell` is the index of :math:`\ell` in the
order list. Selecting :math:`[0, 2]` builds a
:math:`\mathcal{G}_{2050 \times 40}` matrix for ordinary VMI, whereas
:math:`[0, 1, 2, 3]` builds :math:`\mathcal{G}_{2050 \times 80}`, shared
by both PECD images. At sample :math:`q = 622`, the projected
:math:`(R_k, \ell) = (45, 0)` basis evaluates to 50.87515, sitting at
entry :math:`(622, 18)` in the ordinary matrix and :math:`(622, 36)` in
the paired matrix.

.. figure:: ../figures/matrix-operators.svg
   :alt: Projected basis columns, full paired design matrix, normal matrix, and normalized singular spectra.

   **(1–3)** Three individual columns of :math:`\mathcal{G}` reshaped
   back into :math:`41 \times 50` angle-by-radius images for shell center
   :math:`k = 9` (:math:`R_9 = 45\,\mathrm{px}`) and orders
   :math:`\ell = 0, 1, 2`; **(4)** the complete :math:`2050 \times 80`
   paired design matrix :math:`\mathcal{G}`; **(5)** its
   :math:`80 \times 80` normal matrix :math:`\mathcal{G}^\mathsf{T}\mathcal{G}`;
   **(6)** normalized singular-value spectra :math:`\sigma_i / \sigma_0`,
   with the dotted line marking the cutoff :math:`10^{-8}`.

**How to read the matrix visualizations:**

- **Panels (1)–(3) (what one matrix column looks like).** Each column of
  :math:`\mathcal{G}` is simply a flattened :math:`41 \times 50` polar
  projection of one basis function. Reshaping column :math:`k = 9`
  (:math:`R_9 = 45\,\mathrm{px}`) back to :math:`(j, i)` reveals a bright
  vertical rim near :math:`i \approx 22` (:math:`\rho \approx 44\,\mathrm{px}`)
  together with a broad interior tail for :math:`i < 22` caused by
  line-of-sight integration. For :math:`\ell = 0`, intensity is uniform
  across all angles; for :math:`\ell = 1` (plotted on a diverging red–blue
  scale), the sign flips cleanly across the horizontal equator
  (:math:`j = 20`); for :math:`\ell = 2`, bright bands appear at the
  poles (:math:`j = 0, 40`) and a negative dip appears near the equator.
- **Panel (4) (the full design matrix :math:`\mathcal{G}`).** Stacking
  all 80 flattened columns side by side forms a tall striped block
  structure: moving vertically scans through angles :math:`j` and radii
  :math:`i`, while moving horizontally steps through radial centers
  :math:`k = 0 \ldots 19` with four Legendre columns per center.
- **Panel (5) (the normal matrix :math:`\mathcal{G}^\mathsf{T}\mathcal{G}`).**
  The bright band along the main diagonal shows strong overlap between
  adjacent Gaussian basis functions; off-diagonal ripples reflect the
  line-of-sight coupling between outer and inner shells.
- **Panel (6) (singular-value spectrum).** The gradual exponential decay
  of :math:`\sigma_i / \sigma_0` illustrates the smooth conditioning of
  the inverse Abel problem and shows which modes lie above the truncation
  threshold.

Step 4: Solve the least-squares system by economy SVD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With unit weights, fitting minimizes :math:`\|\mathcal{G}c - p\|_2^2`.
Forming and inverting the normal matrix
:math:`N = \mathcal{G}^\mathsf{T}\mathcal{G}` directly squares the
condition number: for the full-rank ordinary matrix here, the 2-norm
condition number jumps from roughly 2,062 for :math:`\mathcal{G}` to
4.25 million for :math:`N`. With nonuniform residual multipliers
:math:`W`, replace :math:`\mathcal{G}` and :math:`p` by
:math:`W\mathcal{G}` and :math:`Wp` before factorization.

Instead, compute the economy SVD :math:`\mathcal{G} = U\Sigma V^\mathsf{T}`.
For :math:`n = 40` or :math:`80`, the factors have shapes
:math:`U_{2050 \times n}`, :math:`\Sigma_{n \times n}`, and
:math:`V^\mathsf{T}_{n \times n}`. Projecting the data via
:math:`U^\mathsf{T}p`, dividing retained entries by their singular values
(zeroing truncated modes), and multiplying by :math:`V` yields
:math:`\hat{c} = \mathcal{G}^+ p` with pseudoinverse
:math:`\mathcal{G}^+ = V\Sigma^+ U^\mathsf{T}`.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-solve
   :end-before: # end-solve

At a relative cutoff of :math:`10^{-8}`, all 40 and 80 singular modes are
retained. Raising the cutoff to :math:`0.01` reduces the retained ranks
to 27 and 52 and increases the relative sample residuals from about
0.0036% to 0.280% (ordinary VMI) and 0.292% (:math:`h = +1`); on noisy
experimental data, discarding weak modes trades a slightly larger fitting
residual for substantially lower noise amplification. In the untruncated
ordinary fit, our traced entry :math:`q = 622` evaluates to
:math:`\hat{p}_{622} = 87.91959` with residual
:math:`e_{622} = -0.00385`, and the normal-equation orthogonality
condition :math:`\mathcal{G}^\mathsf{T}e = 0` holds to numerical
precision.

Step 5: Inspect reconstructed slices, coefficients, and residuals
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reshaping :math:`\hat{c}` to :math:`C_{20 \times L}` and evaluating
:math:`D_{ik} = G_k(r_i)` on 199 radii from 0 to 99 px gives
:math:`(DC)_{i, a_\ell} = H_\ell(r_i)`, yielding the reconstructed
three-dimensional density and radial yield:

.. math::

   \hat{F}(r, u) = \sum_\ell H_\ell(r) P_\ell(u), \qquad
   \frac{\mathrm{d}N}{\mathrm{d}r} = 4\pi r^2 H_0(r).

Setting :math:`w = 0` produces the central slice, while integrating
:math:`\hat{F}` along :math:`w` predicts the full 199 × 199 detector
image for pixel-by-pixel residual checks in the original signal units.
For ordinary VMI, the relative sample residual is 0.0036%, the
full-detector residual is 0.0049%, and the relative error in
:math:`H_0(r)` across the 199 radii is 0.033%.

.. figure:: ../figures/matrix-vmi.svg
   :alt: Ordinary VMI sampled and fitted maps, residuals, central slices, coefficient matrix, and radial spectra.

   Ordinary VMI diagnostic grid. **Top row (a–c)**: sampled polar array,
   fitted polar array, and sampling-grid residual (% of peak, fixed
   :math:`\pm 0.05\%`). **Middle row (d–f)**: true central slice,
   recovered central slice, and full-detector residual (% of peak,
   :math:`\pm 0.05\%`) in pixel ``(Row, Column)`` coordinates.
   **Bottom row (g–i)**: fitted coefficient matrix :math:`C`, radial
   harmonics :math:`H_0, H_2`, and radial yield (solid recovered, dashed
   reference).

Look especially at **panel (g)** (the coefficient matrix ``imshow``):
rows index the 20 Gaussian radial centers :math:`k = 0 \ldots 19`
(:math:`R_k = 5k\,\mathrm{px}`) and columns index the fitted Legendre
orders. Bright spots concentrate cleanly around :math:`k = 9` (45 px) and
:math:`k = 16` (80 px), giving a direct visual check of which radial
basis functions carry the reconstructed signal. Compare **panel (c)**
(residual on the fitted polar grid) against **panel (f)** (residual
across every pixel of the 199 × 199 detector) to confirm that no
artifacts hide between sampled rays.

For the PECD pair, linearity ensures
:math:`\mathcal{G}^+(p_+ - p_-)/2 = (\hat{c}_+ - \hat{c}_-)/2`.
Normalizing by
:math:`b_\ell = (H_\ell^{(+)} - H_\ell^{(-)}) / (H_0^{(+)} + H_0^{(-)})`
recovers :math:`(b_1, b_3) = (+0.2000, -0.0600)` at 45 px and
:math:`(-0.1400, +0.1000)` at 80 px, matching the reference in both sign
and magnitude.

.. figure:: ../figures/matrix-pecd.svg
   :alt: Signed PECD maps, residuals, odd slices, coefficient matrix, radial harmonics, and normalized ratios.

   PECD diagnostic grid. Panels **(a–h)** display half-differences on
   diverging red–blue color scales; **(g)** shows the fitted odd and even
   coefficients by center index :math:`k`; **(i)** shows the normalized
   odd coefficients :math:`b_1` and :math:`b_3` (solid recovered, dashed
   reference, masked below 5% of peak isotropic mean).

Finally, compare the input detector images against their full-detector
reprojections side by side:

.. figure:: ../figures/matrix-projection.svg
   :alt: 199-by-199 input, reprojected, and residual images for ordinary VMI and the PECD half-difference.

   Top row: ordinary VMI (unsigned color scale). Bottom row: PECD
   half-difference (diverging red–blue scale). Input and reprojection
   share an identical color scale in each row; the right-hand residual
   panels use a fixed diverging range of :math:`\pm 0.05\%` of each row's
   peak magnitude.

Across the entire 199 × 199 detector, the relative L2 reprojection error
is **0.0049%** for ordinary VMI and **0.0069%** for the PECD
half-difference (normalized by the signed half-difference norm). Varying
the number of sampled angles from 11 to 161 while holding all other
settings fixed leaves both errors virtually unchanged, confirming that
detector pixel resolution—not angular interpolation density—sets the
information limit.
