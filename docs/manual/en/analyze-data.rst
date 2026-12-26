Analyzing detector images
=========================

The workflow below assumes a calibrated image center, vertical symmetry
axis, and usable radial acceptance. Replace the file path and geometric
parameters with values matching your experiment.

.. code-block:: python

   from pathlib import Path

   import numpy as np
   from pypbasex import PBasex, PBasexBasis

   image = np.load("detector.npy", allow_pickle=False)
   basis = PBasexBasis(
       image.shape,
       origin=(40.0, 40.0),
       rmax=39,
       legendre_orders=[0, 2],
       sampling="polar",
   ).prepare(n_jobs=1)

   model = basis.factorize(radial_center_range=(0, 38), fit_radius=(0, 39))
   Path("artifacts").mkdir(exist_ok=True)
   model.save("artifacts/vmi-model")
   model = PBasex.load("artifacts/vmi-model")

   result = model.transform(image)
   fitted_detector = model.project(result)
   preview = model.project(result, use_fitting=True, n_jobs=2)
   radial_yield = result.intensity

Key parameters and workflow considerations
------------------------------------------

- **Basis preparation, factorization, and reuse.**
  Call ``prepare()`` to compute the projected basis and ``factorize()`` to
  build reusable SVD factors for the chosen Legendre-order subset, radial
  mask, and optional residual weights. On supported polar grids,
  ``prepare()`` automatically applies angular QR compression to reduce the
  factorization size (see :ref:`opt-polar-qr`). Reuse a single factorized
  model across all images sharing the same detector geometry and
  preprocessing. Both ``save()`` methods write into a new directory without
  overwriting existing destinations, and ``load()`` restores them for later
  analysis; ``PBasex.save()`` also supports ``compression="compressed"``.
- **Subset selection and residual weights.**
  ``radial_center_range`` restricts **basis columns** by Gaussian center
  radius, whereas ``fit_radius`` restricts **detector sampling rows** by
  projected radius; neither acts directly as a kinetic-energy window.
  ``weights`` supplies nonnegative residual multipliers on the full native
  sampling grid. Apply the same model and weighting to every dataset in a
  paired comparison.
- **Regularization and parallel execution.**
  In ``transform()``, ``rcond`` sets the relative singular-value cutoff
  for truncating noise-amplifying modes. All core calculations execute in
  ``float64``. Check residuals and parameter sensitivity to ``rcond``,
  ``radial_step``, and ``legendre_orders`` on representative frames before
  batch processing. Parallel execution via ``n_jobs`` is available for
  ``prepare()`` and ``project()``.
- **On-demand outputs and forward projection.**
  ``transform()`` solves for the basis coefficients and evaluates radial
  profiles and central slices on first access. To inspect how well the
  reconstructed distribution reproduces the measured image, call
  ``model.project(result)`` on the Cartesian detector grid
  (``mode="cartesian"``, default) or on a polar angle-by-radius grid
  (``mode="polared"``, using 180 angles for Cartesian models). Direct
  projection of the fitted basis is the default and should be used for
  quantitative residuals; ``use_fitting=True`` resamples the native fit
  (radial cubic splines from polar data, or bilinear interpolation from
  Cartesian data to polar coordinates) for faster visual inspection.
- **Analytical uncertainty propagation.**
  For independent raw Poisson counts, call ``u = result.compute_uncertainty()``
  while the parent ``model`` remains alive. Propagation returns a separate
  :py:class:`~pypbasex.uncertainty.Uncertainty` report containing pointwise
  standard deviations, same-radius covariances, and cross-radius linear
  variance queries (see :doc:`uncertainty`).
- **Array indexing and radial observables.**
  ``coefficients`` has shape ``(n_orders, n_centers)`` and ``harmonics``
  has shape ``(n_orders, rmax + 1)``. Along axis 0, both arrays are indexed
  by position in ``legendre_orders`` rather than by the Legendre degree
  itself; use ``result.legendre_orders`` and ``result.beta_orders`` to
  locate specific orders. When order 0 is included, ``intensity`` equals
  :math:`4\pi r^2 H_0(r)` and ``beta`` stores :math:`H_\ell / H_0` (with
  order 0 fixed at 1); if order 0 is omitted, accessing either raises
  ``ValueError``. Interpret anisotropy ratios cautiously where intensity
  approaches zero.

Converting radius to kinetic energy
-----------------------------------

pypBasex reports radial observables in pixels rather than kinetic energy.
Given an independent calibration :math:`E = a r^2 + b`, map the horizontal
axis accordingly. To express counts per unit energy, transform the radial
bin **edges** to energy and divide each bin yield by its energy width (or
multiply by the Jacobian :math:`\mathrm{d}r / \mathrm{d}E` away from the
origin); relabeling the horizontal axis alone does not convert
:math:`\mathrm{d}N / \mathrm{d}r` into :math:`\mathrm{d}N / \mathrm{d}E`.

When the calibration has zero offset (:math:`E = k r^2`),
:py:func:`pypbasex.tools.energy_spectrum` computes the energy spectral
density directly:

.. math::

   E = k r^2, \qquad Y(r) = 4\pi r^2 H_0(r), \qquad
   S(E) = \frac{Y(r)}{2 k r} = \frac{2\pi r H_0(r)}{k}.

When standard deviations are requested via ``uncertainty=u``, the
calibration constant :math:`k` and any normalization factors are treated
as exact constants.

Selecting an interface by task
------------------------------

- **Standard inversion**: ``model.transform(image)``
- **Radial harmonics only**: ``model.transform(image).harmonics``
- **Independent Poisson uncertainty**: ``result.compute_uncertainty()``
- **Signed data or external pixel variances**: ``result.adjoint(weights)`` (see :doc:`uncertainty`)
- **Full-detector forward projection and preview**: ``model.project(result)`` or ``use_fitting=True``
- **Zero-offset kinetic energy spectrum**: ``tools.energy_spectrum(result, k)``
- **Single-exposure LPECD combination**: ``tools.pecd.lpecd(result)``
- **Paired-helicity PECD analysis**: ``tools.pecd.paired_process(left, right)``

See :doc:`uncertainty` for analytical uncertainty propagation and exact
numerical formulations, and :doc:`api-tools` for the analysis helper
reference.
