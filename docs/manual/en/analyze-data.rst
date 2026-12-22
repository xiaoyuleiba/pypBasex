Analyze your own detector image
===============================

The example below assumes a calibrated center, vertical symmetry axis, and
usable radial range. Replace the file path and geometry parameters with the
values for your detector.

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
   result = model.transform(image, reconstruct=True)
   fitted_detector = model.project(result)
   radial_yield = result.intensity

Key workflow choices
--------------------

- **Basis preparation, factorization, and reuse.** Calling ``prepare()``
  computes the projected basis, and ``factorize()`` applies the subset,
  radial mask, and optional weights to build reusable SVD factors. Reuse
  the same model across all images sharing the same geometry and
  preprocessing. The basis and model ``save()`` methods create an artifact
  directory under an existing parent. Use a fresh destination for each save
  or call ``load()`` to reuse an existing artifact. Store acquisition
  metadata separately. Models also accept ``compression="compressed"``
  when saving.
- **Subsets and weights.** ``radial_center_range`` selects **basis
  columns** by their center radius, whereas ``fit_radius`` selects
  **detector sampling rows** by radius; neither acts directly as an
  energy window. The ``weights`` array specifies residual multipliers on
  the full native sampling grid (rather than raw counts). Use a common
  model and weighting for paired datasets.
- **Regularization, precision, and performance.** ``transform()`` accepts
  ``rcond`` to set a relative singular-value cutoff; even when set to zero, a
  machine-precision numerical-rank floor remains. All calculations run in
  ``float64``; inspect residuals and recovery on known inputs, and check
  sensitivity to ``rcond``, ``radial_step``, and ``legendre_orders``.
  Although the prepared basis is sparse, factorization allocates dense SVD
  arrays, so test on a smaller crop first and reuse saved factors. The
  ``n_jobs`` option applies to ``prepare()`` and ``project()`` only.
- **Uncertainty propagation.** Pass ``variance="poisson"`` or an explicit
  per-pixel variance array to ``transform()`` to populate
  ``result.uncertainty`` with pointwise standard deviations, same-radius
  covariances, and linear error propagation for integrated radial bands; see
  :doc:`uncertainty`.
- **Outputs and forward checks.** ``result.fitted_input`` holds the fitted
  signal on the native solver grid, while ``model.project(result)``
  evaluates the fitted forward projection across the full Cartesian
  detector for direct comparison with the input image. ``result.sliced`` is
  the reconstructed Cartesian central slice; pass ``reconstruct=False`` to
  skip computing it while keeping ``fitted_input`` and all radial outputs.
- **Indexing and radial quantities.** ``coefficients`` has shape
  ``(n_orders, n_centers)`` and ``harmonics`` has shape
  ``(n_orders, rmax + 1)``, indexed by position in the order list rather
  than by the Legendre order integer itself. Look up row indices via
  ``result.legendre_orders`` and ``result.beta_orders``. When order 0 is
  included, ``intensity`` equals :math:`4\pi r^2 H_0(r)` and ``beta``
  stores :math:`H_\ell / H_0` for each nonzero order; otherwise both are
  ``None``. Treat anisotropy ratios cautiously where the intensity is close
  to zero.

Converting radius to kinetic energy
-----------------------------------

pypBasex reports radii in pixels rather than electron kinetic energy. Given
an independent calibration :math:`E = a r^2 + b`, convert the horizontal
axis accordingly. To express the spectrum as counts per unit energy,
transform the radial bin **edges** to energy and divide each bin yield by
its energy width (or multiply by :math:`\mathrm{d}r / \mathrm{d}E` away
from the origin). Simply relabeling the horizontal axis does not convert
:math:`\mathrm{d}N / \mathrm{d}r` into :math:`\mathrm{d}N / \mathrm{d}E`.
