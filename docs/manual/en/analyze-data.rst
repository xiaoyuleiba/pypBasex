Analyzing detector images
=========================

The example below assumes a calibrated image center, vertical symmetry
axis, and usable radial acceptance. Replace the file path and geometry
parameters with values matching your detector.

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
   fitted_detector = model.project_cartesian(result)
   preview = model.project_cartesian(result, use_fitting=True, n_jobs=2)
   radial_yield = result.intensity

Key parameters and workflow considerations
------------------------------------------

- **Basis preparation, factorization, and reuse.**
  Call ``prepare()`` to compute the projected basis and ``factorize()`` to
  build reusable SVD factors for the chosen order subset, radial mask, and
  optional residual weights. Reuse one factorized model across all images
  sharing the same geometry and preprocessing. Both ``save()`` methods
  write atomically into a new directory under an existing parent and never
  overwrite existing destinations; use ``load()`` to restore saved
  artifacts, and archive acquisition metadata separately. Saved models
  also accept ``compression="compressed"``.
- **Subset selection and residual weights.**
  ``radial_center_range`` filters **basis columns** by their center
  radius, whereas ``fit_radius`` filters **detector sampling rows** by
  radius; neither acts directly as an energy window. The ``weights`` array
  specifies residual multipliers on the full native sampling grid (not raw
  counts). Always use a common model and weighting across paired datasets.
- **Regularization, precision, and performance.**
  ``transform()`` accepts ``rcond`` as a relative singular-value cutoff;
  even when set to zero, a ``float64`` machine-precision rank floor
  remains. All core computations execute in ``float64``. Although the
  prepared basis is stored in sparse format, factorization allocates dense
  SVD arrays; for polar grids, calling ``prepare(compressed=True)`` on
  initial preparation enables angular QR compression to reduce the
  factorization size (see :ref:`opt-polar-qr`). Validate residuals and
  sensitivity to ``rcond``, ``radial_step``, and ``legendre_orders`` on a
  smaller crop first. Parallel execution via ``n_jobs`` applies to
  ``prepare()`` and ``project_cartesian()``.
- **Uncertainty propagation and repeated scans.**
  Pass ``variance=True`` for independent raw Poisson counts to populate
  ``result.uncertainty`` with pointwise standard deviations, same-radius
  covariances, and cross-radius linear error propagation. Single-frame
  analyses can use the default streaming mode; for repeated scans sharing
  one model, pass a per-call memory budget via ``variance_cache_bytes``
  (see :doc:`uncertainty`).
- **Outputs and forward-projection checks.**
  ``result.fitted_input`` holds the fitted signal on the native solver
  grid, while ``model.project_cartesian(result)`` evaluates the forward
  projection across the full Cartesian detector for pixel-by-pixel
  comparison with the input image. Polar models use direct line-of-sight
  integration by default and accept ``use_fitting=True`` for a fast
  spline-interpolated preview. ``result.sliced`` and
  ``result.sliced_polar`` contain the Cartesian and polar central slices;
  pass ``reconstruct=False`` to skip slice reconstruction while retaining
  ``fitted_input`` and all radial profiles. Pass ``output="spectra"`` to
  defer image attributes until first access.
- **Array indexing and radial observables.**
  ``coefficients`` has shape ``(n_orders, n_centers)`` and ``harmonics``
  has shape ``(n_orders, rmax + 1)``, indexed along axis 0 by position in
  ``legendre_orders`` rather than by the Legendre degree integer itself.
  Look up row indices via ``result.legendre_orders`` and
  ``result.beta_orders``. When order 0 is included, ``intensity`` equals
  :math:`4\pi r^2 H_0(r)` and ``beta`` stores :math:`H_\ell / H_0` for
  every nonzero order; otherwise both are ``None``. Interpret anisotropy
  ratios cautiously where intensity approaches zero.

Converting radius to kinetic energy
-----------------------------------

pypBasex reports radii in pixels rather than kinetic energy. Given an
independent calibration :math:`E = a r^2 + b`, convert the horizontal axis
accordingly. To report counts per unit energy, map the radial bin
**edges** to energy and divide each bin yield by its energy width (or
multiply by the Jacobian :math:`\mathrm{d}r / \mathrm{d}E` away from the
origin); merely relabeling the horizontal axis does not convert
:math:`\mathrm{d}N / \mathrm{d}r` into :math:`\mathrm{d}N / \mathrm{d}E`.

When the calibration has zero offset (:math:`E = k r^2`),
:py:func:`pypbasex.tools.energy_spectrum` evaluates the energy spectral
density directly:

.. math::

   E = k r^2, \qquad Y(r) = 4\pi r^2 H_0(r), \qquad
   S(E) = \frac{Y(r)}{2 k r} = \frac{2\pi r H_0(r)}{k}.

When standard deviations are requested (``variance=True``), the
calibration constant :math:`k` and any optional normalization factors are
treated as exact constants.

Selecting an interface by task
------------------------------

- **Standard full inversion**: ``model.transform(image)``
- **Polar angular QR compression**: ``basis.prepare(compressed=True)``
- **Radial spectra without central slices**: ``model.transform(image, output="spectra", reconstruct=False)``
- **Independent raw Poisson uncertainty**: ``model.transform(image, variance=True)``
- **Repeated Poisson scans with kernel cache**: ``model.transform(image, variance=True, variance_cache_bytes=...)``
- **Signed images or external variances**: ``result.adjoint(weights)`` (see :doc:`uncertainty`)
- **Full-detector projection and preview**: ``model.project_cartesian(result)`` or ``use_fitting=True``
- **Direct integration at fractional Cartesian reflections**: ``model.project(result)``
- **Zero-offset kinetic energy spectrum**: ``tools.energy_spectrum(result, k)``
- **Single-exposure LPECD combination**: ``tools.pecd.lpecd(result)``
- **Paired independent-exposure PECD analysis**: ``tools.pecd.paired_process(left, right)``

See :doc:`uncertainty` for analytical uncertainty propagation and exact
numerical optimizations, and :doc:`api-tools` for the complete analysis
helper reference.
