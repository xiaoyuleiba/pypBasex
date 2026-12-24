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

   result = model.transform(image)
   fitted_detector = model.project(result)
   preview = model.project(result, use_fitting=True, n_jobs=2)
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
  SVD arrays; on supported polar grids, ``prepare()`` automatically enables angular QR compression to reduce the
  factorization size (see :ref:`opt-polar-qr`). Validate residuals and
  sensitivity to ``rcond``, ``radial_step``, and ``legendre_orders`` on a
  smaller crop first. Parallel execution via ``n_jobs`` applies to
  ``prepare()`` and ``project()``.
- Keep the model alive and call ``u = result.compute_uncertainty()`` on independent Poisson counts. Propagation streams radius batches and returns a separate report.
- Use ``mode="cartesian"`` for detector pixels or ``mode="polared"`` for angles by integer radii (180 angles for Cartesian models). The default evaluates the projected basis. ``use_fitting=True`` resamples the native fit with radial cubic splines from polar data or bilinear interpolation from Cartesian data to polar points. Matching polar grids reuse the same matrix.
- Profiles and slices are computed on first access.
- **Array indexing and radial observables.**
  ``coefficients`` has shape ``(n_orders, n_centers)`` and ``harmonics``
  has shape ``(n_orders, rmax + 1)``, indexed along axis 0 by position in
  ``legendre_orders`` rather than by the Legendre degree integer itself.
  Look up row indices via ``result.legendre_orders`` and
  ``result.beta_orders``. When order 0 is included, ``intensity`` equals
  :math:`4\pi r^2 H_0(r)` and ``beta`` stores :math:`H_\ell / H_0` for
  each order (order zero is fixed at one); otherwise reading either raises ``ValueError``. Interpret anisotropy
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

When standard deviations are requested (``uncertainty=u``), the
calibration constant :math:`k` and any optional normalization factors are
treated as exact constants.

Selecting an interface by task
------------------------------

- **Standard full inversion**: ``model.transform(image)``
- **Polar angular QR compression**: ``basis.prepare()``
- **Radial spectra without central slices**: ``model.transform(image).harmonics``
- **Independent raw Poisson uncertainty**: ``result.compute_uncertainty()``
- **Signed images or external variances**: ``result.adjoint(weights)`` (see :doc:`uncertainty`)
- **Full-detector projection and preview**: ``model.project(result)`` or ``use_fitting=True``
- **Direct integration at fractional Cartesian reflections**: ``model.project(result)``
- **Zero-offset kinetic energy spectrum**: ``tools.energy_spectrum(result, k)``
- **Single-exposure LPECD combination**: ``tools.pecd.lpecd(result)``
- **Paired independent-exposure PECD analysis**: ``tools.pecd.paired_process(left, right)``

See :doc:`uncertainty` for analytical uncertainty propagation and exact
numerical optimizations, and :doc:`api-tools` for the complete analysis
helper reference.
