Apply it to your own detector
=============================

The following example assumes a calibrated center, axis and useful radial
range. Replace the file and geometry values with those from your detector.

.. code-block:: python

   import numpy as np
   from pypbasex import PBasex, PBasexBasis

   image = np.load("detector.npy", allow_pickle=False)
   basis = PBasexBasis(
       image.shape, origin=(40.0, 40.0), rmax=39,
       legendre_orders=[0, 2], sampling="polar",
   ).prepare(n_jobs=1)

   model = basis.factorize(radial_center_range=(0, 38), fit_radius=(0, 39))
   model.save("artifacts/vmi-model")
   model = PBasex.load("artifacts/vmi-model")
   result = model.transform(image, reconstruct=True)
   fitted_detector = model.project(result)
   radial_yield = result.intensity

- ``prepare()`` makes the projected basis. ``factorize()`` chooses a
  mask/weights and basis subset and makes reusable SVD factors. Use the
  same model for all inputs with compatible geometry and preprocessing.
  ``PBasexBasis.save/load`` and ``PBasex.save/load`` use directory
  artifacts; use distinct destinations and retain acquisition metadata
  separately. Models support ``compression="compressed"`` at save time.
- ``radial_center_range`` selects **basis columns** by their center
  coordinates; ``fit_radius`` selects **detector rows** by radius. Neither
  is a direct energy-window filter. ``weights`` are full sampling-grid
  residual multipliers, not counts; estimate them appropriately and keep
  a common model for paired data.
- ``rcond`` in ``transform()`` sets a relative SVD cutoff. Even at
  zero the dtype-dependent numerical floor remains. Changing dtype also
  changes that floor. Start in float64, inspect residuals and recovery
  on known data, and check stability against rank cutoff, radial spacing
  and order selection. Large fits materialize dense SVD arrays even
  though the prepared basis is sparse. Start with a small crop and reuse
  the factors. ``n_jobs`` applies to preparation and direct projection;
  it is not a ``transform()`` option.
- ``fitted_input`` is the fitted array on the native solver grid.
  ``model.project(result)`` evaluates the fitted forward detector image
  for comparison with the input. ``sliced`` is the inverse Cartesian
  central slice, not the original image and not another projection.
  ``reconstruct=False`` skips it, but still returns ``fitted_input``
  and radial outputs.
- ``coefficients`` is indexed by Legendre order **position** then
  basis-center position; ``harmonics`` uses order position then
  radius. Use ``result.legendre_orders`` and ``result.beta_orders``
  rather than assuming an order number is a row index. If order 0 was
  fitted, ``intensity`` is :math:`4\pi r^2H_0(r)` and ``beta`` contains
  :math:`H_\ell/H_0` for nonzero orders; otherwise both are ``None``.
  A finite ratio near zero intensity is not inherently reliable.

pypBasex returns radii in pixels, not electron kinetic energy. With an
independent calibration :math:`E=a r^2+b`, transform the horizontal
axis accordingly. To report counts per unit energy, transform radial
bin **edges** and divide the corresponding bin yields by the resulting
energy widths (or apply :math:`\mathrm{d}r/\mathrm{d}E` away from the
origin). Merely relabeling the horizontal axis does not turn
:math:`\mathrm{d}N/\mathrm{d}r` into :math:`\mathrm{d}N/\mathrm{d}E`.
