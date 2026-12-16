Ordinary VMI: image → radial traces → spectrum
===============================================

The 199 × 199 synthetic input has two shells at radial density centers 45 and 80 px
and a :math:`P_2` anisotropy. It is projected independently of the
pypBasex inverse basis, using Gauss–Legendre quadrature. The curves below
are measured on that synthetic detector input, not on the inverse slice.

.. figure:: ../figures/vmi.svg
   :alt: Six panels trace the detector image and four rays through a polar map, fitted curves, a reconstructed slice and radial spectrum.

   **1** detector projection and four sampling rays; **2** sampled polar grid,
   one curve per row; **3** those radial traces (solid) and their fitted
   traces (dashed); **4** fitted polar map; **5** inverse slice; **6** recovered
   radial yield (solid) and independent analytic reference (dashed). Panel 3
   uses detector radius :math:`\rho`; panel 6 uses reconstructed radius
   :math:`r`. A radial trace is not a speed spectrum.

If reflection symmetry between forward and backward is physically
justified, start with ``[0, 2]`` and add further even orders only when
the experiment and residuals warrant it. In this example the radial yield
agrees with the reference at about 0.008% relative L2 error
(:math:`\|s-s_{\rm ref}\|_2/\|s_{\rm ref}\|_2`); this is not an error
estimate for experimental data.

:doc:`Run this workflow and download the script <run-examples>`.
