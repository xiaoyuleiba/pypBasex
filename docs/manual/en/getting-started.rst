Installation and image preparation
==================================

Install ``pypbasex`` in a Python 3.10 or newer virtual environment:

.. code-block:: bash

   python -m pip install pypbasex

Input format and preprocessing
------------------------------

pypBasex accepts a square, two-dimensional array of finite real values
representing raw detector counts or background-subtracted signal. Retain
the raw acquisition images together with all preprocessing parameters,
including background subtraction, exposure normalization, cropping, and
rotation. When analyzing paired helicity measurements, apply identical
geometry to both images and normalize using independently measured
exposures so that genuine differences in total yield are not inadvertently
removed.

Coordinates and symmetry axis
-----------------------------

The image origin ``(row, column)`` is given in zero-based pixel
coordinates and may be fractional. Physical coordinates on the detector
plane are defined as :math:`x = \mathrm{column} - c_x` (increasing
rightward) and :math:`y = c_y - \mathrm{row}` (increasing upward), with
the polar angle :math:`\theta = 0` directed along :math:`+y`.

Before inversion, rotate or register the image so that the physical
symmetry axis aligns with the vertical :math:`y` axis. For PECD
measurements, record both the orientation of the light wavevector relative
to :math:`+y` and the circular-polarization helicity convention before
interpreting the signs of odd-order coefficients.

When ``origin`` is omitted, pypBasex defaults to the geometric center of
the array rather than fitting an impact center. The maximum radius
``rmax`` is specified in pixels and must fit completely inside the image
around ``origin``. Verify the usable detector acceptance on both sides of
the symmetry axis before choosing ``rmax``, as a square array may still
contain masked or clipped regions.
