Install and prepare an image
============================

Install ``pypbasex`` in a virtual environment with Python 3.10 or newer:

.. code-block:: bash

   python -m pip install pypbasex

Input format and preprocessing
------------------------------

pypBasex accepts a square, two-dimensional array of finite real values
representing detector counts or background-subtracted signal. Retain the
raw acquisition image alongside your preprocessing parameters, including
background subtraction, exposure normalization, cropping, and rotation.
When analyzing paired helicity measurements, apply identical geometry to
both images and normalize using independently measured exposures so that
genuine differences in total yield are not inadvertently removed.

Coordinates and symmetry axis
-----------------------------

The image origin ``(row, column)`` uses zero-based pixel coordinates and
may be fractional. Physical detector coordinates are defined as
:math:`x = \mathrm{column} - c_x` (increasing rightward) and
:math:`y = c_y - \mathrm{row}` (increasing upward), with polar angle
:math:`\theta = 0` along :math:`+y`.

Before inversion, rotate or register the image so that the physical
symmetry axis lies along the vertical :math:`y` axis. For PECD data, record
both the orientation of the light wavevector relative to :math:`+y` and the
helicity convention before assigning signs to the odd-order coefficients.

When ``origin`` is omitted, pypBasex defaults to the geometric center of
the array rather than fitting an impact center. The radial cutoff ``rmax``
is specified in pixels and must fit inside the image around ``origin``.
Always verify the usable detector acceptance on both sides of the symmetry
axis, since a square array can still contain masked or clipped regions.
