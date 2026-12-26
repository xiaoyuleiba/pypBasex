Installation and image preparation
==================================

Install ``pypbasex`` in a Python 3.10 or newer environment:

.. code-block:: bash

   python -m pip install pypbasex

Input format and preprocessing
------------------------------

pypBasex expects a square, two-dimensional array of finite real numbers
representing detector counts or background-subtracted signal. Archive the
raw acquisition images alongside all preprocessing settings—background
subtraction, exposure normalization, cropping, and rotation—so that
reconstructions remain traceable. When analyzing paired helicity
measurements, apply identical detector geometry to both images and
normalize by independently measured exposures rather than forcing equal
image sums, unless total-yield normalization is explicitly intended.

Coordinates and symmetry axis
-----------------------------

The image origin ``(row, column)`` uses zero-based pixel indices and may
take fractional values. Physical coordinates on the detector plane are

.. math::

   x = \mathrm{column} - c_x, \qquad y = c_y - \mathrm{row},

so :math:`x` increases rightward, :math:`y` increases upward, and the
polar angle :math:`\theta = 0` points along :math:`+y`.

Before inversion, rotate or register the detector image so that the
physical symmetry axis coincides with the vertical :math:`y` axis. For
PECD measurements, record both the orientation of the light propagation
vector relative to :math:`+y` and the circular-polarization helicity
definition before interpreting the signs of odd-order coefficients.

If ``origin`` is omitted, pypBasex uses the geometric center of the array
and does not fit an impact center automatically. The maximum radius
``rmax`` is specified in pixels and must lie completely within the image
around ``origin``. Verify the usable detector acceptance on both sides of
the symmetry axis before selecting ``rmax``, since masked or clipped
corners can still occur inside a square frame.
