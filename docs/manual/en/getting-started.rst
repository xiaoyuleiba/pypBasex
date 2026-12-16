Install and prepare an image
============================

Use Python 3.10 or later in a virtual environment:

.. code-block:: bash

   python -m pip install pypbasex

The input is a finite, two-dimensional square array of detector counts or
background-corrected signal. Keep the original image and record how you
subtracted background, normalized exposure, cropped and rotated it. For a
pair of helicities use the same geometry and independently determined
exposures. Do not normalize away a physical yield difference without deciding
which quantity you intend to measure.

The package takes the origin as zero-based **(row, column)**, allowing a
fractional pixel. In its physical detector coordinates,
:math:`x=\mathrm{column}-c_x` increases rightward and
:math:`y=c_y-\mathrm{row}` increases upward; :math:`\theta=0` points
along :math:`+y`. Rotate or register the images so the **known symmetry
axis is vertical**. In PECD, define which direction of the light wavevector
is :math:`+y` and record the helicity convention before assigning a sign.
The default center is the geometric center, not an estimated impact center.
The fit radius limit ``rmax`` is in pixels and must fit inside the image
about that center. Inspect the usable support on both sides of the axis;
the fact that an image is square does not guarantee full detector acceptance.
