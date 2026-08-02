# Detector polar resampling library evaluation

Date: 2026-08-02

## Scope

This note evaluates whether the detector resampling stage in
`PBasex.transform()` can be replaced by a higher-level library call when runtime
cost is ignored and numerical accuracy is the only optimization target.

The required native polar grid is

\[
\theta_i = i\pi/n_\theta,\qquad r_j=j,
\]

with source coordinates

\[
\begin{aligned}
\text{row}_{ij} &= o_r-r_j\cos\theta_i,\\
\text{column}^{+}_{ij} &= o_c+r_j\sin\theta_i,\\
\text{column}^{-}_{ij} &= o_c-r_j\sin\theta_i.
\end{aligned}
\]

The solver input is the pointwise symmetric average

\[
p_{ij}=\frac{1}{2}\left[
I(\text{row}_{ij},\text{column}^{+}_{ij})+
I(\text{row}_{ij},\text{column}^{-}_{ij})
\right].
\]

The current implementation constructs these coordinate arrays explicitly and
calls `scipy.ndimage.map_coordinates()` twice with `order=3`, `mode="constant"`,
and `cval=0`, then averages the two arrays. See
[`geometry.py`](../../src/pypbasex/geometry.py) and
[`sampling.py`](../../src/pypbasex/sampling.py).

## Main finding

The current implementation is already a thin, library-backed implementation.
No higher-level polar wrapper provides more interpolation information than the
original Cartesian pixels contain.

Three conclusions follow.

1. `scipy.ndimage.map_coordinates()` remains the most direct precision reference
   because it accepts the exact required coordinate arrays and exposes the spline
   order, boundary mode, prefilter, and output dtype.
2. `skimage.transform.warp_polar()` can reproduce the current result when its
   full-circle grid is configured algebraically and the two required angular rows
   are averaged. It provides no accuracy gain and adds coordinate-layout and
   default-argument risks.
3. `abel.tools.polar.reproject_image_into_polar()` is not a drop-in replacement.
   It uses the same SciPy sampler internally but generates a different radial and
   angular grid. Converting its output back to the solver grid requires another
   interpolation and increases error.

If the continuous pBasex projection is the accuracy target, changing the existing
SciPy call from cubic to quintic interpolation is the only tested library-only
change that improved both benchmark cases. It must remain optional until tests on
sharp and noisy detector data establish acceptable ringing and overshoot.

## Accuracy properties of the current SciPy path

The SciPy API accepts one source-coordinate array per input dimension and evaluates
the input at precisely those coordinates. Orders zero through five are supported.
For orders above one, the default prefilter creates temporary `float64` spline
coefficients. The returned array otherwise follows the requested output dtype or,
when omitted, the input dtype. The documented `constant` boundary mode performs no
interpolation at coordinates outside the array extent.

Sources:

* [SciPy `map_coordinates` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.map_coordinates.html)
* [SciPy ndimage spline interpolation tutorial](https://docs.scipy.org/doc/scipy-1.15.3/tutorial/ndimage.html#interpolation-functions)

`scipy.ndimage.geometric_transform()` uses the same spline order and prefilter
model, but obtains each source coordinate through a callback. It can express the
polar map exactly, although it offers no numerical advantage over precomputed
coordinate arrays.

Source:

* [SciPy `geometric_transform` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.geometric_transform.html)

`scipy.interpolate.RegularGridInterpolator()` also accepts the exact points and
supports linear, cubic, and quintic tensor-product splines. Its cubic and quintic
methods construct an `NdBSpline` through a sparse solver, so they are a different
construction from the ndimage recursive spline prefilter. In the benchmark below,
their errors were essentially the same as the corresponding ndimage orders, with
no consistent improvement.

Source:

* [SciPy `RegularGridInterpolator` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RegularGridInterpolator.html)

## PyAbel `reproject_image_into_polar`

The current PyAbel source performs these operations:

1. It finds the minimum and maximum radius and angle over every Cartesian pixel.
2. It calculates `nr = ceil((r.max() - r.min()) / dr)`.
3. It calculates the angular count from the image dimensions or
   `ceil((theta.max() - theta.min()) / dt)`.
4. It uses `linspace(..., endpoint=False)` for both grids.
5. It converts the resulting full polar grid to Cartesian coordinates.
6. It calls SciPy `map_coordinates(data, coords, output=float)` with SciPy defaults.
7. It optionally multiplies each radial row by its radius when `Jacobian=True`.

The output layout is `(radius, theta)`. Angles are measured clockwise from the
upward direction. The call uses cubic spline interpolation because SciPy's default
order is three, and it forces a floating output through `output=float`.

Source:

* [PyAbel official source for `abel.tools.polar`](https://pyabel.readthedocs.io/en/latest/_modules/abel/tools/polar.html)

The grid construction prevents an exact native-grid replacement:

* `dr=1` determines the number of samples but not an exact one-pixel step. For the
  129 by 129 benchmark, the actual step was 0.9946117362 pixels.
* `dt=pi/n_theta` determines the count but not an exact angular step or phase. In
  the same benchmark, the actual step was 0.01740989327 radians instead of
  `pi/180 = 0.01745329252` radians.
* The radial extent reaches image corners, while pypBasex stops at the configured
  inscribed `rmax`.
* The function returns the full angular domain and does not perform the required
  pointwise left-right average.
* `Jacobian` must remain false because the pBasex design matrix is fitted to
  intensity samples, not samples multiplied by radius.

Calling this function and then interpolating its output onto the pypBasex grid
therefore applies two interpolation stages. Its internal SciPy call is sound, but
the wrapper grid is unsuitable for the solver contract.

## scikit-image

### `transform.warp`

`warp()` accepts a direct coordinate array with shape `(2, output_rows,
output_columns)` and supports interpolation orders zero through five. The direct
coordinate path uses SciPy `ndimage.map_coordinates()`. To preserve the current
semantics it must be called with explicit values equivalent to

```python
order=3
mode="constant"
cval=0.0
clip=False
preserve_range=True
```

The defaults are unsafe for scientific detector data: interpolation defaults to
linear for non-Boolean inputs, output clipping defaults to true, and range
preservation defaults to false.

Sources:

* [scikit-image `warp` documentation](https://scikit-image.org/docs/stable/api/skimage.transform.html#skimage.transform.warp)
* [scikit-image warp implementation](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/transform/_warps.py)

With explicit coordinates and safe arguments, `warp()` matched the current SciPy
results to displayed numerical precision in the benchmark. It is a wrapper around
the same numerical operation, so adding it would not improve accuracy.

### `transform.warp_polar`

For linear polar scaling, `warp_polar()` maps output row `a` and column `j` using

\[
\alpha_a=2\pi a/N_a,\qquad
r_j=jR/N_r,
\]

then evaluates

\[
\text{row}=o_r+r_j\sin\alpha_a,\qquad
\text{column}=o_c+r_j\cos\alpha_a.
\]

The pypBasex native radii are obtained by setting
`radius = output_width = rmax + 1`. A full-circle output height of
`2 * n_theta` gives the required angular step when `n_theta` is even. The positive
and negative pypBasex samples are rows

\[
a_i^+=(i-n_\theta/2)\bmod 2n_\theta,
\qquad
a_i^-=(-i-n_\theta/2)\bmod 2n_\theta.
\]

For arbitrary odd `n_theta`, a height of `4 * n_theta` and every second row keeps
the phase shift integral. The selected rows must still be averaged explicitly.

Source:

* [scikit-image `warp_polar` documentation](https://scikit-image.org/docs/stable/api/skimage.transform.html#skimage.transform.warp_polar)

With this configuration, scikit-image 0.26.0 matched the direct SciPy cubic and
quintic results to displayed numerical precision. This is feasible but more
fragile than the current coordinate arrays because the full-circle orientation,
radius scaling, clipping, and value-range behavior must all be overridden.

## OpenCV

`cv.remap()` accepts separate floating maps for source `x` and `y`, so it can
represent the two exact pypBasex coordinate sets, subject to the precision of the
map dtype. `cv.warpPolar()` generates a full polar grid and internally uses
`remap()`. Its documented scaling is

\[
K_{angle}=N_a/(2\pi),\qquad K_{lin}=N_r/R.
\]

Sources:

* [OpenCV `remap` documentation](https://docs.opencv.org/4.5.1/da/d54/group__imgproc__transform.html#gab75ef31ce5cdfb5c44b6da5f3b908ea4)
* [OpenCV `warpPolar` documentation](https://docs.opencv.org/3.4.3/da/d54/group__imgproc__transform.html)
* [OpenCV 5 interpolation implementation note](https://github.com/opencv/opencv/wiki/OpenCV-5)

OpenCV interpolation is not numerically equivalent to SciPy's prefiltered
B-splines. Bicubic interpolation uses a cubic-convolution kernel, and OpenCV 4
historically used interpolation tables. OpenCV 5 removed the table approximation
for bilinear and bicubic warps, but the interpolation kernel remains different.
`warpPolar()` also has a full-circle layout and no built-in pypBasex symmetry
average.

The OpenCV 5.0.0 benchmark showed materially larger error for `INTER_CUBIC` than
SciPy cubic in both tested profiles. `INTER_LANCZOS4` approached SciPy cubic for
the narrow profile but was over an order of magnitude worse for the broad profile.
It is therefore unsuitable as the precision reference for this project.

## PyTorch

`torch.nn.functional.grid_sample()` accepts an arbitrary normalized coordinate
grid and supports bilinear, nearest, and bicubic modes. Exact pixel-center mapping
requires an explicit normalization and `align_corners=True`. The documented
bicubic kernel is cubic convolution with parameter `alpha=-0.75`, not SciPy's
prefiltered cubic B-spline. It can overshoot and preserves the tensor's numerical
precision constraints.

Source:

* [PyTorch `grid_sample` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html)

The operation can implement the map, but it changes the interpolation model. It is
appropriate for differentiable or accelerator workflows, not as a higher-accuracy
replacement for the present CPU reference.

## JAX

`jax.scipy.ndimage.map_coordinates()` accepts arbitrary coordinates but supports
only nearest-neighbor and linear interpolation. Its `constant` mode follows
SciPy's `grid-constant` semantics rather than SciPy's legacy `constant` semantics.
It cannot reproduce the current cubic sampler and is not a maximum-accuracy
candidate.

Source:

* [JAX `map_coordinates` documentation](https://docs.jax.dev/en/latest/_autosummary/jax.scipy.ndimage.map_coordinates.html)

## CuPy

CuPy 14.1 documents `cupyx.scipy.ndimage.map_coordinates()` with orders zero
through five, a spline prefilter, the same coordinate-array model, and the relevant
SciPy boundary modes. At API level it is the closest GPU candidate.

Sources:

* [CuPy 14.1 `map_coordinates` documentation](https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.ndimage.map_coordinates.html)
* [CuPy release history](https://github.com/cupy/cupy/releases)

Recent CuPy releases include changes specifically described as interpolation
precision fixes. No compatible GPU was available for this evaluation, so exact
agreement with SciPy was not established. Adoption would require conformance tests
for float32 and float64 across the full coordinate range, including samples near
the detector boundary. When runtime does not matter, CPU SciPy remains the safer
accuracy reference.

## TensorFlow and Pillow

TensorFlow Addons provided an arbitrary-coordinate resampler, but it supports only
bilinear interpolation. The project ended active development, planned end of life
for May 2024, and its repository was archived in March 2026. It is not suitable for
a new numerical dependency.

Sources:

* [TensorFlow Addons resampler source](https://github.com/tensorflow/addons/blob/master/tensorflow_addons/image/resampler_ops.py)
* [TensorFlow Addons repository status](https://github.com/tensorflow/addons)

Pillow exposes affine, perspective, quad, and mesh transforms. Its mesh interface
approximates a nonlinear polar transformation through quadrilaterals rather than
accepting the exact independent source coordinate of every output sample. It is
not suitable for this solver grid.

Source:

* [Pillow `ImageTransform` documentation](https://pillow.readthedocs.io/en/stable/reference/ImageTransform.html)

## Numerical benchmark

### Method

The benchmark used:

* detector shape 129 by 129;
* origin `(64, 64)` and `rmax=60`;
* `n_theta=180`;
* Legendre orders 0, 2, 4, and 6;
* radial centers 8, 20, 35, and 50 pixels;
* `projection_step=0.05` and `projection_cutoff=10`;
* two Gaussian radial widths, `fwhm=2` and `fwhm=4`;
* a nontrivial signed coefficient matrix across all four orders.

The exact target on the native polar grid was evaluated directly with
`project_polar_block()`. The Cartesian detector image was evaluated independently
with `build_calc_projection()`. Every interpolation result was compared with the
direct polar target. The metric is relative L2 error. The peak-normalized maximum
error is also reported for the main SciPy and PyAbel cases.

Tested local versions were NumPy 2.5.1, SciPy 1.18.0, PyAbel 0.9.1,
scikit-image 0.26.0, and OpenCV 5.0.0. The inspected PyAbel 0.9.1 function is
identical in the relevant grid and interpolation operations to the current
official PyAbel development source.

### Results

| Method | FWHM 2 relative L2 | FWHM 2 max over peak | FWHM 4 relative L2 | FWHM 4 max over peak |
|---|---:|---:|---:|---:|
| SciPy linear | 2.30484e-2 | 6.78675e-2 | 6.32778e-3 | 1.96123e-2 |
| SciPy cubic, current | 3.52748e-3 | 1.49379e-2 | 1.06786e-4 | 4.48343e-4 |
| SciPy quintic | 2.13873e-3 | 8.52456e-3 | 7.19650e-6 | 3.57974e-5 |
| RegularGridInterpolator cubic | 3.52746e-3 | 1.49373e-2 | 1.06900e-4 | 4.49981e-4 |
| RegularGridInterpolator quintic | 2.13884e-3 | 8.52455e-3 | 1.17723e-5 | 4.07853e-5 |
| PyAbel on its own grid | 4.29671e-3 | 1.81937e-2 | 1.19342e-4 | 5.14819e-4 |
| PyAbel then cubic onto native grid | 5.13729e-3 | 1.80981e-2 | 1.97108e-4 | 6.90819e-4 |
| OpenCV 5 linear | 2.30905e-2 | 6.93119e-2 | 6.41297e-3 | 1.95391e-2 |
| OpenCV 5 cubic | 8.56884e-3 | 2.45464e-2 | 4.27184e-3 | 1.38328e-2 |
| OpenCV 5 Lanczos4 | 3.48458e-3 | 1.32361e-2 | 1.39634e-3 | 5.59177e-3 |

`skimage.transform.warp()` and carefully configured `warp_polar()` produced the
same displayed errors as SciPy for orders three and five, so duplicate rows are
omitted from the table.

These figures measure interpolation of smooth, analytically known pBasex
projections. They do not establish that quintic interpolation is universally
better for measured images. Quintic interpolation has wider support and can create
larger oscillations around sharp detector artifacts, masked pixels, saturation,
or high-frequency noise.

## Ranked feasibility

1. **Keep explicit coordinates with SciPy `map_coordinates`.** Exact grid,
   explicit symmetry, established float32 and float64 behavior, and no new
   dependency. Consider a configurable interpolation order with cubic as the
   compatibility default and quintic as an experimental precision option.
2. **Use scikit-image `warp_polar` only as a convenience alternative.** It can
   match SciPy after exact radius, angle, orientation, clipping, range, order, and
   symmetry configuration. It offers no numerical gain.
3. **Use CuPy `map_coordinates` only for a separately validated GPU backend.** Its
   API is the closest candidate, but exact CPU and GPU agreement remains a test
   requirement.
4. **Use SciPy `RegularGridInterpolator` only when nonuniform source grids become
   necessary.** It has no accuracy advantage on the present unit-spaced detector.
5. **Do not use PyAbel `reproject_image_into_polar` as the solver sampler.** Its
   self-selected grid forces a second resampling step and measurably increases
   error.
6. **Do not use OpenCV, PyTorch, JAX, TensorFlow Addons, or Pillow as the precision
   reference.** Their available kernels, coordinate conventions, boundary
   semantics, or transform model differ from the current cubic B-spline contract.
