# pypBasex Core Design

## Status

This document records the approved design for the first pypBasex implementation.
It is an implementation specification, not a claim that the algorithm is already
available in the package.

The mathematical reference is García, Nahon, and Powis, "Two-dimensional charged
particle image inversion using a polar basis function expansion," Review of
Scientific Instruments 75, 4989 to 4996 (2004), DOI
`10.1063/1.1807578`. The local source is the Zotero item
`garciaTwodimensionalChargedParticle2004`.

## Goals

The first release shall provide a reusable Python implementation of the original
pBasex strategy:

* Gaussian radial basis functions
* Legendre angular basis functions
* numerical forward projection of each basis function
* one global overdetermined least-squares problem
* economy singular value decomposition
* direct recovery of radial Legendre components

The implementation shall support arbitrary requested nonnegative Legendre orders,
including odd orders needed for photoelectron circular dichroism. It shall expose a
standalone package suitable for PyPI and keep the numerical core separable enough
for a later PyAbel pull request.

NumPy and SciPy are required runtime dependencies. PyAbel integration is isolated
in an adapter. Joblib is an optional dependency used only for parallel basis
generation.

## Non-goals for the First Release

The first release does not include:

* triangular rBasex radial bases
* onion peeling or radial back substitution
* Tikhonov, nonnegative, or other regularized solvers
* ray-traced detector projections
* multiple symmetry axes
* a single library-defined PECD scalar
* quarter-plane storage
* automatic repair or overwrite of corrupted disk caches

These omissions preserve a direct line from the 2004 pBasex method to the Python
implementation.

## Mathematical Model

### Coordinates

Array coordinates use row and column indices. The physical detector coordinates
are

\[
x = \mathrm{column} - c_x, \qquad
y = c_y - \mathrm{row}.
\]

Thus positive \(y\) points toward decreasing row index. The polar angle is measured
from positive \(y\):

\[
R = \sqrt{x^2+y^2}, \qquad
\cos\theta = y/R.
\]

The convention fixes the sign of all odd Legendre components. Result metadata
shall retain the origin and this axis convention.

### Three-dimensional basis

For radial center \(R_k\), full width at half maximum \(w\), and Legendre order
\(l\), define

\[
\phi_k(R) =
\exp\left[-4\ln 2\left(\frac{R-R_k}{w}\right)^2\right],
\]

\[
f_{kl}(R,\theta) = \phi_k(R)P_l(\cos\theta).
\]

The reconstructed cylindrically symmetric distribution is

\[
F(R,\theta) = \sum_l\sum_k c_{lk}f_{kl}(R,\theta).
\]

The paper writes its Gaussian as
\(\exp[-(R-R_k)^2/\sigma_{\mathrm{paper}}]\). The exact parameter conversion is

\[
\sigma_{\mathrm{paper}} = \frac{w^2}{4\ln 2}.
\]

The public API uses `fwhm`, because that name states the width convention without
ambiguity. Its default is 2 pixels.

Radial centers start at zero and advance by `radial_step`:

\[
0,\ \Delta R,\ 2\Delta R,\ldots
\]

where `radial_step` is a positive Python integer and defaults to 2 in the public
transform. If `rmax` is not an exact multiple of `radial_step`, `rmax` is appended
as the final center.

### Forward projection

Let \(u\) be the detector line-of-sight coordinate. At a detector point
\((R',\theta')\),

\[
R = \sqrt{R'^2+u^2}, \qquad
\cos\theta = \frac{R'\cos\theta'}{R}.
\]

The projected basis is

\[
g_{kl}(R',\theta') = 2\int_0^\infty
\phi_k\left(\sqrt{R'^2+u^2}\right)
P_l\left(\frac{R'\cos\theta'}{\sqrt{R'^2+u^2}}\right)\,du.
\]

This is the line-of-sight form of equation (4) in García et al. It avoids the
integrable lower-limit singularity in the paper's radial-coordinate form.

The production integrator is a fixed composite trapezoidal rule with
`projection_step=0.1` pixels. The Gaussian is truncated where its exponent reaches
`projection_cutoff=10`:

\[
R_{\mathrm{cut}} = R_k + w\sqrt{\frac{10}{4\ln 2}},
\]

\[
u_{\max} =
\sqrt{\max\left(R_{\mathrm{cut}}^2-R'^2,0\right)}.
\]

The endpoint is always included. Adaptive SciPy quadrature is reserved for small,
high-accuracy regression tests.

### Discrete least squares

The sampled detector data are flattened into \(d\), and the corresponding
projected basis functions form the columns of \(G\). With solver-grid residual
weights \(W\), the fitted coefficients are

\[
\widehat c = \arg\min_c
\left\|\operatorname{diag}(W)(Gc-d)\right\|_2^2.
\]

Define

\[
A = \operatorname{diag}(W)G, \qquad
b = \operatorname{diag}(W)d.
\]

The economy decomposition is

\[
A = U\operatorname{diag}(s)V^\mathsf{T}.
\]

SciPy stores the final factor as `Vh`. A transform computes

\[
\widehat c = V\operatorname{diag}(s^+)U^\mathsf{T}b.
\]

Let \(m\) and \(n\) be the design-matrix dimensions and let
\(\epsilon_{\mathrm{dtype}}\) be machine precision. Application uses

\[
\mathrm{rcond}_{\mathrm{effective}} =
\max\left(\mathrm{rcond},
          \epsilon_{\mathrm{dtype}}\max(m,n)\right).
\]

A singular value is retained only when
\(s_i>\mathrm{rcond}_{\mathrm{effective}}s_{\max}\). Thus `rcond=0.0` uses the
standard numerical-rank floor rather than inverting roundoff representations of a
theoretical zero. A larger positive `rcond` applies additional truncation. Since
truncation happens while applying the factors, `rcond` is not part of the
factorization cache key. Rank-deficient systems return the numerical-rank
minimum-norm solution.

## Sampling and Symmetry

### Canonical polar grid

The original Cartesian detector image is sampled on

\[
r_j=j,\quad j=0,\ldots,r_{\max},
\]

\[
\theta_i=\frac{\pi i}{n_\theta},\quad
i=0,\ldots,n_\theta-1.
\]

`n_theta` is a positive Python integer and defaults to 180. The canonical polar
array shape is `(n_theta, rmax + 1)`, with angle as the first axis and radius as the
second axis.

For the default orders `[0, 2]`, let \(n_r=r_{\max}+1\) be the number of radial
samples and let \(n_k\) be the number of radial centers. Each nonzero radius
supplies at most two projected angular modes, while the \(r=0\) rows all describe
the same detector coordinate. The default-order polar design therefore has at
most

\[
1+2(n_r-1)
\]

independent constraints for \(2n_k\) coefficients. With `radial_step=1`,
\(n_k=n_r\), so this default-order design is rank deficient by at least one. The
public default `radial_step=2` avoids this structural deficit for ordinary
\(r_{\max}\ge2\) configurations and matches the laboratory reference center
spacing. Higher sparse Legendre orders can span additional projected angular modes,
so the default-order bound does not generalize by substituting the number of
requested orders. Explicit finer center spacing remains valid but may return a
non-unique minimum-norm coefficient vector. The Cartesian backend supplies
additional independent detector points when individual coefficients must remain
identifiable.

Sampling coordinates are

\[
x_{ij}=r_j\sin\theta_i, \qquad
y_{ij}=r_j\cos\theta_i,
\]

\[
\mathrm{row}_{ij}=c_y-y_{ij}, \qquad
\mathrm{column}^{\pm}_{ij}=c_x\pm x_{ij}.
\]

The first implementation uses `scipy.ndimage.map_coordinates` with spline order 3,
`mode="constant"`, and `cval=0`. The two left-right samples are averaged. There is no
Jacobian weighting. The sampling implementation is behind an internal interface so
a later PyAbel adapter can use existing PyAbel infrastructure without changing the
solver.

### Half-plane symmetry

Cylindrical symmetry gives

\[
g_l(-x,y)=g_l(x,y).
\]

Legendre parity gives

\[
g_l(x,-y)=(-1)^l g_l(x,y).
\]

Therefore only the right half-plane, equivalently
\(0\leq\theta<\pi\), is stored and fitted. Final Cartesian results may be mirrored
left to right once. Top and bottom data must never be averaged or folded, because
that would cancel odd orders.

The first release does not apply a quarter-plane optimization. Such an optimization
would have to store explicit parity metadata and prove that reconstruction preserves
odd signs.

### Cartesian solver grid

Architecture C also provides a Cartesian solver backend. It fits the same projected
basis on a right-half Cartesian grid instead of resampling the data into polar
coordinates. The default remains `sampling="polar"`, which reproduces the sequence
described by García et al. `sampling="cartesian"` selects this second backend.

For origin column \(c_x\), the stored grid uses original image rows and columns

\[
j=\lceil c_x\rceil,\ldots,N-1.
\]

Its rectangular shape is

```text
(N, N - ceil(cx))
```

Only coordinates satisfying \(x^2+y^2\leq r_{\max}^2\) enter the flattened
least-squares system. Each right-side data value is averaged with the sample at its
reflected coordinate \((y,-x)\). For a geometric center the reflected coordinate is
an exact pixel. For an explicitly supplied subpixel origin it is evaluated with the
same fixed cubic sampler used by the polar backend.

Cartesian projected bases are generated and cached lazily. Their persistent blocks
store the valid right-half samples and are mirrored only when a full Cartesian basis
or reconstruction is explicitly requested.

### Image size and center

The core accepts any positive integer square shape \(N\times N\), including even and
odd \(N\). The default geometric center is

\[
(c_y,c_x)=\left(\frac{N-1}{2},\frac{N-1}{2}\right).
\]

For \(N=2m+1\), the center lies on pixel \((m,m)\). For \(N=2m\), it lies between
the four central pixels at \((m-1/2,m-1/2)\). Exact left-right mirror indices for
the default center satisfy

\[
j'=N-1-j.
\]

The default `rmax` is the integer radius of the largest inscribed circle:

\[
r_{\max}=\left\lfloor
\min(c_y,c_x,N-1-c_y,N-1-c_x)
\right\rfloor.
\]

Thus centered 1024 by 1024 and 1023 by 1023 inputs both default to `rmax=511`.
Polar projection caches can be shared when all basis-defining parameters match,
even if the original image sizes differ. Cartesian projection artifacts include the
shape and origin in their metadata.

An explicit origin is a pair of finite row and column coordinates inside the image.
The default `rmax` formula is evaluated against that origin, so all paired samples in
the inscribed circle remain inside the source image.

## Legendre Orders

The public parameter is `legendre_orders: list[int]`. The default logical value is
`[0, 2]`. The list must be nonempty. Each element must be a nonnegative built-in
Python integer. Boolean values, floating-point values, and negative integers are
rejected.

Duplicates and arbitrary input order are accepted. Internally the implementation
applies the equivalent of `np.unique` and stores the orders in strictly increasing
canonical order. For example,

```python
[3, 0, 1, 3] -> [0, 1, 3]
```

All result rows, cache metadata, and basis blocks use this canonical order. There is
no `odd` Boolean and no requirement for a contiguous range. Pure odd-order lists are
valid.

## Public API

The package exposes two entry points:

* `pbasex_transform(...)` for one-shot use
* `PBasex(...)` for repeated transforms with the same geometry, basis, weights, and
  factorization

The functional entry point constructs a `PBasex` instance and calls its transform
method. Public methods and parameters shall have type annotations. Shape, axis order,
origin, units, and angular convention shall be explicit in docstrings.

`PBasex` owns immutable validated configuration and references to loaded or generated
artifacts. `weights` belongs to construction because changing it changes the matrix
whose SVD is required. `rcond` belongs to each transform because it only changes how
stored singular values are applied.

The detailed signature may be split across focused configuration objects during
implementation, but the public concepts are fixed:

```python
PBasex(
    image_shape,
    *,
    origin=None,
    legendre_orders=None,
    rmax=None,
    fwhm=2.0,
    radial_step=2,
    n_theta=180,
    projection_step=0.1,
    projection_cutoff=10.0,
    sampling="polar",
    weights=None,
    dtype=np.float64,
    basis_dir=None,
    n_jobs=None,
)
```

Both sampling backends are part of the first implementation and use the same basis,
SVD, result, and cache infrastructure. The paper-compatible polar backend is the
default.

### Validation

`image_shape` is a pair of equal positive built-in Python integers. `origin` is
either `None` or a pair of finite real coordinates inside the image. `rmax` is
either `None` or a nonnegative built-in Python integer no larger than the inscribed
radius for the selected origin.

`fwhm`, `projection_step`, and `projection_cutoff` must be finite and positive.
`radial_step` and `n_theta` must be positive built-in Python integers. Boolean values
are rejected wherever an integer or real numerical parameter is expected.
`sampling` accepts only `"polar"` and `"cartesian"`. The computation dtype accepts
only NumPy `float32` and `float64`.

## Weights

Weights are defined directly on the actual SVD sampling grid. For the polar backend,

```text
weights.shape == (n_theta, rmax + 1)
```

For the Cartesian backend,

```text
weights.shape == (N, N - ceil(cx))
```

Cartesian weight entries outside the stored valid-radius mask are ignored and never
enter the flattened least-squares system.

`weights=None` means all ones. Explicit weights must be finite and nonnegative, with
at least one positive element. Zero excludes a sample from the fit. The supplied
array is copied into immutable instance state so later caller mutation cannot make
the cached factorization inconsistent.

The values multiply residuals. If \(q_i=1/\sigma_i^2\) is an inverse-variance
statistical weight, the API value is

\[
W_i=\sqrt{q_i}=1/\sigma_i.
\]

The exact weights content digest is part of the SVD factorization key, while weights
are absent from projection-basis keys. Raw Cartesian image masks are not silently
interpolated into solver weights. A future PyAbel adapter may define that conversion
as a separate, documented operation.

## Results

`PBasex.transform` returns a `PBasexResult`. It contains at least:

* `radii`, with shape `(n_radius,)`
* `radial_centers`, with shape `(n_centers,)`
* `legendre_orders`, with shape `(n_orders,)`
* `coefficients`, with shape `(n_orders, n_centers)`
* `harmonics`, with shape `(n_orders, n_radius)`
* `fitted_input`: the fitted forward model on the solver's native sampling
  grid — shape `(n_theta, rmax + 1)` for polar, right-half rectangle for
  Cartesian
* `calc_projection`: the fitted forward projection evaluated directly on the
  full detector grid, shape equal to the input image shape
* `sliced`: the inverse-reconstructed Cartesian distribution (``None`` when
  ``reconstruct=False``)
* `sampling`: ``"polar"`` or ``"cartesian"``
* geometry and numerical metadata needed to interpret odd-order signs

The continuous radial Legendre components are

\[
a_l(r_j)=\sum_k c_{lk}\phi_k(r_j).
\]

`harmonics` stores \(a_l(r_j)\) without intensity normalization. If and only if order
zero is present, the result also provides the PyAbel-compatible derived quantities

\[
I(r)=4\pi r^2a_0(r),
\]

\[
\beta_l(r)=a_l(r)/a_0(r).
\]

Where \(a_0(r)=0\), the corresponding beta values are zero. The beta rows follow the
canonical requested orders excluding zero.

García et al. equations (9) and (10) use a separate paper-specific normalization
through \(I_{\max}\). The public `intensity` does not reproduce that arbitrary
normalization. Users can reproduce it from `harmonics` when comparing a particular
normalized figure or data set.

No PECD scalar is returned in the first release because half-sphere integration and
normalization conventions differ between experiments. The signed odd `harmonics`
and beta values contain the required information without imposing one convention.

## Cache Architecture

### Artifact layers

The cache is split so expensive reusable products are not duplicated:

1. Factorized slice basis

   * `radial.npy`, shape `(n_centers, n_radius)`
   * `legendre.npy`, shape `(n_orders, n_theta)`

2. Polar projected basis, one artifact per order

   * `polar_l{order}.npy`, shape `(n_theta, n_radius, n_centers)`

3. Cartesian projected basis

   * generated lazily only when requested
   * keyed additionally by image shape and origin
   * stored as valid right-half samples per Legendre order

4. SVD factorization

   * `u.npy`
   * `s.npy`
   * `vh.npy`
   * keyed additionally by solver-grid weights

The full slice basis is not materialized per \((k,l)\), because it factors exactly
into the radial and Legendre arrays. Polar projection blocks remain per order because
the Abel projection couples radius and angle.

### Format and identity

Arrays are standalone uncompressed `.npy` files. They are loaded with
`np.load(..., mmap_mode="r", allow_pickle=False)` where applicable. Runtime ZIP or
NPZ containers are not used because they prevent direct memory mapping and add
decompression work in repeated notebook sessions.

Each artifact family resides in a content-addressed directory. The directory name
contains a format-version prefix and a digest of canonical JSON metadata. Human
readable parameters live in `metadata.json`, including:

* cache schema version
* package version
* artifact type and array layout
* `rmax`, centers, and radial step
* canonical Legendre orders
* `fwhm`
* polar angular grid
* projection integration step and cutoff
* dtype and byte order
* image shape and origin where applicable
* weights digest where applicable
* source equation and coordinate convention identifiers

The hash provides fast lookup. The JSON provides inspectability and collision or
corruption checks. Hashes are never treated as sufficient validation by themselves.

### Dtype

The default dtype is `float64`. Explicit `float32` is supported. Basis generation,
sampling, factorization, solving, and result construction all use the selected dtype.
Mixed-precision cache reuse is forbidden. Dtype is part of every relevant cache key.

### `basis_dir`

`basis_dir` retains PyAbel-compatible naming and has three modes:

* `None` disables disk I/O and uses only the process-wide memory cache.
* `""` resolves the same platform-dependent cache root convention as PyAbel. A
  missing matching artifact is generated and saved there.
* A nonempty path names an existing directory. A missing path raises
  `FileNotFoundError`; a non-directory raises `NotADirectoryError`.

The PyAbel-compatible roots are `$XDG_CACHE_HOME/PyAbel` or `~/.cache/PyAbel` on
Linux and other Unix-like systems, `~/Library/Caches/PyAbel` on macOS, and
`%LOCALAPPDATA%/PyAbel/cache` on Windows. pypBasex artifact directories carry a
distinct schema prefix, so they do not collide with existing PyAbel basis filenames.
Resolving these paths does not require importing PyAbel.

The library does not create a custom directory. This prevents a misspelled user path
from silently creating an unexpected directory tree. It may initialize its own
documented default cache location when `basis_dir=""`.

### Memory state

The process-wide in-memory cache uses strong references and the states

```text
ABSENT -> BUILDING -> READY
```

A failed build returns to `ABSENT` and does not leave a usable partial object.
Concurrent callers for the same key wait for the active builder and then share the
ready object. `clear_memory_cache()` clears only process memory and never deletes
disk artifacts.

This behavior allows repeated Jupyter cell execution with `basis_dir=None` to reuse
the basis and SVD for the lifetime of the kernel.

### Atomic disk publication and errors

The coordinator builds into a private temporary directory adjacent to the final
artifact directory. Worker tasks write only assigned disjoint array slices. After
all arrays, metadata, shapes, dtypes, and finite-value checks pass, the coordinator
publishes the completed directory atomically.

Incomplete temporary directories are never accepted as caches. A completed artifact
with missing files, inconsistent metadata, incorrect shapes, or a failed content
check raises a dedicated cache error. The library does not overwrite such an
artifact automatically.

## Parallel Basis Generation

The coordinator creates a deterministic task list before dispatch. Tasks are blocks
identified by Legendre order and a contiguous range of radial-center indices.
Workers generate projection blocks and write disjoint slices of preallocated `.npy`
memmaps. Workers do not return complete basis arrays through joblib serialization.

The SVD runs once in the coordinator after every projection task succeeds. SVD is
never split across joblib workers.

`n_jobs=None` and `n_jobs=1` use the serial path and do not require joblib. Any other
valid integer requests joblib parallelism. Boolean values, zero, and non-integers are
rejected. If parallelism is requested without joblib installed, the call raises an
error with the package's optional-dependency installation command.

The task decomposition and final array order are deterministic. Tests compare final
projection matrices and reconstructed results. They do not compare raw singular
vectors element by element because valid SVD implementations may choose different
vector signs inside equivalent decompositions.

## Storage Scaling

For a polar grid, let

\[
N_d=n_\theta n_r, \qquad
N_b=n_l n_k.
\]

The dense projected matrix requires

\[
N_dN_b\times\mathrm{itemsize}
\]

bytes. Economy `U` has the same size when \(N_d>N_b\), while `Vh` requires
\(N_b^2\times\mathrm{itemsize}\) bytes.

For `rmax=511`, `n_theta=180`, five orders, `radial_step=1`, and float64:

```text
n_radius       = 512
n_centers      = 512
n_data         = 92,160
n_basis        = 2,560
polar basis    = 1.76 GiB
economy U      = 1.76 GiB
Vh             = 50.0 MiB
```

This excludes temporary LAPACK work arrays and any lazy Cartesian projection. The
180-degree grid already uses the approved half-plane symmetry. Changing
`radial_step` from 1 to 2 approximately halves `n_basis`, the polar basis, and `U`,
and reduces `Vh` by approximately a factor of four.

The laboratory reference cache provides a useful scale check. Its float32 polar
slice and polar projection arrays are each 180 by 512, its Cartesian projection is
1024 by 1024, and its five-order SVD uses 1,285 columns. Its `U` array has shape
92,160 by 1,285 and occupies approximately 451.8 MiB. These files remain external
test data.

Requested Cartesian reconstruction is evaluated in pixel blocks. If a block has
\(q\) pixels, its radial basis has \(n_kq\) elements and its angular basis has
\(n_lq\) elements. The implementation bounds \(\max(n_k,n_l)q\), avoiding the
unblocked \(n_kN^2\) temporary array for an \(N\) by \(N\) image.

## Module Boundaries

Source is split into focused modules under `src/pypbasex/`:

* `geometry.py` for origins, grids, coordinate transforms, and parity
* `sampling.py` for Cartesian to polar sampling
* `basis.py` for Gaussian and Legendre evaluation
* `projection.py` for numerical forward projection and block generation
* `solver.py` for weighted SVD and singular-value application
* `cache.py` for keys, metadata, memory state, and atomic disk artifacts
* `result.py` for `PBasexResult` and derived distributions
* `transform.py` for `PBasex` and `pbasex_transform`
* `pyabel.py` for the optional PyAbel-facing adapter

The numerical core shall not import PyAbel. The adapter may import both packages and
translate PyAbel origin, output, and cache conventions into core calls.

## Validation Strategy

### Analytic unit tests

Tests cover:

* Gaussian peak value and exact FWHM
* radial-center generation with an appended `rmax`
* Legendre values and \(P_l(-x)=(-1)^lP_l(x)\)
* left-right projection equality
* top-bottom odd and even parity
* odd-order sign under the documented row and column coordinate convention
* even and odd square centers and mirror indices

### Numerical projection tests

Small projected basis functions from the fixed trapezoidal rule are compared with
adaptive SciPy quadrature. Cases include even and odd Legendre orders, detector-axis
points, off-axis points, and centers near the radial boundary.

### Solver tests

Tests cover:

* reconstruction of \(G\) from economy SVD factors
* known coefficient recovery in an overdetermined synthetic system
* weighted recovery and zero-weight masking on the solver grid
* numerical null-space singular values
* transform-time `rcond` truncation
* a synthetic PECD case with orders `[0, 1, 2, 3]`
* `harmonics`, intensity, beta, and zero-denominator behavior

### Cache and parallel tests

Tests cover:

* `basis_dir=None`, `""`, existing custom directories, and invalid paths
* memory reuse and `clear_memory_cache()`
* canonical equality for duplicated or reordered Legendre input
* rejection of mismatched dtype and metadata
* corrupt and incomplete disk artifacts
* serial and joblib block generation equivalence
* a clear missing-joblib error only when parallelism is requested
* failure cleanup without publishing a partial artifact

### Published and laboratory regression data

Small redistribution-safe fixtures may be committed with provenance and checksums.
The laboratory C cache is optional external data selected through
`PYPBASEX_C_REFERENCE_DIR`; tests skip when it is absent. Repository history shall
not contain the large cache files.

Before any new inspection or derivation from the laboratory cache, the user is told
which file and property are needed. Comparisons account for its float32 precision,
angular-first layout, radial-step convention, and column ordering.

## Acceptance Criteria

The first implementation is acceptable when:

* arbitrary canonicalized even and odd Legendre orders recover known synthetic
  coefficients on an identifiable solver grid
* a top-bottom antisymmetric odd component retains its sign
* centered odd and even square inputs follow the same physical coordinate convention
* serial and parallel basis generation produce numerically equivalent projections
* repeated notebook calls reuse memory when disk caching is disabled
* disk artifacts are memory mappable, self-describing, validated, and atomically
  published
* default numerical-rank SVD and positive `rcond` behavior are independently tested
* public outputs expose raw coefficients, radial harmonics, PyAbel-compatible
  intensity, and beta values
* the NumPy and SciPy core remains independent of PyAbel and joblib

## References

* G. A. García, L. Nahon, and I. Powis, Review of Scientific Instruments 75,
  4989 to 4996 (2004), DOI `10.1063/1.1807578`.
* PyAbel rBasex documentation:
  <https://pyabel.readthedocs.io/en/latest/transform_methods/rbasex.html>
* PyAbel VMI distributions source documentation:
  <https://pyabel.readthedocs.io/en/latest/_modules/abel/tools/vmi.html>
* PyAbel cache-directory source documentation:
  <https://pyabel.readthedocs.io/en/latest/_modules/abel/transform.html>
