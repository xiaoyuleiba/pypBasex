# Explicit Basis and Model Lifecycle Design

## Status

This document records the approved design for separating projected-basis
generation from SVD factorization and for making all in-memory and persistent
resource ownership explicit. It supersedes the process-wide memory-cache and
one-shot transform portions of the original core design.

The numerical definitions, detector coordinates, projection integrator, sampling
backends, weighted least-squares problem, and result conventions in
`2026-07-21-pbasex-core-design.md` remain unchanged unless this document states
otherwise.

## Goals

The lifecycle API shall:

1. let a user prepare a projected basis once and retain it in a notebook or
   ordinary Python script;
2. let one prepared basis produce multiple independent SVD models;
3. support independent selection of Legendre orders, radial-basis centers, and
   detector fit radii when factorizing;
4. save and load prepared bases and factorized models explicitly;
5. compress the structurally sparse projected basis without changing its nonzero
   values;
6. avoid process-wide registries, hidden strong references, and environment
   detection; and
7. preserve identical usage in Jupyter, command-line programs, and `.py` files.

## Non-goals

This stage does not provide:

* a process-wide LRU or singleton model registry;
* `set_memory_cache_size()`, `memory_cache_info()`, or
  `clear_memory_cache()`;
* automatic artifact discovery through `basis_dir`;
* automatic saving or loading;
* a one-shot `pbasex_transform()` function;
* implicit basis preparation during model transformation;
* thresholding of small projected-basis values;
* automatic repair or overwrite of damaged artifacts; or
* sparse or truncated SVD algorithms with semantics different from the current
  weighted economy SVD.

## Public Objects

The public computation objects are `PBasexBasis` and `PBasex`.

### `PBasexBasis`

`PBasexBasis` owns one complete projected basis for one detector geometry,
sampling backend, dtype, and set of Legendre orders:

```python
basis = pypbasex.PBasexBasis(
    image_shape=(1000, 1000),
    legendre_orders=[0, 1, 2, 3, 4, 5, 6],
    sampling="polar",
    dtype=np.float64,
).prepare()
```

Its constructor validates and freezes configuration but performs no projection.
Its `prepare()` method generates the sampling grid and projected basis, is
idempotent, and returns `self`.

One basis covers exactly one sampling backend. Polar and Cartesian projections
have different solver rows and are prepared and persisted separately.

### `PBasex`

`PBasex` is an already factorized model. Users do not directly construct it.
It is created only by factorizing a ready basis or loading a saved model:

```python
model = basis.factorize(...)
model = pypbasex.PBasex.load(path)
```

Every publicly reachable `PBasex` is ready to transform images. It owns the
selected configuration, lightweight sampling data, weights, and SVD factors. It
does not retain the complete projected basis:

```python
model = basis.factorize(...)
del basis
result = model.transform(image)
```

Deleting the basis may therefore release its projected arrays without invalidating
the model.

### Top-level exports

The package exports:

```python
PBasexBasis
PBasex
PBasexResult
__version__
```

The package does not export `pbasex_transform` or any process-wide cache-control
function.

## Basis State and Preparation

`PBasexBasis` has three states:

```text
CONFIGURED -> PREPARING -> READY
```

Construction ends in `CONFIGURED`. A successful `prepare()` publishes all
projected orders atomically to the object and ends in `READY`. A failed
preparation discards partial state and returns the object to `CONFIGURED`.

Concurrent `prepare()` calls on one object share one active preparation. Other
callers wait and receive the same success or failure. Repeating `prepare()` on a
ready basis returns immediately.

Projection is generated one Legendre order at a time so the implementation need
not retain dense blocks for all orders simultaneously. Each completed dense order
is converted to compressed sparse row form using exact zeros only.

## Projected-Basis Layout

Before sparse conversion, the canonical layouts are:

```text
polar:
(n_orders, n_theta, n_detector_radii, n_radial_centers)

cartesian:
(n_orders, n_valid_detector_points, n_radial_centers)
```

Each order is stored internally as a two-dimensional
`scipy.sparse.csr_array`:

```text
polar:
(n_theta * n_detector_radii, n_radial_centers)

cartesian:
(n_valid_detector_points, n_radial_centers)
```

Polar row index is

\[
i_{\mathrm{row}} =
i_{\theta}n_{\mathrm{detector\ radii}} + i_r.
\]

Cartesian row order is the C-order traversal of the valid mask on the canonical
right-half Cartesian rectangle.

The sparse conversion removes only values that are exactly zero because the
projection lies outside the configured Gaussian cutoff. No magnitude threshold is
applied.

For the canonical benchmark configuration, the structural zero fractions implied
by the support mask are 49.2048 percent for Polar and 65.7091 percent for
Cartesian projection blocks.

## Subset Factorization

A ready basis produces an independent model through:

```python
model = basis.factorize(
    legendre_orders=[0, 2, 4, 6],
    radial_center_range=(0.0, 300.0),
    fit_radius=(20.0, 300.0),
    weights=weights,
)
```

The selection rules are:

1. `legendre_orders` is `None` or a nonempty subset of the basis orders.
   Results use canonical increasing order.
2. `radial_center_range` is `None` or a closed physical-pixel interval
   \((R_{\min}, R_{\max})\). It selects Gaussian radial-center columns satisfying
   \(R_{\min}\leq R_k\leq R_{\max}\).
3. `fit_radius` is `None` or a closed physical-pixel interval
   \((r_{\min}, r_{\max})\). It selects detector solver rows satisfying
   \(r_{\min}\leq r\leq r_{\max}\).
4. Polar weights retain full shape `(n_theta, rmax + 1)`.
5. Cartesian weights retain the full canonical right-half rectangle shape.
6. Weights are validated on the full solver grid before the valid and fit-radius
   masks are applied.
7. The selection must retain at least one order, one radial center, one solver row,
   and one positive-weight row.

The selected sparse order blocks are sliced by rows and columns, assembled into
the current order-major design matrix, converted to the dense dtype selected by
the basis, and passed to the existing weighted economy-SVD implementation.

Multiple calls may select different orders, center ranges, fit radii, and weights.
Each call returns an independent immutable `PBasex`.

## Explicit Basis Persistence

A ready basis is saved and loaded explicitly:

```python
basis.save("artifacts/vmi_1000_polar_basis")
basis = pypbasex.PBasexBasis.load(
    "artifacts/vmi_1000_polar_basis"
)
```

The artifact layout is:

```text
vmi_1000_polar_basis/
    metadata.json
    radial_centers.npy
    sampling_grid/
        radii.npy
        theta.npy
        rows.npy
        columns_positive.npy
        columns_negative.npy
    projected/
        order_0.npz
        order_1.npz
```

Each projected order is written with
`scipy.sparse.save_npz(..., compressed=True)`.

A Cartesian basis uses the same top-level layout and these exact grid files:

```text
sampling_grid/
    rows.npy
    columns.npy
    reflected_columns.npy
    radii.npy
    detector_cosine.npy
    valid.npy
```

`PBasexBasis.load()` validates the artifact metadata and returns a disk-supported
ready basis without immediately decompressing every order. The first
`factorize()` that selects an order loads, validates, and retains that order's CSR
array in the basis instance. Later factorization calls on the same basis reuse the
loaded order. Separate basis objects do not share loaded arrays.

Per-order loading has an instance-local synchronization boundary. One thread loads
a given order while concurrent callers wait. Different orders may load
concurrently. Failure to load one order does not discard successfully loaded
orders.

## Explicit Model Persistence

A factorized model is saved and loaded explicitly:

```python
model.save("artifacts/vmi_1000_model")
model = pypbasex.PBasex.load("artifacts/vmi_1000_model")
```

The model artifact is self-contained and does not refer to the source basis:

```text
vmi_1000_model/
    metadata.json
    radial_centers.npy
    weights.npy
    sampling_grid/
        backend-specific grid files
    svd_u.npy or svd_u.npz
    svd_s.npy or svd_s.npz
    svd_vh.npy or svd_vh.npz
```

The model uses the same exact Polar or Cartesian grid-file set defined for basis
artifacts.

The save interface is:

```python
model.save(path)
model.save(path, compression="compressed")
model.save(path, compression="uncompressed")
```

Uncompressed factors use standalone `.npy` files and may be memory mapped.
Compressed factors use one compressed `.npz` file per factor and are fully
decompressed when accessed. Metadata records each factor's representation.

The default representation used when `compression` is omitted is selected at
release time by the benchmark rule in this design. Users may always override it.

## Artifact Format and Publication

Basis and model artifacts follow these rules:

1. `metadata.json` is canonical JSON with sorted keys and no nonfinite numbers.
2. Metadata records schema version, generating package version, artifact kind,
   coordinate convention, sampling backend, normalized configuration, selections,
   array layout, shape, dtype, byte order, and SHA-256 file digests.
3. Pickle and object arrays are forbidden.
4. A save target must not already exist.
5. The parent directory must already exist.
6. Saving writes a private temporary sibling directory.
7. Publication occurs only after every file, digest, shape, dtype, and finite-value
   check succeeds.
8. The completed directory is published by one atomic rename.
9. A failed save removes or abandons only its private temporary directory and
   never publishes a partial target.
10. Missing, malformed, corrupt, or incompatible artifacts are rejected and are
    not automatically repaired or overwritten.

## Error Model

Invalid Python types use `TypeError`. Invalid values, ranges, shapes, or unavailable
orders use `ValueError`. Selection errors report the requested and available
orders or physical ranges before constructing a dense design matrix.

Calling `factorize()` or `save()` on a configured basis raises:

```python
class PBasexBasisNotPreparedError(RuntimeError):
    ...
```

Artifact validation uses:

```python
class PBasexArtifactError(RuntimeError):
    ...

class PBasexArtifactFormatError(PBasexArtifactError):
    ...

class PBasexArtifactIntegrityError(PBasexArtifactError):
    ...

class PBasexArtifactVersionError(PBasexArtifactError):
    ...
```

Filesystem conditions retain `FileNotFoundError`, `NotADirectoryError`,
`FileExistsError`, and other appropriate `OSError` subclasses. SVD nonconvergence
retains the numerical library's `LinAlgError`.

## Concurrency and Ownership

Ready basis arrays and model arrays are read-only.

One ready basis may run multiple concurrent `factorize()` calls. Each call owns its
dense selected design and SVD workspace and returns an independent model. One ready
model may run multiple concurrent `transform()` calls.

Basis and model `save()` operations read immutable arrays and may overlap with
factorization or transformation. Concurrent publication to one target permits at
most one success; other publishers receive `FileExistsError`.

The API does not provide `close()` or a context manager. Basis and model resources
are retained only by ordinary Python references held by the user or by arrays the
user has obtained. No library-global strong reference extends their lifetime.

## Benchmark Plan

The manual benchmark lives at:

```text
benchmarks/benchmark_model_lifecycle.py
```

It is excluded from ordinary pytest and CI and requires an explicit
`--run-large` flag.

The canonical case is:

```text
image_shape        = (1000, 1000)
legendre_orders    = [0, 1, 2, 3, 4, 5, 6]
dtype               = float64
fwhm                = 2.0
radial_step         = 2
projection_step     = 0.1
projection_cutoff   = 10.0
sampling            = polar and cartesian
```

This case has:

```text
rmax                    = 499
n_radial_centers        = 251
n_svd_columns           = 1757
polar rows               = 90,000
polar dense design       = 1.178 GiB
polar dense U            = 1.178 GiB
cartesian rows           = 391,134
cartesian dense design   = 5.120 GiB
cartesian dense U        = 5.120 GiB
dense Vh                 = 0.023 GiB
```

The benchmark computes and prints shapes, byte counts, structural density, system
information, Python and dependency versions, BLAS information, CPU information,
and physical memory before allocating large arrays. Polar and Cartesian cases run
in separate subprocesses.

It measures:

1. full basis preparation time, peak RSS, ready-state memory, nonzero counts, and
   per-order density;
2. compressed basis save size and time;
3. metadata load, first per-order load, and repeated instance-local order reuse;
4. factorization time, peak RSS, factor memory, rank, and singular-value range;
5. compressed and uncompressed model save time, size, warm load time, load peak
   RSS, ready memory, and transformation time; and
6. numerical equivalence among in-memory, saved, loaded, compressed, and
   uncompressed paths.

Each timed phase runs five times and reports raw values, median, minimum, and
maximum. Warm model loading and transformation each have one untimed warm-up.

The factorization cases are:

```text
full:
orders              = [0, 1, 2, 3, 4, 5, 6]
radial_center_range = full
fit_radius           = full

orders_only:
orders              = [0, 2, 4, 6]
radial_center_range = full
fit_radius           = full

radius_only:
orders              = full
radial_center_range = (0, 300)
fit_radius           = (0, 300)

combined:
orders              = [0, 2, 4, 6]
radial_center_range = (0, 300)
fit_radius           = (20, 300)
```

Compressed SVD factors become the release default only if all conditions hold:

```text
compressed_size <= 0.75 * uncompressed_size

compressed_load_median
    <= min(
        1.25 * uncompressed_load_median,
        uncompressed_load_median + 5 seconds
    )

compressed_peak_rss <= 1.25 * uncompressed_peak_rss
```

Otherwise uncompressed factors are the default. The reviewed environment, command,
and result table are committed as a benchmark report. Raw benchmark JSON remains
untracked.

## Test Strategy

Daily tests use small deterministic geometries and matrices.

Basis tests cover:

* state transitions, idempotent preparation, rollback after failure, and
  immutability;
* Polar and Cartesian projected layouts;
* exact equivalence between dense projection and CSR reconstruction;
* preservation of every nonzero value and both supported dtypes; and
* release from user-visible ownership without global strong references.

Subset and factorization tests cover:

* canonical order selection;
* closed physical intervals for radial centers and detector fit rows;
* exact algebraic row and column slicing;
* full-grid weight validation followed by row masking;
* weighted design reconstruction from economy-SVD factors;
* multiple independent models derived from one basis; and
* continued model transformation after the basis is deleted.

Persistence tests cover:

* per-order compressed-CSR basis round trips;
* metadata-only basis loading and one-time instance-local order loading;
* compressed and uncompressed model round trips;
* model independence from the source basis path;
* atomic publication and rejection of existing targets;
* missing files, wrong shape or dtype, digest mismatch, and incompatible schema;
  and
* absence of automatic repair or overwrite.

Concurrency tests cover:

* one active preparation per basis;
* one active load per order per basis;
* independent loading of different orders;
* independent concurrent factorization;
* concurrent transformation of one model; and
* complete single-winner publication to one target path.

Public API tests assert the exact exports and the absence of
`pbasex_transform` and process-wide cache functions.

## Documentation and Migration

README examples use the same explicit flow for notebooks and scripts:

```python
basis = PBasexBasis(...).prepare()
model = basis.factorize(...)
result = model.transform(image)
```

The existing direct `PBasex(...)` constructor workflow and
`pbasex_transform(...)` convenience function are removed without a compatibility
alias. The project is still at its pre-release API stage, and this design favors a
single explicit lifecycle over maintaining the superseded entry points.
