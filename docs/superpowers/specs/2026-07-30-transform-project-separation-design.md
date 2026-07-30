# Transform and Projection Separation Design

**Date:** 2026-07-30

**Status:** Approved for implementation planning

## Purpose

`PBasex.transform()` currently solves for coefficients, evaluates the fitted model
on the native sampling grid, evaluates the forward projection on the full detector
grid, and optionally reconstructs the inverse Cartesian slice. Full detector
projection is substantially more expensive than the coefficient solve and is not
needed by every caller.

This change separates full detector projection from transform while preserving the
native fitted input in `PBasexResult`. It also makes native fitted input a sparse
linear combination of the already prepared projected basis instead of repeating
the numerical line-of-sight integration during every transform.

After the separation is implemented and verified, a benchmark evaluates whether
coordinate-block process parallelism through joblib's `loky` backend is suitable
for the direct full-detector projection path. Production parallelism remains
outside this change. The benchmark determines whether a subsequent interface
design is justified.

## Public Interface

The transform interface remains:

```python
def transform(
    self,
    image: ArrayLike,
    *,
    rcond: Real = 0.0,
    reconstruct: bool = True,
    progress: ProgressSetting = "auto",
) -> PBasexResult:
```

`PBasexResult` continues to expose `fitted_input` and no longer exposes
`calc_projection`:

```python
result.coefficients
result.fitted_input
result.sliced
result.sampling
```

Full detector projection moves to:

```python
def project(
    self,
    result: PBasexResult,
    *,
    progress: ProgressSetting = "auto",
) -> NDArray[np.floating]:
```

Typical use becomes:

```python
result = model.transform(
    image,
    reconstruct=True,
    progress="auto",
)

calc_projection = model.project(
    result,
    progress="auto",
)
```

`project()` accepts a `PBasexResult` directly and returns one owned, read-only
array with shape `result.image_shape` and the model dtype. No additional public
projection result type is introduced.

This is an intentional breaking change at package version `0.1.0`.
`PBasexResult.calc_projection` is removed without a compatibility alias.

## Native Forward Operator

For every selected Legendre order \(l\), the factorized model owns a sparse native
forward operator \(G_l\). Its columns correspond exactly to the model's selected
radial centers.

The fitted native input is:

\[
F_{\mathrm{native}} = \sum_l G_l c_l,
\]

where \(c_l\) is the coefficient row for order \(l\).

For polar sampling, each \(G_l\) has shape:

```text
n_theta * (rmax + 1), n_centers
```

The linear combination is reshaped to:

```text
n_theta, rmax + 1
```

For Cartesian sampling, each \(G_l\) has shape:

```text
n_valid_right_half_points, n_centers
```

The linear combination is inserted at the canonical right-half grid's `valid`
entries. Entries outside `valid` are zero, preserving the existing
`fitted_input` layout.

Weights and `fit_radius` affect coefficient estimation only. The owned sparse
operator retains the complete native sampling domain, including zero-weight rows
and rows excluded from the least-squares objective. This preserves the current
observable semantics.

## Factorization and Ownership

`PBasexBasis.factorize()` processes every selected order as follows:

1. Obtain the prepared full-native-domain CSR block.
2. Select the model's radial-center columns and make an independent CSR copy.
3. Freeze the copy's `data`, `indices`, and `indptr` arrays.
4. Apply the solver row selector to a temporary view of the full CSR block.
5. Convert the selected solver rows to the dense design block used by the
   existing weighted SVD implementation.
6. Pass both the SVD factors and the complete selected CSR blocks to `PBasex`.

The model owns its sparse operators and does not retain a reference to
`PBasexBasis`. Deleting the source basis after factorization does not affect
transform or projection.

The sparse operator is an internal seam. Callers use `transform()` and
`project()` and do not receive the CSR arrays.

## Model Persistence

The model artifact schema advances from version 3 to version 4. Basis artifact
compatibility is unchanged.

Every model artifact adds one required sparse file per selected order:

```text
model/
    metadata.json
    radial_centers.npy
    weights.npy
    svd_u.npy
    svd_s.npy
    svd_vh.npy
    sampling_grid/
    projected/
        order_0.npz
        order_2.npz
```

Compressed model mode continues to control the SVD factor representation.
Projected order blocks always use SciPy's sparse NPZ representation.

Each projected file is listed in the artifact digest manifest. Loading validates
its required path, digest, CSR shape, dtype, finite data, canonical index format,
and absence of explicit zeros. Unrelated directory entries retain the current
tolerant behavior.

`PBasex.load()` loads metadata, grids, centers, weights, and SVD factors as it
does today. It does not eagerly decompress projected order files. The first
`transform()` that needs an order loads it. A model-instance lock ensures one
successful physical load per order. Concurrent callers reuse the identical
frozen CSR object. A call after a failed load may retry.

Schema version 3 model artifacts are rejected through the existing artifact
version error path and must be regenerated.

## Transform Data Flow

Transform performs:

1. Validate `progress`, `reconstruct`, input image, and `rcond`.
2. Sample the input image on the configured native grid.
3. Apply the optional solver row mask.
4. Solve the weighted SVD system.
5. Reshape coefficients to `(n_orders, n_centers)`.
6. Load each required native CSR operator when necessary.
7. Accumulate `G_l @ coefficients[l]` in canonical order.
8. Build the native `fitted_input` layout.
9. Build radial quantities and the optional inverse Cartesian `sliced` array.
10. Freeze the returned arrays and publish one complete `PBasexResult`.

Transform no longer evaluates any full-detector forward projection.

Transform progress has total:

\[
T =
n_l N_{\mathrm{native}}
+ \mathbf{1}_{\mathrm{reconstruct}}N_{\mathrm{slice}},
\]

where \(N_{\mathrm{native}}\) is the complete native row count and
\(N_{\mathrm{slice}}\) is the number of full-detector pixels satisfying
\(r\leq r_{\max}\). Completing one sparse order multiplication advances progress
by \(N_{\mathrm{native}}\). Slice blocks retain their existing point counts.

## Projection Compatibility Validation

`PBasex.project()` first validates `progress`, then requires `result` to be a
`PBasexResult`. A result is compatible when all of the following match the model:

1. `image_shape`
2. `origin`
3. `rmax`
4. `sampling`
5. `legendre_orders`
6. `radial_centers`
7. coefficient shape
8. floating dtype
9. fitted input native layout

The comparison uses exact equality for discrete metadata and canonical stored
coordinate arrays. A compatible result does not need object identity with a
result previously returned by the same Python model instance. This permits model
save and load round trips.

Wrong result type raises `TypeError`. Incompatible result configuration raises
`ValueError` before numerical work begins.

## Fast Cartesian Projection

For a Cartesian model, let the configured origin column be \(c_x\). Every stored
right-half column \(x\) has reflected coordinate:

\[
x_{\mathrm{reflected}} = 2c_x - x.
\]

If every reflected coordinate is an in-bounds integer detector column,
`project()` constructs the full projection from `result.fitted_input`:

1. Allocate a zero full-detector array.
2. Copy valid right-half fitted values to their integer detector coordinates.
3. Copy the same values to the reflected integer columns.
4. Freeze and return the array.

This path performs no line-of-sight integration and is exact for the canonical
integer and half-integer detector origins.

## Direct Full-Detector Projection

Polar models and Cartesian models whose reflected coordinates do not all map to
integer detector columns use direct numerical projection.

For every full-detector pixel:

\[
x = \mathrm{column} - c_x,
\qquad
y = c_y - \mathrm{row},
\]

\[
r = \sqrt{x^2+y^2},
\qquad
\cos\theta =
\begin{cases}
y/r, & r>0,\\
0, & r=0.
\end{cases}
\]

Pixels with \(r>r_{\max}\) are zero. Every other pixel is evaluated in bounded
coordinate blocks through the existing projection primitives and accumulated in
canonical Legendre-order order. The returned array preserves the model dtype and
is read-only.

Direct projection progress has total:

\[
T = n_l N_{\mathrm{projection}},
\]

where \(N_{\mathrm{projection}}\) counts full-detector pixels satisfying
\(r\leq r_{\max}\). The fast Cartesian path completes immediately after one
bulk update.

An exception or `KeyboardInterrupt` returns no partial array. Reporter threads
are stopped and joined through the existing progress context manager.

## Concurrency

All model configuration, SVD arrays, grid arrays, and loaded CSR arrays remain
read-only. Separate `transform()` and `project()` calls allocate their own result
buffers.

Concurrent transforms may share frozen native operators. Per-order lazy-load
locks prevent duplicate physical loads. Concurrent projections do not share
writable output buffers.

No process-wide cache or hidden strong reference is introduced.

## Process Parallelism Feasibility Benchmark

The approved parallel candidate is coordinate-block process parallelism through
joblib's `loky` backend. Thread parallelism and Legendre-order process
partitioning are outside this benchmark.

The serial direct path is the baseline. The experimental process path partitions
the canonical inside-pixel index array into contiguous coordinate blocks. Each
worker:

1. Receives one coordinate block and read-only model parameters.
2. Evaluates every selected Legendre order for those coordinates.
3. Accumulates the coefficient-weighted values locally.
4. Returns only a one-dimensional projection block.

The coordinator writes returned blocks into disjoint positions of the final
array. Workers never return projected basis matrices. Joblib uses:

```python
parallel_config(
    backend="loky",
    inner_max_num_threads=1,
)
```

The benchmark lives at:

```text
benchmarks/benchmark_calc_projection_parallel.py
```

It covers:

```text
image_shape          (120, 120) and (240, 240)
legendre_orders      [0, 2, 4, 6]
radial_step          2
dtype                float64
projection_step      0.1
worker counts        1, 2, and 4
warmup               1
timed repetitions    3
direct polar path    required
subpixel Cartesian   required
```

The benchmark records raw and median wall times, speedups against serial,
numerical equivalence, peak RSS, system information, dependency versions, and
BLAS configuration. A Markdown report is written to:

```text
docs/superpowers/reports/2026-07-30-calc-projection-parallel.md
```

Production process parallelism is considered feasible only when:

1. Every process result matches serial within the existing dtype-specific
   numerical tolerances.
2. Two workers reach at least `1.5` median speedup in both `240 x 240` cases.
3. Four workers are not more than `10%` slower than two workers.
4. Peak RSS does not exceed `2.5` times serial peak RSS.

If any condition fails, `PBasex.project()` remains serial and does not gain an
`n_jobs` parameter. The report records the observed bottleneck. Meeting the
conditions establishes feasibility but does not add production parallelism in
this change; a subsequent interface design must decide how users request worker
counts.

## Testing

Tests at the public interfaces cover:

1. `PBasexResult` retains `fitted_input` and no longer has
   `calc_projection`.
2. Polar and Cartesian fitted inputs equal independent projected-basis linear
   combinations.
3. Zero-weight and `fit_radius` configurations still return fitted values across
   the complete native domain.
4. `model.project(result)` returns an owned, read-only array with
   `image_shape`.
5. Canonical Cartesian projection uses exact right-to-left reflection.
6. Polar and arbitrary-subpixel Cartesian models use direct numerical
   projection.
7. Odd Legendre orders preserve top-bottom antisymmetry.
8. Wrong result types and incompatible results fail before projection work.
9. In-memory, compressed, and uncompressed model round trips preserve fitted
   and projected outputs.
10. Model schema version 3 is rejected.
11. Projected order files are validated for digest, shape, dtype, finiteness,
    canonical CSR format, and explicit zeros.
12. Loaded models defer CSR decompression until transform.
13. Concurrent first transforms perform one physical load per order.
14. Progress totals and cleanup follow the revised transform and project work.
15. The parallel benchmark smoke mode runs in CI without asserting
    machine-specific speedup.

The complete suite, Ruff lint, Ruff format check, and package build must pass.

## Out of Scope

This change does not:

1. Add production `n_jobs` configuration to `PBasex` or `project()`.
2. Add GPU execution.
3. Interpolate a polar fitted input onto the full detector grid.
4. Change basis preparation numerics.
5. Change SVD factorization or coefficient solving.
6. Add a process-wide projection cache.
