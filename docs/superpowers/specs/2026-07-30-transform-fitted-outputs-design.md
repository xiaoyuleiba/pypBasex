# Transform Fitted Outputs Design

**Date:** 2026-07-30

**Status:** Approved for implementation planning

## Purpose

`PBasex.transform()` currently returns fitted coefficients, radial quantities, and
an optional inverse-reconstructed Cartesian slice. It does not return either the
fit evaluated on the solver's native sampling grid or the corresponding calculated
projection on the full detector grid.

This change makes every transform return both forward-fit representations. It also
renames the reconstructed slice field, enables slice reconstruction by default, and
adds progress reporting to the longer transform workflow.

## Public API

The transform signature becomes:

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

`progress` follows the existing `prepare()` and `factorize()` convention:

* `"auto"` displays progress in a Jupyter kernel or interactive terminal and
  remains silent in other environments.
* `True` forces progress display.
* `False` disables progress reporting without creating a renderer or monitoring
  thread.

`reconstruct=True` is the new default. Passing `reconstruct=False` skips only the
inverse slice calculation. Both fitted outputs are always calculated.

`PBasexResult` exposes:

```python
result.fitted_input
result.calc_projection
result.sliced
result.sampling
```

The existing `reconstructed` field is removed without a compatibility alias.

## Result Semantics

### Native fitted input

`fitted_input` contains the fitted forward model on the solver's native sampling
grid.

For `sampling="polar"`, its shape is:

```text
(n_theta, rmax + 1)
```

The first axis follows the canonical angular samples
\(\theta_i=i\pi/n_\theta\), and the second axis follows integer detector radii.

For `sampling="cartesian"`, its shape is:

```text
(n_rows, n_right_columns)
```

This is the canonical right-half Cartesian solver rectangle. Values with
\(r>r_{\max}\) are zero. The returned `sampling` field identifies which layout
applies.

### Calculated projection

`calc_projection` is the fitted forward projection evaluated directly on the full
input detector grid. Its shape always equals `image.shape`.

For a detector pixel at `(row, column)` and origin
\((c_y,c_x)\), evaluation uses:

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

Pixels with \(r>r_{\max}\) are zero. Every other pixel is evaluated through the
same numerical line-of-sight projection convention used to prepare the model.

### Inverse slice

`sliced` replaces `reconstructed`. It is the inverse-reconstructed Cartesian
distribution evaluated from the unprojected Gaussian radial and Legendre angular
bases. Its shape equals `image.shape`, and values with \(r>r_{\max}\) are zero.

When `reconstruct=False`, `sliced` is `None`.

All result arrays preserve the model's `float32` or `float64` dtype. Result arrays
are owned by the result and are read-only.

## Model Configuration and Persistence

Direct forward evaluation requires the numerical integration settings used to
prepare the projected basis. `PBasex` therefore gains immutable
`projection_step` and `projection_cutoff` attributes.

`PBasexBasis.factorize()` passes both settings into the model. Model save and load
include both values in metadata and validate that they are finite and positive.
The model artifact schema advances from version 2 to version 3. Version 2 model
artifacts are rejected through the existing version error path and must be
regenerated. Basis artifact compatibility is unchanged.

The model does not retain the prepared projected basis or an additional dense
design matrix. Its persistent numerical arrays remain the economy SVD factors,
weights, radial centers, row mask when present, and sampling grid.

## Transform Data Flow

Transform performs these stages in order:

1. Validate `progress`, `reconstruct`, the input image, and `rcond`.
2. Sample the input image on the configured native grid.
3. Apply the optional solver-row mask.
4. Solve the weighted SVD system and reshape the coefficient vector to
   `(n_orders, n_centers)`.
5. Evaluate `calc_projection` on all full-detector pixels satisfying
   \(r\leq r_{\max}\).
6. Produce `fitted_input`.
7. Build radial quantities and, when requested, `sliced`.
8. Freeze the returned arrays and publish one complete `PBasexResult`.

For each output coordinate \(q\), the forward fit is:

\[
F(q)=\sum_l\sum_k c_{lk}G_{lk}(q),
\]

where \(G_{lk}(q)\) is evaluated with `projection_step`,
`projection_cutoff`, `fwhm`, the selected radial center \(k\), and Legendre
order \(l\).

Forward evaluation is divided into bounded coordinate blocks. Each temporary
projected basis block has shape `(n_block_points, n_centers)` for one Legendre
order. The implementation never materializes an
`(n_orders, n_centers, n_pixels)` temporary.

For the Cartesian backend, `fitted_input` is extracted from the exact
`calc_projection` values at the right-half integer detector coordinates. The
continuous forward model is symmetric across the detector's \(x=0\) axis, so the
positive-side value equals its reflected-side value even when the configured
origin is subpixel.

For the polar backend, `fitted_input` is evaluated separately and directly on the
polar grid through bounded angular blocks. It is not interpolated from
`calc_projection`.

Weights and `fit_radius` affect coefficient estimation only. Both fitted outputs
evaluate the resulting model throughout their complete configured domains,
including coordinates excluded from the least-squares objective.

## Progress Reporting

`transform()` uses the existing private reporter architecture with operation name
`"transform"`.

The determinate progress total is:

\[
T =
n_l N_{\mathrm{projection}}
+ n_l N_{\mathrm{native,extra}}
+ \mathbf{1}_{\mathrm{reconstruct}}N_{\mathrm{slice}},
\]

where:

* \(n_l\) is the selected Legendre-order count;
* \(N_{\mathrm{projection}}\) is the count of full detector pixels satisfying
  \(r\leq r_{\max}\);
* \(N_{\mathrm{native,extra}}\) is `n_theta * (rmax + 1)` for the polar backend
  and zero for the Cartesian backend;
* \(N_{\mathrm{slice}}\) is the count of full detector pixels satisfying
  \(r\leq r_{\max}\).

Forward-projection progress advances after a complete coordinate and order block
has been evaluated and accumulated. Slice progress advances after a complete
pixel block has been evaluated and stored.

The display follows the existing determinate format:

```text
transform: 18432/92160 20% [elapsed 00:08, remaining 00:32]
```

Successful completion forces a final `100%` display. Ordinary exceptions and
`KeyboardInterrupt` stop and join the monitoring thread without publishing a
partial result. Renderer failures remain isolated from numerical execution.

## Validation and Failure Semantics

`progress` validation occurs before reporter creation and expensive work. It
accepts only `"auto"`, exact `True`, or exact `False`.

`reconstruct` continues to require an exact Boolean. Image dimensionality, image
shape, finite sampling values, and `rcond` retain their existing validation
behavior.

Forward projection errors propagate with their original type and message. No
partially populated `PBasexResult` is returned after any sampling, solve, forward
projection, native-grid evaluation, or slice failure.

## Testing

Result and transform tests cover:

* `sliced` being present when `reconstruct` is omitted;
* `sliced is None` when `reconstruct=False`;
* direct removal of the `reconstructed` field;
* both `fitted_input` layouts;
* `calc_projection.shape == image.shape`;
* exact linear combinations against independently generated projected bases;
* polar and Cartesian backends;
* odd Legendre-order top-bottom signs;
* non-default and subpixel origins;
* `fit_radius` and zero solver weights;
* `float32` preservation;
* result ownership and read-only arrays;
* bounded forward-projection and slice temporary sizes;
* model save and load with both projection integration settings;
* rejection of old and malformed model artifact metadata;
* progress argument validation;
* exact transform progress totals;
* success, ordinary-exception, and `KeyboardInterrupt` reporter cleanup;
* numerical equivalence with progress enabled and disabled.

Documentation updates cover the README, the core design, and the previous progress
design's statement that `transform()` remains silent.

Final verification runs:

```text
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```
