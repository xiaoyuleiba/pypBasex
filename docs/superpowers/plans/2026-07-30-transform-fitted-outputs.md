# Transform Fitted Outputs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every transform return the native-grid fit and a directly evaluated full-detector projection, rename the inverse slice to `sliced`, reconstruct it by default, and report determinate transform progress.

**Architecture:** Add a focused forward-output module that evaluates projected basis functions in bounded coordinate blocks and linearly combines them with fitted coefficients. Keep `PBasex` self-contained by persisting the projection integration settings, orchestrate all output work inside one transform progress reporter, and let `result.py` remain responsible for radial quantities and bounded inverse-slice construction.

**Tech Stack:** Python 3.14, NumPy, SciPy, pytest, Ruff, the existing pypBasex projection kernels, sampling grids, artifact validation, and private progress reporter.

---

## Working Tree Constraint

The unrelated tracked file
`docs/superpowers/specs/2026-07-30-tolerant-artifact-directory-design.md` belongs
to another task. Do not edit or revert it. Every commit in this plan uses
`git commit --only` with exact feature paths so concurrent unrelated work remains
untouched.

### Task 1: Direct forward-fit evaluation

**Files:**

* Create: `src/pypbasex/forward.py`
* Create: `tests/test_forward.py`

- [ ] **Step 1: Write failing polar and Cartesian linear-combination tests**

Create `tests/test_forward.py` with independent expected values from the existing
projection primitives:

```python
import numpy as np

import pypbasex.forward as forward_module
from pypbasex.forward import build_fitted_outputs
from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
from pypbasex.projection import project_cartesian_block, project_polar_block
from pypbasex.sampling import cartesian_sampling_grid


def test_polar_fitted_input_is_direct_projected_basis_combination() -> None:
    geometry = DetectorGeometry.create((7, 7), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    centers = np.array([0.0, 2.0])
    orders = np.array([0, 1], dtype=np.int64)
    coefficients = np.array([[1.0, 0.25], [-0.5, 0.75]])

    fitted_input, calc_projection = build_fitted_outputs(
        geometry=geometry,
        grid=grid,
        radial_centers=centers,
        legendre_orders=orders,
        coefficients=coefficients,
        fwhm=2.0,
        projection_step=0.05,
        projection_cutoff=10.0,
    )

    expected = np.zeros((4, 3))
    cosine = np.cos(grid.theta)
    for order_index, order in enumerate(orders):
        block = project_polar_block(
            grid.radii,
            cosine,
            centers,
            int(order),
            fwhm=2.0,
            projection_step=0.05,
            projection_cutoff=10.0,
        )
        expected += block @ coefficients[order_index]

    np.testing.assert_allclose(fitted_input, expected, rtol=1e-13, atol=1e-13)
    assert calc_projection.shape == geometry.image_shape


def test_cartesian_fitted_input_is_extracted_from_calculated_projection() -> None:
    geometry = DetectorGeometry.create(
        (7, 7),
        origin=(3.0, 2.75),
        rmax=2,
    )
    grid = cartesian_sampling_grid(geometry)
    fitted_input, calc_projection = build_fitted_outputs(
        geometry=geometry,
        grid=grid,
        radial_centers=np.array([0.0, 2.0]),
        legendre_orders=np.array([0, 1], dtype=np.int64),
        coefficients=np.array([[1.0, 0.25], [-0.5, 0.75]]),
        fwhm=2.0,
        projection_step=0.05,
        projection_cutoff=10.0,
    )

    row_indices = grid.rows.astype(np.intp)
    column_indices = grid.columns.astype(np.intp)
    expected = calc_projection[row_indices, column_indices]
    expected = np.where(grid.valid, expected, 0.0)

    np.testing.assert_allclose(fitted_input, expected, rtol=0.0, atol=0.0)
```

- [ ] **Step 2: Run the new tests and verify the missing-module failure**

Run:

```bash
uv run pytest tests/test_forward.py -v
```

Expected: collection fails because `pypbasex.forward` does not exist.

- [ ] **Step 3: Implement bounded direct forward evaluation**

Create `src/pypbasex/forward.py` with this public-to-package interface:

```python
"""Direct forward-fit evaluation on native and full detector grids."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Real
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pypbasex._validation import floating_dtype as _floating_dtype
from pypbasex.geometry import DetectorGeometry, PolarSamplingGrid
from pypbasex.projection import project_cartesian_block, project_polar_block
from pypbasex.sampling import CartesianSamplingGrid

ProgressAdvance: TypeAlias = Callable[[int], None]
_FORWARD_BASIS_ELEMENTS = 1 << 20


def build_fitted_outputs(
    *,
    geometry: DetectorGeometry,
    grid: PolarSamplingGrid | CartesianSamplingGrid,
    radial_centers: ArrayLike,
    legendre_orders: ArrayLike,
    coefficients: ArrayLike,
    fwhm: Real,
    projection_step: Real,
    projection_cutoff: Real,
    dtype: object = np.float64,
    advance: ProgressAdvance | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    resolved_dtype = _floating_dtype(dtype)
    centers = np.asarray(radial_centers, dtype=resolved_dtype)
    orders = np.asarray(legendre_orders, dtype=np.int64)
    coefficient_values = np.asarray(coefficients, dtype=resolved_dtype)
    update = advance if advance is not None else lambda completed: None

    rows, columns = np.indices(geometry.image_shape, dtype=resolved_dtype)
    origin_row = resolved_dtype.type(geometry.origin[0])
    origin_column = resolved_dtype.type(geometry.origin[1])
    x = columns - origin_column
    y = origin_row - rows
    radii = np.hypot(x, y)
    cosine = np.zeros_like(radii)
    np.divide(y, radii, out=cosine, where=radii > 0.0)

    calc_flat = np.zeros(radii.size, dtype=resolved_dtype)
    inside = np.flatnonzero(radii.ravel() <= geometry.rmax)
    full_block_size = max(1, _FORWARD_BASIS_ELEMENTS // centers.size)
    for order_index, order in enumerate(orders):
        for start in range(0, inside.size, full_block_size):
            selected = inside[start : start + full_block_size]
            projected = project_cartesian_block(
                radii.ravel()[selected],
                cosine.ravel()[selected],
                centers,
                int(order),
                fwhm=fwhm,
                projection_step=projection_step,
                projection_cutoff=projection_cutoff,
                dtype=resolved_dtype,
            )
            calc_flat[selected] += projected @ coefficient_values[order_index]
            update(int(selected.size))
    calc_projection = calc_flat.reshape(geometry.image_shape)

    if isinstance(grid, CartesianSamplingGrid):
        row_indices = grid.rows.astype(np.intp)
        column_indices = grid.columns.astype(np.intp)
        fitted_input = calc_projection[row_indices, column_indices].copy()
        fitted_input[~grid.valid] = 0.0
        return fitted_input, calc_projection

    if not isinstance(grid, PolarSamplingGrid):
        raise TypeError("grid must be a PolarSamplingGrid or CartesianSamplingGrid")
    fitted_input = np.zeros(
        (grid.theta.size, grid.radii.size),
        dtype=resolved_dtype,
    )
    theta_block_size = max(
        1,
        _FORWARD_BASIS_ELEMENTS // (grid.radii.size * centers.size),
    )
    detector_cosine = np.cos(grid.theta).astype(resolved_dtype, copy=False)
    for order_index, order in enumerate(orders):
        for start in range(0, grid.theta.size, theta_block_size):
            stop = min(start + theta_block_size, grid.theta.size)
            projected = project_polar_block(
                grid.radii,
                detector_cosine[start:stop],
                centers,
                int(order),
                fwhm=fwhm,
                projection_step=projection_step,
                projection_cutoff=projection_cutoff,
                dtype=resolved_dtype,
            )
            fitted_input[start:stop] += projected @ coefficient_values[order_index]
            update((stop - start) * grid.radii.size)
    return fitted_input, calc_projection
```

Use explicit validation consistent with existing package functions before any
division or block-size calculation. Reject empty or incorrectly shaped centers,
orders, and coefficients with stable messages. Validate the grid type against the
geometry-facing output shape.

- [ ] **Step 4: Add bounded-memory, dtype, sign, and progress-count tests**

Add tests that monkeypatch `_FORWARD_BASIS_ELEMENTS`, record the largest
`project_cartesian_block` and `project_polar_block` output dimensions, and assert
the temporary basis element count never exceeds the configured bound. Add:

```python
def test_forward_outputs_preserve_float32() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    outputs = build_fitted_outputs(
        geometry=geometry,
        grid=polar_sampling_grid(geometry, n_theta=4, dtype=np.float32),
        radial_centers=np.array([1.0], dtype=np.float32),
        legendre_orders=np.array([1], dtype=np.int64),
        coefficients=np.array([[2.0]], dtype=np.float32),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
        dtype=np.float32,
    )
    assert all(output.dtype == np.float32 for output in outputs)


def test_forward_progress_counts_completed_point_order_pairs() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    increments: list[int] = []
    build_fitted_outputs(
        geometry=geometry,
        grid=grid,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([0, 1], dtype=np.int64),
        coefficients=np.array([[1.0], [2.0]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
        advance=increments.append,
    )
    inside = 13
    native = 4 * 3
    assert sum(increments) == 2 * (inside + native)
```

Also assert an odd-only calculated projection changes sign between coordinates
`(row=0, column=cx)` and `(row=4, column=cx)`.

- [ ] **Step 5: Run the forward tests**

Run:

```bash
uv run pytest tests/test_forward.py -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit the forward evaluator**

```bash
git add src/pypbasex/forward.py tests/test_forward.py
git commit --only src/pypbasex/forward.py tests/test_forward.py -m "feat: evaluate fitted forward outputs"
```

### Task 2: Result field rename and bounded slice progress

**Files:**

* Modify: `src/pypbasex/result.py`
* Modify: `tests/test_result.py`

- [ ] **Step 1: Change result tests to the approved API**

Introduce a test helper that supplies fitted arrays:

```python
def _fitted_arrays(
    geometry: DetectorGeometry,
    dtype: object = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.ones((2, geometry.rmax + 1), dtype=dtype),
        np.ones(geometry.image_shape, dtype=dtype),
    )
```

Pass `fitted_input`, `calc_projection`, and `sampling="polar"` into every
`build_result()` call. Replace every `result.reconstructed` assertion with
`result.sliced`. Add:

```python
def test_result_uses_new_fitted_and_slice_field_names() -> None:
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    fitted_input, calc_projection = _fitted_arrays(geometry)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        fitted_input=fitted_input,
        calc_projection=calc_projection,
        sampling="polar",
    )

    assert result.fitted_input.shape == (2, 2)
    assert result.calc_projection.shape == (3, 3)
    assert result.sliced is not None
    assert result.sampling == "polar"
    assert not hasattr(result, "reconstructed")
```

- [ ] **Step 2: Run result tests and verify the API failure**

Run:

```bash
uv run pytest tests/test_result.py -v
```

Expected: tests fail because the new keywords and fields do not exist.

- [ ] **Step 3: Implement the result API and default slice**

In `PBasexResult`, replace `reconstructed` with:

```python
fitted_input: NDArray[np.floating]
calc_projection: NDArray[np.floating]
sliced: NDArray[np.floating] | None
sampling: str
```

Change `build_result()` to accept:

```python
fitted_input: ArrayLike,
calc_projection: ArrayLike,
sampling: str,
reconstruct: bool = True,
dtype: object = np.float64,
advance: Callable[[int], None] | None = None,
```

Validate `sampling in ("polar", "cartesian")`, require
`calc_projection.shape == geometry.image_shape`, require a two-dimensional
`fitted_input`, and require both fitted arrays to contain finite values. Copy and
freeze them in the returned result.

Rename every local `reconstructed` variable to `sliced`. Initialize the complete
slice to zero, evaluate only flat indices satisfying `cartesian_radii <= rmax`,
and call `advance(int(selected.size))` only after a completed slice block is
stored. Preserve `_RECONSTRUCTION_BASIS_ELEMENTS`.

- [ ] **Step 4: Add exact slice progress and ownership tests**

Add:

```python
def test_slice_progress_counts_only_pixels_inside_rmax() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    fitted_input, calc_projection = _fitted_arrays(geometry)
    increments: list[int] = []
    build_result(
        geometry=geometry,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        fitted_input=fitted_input,
        calc_projection=calc_projection,
        sampling="polar",
        advance=increments.append,
    )
    assert sum(increments) == 13
```

Mutate caller-owned fitted arrays after construction and assert the result retains
the original values. Include `fitted_input`, `calc_projection`, and `sliced` in
the read-only and dtype checks. Add validation cases for invalid sampling, fitted
rank, fitted shape, and non-finite fitted values.

- [ ] **Step 5: Run result tests**

Run:

```bash
uv run pytest tests/test_result.py -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit the result API**

```bash
git add src/pypbasex/result.py tests/test_result.py
git commit --only src/pypbasex/result.py tests/test_result.py -m "feat: return fitted outputs and sliced result"
```

### Task 3: Persist projection integration settings in models

**Files:**

* Modify: `src/pypbasex/model.py`
* Modify: `src/pypbasex/basis_model.py`
* Modify: `tests/test_model.py`
* Modify: `tests/test_basis_model.py`

- [ ] **Step 1: Write failing model configuration and round-trip tests**

Add model tests:

```python
def test_model_owns_projection_integration_settings() -> None:
    basis = _prepare_basis(
        projection_step=0.05,
        projection_cutoff=8.0,
    )
    model = basis.factorize()
    assert model.projection_step == 0.05
    assert model.projection_cutoff == 8.0


def test_model_round_trip_preserves_projection_integration_settings(
    tmp_path,
) -> None:
    model = _prepare_basis(
        projection_step=0.05,
        projection_cutoff=8.0,
    ).factorize()
    target = tmp_path / "model"
    model.save(target)
    loaded = PBasex.load(target)
    assert loaded.projection_step == 0.05
    assert loaded.projection_cutoff == 8.0
```

Extend malformed metadata parameterization with zero, negative, infinite,
Boolean, and string values for both fields. Update schema assertions to expect
model schema 3 while leaving basis schema 2.

- [ ] **Step 2: Run persistence tests and verify missing attributes**

Run:

```bash
uv run pytest tests/test_model.py tests/test_basis_model.py -q
```

Expected: the new attribute tests fail.

- [ ] **Step 3: Thread settings through construction**

In `PBasex`:

* add `projection_step` and `projection_cutoff` to `__slots__`;
* add both required float arguments to `__init__()` and `_create_validated()`;
* validate both through the existing positive finite real-number helper;
* freeze them through the existing immutable instance construction;
* set `_SCHEMA_VERSION = 3`.

In `PBasexBasis.factorize()`, pass:

```python
projection_step=self.projection_step,
projection_cutoff=self.projection_cutoff,
```

to `PBasex._create_validated()`.

- [ ] **Step 4: Write and load schema 3 metadata**

Add both keys to the model load `required_keys`, validate their values before
constructing the model, and include:

```python
"projection_step": model.projection_step,
"projection_cutoff": model.projection_cutoff,
```

in `_write_model_artifact()` metadata. Do not change the basis artifact schema.

- [ ] **Step 5: Run model and basis tests**

Run:

```bash
uv run pytest tests/test_model.py tests/test_basis_model.py -q
```

Expected: all tests pass.

- [ ] **Step 6: Commit persistence changes**

```bash
git add src/pypbasex/model.py src/pypbasex/basis_model.py tests/test_model.py tests/test_basis_model.py
git commit --only src/pypbasex/model.py src/pypbasex/basis_model.py tests/test_model.py tests/test_basis_model.py -m "feat: persist model projection settings"
```

### Task 4: Transform orchestration and progress

**Files:**

* Modify: `src/pypbasex/_progress.py`
* Modify: `src/pypbasex/solver.py`
* Modify: `src/pypbasex/model.py`
* Modify: `tests/test_progress.py`
* Modify: `tests/test_solver.py`
* Modify: `tests/test_model.py`

- [ ] **Step 1: Write failing progress and default-output tests**

Add `"transform"` reporter coverage in `tests/test_progress.py`:

```python
def test_transform_reporter_formats_determinate_progress() -> None:
    clock = _Clock()
    renderer = _Renderer()
    reporter = _ProgressReporter(
        "transform",
        total=10,
        renderer=renderer,
        clock=clock,
        interval=3600.0,
    )
    with reporter:
        clock.now = 2.0
        reporter.advance(4)
        reporter._refresh()
    assert "transform: 4/10 40%" in renderer.lines[-2]
    assert renderer.lines[-1] == (
        "transform: 10/10 100% [elapsed 00:02, remaining 00:00]"
    )
```

Add transform tests:

```python
def test_transform_defaults_to_fitted_outputs_and_slice() -> None:
    model = _prepare_basis().factorize()
    result = model.transform(np.ones((10, 10)), progress=False)
    assert result.fitted_input.ndim == 2
    assert result.calc_projection.shape == (10, 10)
    assert result.sliced is not None
    assert not hasattr(result, "reconstructed")


def test_transform_can_skip_slice_only() -> None:
    model = _prepare_basis().factorize()
    result = model.transform(
        np.ones((10, 10)),
        reconstruct=False,
        progress=False,
    )
    assert result.fitted_input.ndim == 2
    assert result.calc_projection.shape == (10, 10)
    assert result.sliced is None
```

Parameterize expected native shapes for polar and Cartesian backends.

- [ ] **Step 2: Run focused tests and verify failures**

Run:

```bash
uv run pytest tests/test_progress.py tests/test_model.py::TestPBasexTransform -v
```

Expected: failures show the unsupported operation, missing progress keyword, old
default, and missing output fields.

- [ ] **Step 3: Centralize `rcond` validation**

In `src/pypbasex/solver.py`, extract the existing checks into:

```python
def validate_rcond(rcond: Real) -> float:
    if isinstance(rcond, bool) or not isinstance(rcond, Real):
        raise TypeError("rcond must be a real number")
    resolved = float(rcond)
    if not np.isfinite(resolved) or resolved < 0.0:
        raise ValueError("rcond must be finite and nonnegative")
    return resolved
```

Make `solve_weighted()` call `validate_rcond()` and use its returned value. Add
direct tests covering accepted zero, positive values, Boolean, non-real, negative,
NaN, and infinity.

- [ ] **Step 4: Extend the progress operation type**

Define one private type alias in `_progress.py`:

```python
ProgressOperation: TypeAlias = Literal["prepare", "factorize", "transform"]
```

Use it in `_ProgressReporter` and `_make_progress_reporter`. Do not change current
text rendering, ETA snapshot behavior, error isolation, or thread lifecycle.

- [ ] **Step 5: Implement transform progress total and orchestration**

Change the transform signature to:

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

Validate `progress` with `_validate_progress()` and validate `rcond` before
creating the reporter. Preserve current image rank and shape checks.

Compute the exact total before entering the reporter:

```python
rows, columns = np.indices(self.geometry.image_shape, dtype=self.dtype)
radius = np.hypot(
    columns - self.geometry.origin[1],
    self.geometry.origin[0] - rows,
)
inside_count = int(np.count_nonzero(radius <= self.geometry.rmax))
native_extra = (
    self._grid.theta.size * self._grid.radii.size
    if isinstance(self._grid, PolarSamplingGrid)
    else 0
)
total = (
    self.legendre_orders.size * (inside_count + native_extra)
    + (inside_count if reconstruct else 0)
)
```

Inside one `with reporter:` block:

1. sample and solve as before;
2. call `build_fitted_outputs(..., advance=reporter.advance)`;
3. call `build_result()` with the two fitted arrays, `sampling=self.sampling`,
   `reconstruct=reconstruct`, and `advance=reporter.advance`;
4. return only the complete result.

- [ ] **Step 6: Test exact totals, validation order, cleanup, and equivalence**

Monkeypatch `pypbasex.model._make_progress_reporter` with a recording context
manager. For a `(5, 5)`, `rmax=2`, two-order polar model with `n_theta=4`, assert:

```python
inside_count = 13
native_count = 4 * 3
expected_total = 2 * (inside_count + native_count) + inside_count
assert reporter.total == expected_total
assert sum(reporter.increments) == expected_total
```

For Cartesian, assert `native_extra == 0`. For `reconstruct=False`, assert the
slice term is absent. Add invalid `progress` cases matching `prepare()` and
`factorize()`.

Patch the forward builder to raise `RuntimeError("projection failure")` and assert
the reporter exits without a completed result. Repeat with `KeyboardInterrupt`.
Compare every numerical result field for `progress=True` and `progress=False`.

- [ ] **Step 7: Run transform, progress, solver, and result tests**

Run:

```bash
uv run pytest tests/test_progress.py tests/test_solver.py tests/test_forward.py tests/test_result.py tests/test_model.py -q
```

Expected: all tests pass.

- [ ] **Step 8: Commit transform orchestration**

```bash
git add src/pypbasex/_progress.py src/pypbasex/solver.py src/pypbasex/model.py tests/test_progress.py tests/test_solver.py tests/test_model.py
git commit --only src/pypbasex/_progress.py src/pypbasex/solver.py src/pypbasex/model.py tests/test_progress.py tests/test_solver.py tests/test_model.py -m "feat: report fitted transform progress"
```

### Task 5: Regression coverage and documentation

**Files:**

* Modify: `tests/test_model.py`
* Modify: `tests/test_concurrency.py`
* Modify: `README.md`
* Modify: `docs/superpowers/specs/2026-07-21-pbasex-core-design.md`
* Modify: `docs/superpowers/specs/2026-07-30-progress-reporting-design.md`

- [ ] **Step 1: Add fit-radius, zero-weight, odd-order, and load regressions**

Extend the existing known-coefficient tests to compare `fitted_input` against the
independently assembled prepared basis:

```python
expected_rectangle = np.zeros(cart_grid.valid.shape)
expected_rectangle[cart_grid.valid] = G @ result.coefficients.ravel()
np.testing.assert_allclose(
    result.fitted_input,
    expected_rectangle,
    rtol=1e-12,
    atol=1e-12,
)
```

Use the same assignment after factorization with a `fit_radius` and with a
zero-weight region, showing output evaluation is not masked by the least-squares
selection. After save and load, compare `fitted_input`, `calc_projection`, and
`sliced`.

For an odd-only model, compare algebraically symmetric full-detector coordinates:

```python
np.testing.assert_allclose(
    result.calc_projection[row_top, column],
    -result.calc_projection[row_bottom, column],
)
np.testing.assert_allclose(
    result.sliced[row_top, column],
    -result.sliced[row_bottom, column],
)
```

- [ ] **Step 2: Run regression tests**

Run:

```bash
uv run pytest tests/test_model.py tests/test_concurrency.py -q
```

Expected: all tests pass.

- [ ] **Step 3: Update user documentation**

Update README progress examples to include:

```python
result = model.transform(
    image,
    reconstruct=True,
    progress="auto",
)

fitted_input = result.fitted_input
calc_projection = result.calc_projection
sliced = result.sliced
```

Document both native layouts, the full Cartesian coordinate equations, zeroing
outside `rmax`, direct rather than interpolated forward evaluation, the default
slice behavior, and `reconstruct=False`.

Change the artifact paragraph to distinguish basis schema 2 from model schema 3.
Remove every statement that transform remains silent.

- [ ] **Step 4: Update design records**

In the core design result section, replace the optional reconstructed field with
the approved fitted and slice fields and their shapes. In the older progress design,
mark its transform-silence statement as superseded by:

```text
Superseded on 2026-07-30 by
`2026-07-30-transform-fitted-outputs-design.md`: transform now reports
determinate progress while producing direct fitted outputs.
```

Keep historical preparation and factorization decisions intact.

- [ ] **Step 5: Run documentation and focused regression checks**

Run:

```bash
rg -n "reconstructed|transform\\(\\).*silent|transform.*remains silent" README.md src tests docs/superpowers/specs
uv run pytest tests/test_model.py tests/test_result.py tests/test_progress.py -q
```

Expected: `reconstructed` appears only in explicitly historical context or the
test asserting its removal; no active documentation recommends it. Focused tests
pass.

- [ ] **Step 6: Commit regressions and documentation**

```bash
git add tests/test_model.py tests/test_concurrency.py README.md docs/superpowers/specs/2026-07-21-pbasex-core-design.md docs/superpowers/specs/2026-07-30-progress-reporting-design.md
git commit --only tests/test_model.py tests/test_concurrency.py README.md docs/superpowers/specs/2026-07-21-pbasex-core-design.md docs/superpowers/specs/2026-07-30-progress-reporting-design.md -m "docs: explain transform fitted outputs"
```

### Task 6: Full verification

**Files:**

* Modify only files already listed if verification reveals a defect

- [ ] **Step 1: Run the complete test suite**

```bash
uv run pytest
```

Expected: zero failures.

- [ ] **Step 2: Run Ruff lint**

```bash
uv run ruff check .
```

Expected: exit status 0 with no diagnostics.

- [ ] **Step 3: Run Ruff formatting verification**

```bash
uv run ruff format --check .
```

Expected: all files already formatted.

- [ ] **Step 4: Build both distributions**

```bash
uv build
```

Expected: source and wheel distributions are produced under `dist/`.

- [ ] **Step 5: Inspect the final diff and repository status**

```bash
git status --short
git diff --check
git log --oneline -8
```

Expected: no uncommitted feature changes, no whitespace errors, and the unrelated
tolerant-artifact design remains untouched.
