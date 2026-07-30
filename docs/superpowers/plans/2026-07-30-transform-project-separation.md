# Transform and Projection Separation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Separate full-detector projection from `PBasex.transform()`, generate native fitted input through model-owned sparse operators, add `PBasex.project(result)`, persist those operators, and measure `loky` coordinate-block parallel feasibility.

**Architecture:** `PBasexBasis.factorize()` transfers selected full-native-domain CSR blocks into an independent `PBasex`. Transform combines those blocks with solved coefficients and returns `PBasexResult` without `calc_projection`. `PBasex.project()` validates the result, reflects canonical Cartesian native output when exact, and otherwise calls the bounded direct projection implementation. Model schema 4 persists CSR blocks and loads them lazily.

**Tech Stack:** Python 3.14, NumPy, SciPy sparse arrays, pytest, joblib `loky`, Ruff, uv

---

## File Structure

| File | Responsibility |
|---|---|
| `src/pypbasex/result.py` | Immutable transform result without full projection |
| `src/pypbasex/forward.py` | Native sparse combination, exact Cartesian reflection, direct full projection |
| `src/pypbasex/model.py` | Transform, project, model CSR ownership, lazy loading, persistence |
| `src/pypbasex/basis_model.py` | Transfer selected full-native CSR blocks during factorization |
| `src/pypbasex/_artifact_io.py` | Schema 4 required-file calculation |
| `src/pypbasex/_progress.py` | Accept the `project` operation name |
| `tests/test_result.py` | Result contract |
| `tests/test_forward.py` | Forward numerical primitives |
| `tests/test_model.py` | Public transform, project, and persistence behavior |
| `tests/test_basis_model.py` | Factorization ownership and full-domain selection |
| `tests/test_concurrency.py` | Lazy model CSR loading under concurrent transforms |
| `benchmarks/benchmark_calc_projection_parallel.py` | Serial versus `loky` feasibility benchmark |
| `tests/test_calc_projection_benchmark.py` | Benchmark CLI smoke coverage |
| `docs/superpowers/reports/2026-07-30-calc-projection-parallel.md` | Measured feasibility decision |
| `README.md` | Public workflow and resource ownership |

### Task 1: Remove Full Projection from the Result Contract

**Files:**

- Modify: `tests/test_result.py`
- Modify: `src/pypbasex/result.py`

- [ ] **Step 1: Write the failing result contract test**

Replace the fitted-array helper with one native array and add this focused test:

```python
def _fitted_input(
    geometry: DetectorGeometry,
    dtype: object = np.float64,
) -> np.ndarray:
    return np.ones((2, geometry.rmax + 1), dtype=dtype)


def test_result_keeps_fitted_input_without_calc_projection() -> None:
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        fitted_input=_fitted_input(geometry),
        sampling="polar",
    )

    assert result.fitted_input.shape == (2, 2)
    assert not hasattr(result, "calc_projection")
```

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
uv run pytest tests/test_result.py::test_result_keeps_fitted_input_without_calc_projection -q
```

Expected: FAIL because `build_result()` still requires `calc_projection`.

- [ ] **Step 3: Remove `calc_projection` from production result construction**

In `PBasexResult`, delete:

```python
calc_projection: NDArray[np.floating]
```

Remove the `calc_projection` parameter and validation block from `build_result()`.
Construct the result with:

```python
return PBasexResult(
    radii=_readonly(radii),
    radial_centers=_readonly(centers),
    legendre_orders=_readonly(orders),
    coefficients=_readonly(coefficient_values),
    harmonics=_readonly(harmonics),
    intensity=None if intensity is None else _readonly(intensity),
    beta_orders=None if beta_orders is None else _readonly(beta_orders),
    beta=None if beta is None else _readonly(beta),
    fitted_input=_readonly(resolved_fitted),
    sliced=None if sliced is None else _readonly(sliced),
    sampling=sampling,
    image_shape=geometry.image_shape,
    origin=geometry.origin,
    rmax=geometry.rmax,
    axis_convention=_AXIS_CONVENTION,
)
```

- [ ] **Step 4: Update all result tests to the new constructor**

Delete every `calc_projection=` argument and every assertion over
`result.calc_projection`. Keep validation for two-dimensional and finite
`fitted_input`. Update owned-array and dtype loops to contain:

```python
arrays = (
    result.radii,
    result.radial_centers,
    result.legendre_orders,
    result.coefficients,
    result.harmonics,
    result.intensity,
    result.beta_orders,
    result.beta,
    result.fitted_input,
    result.sliced,
)
```

- [ ] **Step 5: Run result tests and verify GREEN**

Run:

```bash
uv run pytest tests/test_result.py -q
```

Expected: all result tests PASS.

- [ ] **Step 6: Commit the result contract**

```bash
git add src/pypbasex/result.py tests/test_result.py
git commit -m "refactor: separate projection from transform result"
```

### Task 2: Split Native Combination from Direct Projection

**Files:**

- Modify: `tests/test_forward.py`
- Modify: `src/pypbasex/forward.py`

- [ ] **Step 1: Write failing native CSR combination tests**

Replace imports of `build_fitted_outputs` with:

```python
from scipy.sparse import csr_array

from pypbasex.forward import build_calc_projection, build_fitted_input
```

Add:

```python
def test_polar_fitted_input_is_sparse_operator_combination() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=2)
    projected = {
        0: csr_array(np.arange(12, dtype=np.float64).reshape(6, 2)),
        2: csr_array(np.arange(12, 24, dtype=np.float64).reshape(6, 2)),
    }
    coefficients = np.array([[1.0, 0.5], [-0.25, 2.0]])

    actual = build_fitted_input(
        grid=grid,
        projected=projected,
        legendre_orders=np.array([0, 2]),
        coefficients=coefficients,
    )

    expected = (
        projected[0] @ coefficients[0]
        + projected[2] @ coefficients[1]
    ).reshape(2, 3)
    np.testing.assert_allclose(actual, expected)


def test_cartesian_fitted_input_places_only_valid_rows() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = cartesian_sampling_grid(geometry)
    n_valid = int(np.count_nonzero(grid.valid))
    projected = {
        0: csr_array(np.ones((n_valid, 1), dtype=np.float64)),
    }

    actual = build_fitted_input(
        grid=grid,
        projected=projected,
        legendre_orders=np.array([0]),
        coefficients=np.array([[3.0]]),
    )

    np.testing.assert_array_equal(actual[grid.valid], 3.0)
    np.testing.assert_array_equal(actual[~grid.valid], 0.0)
```

- [ ] **Step 2: Run the native tests and verify RED**

Run:

```bash
uv run pytest \
  tests/test_forward.py::test_polar_fitted_input_is_sparse_operator_combination \
  tests/test_forward.py::test_cartesian_fitted_input_places_only_valid_rows -q
```

Expected: collection ERROR because `build_fitted_input` does not exist.

- [ ] **Step 3: Implement `build_fitted_input()`**

Use this interface and accumulation order:

```python
def build_fitted_input(
    *,
    grid: PolarSamplingGrid | CartesianSamplingGrid,
    projected: dict[int, csr_array],
    legendre_orders: ArrayLike,
    coefficients: ArrayLike,
    dtype: object = np.float64,
    advance: ProgressAdvance | None = None,
) -> NDArray[np.floating]:
    resolved_dtype = _floating_dtype(dtype)
    orders = np.asarray(legendre_orders, dtype=np.int64)
    coefficient_values = np.asarray(coefficients, dtype=resolved_dtype)
    update = advance if advance is not None else lambda completed: None
    expected_shape = (
        orders.size,
        next(iter(projected.values())).shape[1],
    )
    if coefficient_values.shape != expected_shape:
        raise ValueError(f"coefficients must have shape {expected_shape}")

    if isinstance(grid, PolarSamplingGrid):
        native_rows = grid.theta.size * grid.radii.size
        flat = np.zeros(native_rows, dtype=resolved_dtype)
        for order_index, order in enumerate(orders):
            flat += projected[int(order)] @ coefficient_values[order_index]
            update(native_rows)
        return flat.reshape(grid.theta.size, grid.radii.size)

    if not isinstance(grid, CartesianSamplingGrid):
        raise TypeError(
            "grid must be a PolarSamplingGrid or CartesianSamplingGrid"
        )
    native_rows = int(np.count_nonzero(grid.valid))
    flat = np.zeros(native_rows, dtype=resolved_dtype)
    for order_index, order in enumerate(orders):
        flat += projected[int(order)] @ coefficient_values[order_index]
        update(native_rows)
    fitted = np.zeros(grid.valid.shape, dtype=resolved_dtype)
    fitted[grid.valid] = flat
    return fitted
```

Import `csr_array` from `scipy.sparse`.

- [ ] **Step 4: Write the failing direct projection test**

Add:

```python
def test_calc_projection_is_direct_full_detector_evaluation() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    actual = build_calc_projection(
        geometry=geometry,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[2.0]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
    )

    assert actual.shape == (5, 5)
    assert actual[0, 0] == 0.0
    assert np.count_nonzero(actual) > 0
```

- [ ] **Step 5: Run the direct test and verify RED**

Run:

```bash
uv run pytest tests/test_forward.py::test_calc_projection_is_direct_full_detector_evaluation -q
```

Expected: collection ERROR because `build_calc_projection` does not exist.

- [ ] **Step 6: Extract `build_calc_projection()` from the current implementation**

Rename the full-detector portion of `build_fitted_outputs()` to:

```python
def build_calc_projection(
    *,
    geometry: DetectorGeometry,
    radial_centers: ArrayLike,
    legendre_orders: ArrayLike,
    coefficients: ArrayLike,
    fwhm: Real,
    projection_step: Real,
    projection_cutoff: Real,
    dtype: object = np.float64,
    advance: ProgressAdvance | None = None,
) -> NDArray[np.floating]:
```

Keep the existing coordinate equations, inside mask, bounded
`_FORWARD_BASIS_ELEMENTS` block size, canonical order loop,
`project_cartesian_block()` calls, and progress increments. Return only:

```python
return calc_flat.reshape(geometry.image_shape)
```

Delete `build_fitted_outputs()` and its second polar evaluation pass.

- [ ] **Step 7: Rewrite bounded-memory and dtype tests around the two functions**

Use `build_calc_projection()` for Cartesian bounded-memory, float dtype, progress,
and odd-order tests. Use `build_fitted_input()` for CSR combination progress. The
native progress assertion is:

```python
assert sum(increments) == len(projected) * projected[0].shape[0]
```

- [ ] **Step 8: Run forward tests and verify GREEN**

Run:

```bash
uv run pytest tests/test_forward.py -q
```

Expected: all forward tests PASS.

- [ ] **Step 9: Commit the forward split**

```bash
git add src/pypbasex/forward.py tests/test_forward.py
git commit -m "refactor: split native fit from detector projection"
```

### Task 3: Transfer Native CSR Ownership into the Model

**Files:**

- Modify: `tests/test_basis_model.py`
- Modify: `tests/test_model.py`
- Modify: `src/pypbasex/basis_model.py`
- Modify: `src/pypbasex/model.py`

- [ ] **Step 1: Write failing ownership and full-domain tests**

Add:

```python
def test_factorized_model_owns_selected_native_projection() -> None:
    basis = _prepare_basis(legendre_orders=[0, 2], radial_step=1)
    model = basis.factorize(
        legendre_orders=[2],
        radial_center_range=(1.0, 2.0),
    )

    assert set(model._projected) == {2}
    expected = basis._projected[2][:, 1:3].toarray()
    np.testing.assert_allclose(model._projected[2].toarray(), expected)
    assert not model._projected[2].data.flags.writeable


def test_fitted_input_covers_rows_excluded_from_fit_radius() -> None:
    basis = _prepare_basis(sampling="polar", radial_step=1)
    model = basis.factorize(fit_radius=(1.0, 2.0))
    result = model.transform(np.ones((10, 10)), progress=False)
    expected = sum(
        (
            model._projected[int(order)] @ result.coefficients[index]
            for index, order in enumerate(model.legendre_orders)
        ),
        start=np.zeros(model._projected[0].shape[0]),
    ).reshape(4, 4)

    np.testing.assert_allclose(result.fitted_input, expected)
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
uv run pytest \
  tests/test_basis_model.py::test_factorized_model_owns_selected_native_projection \
  tests/test_model.py::TestPBasexTransform::test_fitted_input_covers_rows_excluded_from_fit_radius -q
```

Expected: FAIL because `PBasex` does not own `_projected` and transform still
calls direct fitted-output evaluation.

- [ ] **Step 3: Build independent full-native CSR blocks during factorization**

Replace the design loop with:

```python
design_blocks: list[NDArray[np.floating]] = []
model_projected: dict[int, csr_array] = {}
for order in selected_orders:
    if self._loaded_from is not None and order not in (self._projected or {}):
        source_csr = self._load_order(order)
    else:
        source_csr = projected_source[order]
    selected_csr = source_csr[:, center_mask].copy()
    selected_csr.eliminate_zeros()
    selected_csr.sort_indices()
    selected_csr.data.setflags(write=False)
    selected_csr.indices.setflags(write=False)
    selected_csr.indptr.setflags(write=False)
    model_projected[order] = selected_csr
    solver_csr = selected_csr[row_selector, :]
    design_blocks.append(
        solver_csr.toarray().astype(resolved_dtype, copy=False)
    )
```

Pass `projected=model_projected` into `PBasex._create_validated()`.

- [ ] **Step 4: Add model CSR state and validation**

Add these slots:

```python
"_arrays_meta_at_load",
"_digests_at_load",
"_loaded_from",
"_order_locks",
"_projected",
```

Add a required `projected: dict[int, csr_array]` construction parameter. Validate:

```python
if set(projected) != {int(order) for order in legendre_orders}:
    raise PBasexArtifactFormatError(
        "projected orders must match legendre_orders"
    )
for order, block in projected.items():
    if block.shape != (full_rows, n_centers):
        raise PBasexArtifactFormatError(
            f"projected order {order} has shape {block.shape}, "
            f"expected {(full_rows, n_centers)}"
        )
    if block.dtype != resolved_dtype:
        raise PBasexArtifactFormatError(
            f"projected order {order} dtype {block.dtype} "
            f"!= configured {resolved_dtype}"
        )
    if not np.all(np.isfinite(block.data)):
        raise PBasexArtifactFormatError(
            f"projected order {order} contains non-finite values"
        )
    if np.any(block.data == 0.0):
        raise PBasexArtifactFormatError(
            f"projected order {order} contains explicit zeros"
        )
    if not block.has_canonical_format:
        raise PBasexArtifactFormatError(
            f"projected order {order} is not canonical CSR"
        )
```

For an in-memory model initialize:

```python
object.__setattr__(instance, "_projected", projected)
object.__setattr__(instance, "_loaded_from", None)
object.__setattr__(instance, "_arrays_meta_at_load", {})
object.__setattr__(instance, "_digests_at_load", {})
object.__setattr__(instance, "_order_locks", {})
```

- [ ] **Step 5: Change transform to sparse native combination**

Import `build_fitted_input` instead of `build_fitted_outputs`. Compute:

```python
native_rows = (
    self._grid.theta.size * self._grid.radii.size
    if isinstance(self._grid, PolarSamplingGrid)
    else int(np.count_nonzero(self._grid.valid))
)
total = self.legendre_orders.size * native_rows + (
    inside_count if reconstruct else 0
)
```

After solving coefficients:

```python
projected = {
    int(order): self._get_projected_order(int(order))
    for order in self.legendre_orders
}
fitted_input = build_fitted_input(
    grid=self._grid,
    projected=projected,
    legendre_orders=self.legendre_orders,
    coefficients=coefficients,
    dtype=self.dtype,
    advance=reporter.advance,
)
```

Call `build_result()` without `calc_projection`.

For now `_get_projected_order()` returns the in-memory block:

```python
def _get_projected_order(self, order: int) -> csr_array:
    try:
        return self._projected[order]
    except KeyError as exc:
        raise RuntimeError(f"projected order {order} is unavailable") from exc
```

- [ ] **Step 6: Replace obsolete model tests**

Replace `test_model_does_not_retain_projected_basis` with:

```python
def test_model_owns_projected_basis_without_retaining_source_basis() -> None:
    basis = _prepare_basis()
    model = basis.factorize()
    expected = {
        order: block.toarray().copy()
        for order, block in model._projected.items()
    }
    del basis

    result = model.transform(np.ones((10, 10)), progress=False)

    assert result.fitted_input.ndim == 2
    for order, values in expected.items():
        np.testing.assert_array_equal(model._projected[order].toarray(), values)
```

Delete transform assertions over `result.calc_projection`. Update progress totals
to `n_orders * native_rows + optional_slice_inside_count`.

- [ ] **Step 7: Run focused transform and factorization tests**

Run:

```bash
uv run pytest tests/test_basis_model.py tests/test_model.py -q
```

Expected: all tests in both files PASS.

- [ ] **Step 8: Commit model CSR ownership**

```bash
git add \
  src/pypbasex/basis_model.py \
  src/pypbasex/model.py \
  tests/test_basis_model.py \
  tests/test_model.py
git commit -m "feat: retain native sparse projection in models"
```

### Task 4: Add `PBasex.project(result)`

**Files:**

- Modify: `tests/test_model.py`
- Modify: `src/pypbasex/forward.py`
- Modify: `src/pypbasex/model.py`
- Modify: `src/pypbasex/_progress.py`

- [ ] **Step 1: Write failing fast Cartesian projection test**

Add:

```python
def test_project_reflects_canonical_cartesian_fitted_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.model as model_module

    model = _prepare_basis(sampling="cartesian").factorize()
    result = model.transform(np.ones((10, 10)), progress=False)

    def fail_direct(**keywords: object) -> np.ndarray:
        raise AssertionError(f"direct projection called: {sorted(keywords)}")

    monkeypatch.setattr(model_module, "build_calc_projection", fail_direct)
    actual = model.project(result, progress=False)

    grid = model._grid
    assert isinstance(grid, CartesianSamplingGrid)
    expected = np.zeros(model.geometry.image_shape)
    valid = grid.valid
    rows = grid.rows[valid].astype(np.intp)
    columns = grid.columns[valid].astype(np.intp)
    reflected = np.rint(grid.reflected_columns[valid]).astype(np.intp)
    expected[rows, columns] = result.fitted_input[valid]
    expected[rows, reflected] = result.fitted_input[valid]
    np.testing.assert_array_equal(actual, expected)
    assert not actual.flags.writeable
```

- [ ] **Step 2: Run fast path test and verify RED**

Run:

```bash
uv run pytest tests/test_model.py::TestPBasexTransform::test_project_reflects_canonical_cartesian_fitted_input -q
```

Expected: FAIL because `PBasex.project` does not exist.

- [ ] **Step 3: Write failing direct path and compatibility tests**

Add:

```python
def test_project_polar_matches_direct_projection() -> None:
    model = _prepare_basis(sampling="polar").factorize()
    result = model.transform(np.ones((10, 10)), progress=False)

    actual = model.project(result, progress=False)
    expected = build_calc_projection(
        geometry=model.geometry,
        radial_centers=model.radial_centers,
        legendre_orders=model.legendre_orders,
        coefficients=result.coefficients,
        fwhm=model.fwhm,
        projection_step=model.projection_step,
        projection_cutoff=model.projection_cutoff,
        dtype=model.dtype,
    )

    np.testing.assert_allclose(actual, expected)


def test_project_rejects_wrong_type_and_incompatible_result() -> None:
    model = _prepare_basis().factorize()
    with pytest.raises(TypeError, match="PBasexResult"):
        model.project(np.ones((10, 10)), progress=False)  # type: ignore[arg-type]

    other = _prepare_basis(image_shape=(12, 12), rmax=4).factorize()
    other_result = other.transform(np.ones((12, 12)), progress=False)
    with pytest.raises(ValueError, match="incompatible"):
        model.project(other_result, progress=False)


def test_project_progress_uses_direct_projection_work_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.model as model_module

    captured: dict[str, object] = {}

    class Reporter:
        def __enter__(self) -> Reporter:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def advance(self, completed: int) -> None:
            return None

    def factory(
        operation: str,
        setting: object,
        *,
        total: int | None,
    ) -> Reporter:
        captured.update(operation=operation, total=total)
        return Reporter()

    monkeypatch.setattr(model_module, "_make_progress_reporter", factory)
    model = _prepare_basis(sampling="polar").factorize()
    result = model.transform(np.ones((10, 10)), progress=False)
    model.project(result, progress=True)

    rows, columns = np.indices(model.geometry.image_shape, dtype=model.dtype)
    radius = np.hypot(
        columns - model.geometry.origin[1],
        model.geometry.origin[0] - rows,
    )
    inside_count = int(np.count_nonzero(radius <= model.geometry.rmax))
    assert captured == {
        "operation": "project",
        "total": model.legendre_orders.size * inside_count,
    }
```

- [ ] **Step 4: Implement result compatibility validation**

Add:

```python
def _validate_project_result(self, result: object) -> PBasexResult:
    if not isinstance(result, PBasexResult):
        raise TypeError("result must be a PBasexResult")
    expected_fitted_shape = self._grid.valid.shape if isinstance(
        self._grid, CartesianSamplingGrid
    ) else (self._grid.theta.size, self._grid.radii.size)
    compatible = (
        result.image_shape == self.geometry.image_shape
        and result.origin == self.geometry.origin
        and result.rmax == self.geometry.rmax
        and result.sampling == self.sampling
        and np.array_equal(result.legendre_orders, self.legendre_orders)
        and np.array_equal(result.radial_centers, self.radial_centers)
        and result.coefficients.shape
        == (self.legendre_orders.size, self.radial_centers.size)
        and result.coefficients.dtype == self.dtype
        and result.fitted_input.dtype == self.dtype
        and result.fitted_input.shape == expected_fitted_shape
    )
    if not compatible:
        raise ValueError("result is incompatible with this PBasex model")
    return result
```

- [ ] **Step 5: Implement `project()`**

First widen the progress operation type:

```python
ProgressOperation: TypeAlias = Literal[
    "prepare",
    "factorize",
    "transform",
    "project",
]
```

Use:

```python
def project(
    self,
    result: PBasexResult,
    *,
    progress: ProgressSetting = "auto",
) -> NDArray[np.floating]:
    resolved_progress = _validate_progress(progress)
    resolved_result = self._validate_project_result(result)
    rows, columns = np.indices(self.geometry.image_shape, dtype=self.dtype)
    radius = np.hypot(
        columns - self.geometry.origin[1],
        self.geometry.origin[0] - rows,
    )
    inside_count = int(np.count_nonzero(radius <= self.geometry.rmax))

    if isinstance(self._grid, CartesianSamplingGrid):
        reflected = self._grid.reflected_columns[self._grid.valid]
        rounded = np.rint(reflected)
        in_bounds = (
            np.all(reflected == rounded)
            and np.all(rounded >= 0)
            and np.all(rounded < self.geometry.image_shape[1])
        )
        if in_bounds:
            reporter = _make_progress_reporter(
                "project", resolved_progress, total=inside_count
            )
            with reporter:
                projected = np.zeros(
                    self.geometry.image_shape,
                    dtype=self.dtype,
                )
                valid = self._grid.valid
                image_rows = self._grid.rows[valid].astype(np.intp)
                image_columns = self._grid.columns[valid].astype(np.intp)
                reflected_columns = rounded.astype(np.intp)
                values = resolved_result.fitted_input[valid]
                projected[image_rows, image_columns] = values
                projected[image_rows, reflected_columns] = values
                reporter.advance(inside_count)
            projected.setflags(write=False)
            return projected

    total = self.legendre_orders.size * inside_count
    reporter = _make_progress_reporter(
        "project", resolved_progress, total=total
    )
    with reporter:
        projected = build_calc_projection(
            geometry=self.geometry,
            radial_centers=self.radial_centers,
            legendre_orders=self.legendre_orders,
            coefficients=resolved_result.coefficients,
            fwhm=self.fwhm,
            projection_step=self.projection_step,
            projection_cutoff=self.projection_cutoff,
            dtype=self.dtype,
            advance=reporter.advance,
        )
    projected = np.array(projected, dtype=self.dtype, copy=True)
    projected.setflags(write=False)
    return projected
```

- [ ] **Step 6: Cover arbitrary subpixel Cartesian fallback**

Add a model with `origin=(4.5, 4.25)` and monkeypatch
`build_calc_projection` with a recording wrapper. Assert one call and returned
shape `(10, 10)`.

- [ ] **Step 7: Run project tests and verify GREEN**

Run:

```bash
uv run pytest tests/test_forward.py tests/test_model.py tests/test_progress.py -q
```

Expected: all tests PASS.

- [ ] **Step 8: Commit the public projection interface**

```bash
git add \
  src/pypbasex/_progress.py \
  src/pypbasex/forward.py \
  src/pypbasex/model.py \
  tests/test_model.py
git commit -m "feat: add on-demand detector projection"
```

### Task 5: Persist and Lazily Load Native CSR Blocks

**Files:**

- Modify: `src/pypbasex/_artifact_io.py`
- Modify: `src/pypbasex/model.py`
- Modify: `tests/test_model.py`
- Modify: `tests/test_concurrency.py`

- [ ] **Step 1: Write failing schema 4 artifact tests**

Add:

```python
def test_model_artifact_contains_projected_orders(tmp_path) -> None:
    model = _prepare_basis(legendre_orders=[0, 2]).factorize()
    target = tmp_path / "model"
    model.save(target)

    assert (target / "projected" / "order_0.npz").is_file()
    assert (target / "projected" / "order_2.npz").is_file()
    metadata = json.loads((target / "metadata.json").read_text())
    assert metadata["schema_version"] == 4
    assert "projected/order_0.npz" in metadata["digests"]
    assert "projected/order_2.npz" in metadata["arrays"]
```

Add a schema rejection test that rewrites `schema_version` to `3` and expects
`PBasexArtifactVersionError`.

- [ ] **Step 2: Run artifact tests and verify RED**

Run:

```bash
uv run pytest \
  tests/test_model.py::TestPBasexPersistence::test_model_artifact_contains_projected_orders \
  tests/test_model.py::TestPBasexPersistence::test_model_load_rejects_schema_v3 -q
```

Expected: FAIL because schema is 3 and no projected files are written.

- [ ] **Step 3: Extend required-file calculation**

Change the interface to:

```python
def model_required_files(
    sampling: str,
    compression: str,
    has_row_mask: bool,
    legendre_orders: list[int],
) -> set[str]:
```

Add:

```python
for order in legendre_orders:
    files.add(f"projected/order_{order}.npz")
```

Update every model caller and test to pass canonical metadata orders.

- [ ] **Step 4: Write model CSR files and metadata**

Set:

```python
_SCHEMA_VERSION = 4
```

In `_write_model_artifact()` create `projected/`, call
`model._get_projected_order(int(order))`, save each block with
this exact loop:

```python
projected_dir = target_dir / "projected"
projected_dir.mkdir()
for order in model.legendre_orders:
    order_int = int(order)
    block = model._get_projected_order(order_int)
    rel = f"projected/order_{order_int}.npz"
    path = target_dir / rel
    save_npz(str(path), block, compressed=True)
    digests[rel] = sha256_hex(path)
```

Add the corresponding arrays entry:

```python
arrays[rel] = {
    "layout": "csr",
    "shape": list(block.shape),
    "dtype": block.dtype.str,
    "finite": True,
    "nnz": int(block.nnz),
}
```

- [ ] **Step 5: Write the failing lazy-load test**

Add:

```python
def test_loaded_model_defers_projected_npz_until_transform(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypbasex.model as model_module

    model = _prepare_basis().factorize()
    target = tmp_path / "model"
    model.save(target)
    loaded = PBasex.load(target)
    assert loaded._projected == {}

    calls: list[str] = []
    original = model_module.load_npz

    def recording(path: str) -> csr_array:
        calls.append(path)
        return original(path)

    monkeypatch.setattr(model_module, "load_npz", recording)
    loaded.transform(np.ones((10, 10)), progress=False)
    loaded.transform(np.ones((10, 10)), progress=False)

    assert len(calls) == loaded.legendre_orders.size
```

- [ ] **Step 6: Run lazy test and verify RED**

Run:

```bash
uv run pytest tests/test_model.py::TestPBasexPersistence::test_loaded_model_defers_projected_npz_until_transform -q
```

Expected: FAIL because load currently constructs no projected lazy state.

- [ ] **Step 7: Implement lazy model order loading**

Import `threading`, `load_npz`, `save_npz`, and `csr_array`. At load, retain:

```python
projected={}
loaded_from=str(source)
arrays_meta_at_load=arrays_meta
digests_at_load=dict(stored_digests_raw)
```

Extend `_create_validated()` with optional values for those four states. Implement:

```python
if loaded_from is None:
    if set(projected) != {int(order) for order in legendre_orders}:
        raise PBasexArtifactFormatError(
            "projected orders must match legendre_orders"
        )
    for order, block in projected.items():
        _validate_projected_order_array(
            order=order,
            block=block,
            full_rows=full_rows,
            n_centers=n_centers,
            dtype=resolved_dtype,
        )
elif projected:
    raise PBasexArtifactFormatError(
        "disk-loaded model must begin with no decompressed projected orders"
    )
```

Then implement:

```python
def _get_projected_order(self, order: int) -> csr_array:
    if order in self._projected:
        return self._projected[order]
    if self._loaded_from is None:
        raise RuntimeError(f"projected order {order} is unavailable")
    lock = self._order_locks.setdefault(order, threading.Lock())
    with lock:
        if order in self._projected:
            return self._projected[order]
        rel = f"projected/order_{order}.npz"
        path = Path(self._loaded_from) / rel
        expected = self._digests_at_load[rel]
        actual = sha256_hex(path)
        if actual != expected:
            raise PBasexArtifactIntegrityError(
                f"digest mismatch for {rel} at lazy load: "
                f"expected {expected}, got {actual}"
            )
        block = load_npz(str(path))
        entry = self._arrays_meta_at_load[rel]
        if list(block.shape) != entry["shape"]:
            raise PBasexArtifactFormatError(
                f"{rel}: shape {block.shape} does not match arrays metadata"
            )
        if block.dtype.str != entry["dtype"]:
            raise PBasexArtifactFormatError(
                f"{rel}: dtype {block.dtype.str} does not match arrays metadata"
            )
        if int(block.nnz) != entry["nnz"]:
            raise PBasexArtifactFormatError(
                f"{rel}: nnz {block.nnz} does not match arrays metadata"
            )
        full_rows = (
            self._grid.theta.size * self._grid.radii.size
            if isinstance(self._grid, PolarSamplingGrid)
            else int(np.count_nonzero(self._grid.valid))
        )
        _validate_projected_order_array(
            order=order,
            block=block,
            full_rows=full_rows,
            n_centers=self.radial_centers.size,
            dtype=self.dtype,
        )
        self._projected[order] = block
        return block
```

Factor the module-level `_validate_projected_order_array()` from construction
validation so in-memory and disk-loaded blocks use the same checks.

- [ ] **Step 8: Add corruption and retry tests**

Cover wrong shape, dtype, nonfinite data, explicit zero, noncanonical CSR, lazy
digest mismatch, and successful retry after a monkeypatched first `load_npz`
failure. Update metadata digests in structural-corruption tests so they reach CSR
validation.

- [ ] **Step 9: Add concurrent single-load test**

In `tests/test_concurrency.py`, save and load a model, instrument
`pypbasex.model.load_npz`, start two transforms through a barrier, and assert:

```python
assert errors == []
assert len(physical_loads) == loaded.legendre_orders.size
```

- [ ] **Step 10: Run persistence and concurrency tests**

Run:

```bash
uv run pytest tests/test_model.py tests/test_concurrency.py -q
```

Expected: all tests PASS.

- [ ] **Step 11: Commit schema 4 persistence**

```bash
git add \
  src/pypbasex/_artifact_io.py \
  src/pypbasex/model.py \
  tests/test_model.py \
  tests/test_concurrency.py
git commit -m "feat: persist model native projection operators"
```

### Task 6: Align Documentation and Existing Tests

**Files:**

- Modify: `tests/test_package.py`
- Modify: `tests/test_benchmark.py`
- Modify: `benchmarks/benchmark_model_lifecycle.py`
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-07-21-pbasex-core-design.md`
- Modify: `docs/superpowers/specs/2026-07-30-progress-reporting-design.md`
- Modify: `docs/superpowers/specs/2026-07-30-transform-fitted-outputs-design.md`

- [ ] **Step 1: Replace old calc-projection assertions throughout tests**

Use:

```python
result = model.transform(image, progress=False)
calc_projection = model.project(result, progress=False)
```

Do not add compatibility access through `result.calc_projection`.

- [ ] **Step 2: Update lifecycle benchmark equivalence**

Keep transform timing as transform-only. Add a separate timed `project` phase:

```python
transform_result = model.transform(image, progress=False)

def _do_project() -> None:
    model.project(transform_result, progress=False)

results["project"] = _timed(_do_project, warmup=1, repeats=repeats)
```

Compare loaded and in-memory projected arrays independently.

- [ ] **Step 3: Update public documentation**

README quick start must show:

```python
result = model.transform(
    image,
    reconstruct=True,
    progress="auto",
)
fitted_input = result.fitted_input
sliced = result.sliced
calc_projection = model.project(result, progress="auto")
```

Document schema 4, model-owned CSR memory, lazy projected-order loading, and the
separate transform and project progress operations. Update superseded specs with
an explicit pointer to
`2026-07-30-transform-project-separation-design.md` instead of silently rewriting
their historical decisions.

- [ ] **Step 4: Run affected tests**

Run:

```bash
uv run pytest \
  tests/test_progress.py \
  tests/test_package.py \
  tests/test_benchmark.py \
  tests/test_model.py \
  tests/test_result.py -q
```

Expected: all tests PASS.

- [ ] **Step 5: Commit documentation and test alignment**

```bash
git add \
  tests/test_package.py \
  tests/test_benchmark.py \
  benchmarks/benchmark_model_lifecycle.py \
  README.md \
  docs/superpowers/specs/2026-07-21-pbasex-core-design.md \
  docs/superpowers/specs/2026-07-30-progress-reporting-design.md \
  docs/superpowers/specs/2026-07-30-transform-fitted-outputs-design.md
git commit -m "docs: describe on-demand detector projection"
```

### Task 7: Build and Run the `loky` Feasibility Benchmark

**Files:**

- Create: `benchmarks/benchmark_calc_projection_parallel.py`
- Create: `tests/test_calc_projection_benchmark.py`
- Create: `docs/superpowers/reports/2026-07-30-calc-projection-parallel.md`

- [ ] **Step 1: Write failing benchmark CLI smoke test**

Create:

```python
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "benchmark_calc_projection_parallel.py"
)


def test_calc_projection_parallel_benchmark_smoke(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--smoke",
            "--repeats",
            "1",
            "--workers",
            "1",
            "2",
            "--json",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text())
    assert payload["authoritative"] is False
    assert set(payload["cases"]) == {"polar", "cartesian_subpixel"}
    for case in payload["cases"].values():
        assert set(case["timings"]) == {"1", "2"}
        assert case["equivalent"]["2"] is True
```

- [ ] **Step 2: Run smoke test and verify RED**

Run:

```bash
uv run pytest tests/test_calc_projection_benchmark.py -q
```

Expected: FAIL because the benchmark script does not exist.

- [ ] **Step 3: Implement deterministic coordinate-block worker**

The worker interface is:

```python
def _project_coordinate_block(
    *,
    indices: np.ndarray,
    radii: np.ndarray,
    cosine: np.ndarray,
    centers: np.ndarray,
    orders: np.ndarray,
    coefficients: np.ndarray,
    fwhm: float,
    projection_step: float,
    projection_cutoff: float,
    dtype: object,
) -> tuple[np.ndarray, np.ndarray]:
    resolved = np.dtype(dtype)
    values = np.zeros(indices.size, dtype=resolved)
    for order_index, order in enumerate(orders):
        block = project_cartesian_block(
            radii[indices],
            cosine[indices],
            centers,
            int(order),
            fwhm=fwhm,
            projection_step=projection_step,
            projection_cutoff=projection_cutoff,
            dtype=resolved,
        )
        values += block @ coefficients[order_index]
    return indices, values
```

The process runner uses contiguous `np.array_split()` chunks, `Parallel`,
`delayed`, and:

```python
with parallel_config(backend="loky", inner_max_num_threads=1):
    completed = Parallel(n_jobs=workers)(
        delayed(_project_coordinate_block)(**task)
        for task in tasks
    )
```

Reassemble by assigning each returned `(indices, values)` into one preallocated
flat output.

- [ ] **Step 4: Implement benchmark cases and CLI**

Smoke configuration is:

```python
SMOKE = {
    "image_shape": (30, 30),
    "legendre_orders": [0, 2],
    "rmax": 14,
    "radial_step": 2,
    "n_theta": 30,
    "projection_step": 0.1,
}
```

Evaluation configurations use `(120, 120)` and `(240, 240)`, orders
`[0, 2, 4, 6]`, float64, radial step 2, and projection step 0.1. Build one polar
model and one Cartesian model with horizontal origin shifted by `0.25` pixels.

The CLI requires exactly one of `--smoke` and `--run-evaluation`. It accepts
`--workers`, `--repeats`, and `--json`. It records raw times, medians, speedups,
equivalence, peak RSS, Python, NumPy, SciPy, joblib, CPU count, platform, and BLAS
configuration.

The parent CLI launches one subprocess per case, image size, and worker count.
Worker count 1 times the production serial `model.project(result)` path. Worker
counts 2 and 4 time the experimental `loky` runner. Each subprocess reports its
own `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`, preventing earlier runs
from contaminating peak RSS.

- [ ] **Step 5: Run benchmark smoke test and verify GREEN**

Run:

```bash
uv run pytest tests/test_calc_projection_benchmark.py -q
```

Expected: PASS.

- [ ] **Step 6: Run the authoritative local evaluation**

Run:

```bash
uv run python benchmarks/benchmark_calc_projection_parallel.py \
  --run-evaluation \
  --workers 1 2 4 \
  --repeats 3 \
  --json /tmp/pypbasex-calc-projection-parallel.json
```

Expected: successful JSON containing both sizes, both direct-path cases, three
worker counts, numerical equivalence, timings, speedups, and peak RSS.

- [ ] **Step 7: Write the measured report**

Create the report with:

1. Exact hardware and dependency information from JSON.
2. A table for every size, path, and worker count.
3. Median speedup and peak RSS ratios.
4. Pass or fail for each approved threshold.
5. One final decision: `feasible for subsequent interface design` or
   `retain serial project implementation`.

Use measured values only. Do not estimate missing measurements.

- [ ] **Step 8: Run benchmark and report tests**

Run:

```bash
uv run pytest \
  tests/test_calc_projection_benchmark.py \
  tests/test_benchmark.py -q
```

Expected: all tests PASS.

- [ ] **Step 9: Commit benchmark and report**

```bash
git add \
  benchmarks/benchmark_calc_projection_parallel.py \
  tests/test_calc_projection_benchmark.py \
  docs/superpowers/reports/2026-07-30-calc-projection-parallel.md
git commit -m "perf: evaluate parallel detector projection"
```

### Task 8: Complete Verification

**Files:**

- Verify all modified source, tests, benchmarks, and documentation

- [ ] **Step 1: Run the focused numerical and lifecycle suites**

```bash
uv run pytest \
  tests/test_forward.py \
  tests/test_result.py \
  tests/test_model.py \
  tests/test_basis_model.py \
  tests/test_concurrency.py \
  tests/test_progress.py \
  tests/test_calc_projection_benchmark.py -q
```

Expected: all tests PASS.

- [ ] **Step 2: Run the complete test suite**

```bash
uv run pytest
```

Expected: all tests PASS with no unexpected warnings.

- [ ] **Step 3: Run lint and formatting checks**

```bash
uv run ruff check .
uv run ruff format --check .
```

Expected: both commands exit 0.

- [ ] **Step 4: Build source and wheel distributions**

```bash
uv build
```

Expected: source and wheel distributions build successfully under `dist/`.

- [ ] **Step 5: Inspect the final worktree and commit history**

```bash
git status --short
git log --oneline -10
```

Expected: only the user's pre-existing
`docs/copyright-open-source-audit.md` remains untracked, and implementation
commits appear in the planned order.

If any verification command fails, return to the task that owns the failing
behavior, add or rerun its focused failing test, apply the minimal correction,
and repeat Task 8 from Step 1.
