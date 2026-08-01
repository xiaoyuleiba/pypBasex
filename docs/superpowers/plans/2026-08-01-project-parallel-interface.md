# Production `PBasex.project()` Parallel Interface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a per-call `n_jobs` interface to `PBasex.project()` with serial-by-default coordinate-block `loky` parallelism, make Joblib a required runtime dependency, and preserve Python 3.10 through 3.14 compatibility.

**Architecture:** Keep worker allocation local to `project()` and `PBasexBasis.prepare()` rather than persisting it. Move direct full-detector projection dispatch into `forward.py`, where serial and parallel paths share validation, geometry preparation, bounded coordinate blocks, and progress accounting. Use a module-level worker with `Parallel(return_as="generator_unordered")`; the coordinator writes disjoint returned blocks into one owned output.

**Tech Stack:** Python 3.10 through 3.14, NumPy, SciPy, Joblib `loky`, pytest, Ruff, uv.

---

## Files and Responsibilities

* Modify `src/pypbasex/_validation.py` to centralize `n_jobs` validation.
* Modify `src/pypbasex/basis_model.py` to reuse the shared validator and remove
  the optional-dependency error path.
* Modify `src/pypbasex/forward.py` to expose bounded serial and parallel direct
  projection evaluation plus a picklable coordinate-block worker.
* Modify `src/pypbasex/model.py` to expose `project(..., n_jobs=...)`, preserve
  the Cartesian fast path, and select the forward execution mode.
* Modify `pyproject.toml` and `uv.lock` so Joblib is a normal runtime dependency.
* Modify `tests/test_validation.py`, `tests/test_basis_model.py`,
  `tests/test_forward.py`, and `tests/test_model.py` with test-first coverage.
* Modify `benchmarks/benchmark_calc_projection_parallel.py` to benchmark the
  production method rather than a duplicate experimental implementation.
* Modify `README.md`, `docs/copyright-open-source-audit.md`,
  `docs/superpowers/specs/2026-07-30-transform-project-separation-design.md`,
  and `docs/superpowers/reports/2026-07-30-calc-projection-parallel.md` to
  describe the production interface and required Joblib dependency.

## Task 1: Centralize Worker Count Validation and Migrate Dependencies

**Files:**

* Modify `src/pypbasex/_validation.py`.
* Modify `src/pypbasex/basis_model.py:676-701`.
* Modify `pyproject.toml:9-23`.
* Modify `tests/test_validation.py`.
* Modify the Joblib error tests in `tests/test_basis_model.py`.

- [ ] **Step 1: Write failing validation tests.**

Append tests to `tests/test_validation.py`:

```python
from pypbasex._validation import validate_n_jobs


@pytest.mark.parametrize("value, expected", [(None, 1), (1, 1), (2, 2), (-1, -1)])
def test_validate_n_jobs_accepts_joblib_values(value: object, expected: int) -> None:
    assert validate_n_jobs(value) == expected


@pytest.mark.parametrize("value", [True, False, np.int64(2), 2.0, "2"])
def test_validate_n_jobs_rejects_non_builtin_integer(value: object) -> None:
    with pytest.raises(TypeError, match="n_jobs"):
        validate_n_jobs(value)


def test_validate_n_jobs_rejects_zero() -> None:
    with pytest.raises(ValueError, match="nonzero"):
        validate_n_jobs(0)
```

- [ ] **Step 2: Run the focused tests and verify the expected failure.**

Run:

```bash
uv run pytest tests/test_validation.py -q
```

Expected: collection succeeds and the new tests fail because
`validate_n_jobs` is not defined.

- [ ] **Step 3: Implement the shared validator.**

Add this function to `src/pypbasex/_validation.py`:

```python
def validate_n_jobs(value: object) -> int:
    """Normalize a Joblib worker count, preserving serial as one worker."""
    if value is None:
        return 1
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError("n_jobs must be a built-in integer or None")
    if value == 0:
        raise ValueError("n_jobs must be nonzero")
    return value
```

Replace the duplicated validation block in `PBasexBasis.prepare()` with:

```python
resolved_n_jobs = validate_n_jobs(n_jobs)
```

Import `validate_n_jobs` from `pypbasex._validation` beside the existing
validation imports.

- [ ] **Step 4: Run the focused tests and the existing prepare validation tests.**

Run:

```bash
uv run pytest tests/test_validation.py tests/test_basis_model.py -k 'n_jobs or prepare' -q
```

Expected: PASS except for tests that still expect the old optional Joblib error.

- [ ] **Step 5: Remove optional dependency assumptions and update metadata.**

Change `pyproject.toml` to:

```toml
dependencies = [
    "numpy>=2.0",
    "scipy>=1.11",
    "joblib>=1.4",
]

[dependency-groups]
dev = ["pytest", "ruff"]
```

Delete `[project.optional-dependencies]` and its `parallel` table. Remove the
`try/except ModuleNotFoundError` block in `PBasexBasis._prepare_parallel()`;
import Joblib directly inside that path because it is now guaranteed by the
runtime dependency declaration. Delete tests that block Joblib imports or
assert an installation message containing `pypbasex[parallel]`. Keep the test
that the serial path does not construct a `Parallel` executor.

- [ ] **Step 6: Regenerate and inspect the lock file.**

Run:

```bash
uv lock
rg -n 'optional-dependencies|parallel =|joblib' pyproject.toml uv.lock
```

Expected: Joblib appears in the package dependency set and no `parallel` extra
appears in `pyproject.toml` or the project metadata portion of `uv.lock`.

- [ ] **Step 7: Commit the validation and dependency migration.**

```bash
git add src/pypbasex/_validation.py src/pypbasex/basis_model.py pyproject.toml uv.lock tests/test_validation.py tests/test_basis_model.py
git commit -m "build: require joblib for runtime parallelism"
```

## Task 2: Add Bounded Coordinate-Block Parallel Projection

**Files:**

* Modify `src/pypbasex/forward.py:69-130`.
* Modify `tests/test_forward.py`.

- [ ] **Step 1: Write the failing forward API and equivalence tests.**

Add a helper fixture configuration and these tests to `tests/test_forward.py`:

```python
def test_calc_projection_parallel_matches_serial() -> None:
    geometry = DetectorGeometry.create(
        (9, 9),
        origin=(4.0, 4.25),
        rmax=4,
    )
    keywords = dict(
        geometry=geometry,
        radial_centers=np.array([0.0, 1.5, 3.0]),
        legendre_orders=np.array([0, 1, 2], dtype=np.int64),
        coefficients=np.array(
            [[1.0, 0.25, -0.1], [0.5, -0.2, 0.3], [-0.4, 0.1, 0.6]],
        ),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
    )
    serial = build_calc_projection(**keywords, n_jobs=1)
    parallel = build_calc_projection(**keywords, n_jobs=2)
    np.testing.assert_allclose(parallel, serial, rtol=1e-13, atol=1e-13)


def test_calc_projection_parallel_progress_covers_all_order_pixel_pairs() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    increments: list[int] = []
    build_calc_projection(
        geometry=geometry,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([0, 1]),
        coefficients=np.array([[1.0], [2.0]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
        n_jobs=2,
        advance=increments.append,
    )
    assert sum(increments) == 2 * 13
```

- [ ] **Step 2: Run the focused tests and verify they fail.**

Run:

```bash
uv run pytest tests/test_forward.py -k 'parallel' -q
```

Expected: failures report that `build_calc_projection()` has no `n_jobs`
parameter.

- [ ] **Step 3: Implement the module-level coordinate worker.**

Add to `src/pypbasex/forward.py`:

```python
def _project_coordinate_block(
    *,
    radii: NDArray[np.floating],
    cosine: NDArray[np.floating],
    centers: NDArray[np.floating],
    orders: NDArray[np.integer],
    coefficients: NDArray[np.floating],
    start: int,
    stop: int,
    fwhm: Real,
    projection_step: Real,
    projection_cutoff: Real,
    dtype: object,
) -> tuple[int, int, NDArray[np.floating]]:
    resolved_dtype = _floating_dtype(dtype)
    values = np.zeros(stop - start, dtype=resolved_dtype)
    for order_index, order in enumerate(orders):
        block = project_cartesian_block(
            radii[start:stop],
            cosine[start:stop],
            centers,
            int(order),
            fwhm=fwhm,
            projection_step=projection_step,
            projection_cutoff=projection_cutoff,
            dtype=resolved_dtype,
        )
        values += block @ coefficients[order_index]
    return start, stop, values
```

Keep the function at module level so Joblib `loky` can serialize it on Python
3.10 through Python 3.14.

- [ ] **Step 4: Add the parallel branch while retaining the serial branch.**

Extend `build_calc_projection()` with `n_jobs: int | None = None` after `dtype`.
Normalize it with `validate_n_jobs`. Keep the existing serial loop unchanged
when the result is one. For a non-one result, prepare `inside`, `radii`, and
`cosine` exactly as the existing loop does, choose:

```python
block_size = max(1, _FORWARD_BASIS_ELEMENTS // max(centers.size, 1))
```

and dispatch intervals using:

```python
inside_radii = radii.ravel()[inside]
inside_cosine = cosine.ravel()[inside]
inside_values = np.zeros(inside.size, dtype=resolved_dtype)
tasks = (
    delayed(_project_coordinate_block)(
        radii=inside_radii,
        cosine=inside_cosine,
        centers=centers,
        orders=orders,
        coefficients=coefficient_values,
        start=start,
        stop=min(start + block_size, inside.size),
        fwhm=fwhm,
        projection_step=projection_step,
        projection_cutoff=projection_cutoff,
        dtype=resolved_dtype,
    )
    for start in range(0, inside.size, block_size)
)
with parallel_config(backend="loky", inner_max_num_threads=1):
    completed = Parallel(
        n_jobs=resolved_n_jobs,
        return_as="generator_unordered",
    )(tasks)
    for start, stop, values in completed:
        inside_values[start:stop] = values
        update((stop - start) * orders.size)
calc_flat[inside] = inside_values
```

Import `Parallel`, `delayed`, and `parallel_config` at module scope in
`forward.py`. Joblib is a required runtime dependency, and module-scope imports
allow backend instrumentation tests to patch these names directly. The serial
path must still avoid constructing a `Parallel` executor.

The `Parallel` call and generator iteration must remain inside the
`parallel_config` context. Return `calc_flat.reshape(geometry.image_shape)`
after the branch.

- [ ] **Step 5: Add backend instrumentation tests.**

Monkeypatch `forward_module.parallel_config` and `forward_module.Parallel` with
recording wrappers. Assert `backend == "loky"`, `inner_max_num_threads == 1`,
the requested `n_jobs` is passed to `Parallel`, and the generated output still
matches the serial reference. Add a test that the maximum recorded
`radii.size * centers.size` is no greater than `_FORWARD_BASIS_ELEMENTS`.

- [ ] **Step 6: Run forward tests and commit the kernel.**

Run:

```bash
uv run pytest tests/test_forward.py -q
uv run ruff check src/pypbasex/forward.py tests/test_forward.py
```

Expected: all forward tests pass, including serial regressions, parallel
equivalence, progress, backend configuration, and memory bound checks.

```bash
git add src/pypbasex/forward.py tests/test_forward.py
git commit -m "feat: add parallel forward projection"
```

## Task 3: Expose `n_jobs` on `PBasex.project()`

**Files:**

* Modify `src/pypbasex/model.py:377-437`.
* Modify `tests/test_model.py`.

- [ ] **Step 1: Write failing public API tests.**

Add tests covering the public method:

```python
@pytest.mark.parametrize("n_jobs", [None, 1, 2, -1])
def test_project_accepts_worker_count(n_jobs: int | None) -> None:
    model = _prepare_basis(
        sampling="cartesian",
        origin=(4.0, 4.25),
        image_shape=(10, 10),
    ).factorize()
    result = model.transform(np.ones((10, 10)), progress=False)
    projection = model.project(result, n_jobs=n_jobs, progress=False)
    assert projection.shape == (10, 10)


@pytest.mark.parametrize("n_jobs, exception", [(0, ValueError), (True, TypeError), (2.5, TypeError)])
def test_project_rejects_invalid_worker_count(n_jobs: object, exception: type[Exception]) -> None:
    model = _prepare_basis().factorize()
    result = model.transform(np.ones((10, 10)), progress=False)
    with pytest.raises(exception, match="n_jobs"):
        model.project(result, n_jobs=n_jobs)  # type: ignore[arg-type]


def test_project_parallel_matches_serial_for_subpixel_cartesian() -> None:
    model = _prepare_basis(
        sampling="cartesian",
        origin=(4.0, 4.25),
        image_shape=(10, 10),
    ).factorize()
    result = model.transform(np.ones((10, 10)), progress=False)
    serial = model.project(result, n_jobs=1, progress=False)
    parallel = model.project(result, n_jobs=2, progress=False)
    np.testing.assert_allclose(parallel, serial, rtol=1e-13, atol=1e-13)
```

Add an instrumentation test that patches `model_module.build_calc_projection`
and records `n_jobs`, then asserts `model.project(..., n_jobs=2)` passes two to
the forward layer. Add a Cartesian integer-reflection test that patches the
forward function to fail and confirms `n_jobs=2` still completes through the
indexed fast path.

- [ ] **Step 2: Run the focused tests and verify the new tests fail.**

Run:

```bash
uv run pytest tests/test_model.py -k 'project and (worker or parallel or n_jobs)' -q
```

Expected: failures show that `project()` does not accept `n_jobs` and does not
forward it to the direct projection builder.

- [ ] **Step 3: Implement the public method change.**

Import `validate_n_jobs` in `src/pypbasex/model.py`. Change the signature to:

```python
def project(
    self,
    result: PBasexResult,
    *,
    n_jobs: int | None = None,
    progress: ProgressSetting = "auto",
) -> NDArray[np.floating]:
```

At method entry, resolve:

```python
resolved_progress = _validate_progress(progress)
resolved_n_jobs = validate_n_jobs(n_jobs)
resolved_result = self._validate_project_result(result)
```

Keep the Cartesian integer-reflection branch unchanged after validation. Pass
`n_jobs=resolved_n_jobs` to `build_calc_projection()` in the direct path. Keep
the existing progress total and output freezing.

- [ ] **Step 4: Run all model tests.**

Run:

```bash
uv run pytest tests/test_model.py -q
```

Expected: all existing model behavior and the new public parallel tests pass.

- [ ] **Step 5: Commit the public interface.**

```bash
git add src/pypbasex/model.py tests/test_model.py
git commit -m "feat: add project worker count interface"
```

## Task 4: Update Benchmark, Documentation, and Compatibility Metadata

**Files:**

* Modify `benchmarks/benchmark_calc_projection_parallel.py`.
* Modify `README.md`.
* Modify `docs/copyright-open-source-audit.md`.
* Modify `docs/superpowers/specs/2026-07-30-transform-project-separation-design.md`.
* Modify `docs/superpowers/reports/2026-07-30-calc-projection-parallel.md`.
* Modify `pyproject.toml` Ruff target to `py310` for the lowest supported runtime.

- [ ] **Step 1: Write the benchmark regression test.**

Update `tests/test_calc_projection_benchmark.py` so its smoke invocation still
uses workers `1`, `2`, and `4`, then add a source assertion that the benchmark
contains:

```python
model.project(result, n_jobs=worker_count, progress=False)
```

and no duplicate `_project_coordinate_block` definition.

- [ ] **Step 2: Run the benchmark test to observe the expected failure.**

Run:

```bash
uv run pytest tests/test_calc_projection_benchmark.py -q
```

Expected: the source assertion fails while the benchmark still calls its
experimental helper.

- [ ] **Step 3: Refactor the benchmark to call production code.**

Remove the benchmark-local coordinate worker and the `worker_count >= 2`
branch that reconstructs inputs and invokes Joblib directly. In each timing
branch call:

```python
projection = model.project(
    result,
    n_jobs=worker_count,
    progress=False,
)
```

Keep isolated subprocess execution, warmup, repetitions, numerical equivalence,
RSS measurement, and system metadata. For worker counts greater than one,
compare the production result against the serial projection from worker count
one.

- [ ] **Step 4: Update user and project documentation.**

Replace README text that says `pip install "pypbasex[parallel]"` with the normal
runtime dependency statement. Document:

```python
result = model.transform(image, progress=False)
projection = model.project(result, n_jobs=4, progress=False)
```

State that `n_jobs=None` and `1` are serial, `-1` uses all available CPUs, and
the fast Cartesian reflection path may remain serial. Update the copyright audit
to classify Joblib as required runtime code. Add a dated production-status note
to the old feasibility report and mark the old deferred-interface wording in the
separation design as superseded.

- [ ] **Step 5: Align lint metadata with Python 3.10 support.**

Change `target-version = "py314"` to `target-version = "py310"` so Ruff rejects
accidental syntax newer than the lowest supported runtime. Keep the user's dependency lower bounds
`numpy>=2.0`, `scipy>=1.11`, `joblib>=1.4` and `requires-python = ">=3.10"`.

- [ ] **Step 6: Run documentation and benchmark tests.**

Run:

```bash
uv run pytest tests/test_calc_projection_benchmark.py -q
uv run ruff check .
uv run ruff format --check .
```

Expected: benchmark smoke and lint checks pass without any `pypbasex[parallel]`
references in user-facing documentation.

- [ ] **Step 7: Commit documentation and benchmark migration.**

```bash
git add benchmarks/benchmark_calc_projection_parallel.py tests/test_calc_projection_benchmark.py README.md docs/copyright-open-source-audit.md docs/superpowers/specs/2026-07-30-transform-project-separation-design.md docs/superpowers/reports/2026-07-30-calc-projection-parallel.md pyproject.toml
git commit -m "docs: publish project parallel interface"
```

## Task 5: Full Verification and Python Matrix

**Files:**

* No new production files.
* Modify tests or implementation only if a verification failure identifies a
  concrete regression.

- [ ] **Step 1: Run the full test suite on the active interpreter.**

```bash
uv run pytest
```

Expected: all tests pass, including the new parallel projection and dependency
migration coverage.

- [ ] **Step 2: Run all static and packaging checks.**

```bash
uv run ruff check .
uv run ruff format --check .
uv build
```

Expected: Ruff reports no violations and `uv build` creates valid source and
wheel distributions.

- [ ] **Step 3: Run the full suite under Python 3.10 and Python 3.14 when both
  interpreters are available.**

```bash
uv run --python 3.10 pytest
uv run --python 3.14 pytest
```

Expected: both commands pass. If a requested interpreter is unavailable in the
local environment, record that fact and run the available interpreter's full
suite without changing the supported-version requirement.

- [ ] **Step 4: Run the production benchmark smoke test.**

```bash
uv run python benchmarks/benchmark_calc_projection_parallel.py --smoke --workers 1 2 4 --repeats 1
```

Expected: worker counts one, two, and four produce numerically equivalent output
and a JSON result without exceptions.

- [ ] **Step 5: Inspect the final diff and status.**

```bash
git diff HEAD~4 --stat
git status --short
rg -n 'pypbasex\[parallel\]|optional.*parallel|no `n_jobs` parameter' README.md docs src tests pyproject.toml
```

Expected: no stale user-facing optional-install instructions remain, only
intentional historical references are retained, and the worktree contains only
the implementation changes and their tests.
