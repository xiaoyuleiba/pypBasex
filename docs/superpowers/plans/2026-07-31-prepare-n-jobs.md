# Prepare Worker Configuration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move `n_jobs` from `PBasexBasis` construction and persistence into
the `prepare()` execution call.

**Architecture:** `PBasexBasis` retains only numerical basis configuration.
`prepare()` validates a keyword-only `n_jobs` value, keeps it local to the
single-flight leader, and passes it explicitly into the parallel preparation
path. Basis artifact writers omit the execution setting, while the loader
continues accepting old schema-version-2 metadata that contains the extra key.

**Tech Stack:** Python 3.14, NumPy, SciPy sparse arrays, joblib, pytest, Ruff

**Design:** `docs/superpowers/specs/2026-07-30-prepare-n-jobs-design.md`

---

## File Map

| File | Responsibility |
|---|---|
| `src/pypbasex/basis_model.py` | Public constructor and `prepare()` API, serial and parallel dispatch, basis artifact write and load |
| `tests/test_basis_model.py` | API, dispatch, numerical equivalence, progress, failure recovery, and persistence regression tests |
| `tests/test_concurrency.py` | Single-flight preparation behavior when callers request different worker counts |
| `README.md` | User-facing parallel preparation instructions and example |

Historical design and implementation records remain unchanged.

### Task 1: Move Worker Selection Into `prepare()` and Out of Artifacts

**Files:**

* Modify: `tests/test_basis_model.py:20-105`
* Modify: `tests/test_basis_model.py:106-420`
* Modify: `tests/test_basis_model.py:807-1060`
* Modify: `tests/test_basis_model.py:1313-1329`
* Modify: `tests/test_basis_model.py:1994-2385`
* Modify: `tests/test_concurrency.py:1-40`
* Modify: `src/pypbasex/basis_model.py:120-265`
* Modify: `src/pypbasex/basis_model.py:398-760`
* Modify: `src/pypbasex/basis_model.py:1120-1160`

- [ ] **Step 1: Write failing API, validation, and artifact tests**

Add a constructor boundary test to `TestPBasexBasisConstruction`:

```python
def test_constructor_rejects_preparation_worker_setting(self) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'n_jobs'"):
        PBasexBasis((10, 10), n_jobs=2)
```

Move the intent of the three constructor-level `n_jobs` tests near line 1313
into `TestPBasexBasisPrepare` as `prepare()` behavior tests:

```python
@pytest.mark.parametrize("n_jobs", [None, 1])
def test_prepare_accepts_serial_n_jobs(self, n_jobs: int | None) -> None:
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)

    assert basis.prepare(n_jobs=n_jobs) is basis
    assert basis._state is _BasisState.READY

@pytest.mark.parametrize(
    ("n_jobs", "exception"),
    [
        (True, TypeError),
        (0, ValueError),
        (2.5, TypeError),
    ],
)
def test_prepare_rejects_invalid_n_jobs(
    self,
    n_jobs: object,
    exception: type[Exception],
) -> None:
    basis = PBasexBasis((10, 10))

    with pytest.raises(exception, match="n_jobs"):
        basis.prepare(n_jobs=n_jobs)  # type: ignore[arg-type]

def test_ready_basis_still_validates_n_jobs(self) -> None:
    basis = PBasexBasis(
        (10, 10),
        rmax=3,
        n_theta=4,
        radial_step=2,
    ).prepare()

    with pytest.raises(TypeError, match="n_jobs"):
        basis.prepare(n_jobs=2.5)  # type: ignore[arg-type]
```

Add these tests to `TestPBasexBasisPersistence`:

```python
def test_saved_metadata_omits_n_jobs(self, tmp_path: Path) -> None:
    import json

    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0],
        rmax=3,
        n_theta=4,
        radial_step=2,
    ).prepare()
    target = tmp_path / "basis"

    basis.save(target)

    metadata = json.loads(
        (target / "metadata.json").read_text(encoding="utf-8")
    )
    assert "n_jobs" not in metadata

def test_legacy_n_jobs_is_ignored_and_not_resaved(
    self,
    tmp_path: Path,
) -> None:
    import json

    basis = PBasexBasis(
        (10, 10),
        legendre_orders=[0],
        rmax=3,
        n_theta=4,
        radial_step=2,
    ).prepare()
    legacy = tmp_path / "legacy"
    basis.save(legacy)
    metadata_path = legacy / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["n_jobs"] = -1
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    loaded = PBasexBasis.load(legacy)
    assert not hasattr(loaded, "n_jobs")

    republished = tmp_path / "republished"
    loaded.save(republished)
    republished_metadata = json.loads(
        (republished / "metadata.json").read_text(encoding="utf-8")
    )
    assert "n_jobs" not in republished_metadata
```

Add a deterministic single-flight test to `tests/test_concurrency.py`:

```python
def test_prepare_leader_n_jobs_controls_shared_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
    leader_inside = threading.Event()
    release_leader = threading.Event()
    waiter_inside = threading.Event()
    paths: list[str] = []
    results: list[PBasexBasis] = []
    errors: list[Exception] = []
    original_serial = PBasexBasis._prepare_serial
    original_result = Future.result

    def blocking_serial(
        self: PBasexBasis,
        *,
        on_columns_completed,
    ):
        paths.append("serial")
        leader_inside.set()
        assert release_leader.wait(timeout=2)
        return original_serial(
            self,
            on_columns_completed=on_columns_completed,
        )

    def forbidden_parallel(self: PBasexBasis, **kwargs):
        paths.append("parallel")
        raise AssertionError("waiter started a second preparation")

    def signaling_result(self: Future, timeout=None):
        waiter_inside.set()
        return original_result(self, timeout)

    monkeypatch.setattr(PBasexBasis, "_prepare_serial", blocking_serial)
    monkeypatch.setattr(PBasexBasis, "_prepare_parallel", forbidden_parallel)
    monkeypatch.setattr(Future, "result", signaling_result)

    def worker(n_jobs: int) -> None:
        try:
            results.append(basis.prepare(n_jobs=n_jobs))
        except Exception as exc:
            errors.append(exc)

    leader = threading.Thread(target=worker, args=(1,))
    waiter = threading.Thread(target=worker, args=(2,))
    leader.start()
    assert leader_inside.wait(timeout=2)
    waiter.start()
    assert waiter_inside.wait(timeout=2)
    release_leader.set()
    leader.join(timeout=2)
    waiter.join(timeout=2)

    assert not errors
    assert paths == ["serial"]
    assert results == [basis, basis]
```

- [ ] **Step 2: Run the new tests and verify the behavior is red**

Run:

```bash
uv run pytest \
  tests/test_basis_model.py::TestPBasexBasisConstruction::test_constructor_rejects_preparation_worker_setting \
  tests/test_basis_model.py::TestPBasexBasisPrepare::test_prepare_accepts_serial_n_jobs \
  tests/test_basis_model.py::TestPBasexBasisPrepare::test_prepare_rejects_invalid_n_jobs \
  tests/test_basis_model.py::TestPBasexBasisPrepare::test_ready_basis_still_validates_n_jobs \
  tests/test_basis_model.py::TestPBasexBasisPersistence::test_saved_metadata_omits_n_jobs \
  tests/test_basis_model.py::TestPBasexBasisPersistence::test_legacy_n_jobs_is_ignored_and_not_resaved \
  tests/test_concurrency.py::test_prepare_leader_n_jobs_controls_shared_work \
  -v
```

Expected: failures show that the constructor still accepts `n_jobs` and
`prepare()` does not accept it. Artifact failures show that metadata still
contains and restores `n_jobs`.

- [ ] **Step 3: Implement local validation, dispatch, and artifact cleanup**

In `PBasexBasis`, remove `"n_jobs"` from `__slots__`, remove the constructor
parameter and validation block, and remove `self.n_jobs = resolved_n_jobs`.
Replace the class docstring worker description with:

```python
"""Validated, frozen configuration for one projected pBasex basis.

The constructor validates and freezes basis configuration but performs no
numerical projection. Call ``prepare()`` to select execution settings,
generate the projected basis, and transition to READY state.

One basis covers exactly one sampling backend, detector geometry,
computation dtype, and set of Legendre orders.
"""
```

Change `_prepare_parallel()` to receive the resolved worker count:

```python
def _prepare_parallel(
    self,
    *,
    n_jobs: int,
    on_columns_completed: Callable[[int], None],
) -> tuple[dict[int, csr_array], PolarSamplingGrid | CartesianSamplingGrid]:
```

Inside `_prepare_parallel()`, replace both `self.n_jobs` reads:

```python
with Parallel(
    n_jobs=n_jobs,
    return_as="generator_unordered",
) as parallel:
```

```python
tasks = _build_parallel_tasks(
    [order_int],
    n_centers,
    n_jobs,
)
```

Change `prepare()` and place validation before the ready fast path:

```python
def prepare(
    self,
    *,
    n_jobs: int | None = None,
    progress: ProgressSetting = "auto",
) -> PBasexBasis:
    """Generate the projected basis and transition to READY.

    Idempotent: a ready basis validates the call and returns immediately.
    Concurrent callers share one active preparation. The leader's valid
    ``n_jobs`` value determines worker allocation for that preparation.

    *n_jobs* is ``None`` or ``1`` for serial execution. Other nonzero
    built-in integers use joblib, including its negative worker convention.
    *progress* controls display: ``"auto"`` (default), ``True``, or
    ``False``.
    """
    resolved_progress = _validate_progress(progress)
    if n_jobs is None:
        resolved_n_jobs = 1
    else:
        if isinstance(n_jobs, bool) or type(n_jobs) is not int:
            raise TypeError("n_jobs must be a built-in integer or None")
        if n_jobs == 0:
            raise ValueError("n_jobs must be nonzero")
        resolved_n_jobs = n_jobs
```

Keep the existing single-flight code after that validation. Change only its
leader dispatch:

```python
if resolved_n_jobs == 1:
    projected, grid = self._prepare_serial(
        on_columns_completed=reporter.advance,
    )
else:
    projected, grid = self._prepare_parallel(
        n_jobs=resolved_n_jobs,
        on_columns_completed=reporter.advance,
    )
```

Delete this entry from the metadata dictionaries in both
`_write_basis_artifact()` and `_write_basis_artifact_from_disk()`:

```python
"n_jobs": basis.n_jobs,
```

Delete this line from `PBasexBasis.load()`:

```python
object.__setattr__(instance, "n_jobs", metadata.get("n_jobs", 1))
```

Do not add `n_jobs` to `required_keys` and do not change `_SCHEMA_VERSION`.
Top-level extra metadata keys remain accepted, so old artifacts load without a
schema migration.

- [ ] **Step 4: Migrate existing parallel tests to the new call site**

For every existing basis setup in `TestJoblibParallel`, remove `n_jobs` from
`PBasexBasis(...)` and pass it to the following preparation call. Representative
transformations are:

```python
basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
basis.prepare(n_jobs=1)
```

```python
basis = PBasexBasis((10, 10), rmax=3, n_theta=4, radial_step=2)
with pytest.raises(ImportError, match=r"pypbasex\[parallel\]"):
    basis.prepare(n_jobs=2)
```

```python
basis_serial = PBasexBasis(**cfg)
basis_serial.prepare(n_jobs=1)
basis_parallel = PBasexBasis(**cfg)
basis_parallel.prepare(n_jobs=2)
```

Apply the same move in these tests:

* `test_parallel_prepare_generates_one_order_at_a_time`
* `test_serial_n_jobs_1_does_not_import_joblib`
* `test_missing_joblib_raises_clear_error`
* `test_serial_still_works_when_joblib_blocked`
* `test_negative_n_jobs_accepted`
* `test_serial_vs_parallel_numerical_equivalence_polar`
* `test_serial_vs_parallel_numerical_equivalence_cartesian`
* `test_parallel_prepare_failure_cleans_temp_and_resets_state`
* `test_parallel_config_instrumented_backend_and_threads`
* `test_parallel_with_inner_max_num_threads_executes`
* `test_parallel_worker_dispatch_instrumented`
* `test_parallel_prepare_reports_completed_columns`

Remove assertions that read `basis.n_jobs`. Keep `_effective_n_jobs()` and
`_build_parallel_tasks()` unit tests unchanged because their interfaces remain
valid.

- [ ] **Step 5: Run focused API and parallel tests**

Run:

```bash
uv run pytest \
  tests/test_basis_model.py::TestPBasexBasisConstruction \
  tests/test_basis_model.py::TestPBasexBasisPrepare \
  tests/test_basis_model.py::TestPBasexBasisPersistence \
  tests/test_basis_model.py::TestJoblibParallel \
  tests/test_concurrency.py \
  -v
```

Expected: all selected tests pass. Tests guarded by missing optional joblib may
skip.

- [ ] **Step 6: Commit the API migration**

```bash
git add src/pypbasex/basis_model.py tests/test_basis_model.py tests/test_concurrency.py
git commit -m "refactor: move basis workers to prepare"
```

### Task 2: Update User Documentation

**Files:**

* Modify: `README.md:22-30`
* Modify: `README.md:73-82`

- [ ] **Step 1: Update the optional dependency instructions**

Replace the parallel preparation paragraph with:

```markdown
* **Parallel basis generation**: `pip install "pypbasex[parallel]"` installs
  joblib. Pass `n_jobs > 1` to `PBasexBasis.prepare()` for parallel dispatch
  over disjoint center-column tasks within one Legendre order at a time, with
  deterministic memmap output.
  `prepare(n_jobs=1)` and `prepare(n_jobs=None)` use the serial path and never
  import joblib. Negative values are valid per joblib.
```

- [ ] **Step 2: Show the execution setting at preparation time**

Change the quick-start chain to:

```python
basis = pypbasex.PBasexBasis(
    image_shape=(1000, 1000),
    legendre_orders=[0, 1, 2, 3, 4, 5, 6],
    sampling="polar",
).prepare(n_jobs=-1, progress="auto")
```

- [ ] **Step 3: Check all active source, tests, and README references**

Run:

```bash
rg -n "n_jobs" src/pypbasex tests README.md
```

Expected:

* `PBasexBasis.__init__` and instance metadata contain no `n_jobs`.
* Runtime examples pass `n_jobs` to `prepare()`.
* The deliberate constructor rejection test is the only active constructor
  call that passes `n_jobs`.
* Private task helpers still accept explicit `n_jobs` arguments.

- [ ] **Step 4: Commit documentation**

```bash
git add README.md
git commit -m "docs: pass worker count to prepare"
```

### Task 3: Complete Verification

**Files:**

* Verify: `src/pypbasex/basis_model.py`
* Verify: `tests/test_basis_model.py`
* Verify: `README.md`

- [ ] **Step 1: Run the complete test suite**

Run:

```bash
uv run pytest
```

Expected: all tests pass, with only documented optional skips.

- [ ] **Step 2: Run Ruff lint**

Run:

```bash
uv run ruff check .
```

Expected: exit code 0 with no lint errors.

- [ ] **Step 3: Run Ruff format verification**

Run:

```bash
uv run ruff format --check .
```

Expected: exit code 0 and all files already formatted.

- [ ] **Step 4: Inspect the final scoped diff**

Run:

```bash
git status --short
git diff HEAD~2 -- src/pypbasex/basis_model.py tests/test_basis_model.py README.md
```

Expected: only the approved API migration, artifact cleanup, documentation,
and their tests appear. Existing unrelated untracked files remain untouched.
