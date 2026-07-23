# Explicit Basis and Model Lifecycle — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development`.
> Steps use checkbox (`- [ ]`) syntax. Complete each task's RED→GREEN→REFACTOR→COMMIT
> cycle before proceeding.

**Goal:** Replace the monolithic `PBasex`/`pbasex_transform` with `PBasexBasis`
(CONFIGURED→READY, sparse CSR projection, explicit persistence) and a
factorized-only `PBasex` (created via `basis.factorize()` or `PBasex.load()`),
remove the one-shot entry point, and add atomic artifact save/load, subset
factorization, concurrency safety, and a public error hierarchy.

**Architecture:** Three new modules (`errors.py`, `basis_model.py`, `model.py`)
hold the new public classes. `transform.py` is deleted. `__init__.py` exports
`PBasexBasis`, `PBasex`, `PBasexResult`, `__version__`. Existing `basis.py`,
`geometry.py`, `projection.py`, `sampling.py`, `solver.py`, `result.py` are
preserved as internal dependencies.

**Tech Stack:** Python 3.14, NumPy, SciPy (sparse CSR, SVD), pytest, ruff.

---
## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `src/pypbasex/errors.py` | **Create** | Exception hierarchy |
| `src/pypbasex/basis_model.py` | **Create** | `PBasexBasis` (config, prepare, factorize, save, load) |
| `src/pypbasex/model.py` | **Create** | `PBasex` rewritten (transform, save, load) |
| `src/pypbasex/__init__.py` | **Modify** | New exports, remove old |
| `src/pypbasex/transform.py` | **Delete** | Superseded |
| `tests/test_errors.py` | **Create** | Error class tests |
| `tests/test_basis_model.py` | **Create** | PBasexBasis tests (state, sparse, prepare, factorize, persist, concurrent) |
| `tests/test_model.py` | **Create** | Rewritten PBasex tests (transform, persist, concurrent) |
| `tests/test_package.py` | **Modify** | Update export assertions |
| `tests/test_transform.py` | **Delete** | Superseded by test_basis_model.py + test_model.py |
| `benchmarks/benchmark_model_lifecycle.py` | **Create** | Manual benchmark (excluded from CI) |

---
## Spec Coverage Table

| Spec Section | Tasks |
|---|---|
| Public Objects (`PBasexBasis`, `PBasex`, exports) | 2, 4, 6, 8 |
| Basis State & Preparation (CONFIGURED→READY, idempotent, rollback) | 2, 3 |
| Projected-Basis Layout (CSR, exact zeros, structural fractions) | 3 |
| Subset Factorization (orders, centers, radii, weights) | 4 |
| Explicit Basis Persistence (atomic, per-order lazy load, digests) | 5 |
| Explicit Model Persistence (compressed/uncompressed, self-contained) | 7 |
| Artifact Format & Publication (10 rules) | 5, 7 |
| Error Model (TypeError, ValueError, RuntimeError hierarchy) | 1 |
| Concurrency & Ownership (read-only, concurrent factorize/transform/save) | 9 |
| Top-level exports, no `pbasex_transform`, no cache fns | 8 |
| Documentation & Migration (README, removal without alias) | 10 |
| Benchmark Plan (manual script at `benchmarks/`) | 11 |
| Test Strategy (basis, subset, persistence, concurrency, public API) | 2–10 |

---
## Task 1: Error Hierarchy

**Files:** Create `src/pypbasex/errors.py`, `tests/test_errors.py`

- [ ] **Step 1: RED** — Write `tests/test_errors.py` with:
  * `PBasexBasisNotPreparedError(RuntimeError)` — raised by `factorize()`/`save()` on configured basis
  * `PBasexArtifactError(RuntimeError)` — base for artifact failures
  * `PBasexArtifactFormatError(PBasexArtifactError)`
  * `PBasexArtifactIntegrityError(PBasexArtifactError)`
  * `PBasexArtifactVersionError(PBasexArtifactError)`
  * Test each is importable, has correct MRO, carries a message, `isinstance` checks
  ```bash
  uv run pytest tests/test_errors.py -v  # FAIL — module not found
  ```

- [ ] **Step 2: GREEN** — Implement `src/pypbasex/errors.py` with the five exception classes
  ```bash
  uv run pytest tests/test_errors.py -v  # PASS
  ```

- [ ] **Step 3: COMMIT**
  ```bash
  git add src/pypbasex/errors.py tests/test_errors.py
  git commit -m "feat: add public error hierarchy for basis and artifact lifecycle"
  ```

---
## Task 2: PBasexBasis — Config, State, Immutability

**Files:** Create `src/pypbasex/basis_model.py`, `tests/test_basis_model.py`

- [ ] **Step 1: RED** — Write tests in `tests/test_basis_model.py`:
  * `test_constructor_validates_and_freezes_configuration` — valid args → CONFIGURED, all config attrs readable, `_state` is CONFIGURED
  * `test_constructor_rejects_invalid_sampling` — `sampling="invalid"` → ValueError
  * `test_constructor_rejects_bool_for_int_params` — `n_theta=True` → TypeError
  * `test_constructor_rejects_float16_dtype` — `dtype=np.float16` → TypeError
  * `test_constructor_accepts_defaults` — `PBasexBasis((100,100))` works with all defaults
  * `test_configured_basis_is_immutable` — `setattr` → AttributeError
  * `test_factorize_on_configured_raises_not_prepared` — `basis.factorize()` → `PBasexBasisNotPreparedError`
  * `test_save_on_configured_raises_not_prepared` — `basis.save(path)` → `PBasexBasisNotPreparedError`
  * `test_image_shape_accepts_sequence` — `[5,5]` works
  ```bash
  uv run pytest tests/test_basis_model.py -v  # FAIL
  ```

- [ ] **Step 2: GREEN** — Implement `PBasexBasis.__init__` with:
  * Validate/freeze: `image_shape`, `legendre_orders`, `sampling`, `dtype`, `fwhm`, `radial_step`, `n_theta`, `projection_step`, `projection_cutoff`, `origin`, `rmax`
  * Use existing validators from `basis.py`, `geometry.py`, `transform.py`
  * `_state = _BasisState.CONFIGURED`
  * `_initialized` immutability guard (same pattern as old `PBasex`)
  * `factorize()` and `save()` stub that raises `PBasexBasisNotPreparedError`
  ```bash
  uv run pytest tests/test_basis_model.py -v  # PASS
  ```

- [ ] **Step 3: COMMIT**
  ```bash
  git add src/pypbasex/basis_model.py tests/test_basis_model.py
  git commit -m "feat: add PBasexBasis configuration, state, and immutability"
  ```

---
## Task 3: PBasexBasis — prepare() with Sparse CSR Projection

**Files:** Modify `src/pypbasex/basis_model.py`, `tests/test_basis_model.py`

- [ ] **Step 1: RED** — Add tests to `tests/test_basis_model.py`:
  * `test_prepare_polar_returns_self_and_transitions_to_ready` — `basis.prepare()` returns `basis`, `_state` is READY
  * `test_prepare_is_idempotent` — second call returns immediately
  * `test_prepare_polar_stores_csr_per_order` — each `_projected[order]` is `scipy.sparse.csr_array`
  * `test_csr_polar_block_has_correct_shape` — `(n_theta * (rmax+1), n_centers)`
  * `test_csr_only_drops_exact_zeros` — all nonzero values preserved exactly
  * `test_dense_to_csr_reconstruction_matches_original` — CSR `.toarray()` == original dense
  * `test_prepare_polar_and_cartesian_both_supported` — both backends work
  * `test_prepare_preserves_float32` — dtype propagated
  * `test_structural_zero_fraction_polar` — for canonical config, fraction ≈ 49.2%
  * `test_structural_zero_fraction_cartesian` — ≈ 65.7%
  * `test_prepare_failure_rolls_back_to_configured` — mock projection to raise → state back to CONFIGURED, `_projected` is None
  * `test_ready_basis_is_still_immutable` 
  ```bash
  uv run pytest tests/test_basis_model.py -v  # FAIL
  ```

- [ ] **Step 2: GREEN** — Implement `PBasexBasis.prepare()`:
  * Threading lock for concurrent prepare safety
  * Generate sampling grid (polar or cartesian)
  * For each Legendre order: compute dense projection block → `scipy.sparse.csr_array` (eliminating exact zeros only, no threshold)
  * Store as `dict[int, csr_array]` keyed by order
  * Set `_state = READY`, freeze grid arrays
  * On failure: discard partial state, `_state = CONFIGURED`, re-raise
  ```bash
  uv run pytest tests/test_basis_model.py -v  # PASS
  ```

- [ ] **Step 3: REFACTOR** — Extract helper `_project_one_order()` for clarity
  ```bash
  uv run pytest tests/test_basis_model.py tests/test_projection.py -v  # PASS
  ```

- [ ] **Step 4: COMMIT**
  ```bash
  git add src/pypbasex/basis_model.py tests/test_basis_model.py
  git commit -m "feat: implement PBasexBasis.prepare() with sparse CSR projection"
  ```

---
## Task 4: PBasexBasis — factorize() with Subset Selection

**Files:** Modify `src/pypbasex/basis_model.py`, `tests/test_basis_model.py`

- [ ] **Step 1: RED** — Add tests:
  * `test_factorize_returns_pbasex` — returns `PBasex` instance (name-only check until Task 6)
  * `test_factorize_requires_ready_state` → `PBasexBasisNotPreparedError`
  * `test_factorize_full_orders_reconstructs_from_svd` — full set, verify weighted design reconstruction
  * `test_factorize_subset_orders` — `legendre_orders=[0,2]` from `[0,1,2]` basis
  * `test_factorize_radial_center_range` — closed interval `(0.0, 300.0)` selects correct columns
  * `test_factorize_fit_radius` — `(20.0, 300.0)` selects correct rows
  * `test_factorize_weights_validated_on_full_grid_then_masked` — weights with full-grid shape, only valid/fit-radius rows enter SVD
  * `test_factorize_selection_must_retain_at_least_one` — empty selection → ValueError
  * `test_factorize_rejects_order_not_in_basis` — `[8]` when basis has `[0,2]` → ValueError
  * `test_multiple_factorize_calls_independent` — 3 calls with different subsets → 3 independent results
  * `test_basis_deleted_after_factorize_model_still_works` — `del basis; model.transform(...)` works
  ```bash
  uv run pytest tests/test_basis_model.py -v  # FAIL
  ```

- [ ] **Step 2: GREEN** — Implement `PBasexBasis.factorize()`:
  * Validate ready state
  * Resolve subset: `legendre_orders`, `radial_center_range`, `fit_radius`
  * Select CSR order blocks, slice by row mask (fit_radius) and column mask (center_range)
  * Assemble design matrix (vstack CSR blocks → dense order-major)
  * Validate weights on full grid, apply row mask
  * `factorize_weighted(design, weights)` → SVDFactors
  * Construct and return `PBasex` (stub class for now, Task 6 will expand)
  ```bash
  uv run pytest tests/test_basis_model.py -v  # PASS
  ```

- [ ] **Step 3: COMMIT**
  ```bash
  git add src/pypbasex/basis_model.py tests/test_basis_model.py
  git commit -m "feat: implement PBasexBasis.factorize() with subset selection"
  ```

---
## Task 5: PBasexBasis — save() and load()

**Files:** Modify `src/pypbasex/basis_model.py`, `tests/test_basis_model.py`

- [ ] **Step 1: RED** — Add persistence tests:
  * `test_save_and_load_round_trip` — polar basis save/load, loaded basis is READY, same config
  * `test_save_requires_ready_state` → `PBasexBasisNotPreparedError`
  * `test_save_rejects_existing_target` — `FileExistsError`
  * `test_save_requires_existing_parent_dir` — `FileNotFoundError` for nonexistent parent
  * `test_load_metadata_only_no_eager_decompress` — loaded basis is READY but `_projected` empty, first factorize triggers load
  * `test_first_factorize_loads_and_caches_order` — order loaded once, reused
  * `test_per_order_load_is_instance_local` — two loaded bases don't share arrays
  * `test_artifact_layout_matches_spec` — check dir structure (metadata.json, radial_centers.npy, sampling_grid/, projected/order_N.npz)
  * `test_save_is_atomic` — kill during write → no partial target published
  * `test_load_rejects_missing_file` → `PBasexArtifactIntegrityError`
  * `test_load_rejects_digest_mismatch` → `PBasexArtifactIntegrityError`
  * `test_load_rejects_wrong_schema_version` → `PBasexArtifactVersionError`
  * `test_load_rejects_malformed_metadata` → `PBasexArtifactFormatError`
  * `test_cartesian_basis_round_trip` — same as polar but cartesian
  * `test_save_no_pickle_no_object_arrays` — verify metadata.json structure
  ```bash
  uv run pytest tests/test_basis_model.py -v  # FAIL
  ```

- [ ] **Step 2: GREEN** — Implement `PBasexBasis.save(path)`:
  * Validate READY state, parent exists, target absent
  * Create temp sibling dir `<path>.tmp.<uuid>`
  * Write `metadata.json` (sorted keys, schema version, package version, digests)
  * Write `radial_centers.npy`, sampling grid `.npy` files
  * Write each projected order via `scipy.sparse.save_npz(..., compressed=True)`
  * Compute SHA-256 per file → store in metadata
  * `os.replace(temp, path)` atomic publish
  * On failure: `shutil.rmtree(temp)`, never publish partial
  * Implement `PBasexBasis.load(path)`:
    * Validate metadata.json, schema version, digests
    * Return READY basis with `_projected = {}` and `_loaded_from = path`
    * Lazy-load on first `factorize()` per order (thread-safe per-order lock)
  ```bash
  uv run pytest tests/test_basis_model.py -v  # PASS
  ```

- [ ] **Step 3: COMMIT**
  ```bash
  git add src/pypbasex/basis_model.py tests/test_basis_model.py
  git commit -m "feat: implement PBasexBasis save/load with atomic publication"
  ```

---
## Task 6: Rewrite PBasex as Factorized Model

**Files:** Create `src/pypbasex/model.py`, `tests/test_model.py`

- [ ] **Step 1: RED** — Write `tests/test_model.py`:
  * `test_model_transform_returns_pbasex_result` — basic transform
  * `test_model_owns_svd_factors_and_weights` — factors stored, read-only
  * `test_model_does_not_retain_projected_basis` — no `_projected` attribute
  * `test_model_created_via_factorize` — from `basis.factorize(...)`
  * `test_model_transform_with_rcond` — rcond truncation works
  * `test_model_transform_with_reconstruct` — reconstruction works
  * `test_model_is_immutable` — setattr → AttributeError
  * `test_model_transform_rejects_wrong_shape_image` — ValueError
  * `test_model_transform_polar_and_cartesian` — both backends
  * `test_model_float32_end_to_end` — dtype preserved
  * `test_model_weights_are_copied` — caller mutation doesn't affect
  ```bash
  uv run pytest tests/test_model.py -v  # FAIL (no module)
  ```

- [ ] **Step 2: GREEN** — Implement `src/pypbasex/model.py`:
  * `PBasex` with private constructor (called by `basis.factorize()`)
  * Store: geometry, legendre_orders, radial_centers, sampling grid, SVDFactors, weights, dtype, fwhm, sampling
  * `transform(image, rcond=0.0, reconstruct=False)` → `PBasexResult` (adapt from old `PBasex.transform`)
  * Immutability guard
  * Update `basis_model.py` `factorize()` to construct real `PBasex`
  ```bash
  uv run pytest tests/test_model.py tests/test_basis_model.py -v  # PASS
  ```

- [ ] **Step 3: COMMIT**
  ```bash
  git add src/pypbasex/model.py tests/test_model.py src/pypbasex/basis_model.py
  git commit -m "feat: rewrite PBasex as factorized model created via basis.factorize()"
  ```

---
## Task 7: PBasex — save() and load()

**Files:** Modify `src/pypbasex/model.py`, `tests/test_model.py`

- [ ] **Step 1: RED** — Add tests:
  * `test_model_save_load_round_trip_uncompressed` — `.npy` factors, memory-mappable
  * `test_model_save_load_round_trip_compressed` — `.npz` factors
  * `test_model_save_default_compression` — when `compression` omitted
  * `test_model_is_self_contained` — load works without source basis
  * `test_model_save_rejects_existing_target` — FileExistsError
  * `test_model_save_atomic` — temp dir, no partial publish
  * `test_model_load_rejects_missing_files` — PBasexArtifactIntegrityError
  * `test_model_load_rejects_digest_mismatch` — PBasexArtifactIntegrityError
  * `test_model_artifact_layout_matches_spec` — verify directory structure
  * `test_model_transform_after_load` — loaded model transforms correctly
  ```bash
  uv run pytest tests/test_model.py -v  # FAIL
  ```

- [ ] **Step 2: GREEN** — Implement `PBasex.save(path, compression="compressed")` and `PBasex.load(path)`:
  * Same atomic publication pattern as basis
  * `compression="uncompressed"` → standalone `.npy` (memory-mappable)
  * `compression="compressed"` → `.npz` per factor
  * Self-contained: no reference to source basis
  * Model metadata includes selected orders, center ranges, fit radii, weights digest
  * `load()` validates metadata, digests, schema, reconstructs `PBasex`
  ```bash
  uv run pytest tests/test_model.py -v  # PASS
  ```

- [ ] **Step 3: COMMIT**
  ```bash
  git add src/pypbasex/model.py tests/test_model.py
  git commit -m "feat: implement PBasex save/load with compressed and uncompressed support"
  ```

---
## Task 8: Update Package Exports and Remove Old Code

**Files:** Modify `src/pypbasex/__init__.py`, delete `src/pypbasex/transform.py`, modify `tests/test_package.py`, delete `tests/test_transform.py`

- [ ] **Step 1: RED** — Update `tests/test_package.py`:
  * Assert `__all__` is exactly `["PBasexBasis", "PBasex", "PBasexResult", "__version__"]`
  * Assert `pypbasex.pbasex_transform` → AttributeError
  * Assert no `set_memory_cache_size`, `memory_cache_info`, `clear_memory_cache` in namespace
  * Assert `PBasexBasis`, `PBasex`, `PBasexResult`, `__version__` all importable
  ```bash
  uv run pytest tests/test_package.py -v  # FAIL
  ```

- [ ] **Step 2: GREEN** — Rewrite `__init__.py`, delete `transform.py`:
  ```python
  from pypbasex.basis_model import PBasexBasis
  from pypbasex.model import PBasex
  from pypbasex.result import PBasexResult
  __version__ = "0.1.0"
  __all__ = ["PBasexBasis", "PBasex", "PBasexResult", "__version__"]
  ```
  Delete `tests/test_transform.py`
  ```bash
  uv run pytest tests/ -v  # All tests PASS (old tests that used PBasex/pbasex_transform removed)
  ```

- [ ] **Step 3: COMMIT**
  ```bash
  git rm src/pypbasex/transform.py tests/test_transform.py
  git add src/pypbasex/__init__.py tests/test_package.py
  git commit -m "feat: update public exports — add PBasexBasis, remove pbasex_transform"
  ```

---
## Task 9: Concurrency Safety

**Files:** Modify `src/pypbasex/basis_model.py`, `tests/test_basis_model.py`; create `tests/test_concurrency.py`

- [ ] **Step 1: RED** — Write `tests/test_concurrency.py`:
  * `test_one_active_prepare_per_basis` — 5 threads call `prepare()`, only 1 does work, all get same result
  * `test_concurrent_factorize_independent` — 3 threads factorize same basis with different subsets → all succeed
  * `test_concurrent_transform_one_model` — 3 threads transform same model → all succeed
  * `test_concurrent_save_single_winner` — 2 threads save same basis to same path → 1 succeeds, 1 gets FileExistsError
  * `test_one_active_load_per_order_per_basis` — 2 threads load same order → 1 loads, other waits
  * `test_independent_loading_of_different_orders` — 2 threads load different orders concurrently
  * `test_save_overlaps_with_factorize` — save + factorize concurrently, both succeed
  ```bash
  uv run pytest tests/test_concurrency.py -v  # FAIL
  ```

- [ ] **Step 2: GREEN** — Add thread safety:
  * `threading.Lock` for prepare (double-checked locking)
  * Per-order locks for lazy loading from disk
  * `save()` uses temp dir per call → atomic rename, `FileExistsError` for losers
  * Factorize works on read-only CSR arrays, no shared mutable state
  * Transform works on read-only SVD factors
  ```bash
  uv run pytest tests/test_concurrency.py -v  # PASS
  ```

- [ ] **Step 3: COMMIT**
  ```bash
  git add src/pypbasex/basis_model.py tests/test_concurrency.py
  git commit -m "feat: add concurrency safety for prepare, factorize, transform, save, and load"
  ```

---
## Task 10: Documentation and Migration

**Files:** Modify `README.md`

- [ ] **Step 1:** Update README with explicit lifecycle examples:
  ```python
  import pypbasex
  basis = pypbasex.PBasexBasis((1000, 1000), legendre_orders=[0,1,2,3,4,5,6]).prepare()
  model = basis.factorize(legendre_orders=[0,2,4,6], radial_center_range=(0,300), fit_radius=(20,300))
  result = model.transform(image)
  # Persistence:
  basis.save("artifacts/vmi_1000_polar_basis")
  model.save("artifacts/vmi_1000_model")
  basis = pypbasex.PBasexBasis.load("artifacts/vmi_1000_polar_basis")
  model = pypbasex.PBasex.load("artifacts/vmi_1000_model")
  ```
  Remove any reference to `pbasex_transform()` or old `PBasex(...)` constructor workflow.

- [ ] **Step 2: COMMIT**
  ```bash
  git add README.md
  git commit -m "docs: update README for explicit basis and model lifecycle API"
  ```

---
## Task 11: Manual Benchmark Script

**Files:** Create `benchmarks/benchmark_model_lifecycle.py`

- [ ] **Step 1:** Write the benchmark script with:
  * `--run-large` flag gate
  * Canonical config: `(1000,1000)`, orders `[0..6]`, float64, fwhm=2.0, radial_step=2
  * Measures: prepare time/RSS/memory, CSR nonzero counts/density, save size/time, load time, factorize time/RSS/memory, SVD rank, singular-value range, model save/load time/size, transform time
  * Polar and Cartesian in separate subprocesses
  * Each timed phase: 5 runs, raw+median+min+max
  * Compare compressed vs uncompressed model paths
  * Print shapes, byte counts, system info, BLAS info, versions
  * Does NOT import pytest; excluded from `testpaths`
  ```bash
  uv run python benchmarks/benchmark_model_lifecycle.py --help  # succeeds
  ```

- [ ] **Step 2: COMMIT**
  ```bash
  git add benchmarks/benchmark_model_lifecycle.py
  git commit -m "perf: add manual model-lifecycle benchmark script"
  ```

---
## Task 12: Final Verification

**No new code.** Run the full quality gate:

- [ ] **Step 1: Full test suite**
  ```bash
  uv run pytest -v  # All tests PASS
  ```

- [ ] **Step 2: Lint and format**
  ```bash
  uv run ruff check .        # 0 errors
  uv run ruff format --check .  # Would be formatted: 0
  ```

- [ ] **Step 3: Build**
  ```bash
  uv build  # succeeds
  ```

- [ ] **Step 4: Spec coverage self-review**
  Review each spec section against the implemented tests and code. Confirm:
  * All public objects (PBasexBasis, PBasex, PBasexResult, __version__) exported
  * No pbasex_transform, no cache functions
  * State machine: CONFIGURED → PREPARING → READY, idempotent, rollback
  * CSR sparse: exact zeros only, correct block shapes, structural fractions
  * Subset factorization: order, center, radius selection with closed intervals
  * Persistence: atomic publish, per-order lazy load, digests, schema versioning
  * Concurrency: per-basis prepare lock, per-order load lock, concurrent factorize/transform/save
  * Error model: full hierarchy with correct MRO
  * All 10 artifact format rules followed

- [ ] **Step 5: git diff review**
  ```bash
  git diff --stat main
  ```
  Confirm no accidental deletions, no leftover references to old API.

- [ ] **Step 6: COMMIT** (if any final fixups needed)
  ```bash
  git commit -m "chore: final verification fixups"
  ```
