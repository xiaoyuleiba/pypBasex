# Move `n_jobs` to `PBasexBasis.prepare()`

## Goal

`PBasexBasis` construction describes only the projected basis itself. Worker
allocation is an execution choice made when preparation starts, so `n_jobs`
moves from `PBasexBasis.__init__()` to `PBasexBasis.prepare()`.

## Public API

The constructor no longer accepts or exposes `n_jobs`:

```python
basis = PBasexBasis(
    image_shape=(1000, 1000),
    legendre_orders=[0, 2, 4, 6],
    sampling="polar",
)
```

Preparation accepts the worker choice as a keyword-only argument:

```python
basis.prepare(n_jobs=-1, progress="auto")
```

The signature is:

```python
def prepare(
    self,
    *,
    n_jobs: int | None = None,
    progress: ProgressSetting = "auto",
) -> PBasexBasis:
```

`None` and `1` select the serial path without importing joblib. Other nonzero
built-in integers select the existing joblib path. Negative integers retain
joblib semantics. Booleans, zero, and non-integers are rejected before checking
whether the basis is already ready.

No constructor compatibility alias or deprecation period is provided. Passing
`n_jobs` to `PBasexBasis()` raises Python's normal unexpected-keyword
`TypeError`.

## State and Concurrency

`n_jobs` is resolved to a local value inside each `prepare()` call and is never
stored on `PBasexBasis`. The preparation leader passes that value into the
parallel implementation and task builder.

Concurrent calls retain the existing single-flight behavior. Each caller first
validates its arguments. The first caller that becomes leader determines the
worker allocation for that preparation. Later callers wait on the same future,
even if they supplied a different valid `n_jobs` value.

Calling `prepare()` on an already ready basis remains idempotent. Its `n_jobs`
and `progress` arguments are validated, then the method returns the same basis
without performing work.

## Persistence

New basis artifact metadata omits `n_jobs` because worker allocation does not
describe the numerical basis. Loaded `PBasexBasis` objects do not gain an
`n_jobs` attribute.

The basis artifact schema version remains unchanged. Existing schema-version-2
artifacts may contain an extra `n_jobs` key, and the loader already permits
unrecognized top-level metadata keys. The loader ignores that legacy key.
Saving a loaded legacy artifact writes new metadata without `n_jobs`.

## Internal Changes

The immutable public slot list drops `n_jobs`. `_prepare_parallel()` receives
the resolved worker count explicitly and uses it for both `joblib.Parallel` and
`_build_parallel_tasks()`. Artifact writers stop reading `basis.n_jobs`, and
the loader stops restoring it.

No numerical projection, chunking, progress reporting, factorization, or model
behavior changes.

## Documentation

The optional-dependency section and quick-start example document
`prepare(n_jobs=...)` as the parallel entry point. Existing examples that rely
on serial preparation remain valid.

## Tests

Tests establish the following behavior:

1. `PBasexBasis(..., n_jobs=...)` is rejected.
2. `prepare(n_jobs=None)` and `prepare(n_jobs=1)` use the serial path.
3. `prepare(n_jobs=2)` and negative values use the existing parallel path.
4. Invalid `n_jobs` values fail at `prepare()`, including on a ready basis.
5. Serial and parallel numerical results remain equivalent for polar and
   Cartesian sampling.
6. New saved metadata omits `n_jobs`.
7. A legacy artifact containing `n_jobs` loads successfully, exposes no
   `n_jobs` attribute, and is resaved without that key.
8. The complete test suite, Ruff lint, and Ruff format checks pass.
