# pBasex In-Memory Transform Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify polar and right-half Cartesian sampling, weighted economy-SVD solving, result construction, and the public in-memory pBasex transform.

**Architecture:** Keep interpolation in `sampling.py`, weighted factorization and singular-value application in `solver.py`, derived distributions in `result.py`, and orchestration in `transform.py`. `PBasex` owns one immutable configuration and one in-memory factorization; `pbasex_transform` constructs that object for one-shot use. This stage performs no process-global reuse, disk I/O, joblib dispatch, or PyAbel integration.

**Tech Stack:** Python 3.14, NumPy 2.4 or newer, SciPy 1.17 or newer, pytest, Ruff, uv

---

## Delivery boundary

This is the second of the four plans defined by the approved core design.

1. The numerical foundation already supplies geometry, Gaussian and Legendre
   evaluation, and fixed-step forward projection.
2. This plan adds both solver-grid samplers, Cartesian point projection, weighted
   SVD, result construction, and in-memory public transforms.
3. The next plan adds process memory reuse, atomic content-addressed disk artifacts,
   and deterministic optional joblib generation.
4. The completion plan adds the PyAbel adapter, external regression hooks, public
   documentation, and full acceptance testing.

The cache parameters `basis_dir` and `n_jobs` are intentionally absent in this
stage. All arrays are generated in memory and owned by the `PBasex` instance.

## File map

* Create `src/pypbasex/sampling.py` for cubic polar and right-half Cartesian image
  sampling.
* Create `tests/test_sampling.py` for coordinate layout, reflection averaging,
  subpixel interpolation, masks, dtype, and validation.
* Modify `src/pypbasex/projection.py` to project paired Cartesian point arrays.
* Modify `tests/test_projection.py` for Cartesian point-block layout and parity.
* Create `src/pypbasex/solver.py` for polar block assembly, immutable weighted
  economy-SVD factors, and transform-time `rcond`.
* Create `tests/test_solver.py` for factor reconstruction, coefficient recovery,
  weighting, masking, singular values, dtype, and validation.
* Create `src/pypbasex/result.py` for immutable coefficients, harmonics, intensity,
  beta values, and optional Cartesian reconstruction.
* Create `tests/test_result.py` for analytic radial quantities, zero denominators,
  odd-order sign, masking, and immutable output.
* Create `src/pypbasex/transform.py` for `PBasex` and `pbasex_transform`.
* Create `tests/test_transform.py` for polar configuration, both sampling backends,
  weighted fitting, odd-order recovery, and public validation.
* Modify `src/pypbasex/__init__.py` to export the two public entry points and result
  type.
* Modify `README.md` to record the implemented in-memory boundary and remaining
  cache and integration stages.

### Task 1: Implement polar and right-half Cartesian sampling

**Files:**

* Create: `tests/test_sampling.py`
* Create: `src/pypbasex/sampling.py`

- [ ] **Step 1: Write the failing sampling tests**

The tests must define these exact behaviors:

```python
def test_polar_sampler_averages_left_and_right_cubic_samples() -> None:
    image = np.zeros((5, 5), dtype=np.float64)
    image[2, 1] = 2.0
    image[2, 3] = 6.0
    geometry = DetectorGeometry.create((5, 5), rmax=1)
    grid = polar_sampling_grid(geometry, n_theta=2)

    sampled = sample_polar_image(image, grid)

    assert sampled.shape == (2, 2)
    np.testing.assert_allclose(sampled[1, 1], 4.0, atol=1e-12)


def test_cartesian_grid_uses_right_rectangle_and_inscribed_mask() -> None:
    geometry = DetectorGeometry.create((5, 5))

    grid = cartesian_sampling_grid(geometry)

    assert grid.rows.shape == (5, 3)
    assert grid.columns.shape == (5, 3)
    assert grid.valid.shape == (5, 3)
    np.testing.assert_array_equal(grid.columns[0], [2.0, 3.0, 4.0])
    assert np.count_nonzero(grid.valid) == 9
    np.testing.assert_array_equal(grid.reflected_columns[2], [2.0, 1.0, 0.0])


def test_cartesian_sampler_averages_reflected_detector_values() -> None:
    image = np.arange(25, dtype=np.float64).reshape(5, 5)
    grid = cartesian_sampling_grid(DetectorGeometry.create((5, 5)))

    sampled = sample_cartesian_image(image, grid)

    np.testing.assert_allclose(sampled[2], [12.0, 12.0, 12.0], atol=1e-12)


def test_sampling_preserves_float32() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=1)
    polar = polar_sampling_grid(geometry, n_theta=2, dtype=np.float32)
    cartesian = cartesian_sampling_grid(geometry, dtype=np.float32)
    image = np.ones((5, 5), dtype=np.float32)

    assert sample_polar_image(image, polar, dtype=np.float32).dtype == np.float32
    assert (
        sample_cartesian_image(image, cartesian, dtype=np.float32).dtype
        == np.float32
    )
```

Add parametrized rejection tests for non-two-dimensional input, a shape that does
not cover the grids, nonfinite image values, nonfloating computation dtypes, and a
non-`DetectorGeometry` Cartesian-grid argument.

- [ ] **Step 2: Run the sampling tests and verify the missing-module failure**

Run:

```bash
uv run pytest tests/test_sampling.py -q
```

Expected: collection fails because `pypbasex.sampling` does not exist.

- [ ] **Step 3: Add the minimal sampling implementation**

Implement:

```python
@dataclass(frozen=True, slots=True)
class CartesianSamplingGrid:
    rows: NDArray[np.floating]
    columns: NDArray[np.floating]
    reflected_columns: NDArray[np.floating]
    radii: NDArray[np.floating]
    detector_cosine: NDArray[np.floating]
    valid: NDArray[np.bool_]


def cartesian_sampling_grid(
    geometry: DetectorGeometry,
    *,
    dtype: object = np.float64,
) -> CartesianSamplingGrid


def sample_polar_image(
    image: ArrayLike,
    grid: PolarSamplingGrid,
    *,
    dtype: object = np.float64,
) -> NDArray[np.floating]


def sample_cartesian_image(
    image: ArrayLike,
    grid: CartesianSamplingGrid,
    *,
    dtype: object = np.float64,
) -> NDArray[np.floating]
```

`cartesian_sampling_grid` uses every row and columns
from `ceil(origin_column)` through `N - 1`. Its physical coordinates are
`x = column - origin_column`, `y = origin_row - row`,
`radius = hypot(x, y)`, and `detector_cosine = y / radius` with zero at the origin.
The valid mask is `radius <= rmax`. Reflection uses
`reflected_column = 2 * origin_column - column`.

Both samplers convert the input to the selected computation dtype, require a finite
two-dimensional array, and evaluate both sides with
`scipy.ndimage.map_coordinates(order=3, mode="constant", cval=0.0)`. They return
the arithmetic mean of the right and reflected samples with the solver-grid shape.

- [ ] **Step 4: Run sampling tests and the full suite**

Run:

```bash
uv run pytest tests/test_sampling.py -q
uv run pytest -q
```

Expected: all sampling tests and the complete suite pass.

- [ ] **Step 5: Commit the sampling boundary**

```bash
git add src/pypbasex/sampling.py tests/test_sampling.py
git commit -m "feat: add polar and Cartesian image sampling"
```

### Task 2: Add Cartesian point projection and weighted SVD

**Files:**

* Modify: `tests/test_projection.py`
* Modify: `src/pypbasex/projection.py`
* Create: `tests/test_solver.py`
* Create: `src/pypbasex/solver.py`

- [ ] **Step 1: Write failing Cartesian projection tests**

```python
def test_cartesian_projection_block_pairs_each_point_with_all_centers() -> None:
    block = project_cartesian_block(
        radii=np.array([1.0, 2.0]),
        detector_cosine=np.array([0.5, -0.25]),
        centers=np.array([0.0, 2.0, 4.0]),
        legendre_order=1,
        projection_step=0.05,
    )

    assert block.shape == (2, 3)
    for point in range(2):
        for center in range(3):
            np.testing.assert_allclose(
                block[point, center],
                project_basis_point(
                    [1.0, 2.0][point],
                    [0.5, -0.25][point],
                    [0.0, 2.0, 4.0][center],
                    1,
                    projection_step=0.05,
                ),
            )
```

Add rejection tests requiring one-dimensional arrays, equal radius and cosine
lengths, finite values, nonnegative radii and centers, and cosine values in
`[-1, 1]`.

- [ ] **Step 2: Verify the new projection test fails**

Run:

```bash
uv run pytest tests/test_projection.py -q
```

Expected: collection fails because `project_cartesian_block` is absent.

- [ ] **Step 3: Implement paired-point Cartesian projection**

Add:

```python
def project_cartesian_block(
    radii: ArrayLike,
    detector_cosine: ArrayLike,
    centers: ArrayLike,
    legendre_order: int,
    *,
    fwhm: Real = 2.0,
    projection_step: Real = 0.1,
    projection_cutoff: Real = 10.0,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Return a projection block shaped `(n_points, n_centers)`."""
```

Validate vectors before allocating. Loop over paired `(radius, cosine)` values and
all centers, delegating each scalar integral to `project_basis_point` so endpoint,
cutoff, dtype, and Legendre validation stay identical to the polar primitive.

- [ ] **Step 4: Write failing weighted-SVD tests**

```python
def test_economy_factors_reconstruct_weighted_design_matrix() -> None:
    design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    weights = np.array([1.0, 2.0, 0.5])

    factors = factorize_weighted(design, weights)

    assert factors.u.shape == (3, 2)
    assert factors.s.shape == (2,)
    assert factors.vh.shape == (2, 2)
    np.testing.assert_allclose(
        (factors.u * factors.s) @ factors.vh,
        weights[:, None] * design,
        rtol=1e-13,
        atol=1e-13,
    )


def test_weighted_solver_recovers_known_coefficients() -> None:
    design = np.array(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]]
    )
    expected = np.array([2.0, -3.0])
    weights = np.array([1.0, 0.0, 2.0, 0.5])

    actual = solve_weighted(
        factorize_weighted(design, weights),
        design @ expected,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_rcond_is_applied_when_solving_not_factorizing() -> None:
    design = np.diag([4.0, 1.0])
    factors = factorize_weighted(design)

    untruncated = solve_weighted(factors, np.array([4.0, 1.0]))
    truncated = solve_weighted(factors, np.array([4.0, 1.0]), rcond=0.3)

    np.testing.assert_allclose(untruncated, [1.0, 1.0])
    np.testing.assert_allclose(truncated, [1.0, 0.0])


def test_exact_zero_singular_values_have_zero_reciprocal() -> None:
    factors = factorize_weighted(np.zeros((3, 2)))

    np.testing.assert_array_equal(solve_weighted(factors, np.ones(3)), [0.0, 0.0])
```

Also test order-major assembly of a four-dimensional polar projection array,
float32 preservation, copied read-only factor arrays and weights, and rejection of
invalid matrix shapes, mismatched or invalid weights, nonfinite data, and invalid
`rcond`.

- [ ] **Step 5: Verify the solver tests fail**

Run:

```bash
uv run pytest tests/test_solver.py -q
```

Expected: collection fails because `pypbasex.solver` does not exist.

- [ ] **Step 6: Implement the weighted economy-SVD solver**

Implement:

```python
@dataclass(frozen=True, slots=True)
class SVDFactors:
    u: NDArray[np.floating]
    s: NDArray[np.floating]
    vh: NDArray[np.floating]
    weights: NDArray[np.floating]


def assemble_polar_design(
    projected: ArrayLike,
    *,
    dtype: object = np.float64,
) -> NDArray[np.floating]


def factorize_weighted(
    design_matrix: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    dtype: object = np.float64,
) -> SVDFactors


def solve_weighted(
    factors: SVDFactors,
    data: ArrayLike,
    *,
    rcond: Real = 0.0,
) -> NDArray[np.floating]
```

`assemble_polar_design` accepts
`(n_orders, n_theta, n_radius, n_centers)` and produces
`(n_theta * n_radius, n_orders * n_centers)` with order-major coefficient columns.
`factorize_weighted` requires a finite nonempty two-dimensional matrix with at least
as many samples as basis columns. It validates or creates a one-dimensional
nonnegative residual-weight vector with at least one positive entry, computes
`A = weights[:, None] * G`, and calls
`scipy.linalg.svd(A, full_matrices=False, check_finite=False)`. All stored arrays are
owned immutable copies in the selected dtype.

`solve_weighted` validates finite one-dimensional data and finite nonnegative real
`rcond`, forms `b = weights * data`, and uses
`vh.T @ (reciprocal * (u.T @ b))`. The effective relative cutoff is
`max(rcond, np.finfo(dtype).eps * max(n_samples, n_basis))`; a singular value is
retained only when it is strictly greater than that cutoff times `s.max()`.
Rank-deficient systems therefore return the numerical-rank minimum-norm solution
without amplifying roundoff representations of theoretical zero singular values.

- [ ] **Step 7: Run focused and complete tests**

Run:

```bash
uv run pytest tests/test_projection.py tests/test_solver.py -q
uv run pytest -q
```

Expected: all focused tests and the complete suite pass.

- [ ] **Step 8: Commit the solver boundary**

```bash
git add src/pypbasex/projection.py src/pypbasex/solver.py \
  tests/test_projection.py tests/test_solver.py
git commit -m "feat: add weighted economy SVD solver"
```

### Task 3: Construct immutable pBasex results

**Files:**

* Create: `tests/test_result.py`
* Create: `src/pypbasex/result.py`

- [ ] **Step 1: Write failing result tests**

```python
def test_result_builds_harmonics_intensity_and_beta() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    coefficients = np.array([[2.0], [1.0]])

    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0, 1]),
        coefficients=coefficients,
        fwhm=2.0,
    )

    radial = np.exp(-4.0 * np.log(2.0) * (result.radii / 2.0) ** 2)
    np.testing.assert_allclose(result.harmonics, coefficients * radial)
    np.testing.assert_allclose(
        result.intensity,
        4.0 * np.pi * result.radii**2 * result.harmonics[0],
    )
    np.testing.assert_array_equal(result.beta_orders, [1])
    np.testing.assert_allclose(result.beta, [[0.5, 0.5, 0.5]])


def test_zero_order_denominator_produces_zero_beta() -> None:
    result = build_result(
        geometry=DetectorGeometry.create((3, 3), rmax=1),
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0, 1]),
        coefficients=np.array([[0.0], [1.0]]),
        fwhm=2.0,
    )

    np.testing.assert_array_equal(result.intensity, [0.0, 0.0])
    np.testing.assert_array_equal(result.beta, [[0.0, 0.0]])


def test_pure_odd_result_has_no_intensity_or_beta() -> None:
    result = build_result(
        geometry=DetectorGeometry.create((3, 3), rmax=1),
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([1]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
    )

    assert result.intensity is None
    assert result.beta_orders is None
    assert result.beta is None


def test_cartesian_reconstruction_preserves_odd_top_bottom_sign() -> None:
    result = build_result(
        geometry=DetectorGeometry.create((5, 5), rmax=2),
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([1]),
        coefficients=np.array([[2.0]]),
        fwhm=2.0,
        reconstruct=True,
    )

    assert result.reconstructed is not None
    np.testing.assert_allclose(result.reconstructed[0, 2], -result.reconstructed[4, 2])
    np.testing.assert_allclose(result.reconstructed[:, 0], result.reconstructed[:, 4])
    assert result.reconstructed[0, 0] == 0.0
```

Add tests that every returned array is read-only, `coefficients` has exact
`(n_orders, n_centers)` layout, reconstruction is zero beyond `rmax`, float32 is
preserved, and invalid shapes, values, orders, widths, and `reconstruct` values are
rejected.

- [ ] **Step 2: Verify the result tests fail**

Run:

```bash
uv run pytest tests/test_result.py -q
```

Expected: collection fails because `pypbasex.result` does not exist.

- [ ] **Step 3: Implement result construction**

Implement:

```python
@dataclass(frozen=True, slots=True)
class PBasexResult:
    radii: NDArray[np.floating]
    radial_centers: NDArray[np.floating]
    legendre_orders: NDArray[np.int64]
    coefficients: NDArray[np.floating]
    harmonics: NDArray[np.floating]
    intensity: NDArray[np.floating] | None
    beta_orders: NDArray[np.int64] | None
    beta: NDArray[np.floating] | None
    reconstructed: NDArray[np.floating] | None
    image_shape: tuple[int, int]
    origin: tuple[float, float]
    rmax: int
    axis_convention: str


def build_result(
    *,
    geometry: DetectorGeometry,
    radial_centers: ArrayLike,
    legendre_orders: Sequence[int],
    coefficients: ArrayLike,
    fwhm: Real,
    reconstruct: bool = False,
    dtype: object = np.float64,
) -> PBasexResult
```

Build radii from zero through `rmax`, evaluate the center-first Gaussian radial basis, and
compute `harmonics = coefficients @ radial_basis`. If order zero exists, calculate
`intensity = 4 * pi * radii**2 * harmonics[zero_row]`, exclude zero from
`beta_orders`, and divide the remaining harmonics by the zero-order row with zeros
where its denominator is exactly zero. If zero is absent, all three derived fields
are `None`.

For requested reconstruction, evaluate the separable Gaussian and Legendre basis in
bounded Cartesian-pixel blocks using
`x = column - origin_column`, `y = origin_row - row`,
`cos(theta) = y / hypot(x, y)` with zero at the origin. Contract coefficients,
angular values, and radial values without materializing one array per `(l, k)`.
Set every pixel with radius greater than `rmax` to zero. Copy and mark every public
array read-only. Set `axis_convention` to
`"theta from +y; x=column-cx; y=cy-row"`.

- [ ] **Step 4: Run result tests and the complete suite**

Run:

```bash
uv run pytest tests/test_result.py -q
uv run pytest -q
```

Expected: all result tests and the complete suite pass.

- [ ] **Step 5: Commit the result boundary**

```bash
git add src/pypbasex/result.py tests/test_result.py
git commit -m "feat: add pBasex result construction"
```

### Task 4: Build the public in-memory transform

**Files:**

* Create: `tests/test_transform.py`
* Create: `src/pypbasex/transform.py`
* Modify: `src/pypbasex/__init__.py`

- [ ] **Step 1: Write failing transform tests**

Define a small synthetic detector helper that evaluates
`project_basis_point` at every pixel from supplied order-major coefficients. Use it
for these tests:

```python
def test_cartesian_one_shot_recovers_even_and_odd_coefficients() -> None:
    coefficients = np.array([[1.0, -0.2, 0.1], [0.3, 0.1, -0.05]])
    image = synthetic_projected_image(
        image_shape=(5, 5),
        radial_centers=np.array([0.0, 1.0, 2.0]),
        legendre_orders=np.array([0, 1]),
        coefficients=coefficients,
        fwhm=2.0,
        projection_step=0.05,
    )

    result = pbasex_transform(
        image,
        legendre_orders=[1, 0, 1],
        rmax=2,
        n_theta=8,
        projection_step=0.05,
        sampling="cartesian",
    )

    np.testing.assert_allclose(result.coefficients, coefficients, atol=2e-9)
    assert result.harmonics[1, 1] > 0.0


def test_pbasex_instance_reuses_its_in_memory_factorization() -> None:
    transform = PBasex((5, 5), rmax=1, n_theta=4, radial_step=1)

    first = transform.transform(np.ones((5, 5)))
    second = transform.transform(np.ones((5, 5)), rcond=0.1)

    assert first.coefficients.shape == (2, 2)
    assert second.coefficients.shape == (2, 2)
    assert transform.factors is transform.factors


def test_polar_weights_are_copied_and_zero_excludes_a_sample() -> None:
    weights = np.ones((4, 2))
    weights[0, 0] = 0.0
    transform = PBasex(
        (5, 5),
        rmax=1,
        n_theta=4,
        legendre_orders=[0],
        weights=weights,
    )
    weights[:] = 0.0

    assert transform.weights[0, 0] == 0.0
    assert np.count_nonzero(transform.weights) == 7
    assert not transform.weights.flags.writeable
```

Also test polar sampling produces the documented `(n_theta, rmax + 1)` internal
data length, Cartesian weights outside the valid-radius mask never enter the SVD,
`reconstruct=True` produces a full square slice, float32 flows through sampling,
factorization, solving, and results, and public exports resolve from `pypbasex`.

Add parametrized rejection tests for image-shape mismatch, invalid sampling string,
wrong weight shape, nonfinite or negative active weights, all-zero active weights,
invalid `rcond`, invalid `reconstruct`, and every geometry, basis, projection, and
dtype validation already defined by the lower-level modules.

- [ ] **Step 2: Verify the transform tests fail**

Run:

```bash
uv run pytest tests/test_transform.py -q
```

Expected: collection fails because `pypbasex.transform` does not exist.

- [ ] **Step 3: Implement `PBasex` and `pbasex_transform`**

Implement:

```python
class PBasex:
    def __init__(
        self,
        image_shape: Sequence[int],
        *,
        origin: Sequence[Real] | None = None,
        legendre_orders: Sequence[int] | None = None,
        rmax: int | None = None,
        fwhm: Real = 2.0,
        radial_step: int = 2,
        n_theta: int = 180,
        projection_step: Real = 0.1,
        projection_cutoff: Real = 10.0,
        sampling: str = "polar",
        weights: ArrayLike | None = None,
        dtype: object = np.float64,
    ) -> None

    def transform(
        self,
        image: ArrayLike,
        *,
        rcond: Real = 0.0,
        reconstruct: bool = False,
    ) -> PBasexResult


def pbasex_transform(
    image: ArrayLike,
    *,
    origin: Sequence[Real] | None = None,
    legendre_orders: Sequence[int] | None = None,
    rmax: int | None = None,
    fwhm: Real = 2.0,
    radial_step: int = 2,
    n_theta: int = 180,
    projection_step: Real = 0.1,
    projection_cutoff: Real = 10.0,
    sampling: str = "polar",
    weights: ArrayLike | None = None,
    dtype: object = np.float64,
    rcond: Real = 0.0,
    reconstruct: bool = False,
) -> PBasexResult
```

Construction validates geometry, canonicalizes orders, builds centers, and selects
one solver grid. For polar sampling, generate one
`(n_theta, n_radius, n_centers)` projection block per order, stack order-first,
assemble the design matrix, flatten weights angle-first then radius. For Cartesian
sampling, select valid points from the right-half grid, generate one
`(n_valid, n_centers)` block per order, concatenate in canonical order, and select
only valid weights. Factorize exactly once and retain the immutable factors.

For the default orders `[0, 2]`, each nonzero polar radius supplies at most two
projected angular modes and the origin supplies one independent detector coordinate.
With `n_r` radial samples and `n_k` centers, this gives at most
`1 + 2 * (n_r - 1)` independent constraints for `2 * n_k` coefficients. The public
`radial_step=2` default avoids the resulting `radial_step=1` deficit for ordinary
`rmax >= 2` grids. Other order sets can span a different number of projected
angular modes; any rank-deficient configuration returns its numerical-rank
minimum-norm result.

`transform` validates the source image shape, samples with the configured backend,
selects valid Cartesian entries where needed, solves with transform-time `rcond`,
reshapes coefficients to `(n_orders, n_centers)`, and delegates all output
construction to `build_result`.

`pbasex_transform` requires a two-dimensional input before inferring its shape,
constructs `PBasex`, and calls `transform`. Export `PBasex`, `PBasexResult`, and
`pbasex_transform` from `pypbasex.__init__`.

- [ ] **Step 4: Run transform tests and the complete suite**

Run:

```bash
uv run pytest tests/test_transform.py -q
uv run pytest -q
```

Expected: all transform tests and the complete suite pass.

- [ ] **Step 5: Commit the public in-memory transform**

```bash
git add src/pypbasex/__init__.py src/pypbasex/transform.py \
  tests/test_transform.py
git commit -m "feat: add in-memory pBasex transform"
```

### Task 5: Document and verify the second-stage boundary

**Files:**

* Modify: `README.md`

- [ ] **Step 1: Update the implementation status**

State that the package now implements detector geometry, Gaussian and Legendre
bases, numerical forward projection, polar and right-half Cartesian sampling,
weighted economy-SVD inversion, derived radial results, and in-memory one-shot and
repeated transforms. State that process and disk caching, optional parallel
generation, PyAbel integration, and external regression hooks remain in later
plans.

- [ ] **Step 2: Run all project verification**

Run:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv build
```

Expected: the complete test suite passes, Ruff reports no lint or formatting
errors, and both source and wheel distributions build.

- [ ] **Step 3: Audit the planned file boundary**

Run:

```bash
git status --short
git diff --check
git diff --stat HEAD
```

Expected: only `README.md` remains after the four focused code commits, whitespace
checks pass, and no caches, build outputs, generated data, or unrelated files are
tracked.

- [ ] **Step 4: Commit the verified stage status**

```bash
git add README.md
git commit -m "docs: record in-memory transform status"
```

Expected: Git records the second-stage boundary and its implementation plan.
