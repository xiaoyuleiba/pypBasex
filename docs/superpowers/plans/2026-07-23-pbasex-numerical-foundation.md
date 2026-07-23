# pBasex Numerical Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the geometry, radial and angular basis, and fixed-step forward-projection primitives required by every pBasex solver backend.

**Architecture:** Implement immutable detector geometry and coordinate grids in `geometry.py`, separable Gaussian and Legendre arrays in `basis.py`, and the line-of-sight trapezoidal projection in `projection.py`. Keep these modules independent of caching, joblib, and PyAbel so later plans can compose them into polar and Cartesian transforms without changing their numerical conventions.

**Tech Stack:** Python 3.14, NumPy 2.4 or newer, SciPy 1.17 or newer, pytest, Ruff, uv

---

## Delivery decomposition

The approved core design is split into four independently testable implementation
plans:

1. This plan builds geometry, basis evaluation, and forward projection.
2. The next plan builds weighted SVD, result construction, sampling, and an
   in-memory one-shot transform.
3. A cache plan adds process memory reuse, atomic disk artifacts, and deterministic
   joblib generation.
4. A completion plan adds the PyAbel adapter, external regression hooks, public
   documentation, and full acceptance testing.

This order fixes coordinate and parity behavior before solver and persistence code
depend on it.

## File map

* Modify `pyproject.toml` to declare NumPy and SciPy as runtime dependencies.
* Modify `uv.lock` through `uv sync` so Python 3.14 resolves reproducibly.
* Create `src/pypbasex/geometry.py` for validated square geometry, detector
  coordinates, and the canonical right-half polar grid.
* Create `tests/test_geometry.py` for center, radius, coordinate, grid, dtype, and
  validation behavior.
* Create `src/pypbasex/basis.py` for Legendre-order canonicalization, radial-center
  generation, Gaussian evaluation, and Legendre evaluation.
* Create `tests/test_basis.py` for exact analytic basis behavior and invalid input.
* Create `src/pypbasex/projection.py` for single-point and block line-of-sight
  projection with endpoint-preserving composite trapezoidal integration.
* Create `tests/test_projection.py` for adaptive-quadrature comparisons and parity.
* Modify `README.md` to state the implemented numerical foundation and remaining
  scope.

### Task 1: Declare and resolve the numerical runtime

**Files:**

* Modify: `pyproject.toml`
* Modify: `uv.lock`

- [ ] **Step 1: Add the verified Python 3.14 numerical dependencies**

Run:

```bash
uv add "numpy>=2.4" "scipy>=1.17"
```

Expected: `pyproject.toml` contains both runtime requirements, `uv.lock` records
compatible distributions, and uv exits with status 0.

- [ ] **Step 2: Verify the resolved runtime and current test baseline**

Run:

```bash
uv run python -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"
uv run pytest -q
```

Expected: NumPy reports at least 2.4, SciPy reports at least 1.17, and the existing
package test passes.

- [ ] **Step 3: Commit the runtime dependency boundary**

Run:

```bash
git add pyproject.toml uv.lock
git commit -m "build: add numerical runtime dependencies"
```

Expected: Git records only the dependency metadata and lock update.

### Task 2: Implement detector geometry and canonical polar grids

**Files:**

* Create: `tests/test_geometry.py`
* Create: `src/pypbasex/geometry.py`

- [ ] **Step 1: Write failing geometry tests**

Create `tests/test_geometry.py`:

```python
import numpy as np
import pytest

from pypbasex.geometry import (
    DetectorGeometry,
    detector_coordinates,
    polar_sampling_grid,
)


@pytest.mark.parametrize(
    ("image_shape", "expected_origin", "expected_rmax"),
    [
        ((5, 5), (2.0, 2.0), 2),
        ((4, 4), (1.5, 1.5), 1),
        ((1023, 1023), (511.0, 511.0), 511),
        ((1024, 1024), (511.5, 511.5), 511),
    ],
)
def test_default_geometry_uses_geometric_center_and_inscribed_radius(
    image_shape: tuple[int, int],
    expected_origin: tuple[float, float],
    expected_rmax: int,
) -> None:
    geometry = DetectorGeometry.create(image_shape)

    assert geometry.image_shape == image_shape
    assert geometry.origin == expected_origin
    assert geometry.rmax == expected_rmax


def test_explicit_subpixel_origin_controls_default_rmax() -> None:
    geometry = DetectorGeometry.create((8, 8), origin=(2.25, 4.5))

    assert geometry.origin == (2.25, 4.5)
    assert geometry.rmax == 2


def test_detector_coordinates_use_column_right_and_row_up() -> None:
    rows = np.array([1.0, 2.0, 3.0])
    columns = np.array([1.0, 2.0, 3.0])

    x, y = detector_coordinates(rows, columns, origin=(2.0, 2.0))

    np.testing.assert_array_equal(x, [-1.0, 0.0, 1.0])
    np.testing.assert_array_equal(y, [1.0, 0.0, -1.0])


def test_polar_sampling_grid_has_angular_first_layout() -> None:
    geometry = DetectorGeometry.create((5, 5))

    grid = polar_sampling_grid(geometry, n_theta=4, dtype=np.float64)

    np.testing.assert_array_equal(grid.radii, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(
        grid.theta,
        [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
    )
    assert grid.rows.shape == (4, 3)
    assert grid.columns_positive.shape == (4, 3)
    assert grid.columns_negative.shape == (4, 3)
    np.testing.assert_allclose(grid.rows[0], [2.0, 1.0, 0.0])
    np.testing.assert_allclose(grid.columns_positive[0], [2.0, 2.0, 2.0])
    np.testing.assert_allclose(grid.columns_negative[0], [2.0, 2.0, 2.0])
    np.testing.assert_allclose(grid.rows[2], [2.0, 2.0, 2.0], atol=1e-15)
    np.testing.assert_allclose(grid.columns_positive[2], [2.0, 3.0, 4.0])
    np.testing.assert_allclose(grid.columns_negative[2], [2.0, 1.0, 0.0])


def test_polar_sampling_grid_preserves_selected_dtype() -> None:
    geometry = DetectorGeometry.create((5, 5))

    grid = polar_sampling_grid(geometry, n_theta=3, dtype=np.float32)

    assert grid.radii.dtype == np.float32
    assert grid.theta.dtype == np.float32
    assert grid.rows.dtype == np.float32
    assert grid.columns_positive.dtype == np.float32
    assert grid.columns_negative.dtype == np.float32


@pytest.mark.parametrize(
    ("image_shape", "origin", "rmax", "message"),
    [
        ((0, 0), None, None, "positive"),
        ((5, 4), None, None, "square"),
        ((True, True), None, None, "built-in integers"),
        ((5, 5), (np.nan, 2.0), None, "finite"),
        ((5, 5), (2.0, 5.0), None, "inside"),
        ((5, 5), None, True, "built-in integer"),
        ((5, 5), None, 3, "inscribed radius"),
    ],
)
def test_invalid_geometry_is_rejected(
    image_shape: tuple[object, object],
    origin: tuple[object, object] | None,
    rmax: object,
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        DetectorGeometry.create(image_shape, origin=origin, rmax=rmax)


@pytest.mark.parametrize("n_theta", [True, 0, -1, 2.5])
def test_invalid_polar_grid_count_is_rejected(n_theta: object) -> None:
    geometry = DetectorGeometry.create((5, 5))

    with pytest.raises((TypeError, ValueError), match="n_theta"):
        polar_sampling_grid(geometry, n_theta=n_theta)


@pytest.mark.parametrize("dtype", [int, np.float16, np.int64])
def test_invalid_computation_dtype_is_rejected(dtype: object) -> None:
    geometry = DetectorGeometry.create((5, 5))

    with pytest.raises(TypeError, match="float32 or float64"):
        polar_sampling_grid(geometry, n_theta=4, dtype=dtype)
```

- [ ] **Step 2: Run the geometry tests and verify the missing-module failure**

Run:

```bash
uv run pytest tests/test_geometry.py -q
```

Expected: collection fails with
`ModuleNotFoundError: No module named 'pypbasex.geometry'`.

- [ ] **Step 3: Add the minimal geometry implementation**

Create `src/pypbasex/geometry.py`:

```python
"""Detector geometry and canonical pBasex sampling coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor
from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _pair(value: Sequence[object], *, name: str) -> tuple[object, object]:
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    return value[0], value[1]


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


@dataclass(frozen=True, slots=True)
class DetectorGeometry:
    """Validated square detector geometry in row and column coordinates."""

    image_shape: tuple[int, int]
    origin: tuple[float, float]
    rmax: int

    @classmethod
    def create(
        cls,
        image_shape: Sequence[int],
        *,
        origin: Sequence[Real] | None = None,
        rmax: int | None = None,
    ) -> DetectorGeometry:
        """Create geometry with origin `(row, column)` measured in pixels."""
        raw_rows, raw_columns = _pair(image_shape, name="image_shape")
        if type(raw_rows) is not int or type(raw_columns) is not int:
            raise TypeError("image_shape values must be built-in integers")
        if raw_rows <= 0 or raw_columns <= 0:
            raise ValueError("image_shape values must be positive")
        if raw_rows != raw_columns:
            raise ValueError("image_shape must be square")

        if origin is None:
            center = (raw_rows - 1) / 2.0
            resolved_origin = (center, center)
        else:
            raw_row, raw_column = _pair(origin, name="origin")
            for coordinate in (raw_row, raw_column):
                if isinstance(coordinate, bool) or not isinstance(coordinate, Real):
                    raise TypeError("origin coordinates must be real numbers")
                if not np.isfinite(coordinate):
                    raise ValueError("origin coordinates must be finite")
            resolved_origin = (float(raw_row), float(raw_column))
            if not (
                0.0 <= resolved_origin[0] <= raw_rows - 1
                and 0.0 <= resolved_origin[1] <= raw_columns - 1
            ):
                raise ValueError("origin coordinates must lie inside the image")

        origin_row, origin_column = resolved_origin
        maximum_rmax = floor(
            min(
                origin_row,
                origin_column,
                raw_rows - 1 - origin_row,
                raw_columns - 1 - origin_column,
            )
        )
        if rmax is None:
            resolved_rmax = maximum_rmax
        else:
            if type(rmax) is not int:
                raise TypeError("rmax must be a built-in integer")
            if rmax < 0:
                raise ValueError("rmax must be nonnegative")
            if rmax > maximum_rmax:
                raise ValueError("rmax must not exceed the inscribed radius")
            resolved_rmax = rmax

        return cls(
            image_shape=(raw_rows, raw_columns),
            origin=resolved_origin,
            rmax=resolved_rmax,
        )


@dataclass(frozen=True, slots=True)
class PolarSamplingGrid:
    """Polar solver coordinates with arrays shaped `(n_theta, n_radius)`."""

    radii: NDArray[np.floating]
    theta: NDArray[np.floating]
    rows: NDArray[np.floating]
    columns_positive: NDArray[np.floating]
    columns_negative: NDArray[np.floating]


def detector_coordinates(
    rows: ArrayLike,
    columns: ArrayLike,
    *,
    origin: tuple[float, float],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Return physical `(x, y)` where x is column-right and y is row-up."""
    origin_row, origin_column = origin
    row_values = np.asarray(rows)
    column_values = np.asarray(columns)
    return column_values - origin_column, origin_row - row_values


def polar_sampling_grid(
    geometry: DetectorGeometry,
    *,
    n_theta: int = 180,
    dtype: object = np.float64,
) -> PolarSamplingGrid:
    """Build the right-half grid for `0 <= theta < pi`."""
    if type(n_theta) is not int:
        raise TypeError("n_theta must be a built-in integer")
    if n_theta <= 0:
        raise ValueError("n_theta must be positive")
    resolved_dtype = _floating_dtype(dtype)

    radii = np.arange(geometry.rmax + 1, dtype=resolved_dtype)
    theta = (
        np.arange(n_theta, dtype=resolved_dtype)
        * resolved_dtype.type(np.pi / n_theta)
    )
    radial = radii[np.newaxis, :]
    angular = theta[:, np.newaxis]
    x = radial * np.sin(angular)
    y = radial * np.cos(angular)
    origin_row, origin_column = geometry.origin
    rows = resolved_dtype.type(origin_row) - y
    columns_positive = resolved_dtype.type(origin_column) + x
    columns_negative = resolved_dtype.type(origin_column) - x
    return PolarSamplingGrid(
        radii=radii,
        theta=theta,
        rows=rows,
        columns_positive=columns_positive,
        columns_negative=columns_negative,
    )
```

- [ ] **Step 4: Run geometry tests and the full baseline**

Run:

```bash
uv run pytest tests/test_geometry.py -q
uv run pytest -q
```

Expected: all geometry tests pass, then the complete suite passes.

- [ ] **Step 5: Commit the coordinate convention**

Run:

```bash
git add src/pypbasex/geometry.py tests/test_geometry.py
git commit -m "feat: add detector geometry and polar grids"
```

Expected: Git records the geometry implementation and its analytic tests.

### Task 3: Implement Gaussian radial and Legendre angular bases

**Files:**

* Create: `tests/test_basis.py`
* Create: `src/pypbasex/basis.py`

- [ ] **Step 1: Write failing basis tests**

Create `tests/test_basis.py`:

```python
import numpy as np
import pytest

from pypbasex.basis import (
    canonicalize_legendre_orders,
    gaussian_radial_basis,
    legendre_angular_basis,
    radial_centers,
)


def test_legendre_orders_are_unique_and_strictly_increasing() -> None:
    orders = canonicalize_legendre_orders([3, 0, 1, 3])

    np.testing.assert_array_equal(orders, [0, 1, 3])
    assert not orders.flags.writeable


def test_default_and_pure_odd_legendre_orders_are_valid() -> None:
    np.testing.assert_array_equal(canonicalize_legendre_orders(None), [0, 2])
    np.testing.assert_array_equal(canonicalize_legendre_orders([3, 1]), [1, 3])


@pytest.mark.parametrize("orders", [[], [True], [1.0], [-1], [np.int64(2)]])
def test_invalid_legendre_orders_are_rejected(orders: list[object]) -> None:
    with pytest.raises((TypeError, ValueError), match="Legendre"):
        canonicalize_legendre_orders(orders)


@pytest.mark.parametrize(
    ("rmax", "radial_step", "expected"),
    [
        (0, 1, [0.0]),
        (4, 2, [0.0, 2.0, 4.0]),
        (5, 2, [0.0, 2.0, 4.0, 5.0]),
    ],
)
def test_radial_centers_append_nonmultiple_rmax(
    rmax: int,
    radial_step: int,
    expected: list[float],
) -> None:
    centers = radial_centers(rmax, radial_step=radial_step)

    np.testing.assert_array_equal(centers, expected)


@pytest.mark.parametrize(
    ("rmax", "radial_step"),
    [(True, 1), (-1, 1), (2, True), (2, 0), (2, 1.5)],
)
def test_invalid_radial_center_parameters_are_rejected(
    rmax: object,
    radial_step: object,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        radial_centers(rmax, radial_step=radial_step)


def test_gaussian_basis_has_unit_peak_and_exact_fwhm() -> None:
    values = gaussian_radial_basis(
        np.array([2.0, 3.0, 4.0]),
        np.array([3.0]),
        fwhm=2.0,
    )

    assert values.shape == (1, 3)
    np.testing.assert_allclose(values, [[0.5, 1.0, 0.5]], rtol=1e-15)


def test_gaussian_basis_uses_centers_first_layout_and_dtype() -> None:
    values = gaussian_radial_basis(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 2.0]),
        fwhm=1.0,
        dtype=np.float32,
    )

    assert values.shape == (2, 3)
    assert values.dtype == np.float32
    np.testing.assert_array_equal(values[:, [0, 2]].diagonal(), [1.0, 1.0])


def test_legendre_basis_matches_known_values_and_parity() -> None:
    cosine = np.array([-0.5, 0.0, 0.5])

    values = legendre_angular_basis(cosine, [0, 1, 2, 3])

    expected = np.array(
        [
            [1.0, 1.0, 1.0],
            [-0.5, 0.0, 0.5],
            [-0.125, -0.5, -0.125],
            [0.4375, 0.0, -0.4375],
        ]
    )
    np.testing.assert_allclose(values, expected, atol=1e-15)
    np.testing.assert_allclose(values[:, 0], (-1.0) ** np.arange(4) * values[:, 2])


@pytest.mark.parametrize("fwhm", [True, 0.0, -1.0, np.inf])
def test_invalid_fwhm_is_rejected(fwhm: object) -> None:
    with pytest.raises((TypeError, ValueError), match="fwhm"):
        gaussian_radial_basis([0.0], [0.0], fwhm=fwhm)
```

- [ ] **Step 2: Run the basis tests and verify the missing-module failure**

Run:

```bash
uv run pytest tests/test_basis.py -q
```

Expected: collection fails with
`ModuleNotFoundError: No module named 'pypbasex.basis'`.

- [ ] **Step 3: Add the minimal separable-basis implementation**

Create `src/pypbasex/basis.py`:

```python
"""Gaussian radial and Legendre angular pBasex basis functions."""

from __future__ import annotations

from numbers import Real
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import eval_legendre

_GAUSSIAN_EXPONENT = 4.0 * np.log(2.0)


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def _positive_real(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return resolved


def _nonnegative_vector(
    values: ArrayLike,
    *,
    name: str,
    dtype: np.dtype[np.float32] | np.dtype[np.float64],
) -> NDArray[np.floating]:
    result = np.asarray(values, dtype=dtype)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(result < 0.0):
        raise ValueError(f"{name} must contain only nonnegative values")
    return result


def canonicalize_legendre_orders(
    legendre_orders: Sequence[int] | None,
) -> NDArray[np.int64]:
    """Return unique requested orders in strictly increasing order."""
    if legendre_orders is None:
        raw_orders: Sequence[int] = (0, 2)
    else:
        raw_orders = legendre_orders
    if len(raw_orders) == 0:
        raise ValueError("Legendre orders must be nonempty")
    for order in raw_orders:
        if type(order) is not int:
            raise TypeError("Legendre orders must be built-in integers")
        if order < 0:
            raise ValueError("Legendre orders must be nonnegative")
    result = np.array(sorted(set(raw_orders)), dtype=np.int64)
    result.setflags(write=False)
    return result


def radial_centers(
    rmax: int,
    *,
    radial_step: int = 1,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Return centers from zero through rmax, appending rmax when needed."""
    if type(rmax) is not int:
        raise TypeError("rmax must be a built-in integer")
    if rmax < 0:
        raise ValueError("rmax must be nonnegative")
    if type(radial_step) is not int:
        raise TypeError("radial_step must be a built-in integer")
    if radial_step <= 0:
        raise ValueError("radial_step must be positive")
    resolved_dtype = _floating_dtype(dtype)
    result = np.arange(0, rmax + 1, radial_step, dtype=resolved_dtype)
    if result[-1] != rmax:
        result = np.append(result, resolved_dtype.type(rmax))
    return result


def gaussian_radial_basis(
    radii: ArrayLike,
    centers: ArrayLike,
    *,
    fwhm: Real = 2.0,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Evaluate Gaussian rows shaped `(n_centers, n_radii)` in pixels."""
    resolved_dtype = _floating_dtype(dtype)
    resolved_fwhm = _positive_real(fwhm, name="fwhm")
    radius_values = _nonnegative_vector(
        radii,
        name="radii",
        dtype=resolved_dtype,
    )
    center_values = _nonnegative_vector(
        centers,
        name="centers",
        dtype=resolved_dtype,
    )
    scaled = (
        radius_values[np.newaxis, :] - center_values[:, np.newaxis]
    ) / resolved_dtype.type(resolved_fwhm)
    return np.exp(-resolved_dtype.type(_GAUSSIAN_EXPONENT) * scaled**2).astype(
        resolved_dtype,
        copy=False,
    )


def legendre_angular_basis(
    cosine: ArrayLike,
    legendre_orders: Sequence[int],
    *,
    dtype: object = np.float64,
) -> NDArray[np.floating]:
    """Evaluate Legendre rows shaped `(n_orders, n_points)`."""
    resolved_dtype = _floating_dtype(dtype)
    orders = canonicalize_legendre_orders(legendre_orders)
    cosine_values = np.asarray(cosine, dtype=resolved_dtype)
    if cosine_values.ndim != 1:
        raise ValueError("cosine must be one-dimensional")
    if not np.all(np.isfinite(cosine_values)):
        raise ValueError("cosine must contain only finite values")
    if np.any(np.abs(cosine_values) > 1.0):
        raise ValueError("cosine values must lie from -1 through 1")
    result = np.empty((orders.size, cosine_values.size), dtype=resolved_dtype)
    for row, order in enumerate(orders):
        result[row] = eval_legendre(int(order), cosine_values)
    return result
```

- [ ] **Step 4: Run basis tests and the complete suite**

Run:

```bash
uv run pytest tests/test_basis.py -q
uv run pytest -q
```

Expected: all basis tests pass, then the complete suite passes.

- [ ] **Step 5: Commit the factorized slice basis**

Run:

```bash
git add src/pypbasex/basis.py tests/test_basis.py
git commit -m "feat: add radial and Legendre basis evaluation"
```

Expected: Git records analytic coverage for radial centers, Gaussian width,
canonical orders, and odd-order parity.

### Task 4: Implement fixed-step line-of-sight forward projection

**Files:**

* Create: `tests/test_projection.py`
* Create: `src/pypbasex/projection.py`

- [ ] **Step 1: Write failing projection tests**

Create `tests/test_projection.py`:

```python
from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_legendre

from pypbasex.projection import project_basis_point, project_polar_block

_GAUSSIAN_EXPONENT = 4.0 * np.log(2.0)


def adaptive_reference(
    detector_radius: float,
    detector_cosine: float,
    radial_center: float,
    legendre_order: int,
    *,
    fwhm: float,
    projection_cutoff: float,
) -> float:
    cutoff_radius = radial_center + fwhm * np.sqrt(
        projection_cutoff / _GAUSSIAN_EXPONENT
    )
    if detector_radius >= cutoff_radius:
        return 0.0
    maximum_u = np.sqrt(cutoff_radius**2 - detector_radius**2)

    def integrand(line_of_sight: float) -> float:
        radius = np.hypot(detector_radius, line_of_sight)
        cosine = 0.0 if radius == 0.0 else detector_radius * detector_cosine / radius
        gaussian = np.exp(
            -_GAUSSIAN_EXPONENT * ((radius - radial_center) / fwhm) ** 2
        )
        return float(gaussian * eval_legendre(legendre_order, cosine))

    value, _ = quad(integrand, 0.0, maximum_u, epsabs=1e-12, epsrel=1e-12)
    return 2.0 * value


@pytest.mark.parametrize(
    ("detector_radius", "detector_cosine", "radial_center", "legendre_order"),
    [
        (0.0, 1.0, 0.0, 0),
        (0.5, 1.0, 1.0, 2),
        (1.25, 0.6, 2.0, 1),
        (2.5, -0.4, 3.0, 3),
        (3.8, 0.2, 4.0, 2),
    ],
)
def test_fixed_projection_matches_adaptive_quadrature(
    detector_radius: float,
    detector_cosine: float,
    radial_center: float,
    legendre_order: int,
) -> None:
    arguments = {
        "detector_radius": detector_radius,
        "detector_cosine": detector_cosine,
        "radial_center": radial_center,
        "legendre_order": legendre_order,
        "fwhm": 2.0,
        "projection_cutoff": 10.0,
    }

    actual = project_basis_point(**arguments, projection_step=0.005)
    expected = adaptive_reference(**arguments)

    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-7)


def test_projection_is_zero_beyond_the_gaussian_cutoff() -> None:
    value = project_basis_point(
        detector_radius=20.0,
        detector_cosine=0.5,
        radial_center=1.0,
        legendre_order=0,
    )

    assert value == 0.0


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_projection_obeys_top_bottom_legendre_parity(order: int) -> None:
    positive = project_basis_point(
        detector_radius=1.5,
        detector_cosine=0.7,
        radial_center=2.0,
        legendre_order=order,
        projection_step=0.01,
    )
    negative = project_basis_point(
        detector_radius=1.5,
        detector_cosine=-0.7,
        radial_center=2.0,
        legendre_order=order,
        projection_step=0.01,
    )

    np.testing.assert_allclose(negative, (-1.0) ** order * positive, atol=1e-12)


def test_polar_block_layout_is_angle_radius_center() -> None:
    block = project_polar_block(
        radii=np.array([0.0, 1.0]),
        detector_cosine=np.array([1.0, 0.0, -1.0]),
        centers=np.array([0.0, 2.0]),
        legendre_order=1,
        projection_step=0.05,
    )

    assert block.shape == (3, 2, 2)
    np.testing.assert_allclose(block[2], -block[0], atol=1e-12)
    np.testing.assert_allclose(block[1], 0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("keyword", "value", "error"),
    [
        ("detector_radius", -1.0, ValueError),
        ("detector_cosine", 1.1, ValueError),
        ("radial_center", -1.0, ValueError),
        ("legendre_order", True, TypeError),
        ("legendre_order", -1, ValueError),
        ("fwhm", 0.0, ValueError),
        ("projection_step", 0.0, ValueError),
        ("projection_cutoff", np.inf, ValueError),
        ("dtype", np.float16, TypeError),
    ],
)
def test_invalid_projection_parameter_is_rejected(
    keyword: str,
    value: object,
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "detector_radius": 1.0,
        "detector_cosine": 0.5,
        "radial_center": 1.0,
        "legendre_order": 0,
    }
    arguments[keyword] = value

    function: Callable[..., float] = project_basis_point
    with pytest.raises(error):
        function(**arguments)
```

- [ ] **Step 2: Run the projection tests and verify the missing-module failure**

Run:

```bash
uv run pytest tests/test_projection.py -q
```

Expected: collection fails with
`ModuleNotFoundError: No module named 'pypbasex.projection'`.

- [ ] **Step 3: Add the minimal fixed-step projection implementation**

Create `src/pypbasex/projection.py`:

```python
"""Numerical line-of-sight projection of pBasex basis functions."""

from __future__ import annotations

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import eval_legendre

_GAUSSIAN_EXPONENT = 4.0 * np.log(2.0)


def _floating_dtype(dtype: object) -> np.dtype[np.float32] | np.dtype[np.float64]:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def _finite_real(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return resolved


def _positive_real(value: object, *, name: str) -> float:
    resolved = _finite_real(value, name=name)
    if resolved <= 0.0:
        raise ValueError(f"{name} must be positive")
    return resolved


def project_basis_point(
    detector_radius: Real,
    detector_cosine: Real,
    radial_center: Real,
    legendre_order: int,
    *,
    fwhm: Real = 2.0,
    projection_step: Real = 0.1,
    projection_cutoff: Real = 10.0,
    dtype: object = np.float64,
) -> float:
    """Project one basis at `(R_prime, cos(theta_prime))` in pixels."""
    resolved_dtype = _floating_dtype(dtype)
    radius_prime = _finite_real(detector_radius, name="detector_radius")
    if radius_prime < 0.0:
        raise ValueError("detector_radius must be nonnegative")
    cosine_prime = _finite_real(detector_cosine, name="detector_cosine")
    if abs(cosine_prime) > 1.0:
        raise ValueError("detector_cosine must lie from -1 through 1")
    center = _finite_real(radial_center, name="radial_center")
    if center < 0.0:
        raise ValueError("radial_center must be nonnegative")
    if type(legendre_order) is not int:
        raise TypeError("legendre_order must be a built-in integer")
    if legendre_order < 0:
        raise ValueError("legendre_order must be nonnegative")
    width = _positive_real(fwhm, name="fwhm")
    step = _positive_real(projection_step, name="projection_step")
    cutoff = _positive_real(projection_cutoff, name="projection_cutoff")

    cutoff_radius = center + width * np.sqrt(cutoff / _GAUSSIAN_EXPONENT)
    if radius_prime >= cutoff_radius:
        return 0.0
    maximum_u = np.sqrt(cutoff_radius**2 - radius_prime**2)
    if maximum_u == 0.0:
        return 0.0
    line_of_sight = np.arange(
        0.0,
        maximum_u,
        step,
        dtype=resolved_dtype,
    )
    line_of_sight = np.append(
        line_of_sight,
        resolved_dtype.type(maximum_u),
    )
    radius = np.hypot(resolved_dtype.type(radius_prime), line_of_sight)
    cosine = np.zeros_like(radius)
    np.divide(
        resolved_dtype.type(radius_prime * cosine_prime),
        radius,
        out=cosine,
        where=radius > 0.0,
    )
    gaussian = np.exp(
        -resolved_dtype.type(_GAUSSIAN_EXPONENT)
        * ((radius - resolved_dtype.type(center)) / resolved_dtype.type(width)) ** 2
    )
    angular = eval_legendre(legendre_order, cosine).astype(
        resolved_dtype,
        copy=False,
    )
    return float(
        resolved_dtype.type(2.0)
        * np.trapezoid(gaussian * angular, x=line_of_sight)
    )


def project_polar_block(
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
    """Return a projection block shaped `(n_theta, n_radius, n_centers)`."""
    resolved_dtype = _floating_dtype(dtype)
    radius_values = np.asarray(radii, dtype=resolved_dtype)
    cosine_values = np.asarray(detector_cosine, dtype=resolved_dtype)
    center_values = np.asarray(centers, dtype=resolved_dtype)
    for name, values in (
        ("radii", radius_values),
        ("detector_cosine", cosine_values),
        ("centers", center_values),
    ):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain only finite values")
    if np.any(radius_values < 0.0) or np.any(center_values < 0.0):
        raise ValueError("radii and centers must be nonnegative")
    if np.any(np.abs(cosine_values) > 1.0):
        raise ValueError("detector_cosine values must lie from -1 through 1")

    block = np.empty(
        (cosine_values.size, radius_values.size, center_values.size),
        dtype=resolved_dtype,
    )
    for angular_index, cosine in enumerate(cosine_values):
        for radial_index, radius in enumerate(radius_values):
            for center_index, center in enumerate(center_values):
                block[angular_index, radial_index, center_index] = (
                    project_basis_point(
                        float(radius),
                        float(cosine),
                        float(center),
                        legendre_order,
                        fwhm=fwhm,
                        projection_step=projection_step,
                        projection_cutoff=projection_cutoff,
                        dtype=resolved_dtype,
                    )
                )
    return block
```

- [ ] **Step 4: Run projection tests and the complete suite**

Run:

```bash
uv run pytest tests/test_projection.py -q
uv run pytest -q
```

Expected: the fixed-rule values match adaptive quadrature, even and odd parity
tests pass, block axes are correct, and the complete suite passes.

- [ ] **Step 5: Commit the forward-projection primitive**

Run:

```bash
git add src/pypbasex/projection.py tests/test_projection.py
git commit -m "feat: add numerical forward projection"
```

Expected: Git records the production fixed trapezoidal rule and the independent
adaptive-quadrature regression tests.

### Task 5: Document and verify the numerical foundation

**Files:**

* Modify: `README.md`

- [ ] **Step 1: Replace the scaffold status with the implemented boundary**

In `README.md`, replace:

```markdown
The repository currently contains an importable package scaffold and a LaTeX
workspace. Numerical routines will be added only after their interfaces,
conventions, and validation data are specified.
```

with:

```markdown
The package currently implements the validated detector geometry, Gaussian radial
basis, Legendre angular basis, and fixed-step line-of-sight projection specified
for the pBasex numerical core. Solver, cache, public transform, and PyAbel adapter
work remains under staged implementation plans.
```

- [ ] **Step 2: Run final tests, lint, formatting, and package build**

Run:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv build
```

Expected: every command exits with status 0, all tests pass, Ruff reports no
issues, and uv creates both source and wheel distributions under ignored `dist/`.

- [ ] **Step 3: Confirm the planned file boundary**

Run:

```bash
git status --short
git diff --check
```

Expected: only `README.md` remains uncommitted, and `git diff --check` emits no
output.

- [ ] **Step 4: Commit the verified foundation status**

Run:

```bash
git add README.md
git commit -m "docs: record numerical foundation status"
```

Expected: Git records the README update and the working tree is clean.
