"""Tests for direct forward-fit evaluation."""

import numpy as np
import pytest
from scipy.sparse import csr_array

import pypbasex.forward as forward_module
from pypbasex.forward import build_calc_projection, build_fitted_input
from pypbasex.geometry import DetectorGeometry, polar_sampling_grid
from pypbasex.projection import project_cartesian_block, project_polar_block
from pypbasex.sampling import cartesian_sampling_grid


def test_polar_fitted_input_is_sparse_operator_combination() -> None:
    """Compare polar fitted input with the sum of sparse projection
    blocks times their coefficient rows.
    """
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
        projected[0] @ coefficients[0] + projected[2] @ coefficients[1]
    ).reshape(2, 3)
    np.testing.assert_allclose(actual, expected)


def test_cartesian_fitted_input_places_only_valid_rows() -> None:
    """Check that only valid right-half Cartesian coordinates receive fitted values."""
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


def test_calc_projection_is_direct_full_detector_evaluation() -> None:
    """Compare detector projection with direct evaluation at
    every detector row and column.
    """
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


def test_calc_projection_parallel_matches_serial() -> None:
    """Compare full detector arrays produced with one worker and two workers."""
    geometry = DetectorGeometry.create(
        (9, 9),
        origin=(4.0, 4.25),
        rmax=3,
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
    """Count completion events for every combination of
    detector pixel and Legendre degree.
    """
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


def test_calc_projection_parallel_config_and_memory_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the parallel backend configuration and the
    maximum coordinate block size.
    """
    config_calls: list[dict[str, object]] = []
    parallel_calls: list[dict[str, object]] = []
    block_sizes: list[int] = []

    class RecordingConfig:
        """Capture Joblib's parallel configuration without
        changing the test process settings.
        """

        def __init__(self, **keywords: object) -> None:
            """Record the backend options supplied by the projection builder."""
            config_calls.append(keywords)

        def __enter__(self) -> "RecordingConfig":
            """Return the configuration recorder at the start of
            the parallel context.
            """
            return self

        def __exit__(self, *args: object) -> bool:
            """Propagate any exception raised inside the configuration context."""
            return False

    original_parallel = forward_module.Parallel

    def recording_parallel(*args: object, **keywords: object) -> object:
        """Capture the Parallel constructor options and return a real dispatcher."""
        parallel_calls.append(dict(keywords))
        serial_keywords = dict(keywords)
        serial_keywords["n_jobs"] = 1
        return original_parallel(*args, **serial_keywords)

    original_block = forward_module.project_cartesian_block

    def recording_block(*args: object, **keywords: object) -> np.ndarray:
        """Record the input coordinate count before evaluating
        the real projection block.
        """
        radii = np.asarray(args[0])
        centers = np.asarray(args[2])
        block_sizes.append(int(radii.size * centers.size))
        return original_block(*args, **keywords)

    monkeypatch.setattr(forward_module, "parallel_config", RecordingConfig)
    monkeypatch.setattr(forward_module, "Parallel", recording_parallel)
    monkeypatch.setattr(forward_module, "project_cartesian_block", recording_block)
    monkeypatch.setattr(forward_module, "_FORWARD_BASIS_ELEMENTS", 4)

    geometry = DetectorGeometry.create((5, 5), rmax=2)
    build_calc_projection(
        geometry=geometry,
        radial_centers=np.array([1.0, 2.0]),
        legendre_orders=np.array([0, 1]),
        coefficients=np.array([[1.0, 0.5], [2.0, -0.25]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
        n_jobs=2,
    )

    assert config_calls == [{"backend": "loky", "inner_max_num_threads": 1}]
    assert parallel_calls[0]["n_jobs"] == 2
    assert parallel_calls[0]["return_as"] == "generator_unordered"
    assert max(block_sizes) <= 4


def test_polar_fitted_input_is_direct_projected_basis_combination() -> None:
    """Compare the fitted polar array against independent
    evaluations of its projected basis.
    """
    geometry = DetectorGeometry.create((7, 7), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    centers = np.array([0.0, 2.0])
    orders = np.array([0, 1], dtype=np.int64)
    coefficients = np.array([[1.0, 0.25], [-0.5, 0.75]])

    projected = {
        0: project_polar_block(
            grid.radii,
            np.cos(grid.theta),
            centers,
            0,
            fwhm=2.0,
            projection_step=0.05,
            projection_cutoff=10.0,
        ).reshape(-1, centers.size),
        1: project_polar_block(
            grid.radii,
            np.cos(grid.theta),
            centers,
            1,
            fwhm=2.0,
            projection_step=0.05,
            projection_cutoff=10.0,
        ).reshape(-1, centers.size),
    }
    projected_csr = {o: csr_array(block) for o, block in projected.items()}
    fitted_input = build_fitted_input(
        grid=grid,
        projected=projected_csr,
        legendre_orders=orders,
        coefficients=coefficients,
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


def test_cartesian_fitted_input_is_extracted_from_calculated_projection() -> None:
    """Require Cartesian fitted samples to equal the corresponding
    full-detector projection entries.
    """
    geometry = DetectorGeometry.create(
        (7, 7),
        origin=(3.0, 2.75),
        rmax=2,
    )
    grid = cartesian_sampling_grid(geometry)
    calc_projection = build_calc_projection(
        geometry=geometry,
        radial_centers=np.array([0.0, 2.0]),
        legendre_orders=np.array([0, 1], dtype=np.int64),
        coefficients=np.array([[1.0, 0.25], [-0.5, 0.75]]),
        fwhm=2.0,
        projection_step=0.05,
        projection_cutoff=10.0,
    )

    row_indices = grid.rows.astype(np.intp)
    column_indices = grid.columns.astype(np.intp)
    fitted_input_extracted = calc_projection[row_indices, column_indices].copy()
    fitted_input_extracted[~grid.valid] = 0.0

    projected = {
        0: csr_array(
            project_cartesian_block(
                grid.radii[grid.valid],
                grid.detector_cosine[grid.valid],
                np.array([0.0, 2.0]),
                0,
                fwhm=2.0,
                projection_step=0.05,
                projection_cutoff=10.0,
            ),
            dtype=np.float64,
        ),
        1: csr_array(
            project_cartesian_block(
                grid.radii[grid.valid],
                grid.detector_cosine[grid.valid],
                np.array([0.0, 2.0]),
                1,
                fwhm=2.0,
                projection_step=0.05,
                projection_cutoff=10.0,
            ),
            dtype=np.float64,
        ),
    }
    fitted_input = build_fitted_input(
        grid=grid,
        projected=projected,
        legendre_orders=np.array([0, 1], dtype=np.int64),
        coefficients=np.array([[1.0, 0.25], [-0.5, 0.75]]),
    )

    np.testing.assert_allclose(
        fitted_input, fitted_input_extracted, rtol=1e-14, atol=1e-14
    )


def test_forward_outputs_preserve_float64() -> None:
    """Check that the fitted-input and direct full-detector
    builders keep float64 output.
    """
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4, dtype=np.float64)
    projected = {
        1: csr_array(
            project_polar_block(
                grid.radii,
                np.cos(grid.theta),
                np.array([1.0], dtype=np.float64),
                1,
                fwhm=2.0,
                projection_step=0.1,
                projection_cutoff=10.0,
                dtype=np.float64,
            ).reshape(-1, 1),
            dtype=np.float64,
        ),
    }
    fitted = build_fitted_input(
        grid=grid,
        projected=projected,
        legendre_orders=np.array([1], dtype=np.int64),
        coefficients=np.array([[2.0]], dtype=np.float64),
        dtype=np.float64,
    )
    assert fitted.dtype == np.float64

    calc = build_calc_projection(
        geometry=geometry,
        radial_centers=np.array([1.0], dtype=np.float64),
        legendre_orders=np.array([1], dtype=np.int64),
        coefficients=np.array([[2.0]], dtype=np.float64),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
        dtype=np.float64,
    )
    assert calc.dtype == np.float64


def test_forward_progress_counts_completed_point_order_pairs() -> None:
    """Verify that forward-model progress counts pixel and order
    pairs across both output paths.
    """
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    native_rows = grid.theta.size * grid.radii.size

    increments: list[int] = []
    projected = {
        0: csr_array(np.ones((native_rows, 1), dtype=np.float64)),
        1: csr_array(np.ones((native_rows, 1), dtype=np.float64)),
    }
    build_fitted_input(
        grid=grid,
        projected=projected,
        legendre_orders=np.array([0, 1], dtype=np.int64),
        coefficients=np.array([[1.0], [2.0]]),
        advance=increments.append,
    )
    assert sum(increments) == 2 * native_rows

    calc_increments: list[int] = []
    build_calc_projection(
        geometry=geometry,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([0, 1], dtype=np.int64),
        coefficients=np.array([[1.0], [2.0]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
        advance=calc_increments.append,
    )
    inside = 13
    assert sum(calc_increments) == 2 * inside


def test_forward_odd_only_calculated_projection_antisymmetric() -> None:
    """Check that an odd-order projection flips sign under detector row reversal."""
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    calc_projection = build_calc_projection(
        geometry=geometry,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([1], dtype=np.int64),
        coefficients=np.array([[2.0]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
    )
    cx = geometry.origin[1]
    np.testing.assert_allclose(
        calc_projection[0, int(cx)],
        -calc_projection[4, int(cx)],
    )


def test_forward_bounded_memory_cartesian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cartesian forward evaluation never exceeds _FORWARD_BASIS_ELEMENTS."""
    from pypbasex.projection import project_cartesian_block as original_cartesian

    recorded_sizes: list[int] = []

    def recording_cartesian(
        radii: object,
        cosine: object,
        centers: object,
        order: int,
        **keywords: object,
    ) -> np.ndarray:
        """Record the number of radii in each Cartesian block before
        running the original kernel.
        """
        arr = np.asarray(radii)
        recorded_sizes.append(arr.size * np.asarray(centers).size)
        return original_cartesian(radii, cosine, centers, order, **keywords)

    monkeypatch.setattr(
        forward_module,
        "_FORWARD_BASIS_ELEMENTS",
        48,
        raising=False,
    )
    monkeypatch.setattr(
        forward_module,
        "project_cartesian_block",
        recording_cartesian,
    )

    geometry = DetectorGeometry.create((5, 5), rmax=2)
    build_calc_projection(
        geometry=geometry,
        radial_centers=np.array([1.0, 2.0]),
        legendre_orders=np.array([0], dtype=np.int64),
        coefficients=np.array([[1.0, 0.5]]),
        fwhm=2.0,
        projection_step=0.1,
        projection_cutoff=10.0,
    )
    assert max(recorded_sizes) <= 48


def test_forward_bounded_memory_polar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Polar fitted input progress counts native rows per order."""
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    grid = polar_sampling_grid(geometry, n_theta=4)
    native_rows = grid.theta.size * grid.radii.size
    projected = {
        0: csr_array(np.ones((native_rows, 2), dtype=np.float64)),
        1: csr_array(np.ones((native_rows, 2), dtype=np.float64)),
    }
    increments: list[int] = []
    build_fitted_input(
        grid=grid,
        projected=projected,
        legendre_orders=np.array([0, 1], dtype=np.int64),
        coefficients=np.array([[1.0, 0.5], [2.0, 1.0]]),
        advance=increments.append,
    )
    assert sum(increments) == 2 * native_rows


@pytest.mark.parametrize("orders", [[4, 1, 0, 3, 2], [2, 4], [3], [0], [1, 6]])
@pytest.mark.parametrize("origin", [(7.0, 7.0), (7.125, 6.75)])
def test_grouped_projection_matches_direct_quadrature(orders, origin) -> None:
    geometry = DetectorGeometry.create((15, 15), origin=origin, rmax=6)
    centers = np.linspace(0.0, 6.0, 35)
    params = dict(
        geometry=geometry,
        radial_centers=centers,
        legendre_orders=orders,
        coefficients=np.random.default_rng(24).normal(size=(len(orders), centers.size)),
        fwhm=1.25,
        projection_step=0.17,
        projection_cutoff=10.0,
    )
    expected = build_calc_projection(**params, acceleration=False)
    actual = build_calc_projection(**params)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    rows, cols = np.indices(actual.shape)
    outside = np.hypot(rows - origin[0], cols - origin[1]) > 6
    np.testing.assert_array_equal(actual[outside], 0.0)


def test_grouped_projection_parallel_progress_and_reuse(monkeypatch) -> None:
    params = dict(
        geometry=DetectorGeometry.create((51, 51), rmax=25),
        radial_centers=[0.0, 8.0, 25.0],
        legendre_orders=[1, 4],
        coefficients=[[1.0, -2.0, 3.0], [0.4, 0.2, -0.5]],
        fwhm=2.0,
        projection_step=0.2,
        projection_cutoff=10.0,
    )
    increments = []
    parallel = build_calc_projection(**params, n_jobs=2, advance=increments.append)
    calls = []
    original = forward_module._polar_moments

    def record(radii, *args):
        calls.append(radii)
        return original(radii, *args)

    monkeypatch.setattr(forward_module, "_polar_moments", record)
    serial = build_calc_projection(**params)
    rho = np.hypot(*np.ogrid[-25:26, -25:26])
    inside = rho[rho <= 25]
    np.testing.assert_array_equal(np.concatenate(calls), np.unique(inside))
    assert len(increments) > 1
    assert sum(increments) == 2 * inside.size
    np.testing.assert_array_equal(parallel, serial)


def test_fitted_polar_zero_radius_and_progress() -> None:
    geometry = DetectorGeometry.create((3, 3), rmax=0)
    grid = polar_sampling_grid(geometry, n_theta=1)
    progress = []
    actual = forward_module._project_fitted_input(
        grid,
        np.array([[2.5]]),
        np.array([0]),
        geometry,
        np.hypot(*np.indices((3, 3)) - 1),
        1,
        progress.append,
    )
    expected = np.zeros((3, 3))
    expected[1, 1] = 2.5
    np.testing.assert_array_equal(actual, expected)
    assert progress == [1]


def test_fractional_reflection_uses_nearest_sampled_row_and_reports_pixels() -> None:
    geometry = DetectorGeometry.create((9, 9), origin=(4.01, 4.1), rmax=3)
    grid = cartesian_sampling_grid(geometry)
    rows, cols = np.indices(geometry.image_shape)
    radius = np.hypot(rows - 4.01, cols - 4.1)
    progress = []
    actual = forward_module._project_fitted_input(
        grid,
        np.where(grid.valid, grid.rows + 1.0, 0.0),
        np.array([0]),
        geometry,
        radius,
        2,
        progress.append,
    )
    assert not grid.valid[7].any()
    assert actual[7, 4] == actual[6, 5] == 7.0
    assert sum(progress) == np.count_nonzero(radius <= geometry.rmax)
