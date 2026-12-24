"""Tests for PBasexResult construction."""

import numpy as np
import pytest

import pypbasex.result as result_module
from pypbasex.geometry import DetectorGeometry
from pypbasex.result import build_result


def _sampled_input(
    geometry: DetectorGeometry,
    dtype: object = np.float64,
) -> np.ndarray:
    """Create unit-valued polar fitted input with two angle rows and
    every integer radius through rmax.
    """
    return np.ones((2, geometry.rmax + 1), dtype=dtype)


def test_result_keeps_sampled_input_without_calc_projection() -> None:
    """Check that the result retains the solver-grid fit and leaves
    detector projection to the model.
    """
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )

    assert result.sampled_input.shape == (2, 2)
    assert not hasattr(result, "calc_projection")


def test_result_builds_harmonics_intensity_and_beta() -> None:
    """Compare recovered harmonics, radial intensity and anisotropy
    with known basis coefficients.
    """
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    coefficients = np.array([[2.0], [1.0]])

    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0, 1]),
        coefficients=coefficients,
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )

    radial = np.exp(-4.0 * np.log(2.0) * (result.radii / 2.0) ** 2)
    np.testing.assert_allclose(result.harmonics, coefficients * radial)
    np.testing.assert_allclose(
        result.intensity,
        4.0 * np.pi * result.radii**2 * result.harmonics[0],
    )
    np.testing.assert_array_equal(result.beta_orders, [0, 1])
    np.testing.assert_allclose(result.beta, [[1.0, 1.0, 1.0], [0.5, 0.5, 0.5]])
    assert result.image_shape == (5, 5)
    assert result.origin == (2.0, 2.0)
    assert result.rmax == 2
    assert result.axis_convention == "theta from +y; x=column-cx; y=cy-row"


def test_zero_order_denominator_produces_zero_beta() -> None:
    """Check that beta entries are zero where the degree-zero harmonic vanishes."""
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0, 1]),
        coefficients=np.array([[0.0], [1.0]]),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )

    np.testing.assert_array_equal(result.intensity, [0.0, 0.0])
    np.testing.assert_array_equal(result.beta, [[1.0, 1.0], [0.0, 0.0]])


def test_pure_odd_result_has_no_intensity_or_beta() -> None:
    """Check that odd-only coefficients still make harmonics but
    provide no intensity or beta.
    """
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([1]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )

    for name in ("intensity", "beta_orders", "beta"):
        with pytest.raises(ValueError, match="order zero"):
            getattr(result, name)
    assert result.sliced.shape == geometry.image_shape
    assert result.sliced_polar.shape[1] == len(result.radii)


def test_zero_order_only_result_has_empty_beta_rows() -> None:
    """Check that a degree-zero result has an empty (0, n_radii) anisotropy array."""
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )

    assert result.beta_orders is not None
    assert result.beta is not None
    assert result.beta_orders.shape == (1,)
    assert result.beta.shape == (1, 2)


def test_cartesian_reconstruction_preserves_odd_top_bottom_sign() -> None:
    """Check that odd Legendre reconstruction changes sign
    under detector row reversal.
    """
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([1]),
        coefficients=np.array([[2.0]]),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )

    assert result.sliced is not None
    np.testing.assert_allclose(
        result.sliced[0, 2],
        -result.sliced[4, 2],
    )
    np.testing.assert_allclose(
        result.sliced[:, 0],
        result.sliced[:, 4],
    )
    assert result.sliced[0, 0] == 0.0


def test_reconstruction_evaluates_radial_basis_in_bounded_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that Cartesian reconstruction limits the number of radii
    sent to the Gaussian evaluator.
    """
    original = result_module.gaussian_radial_basis
    radial_sizes: list[int] = []

    def recording_radial_basis(
        radii: object,
        centers: object,
        **keywords: object,
    ) -> np.ndarray:
        """Record the incoming radius count and then call the
        original Gaussian evaluator.
        """
        radial_sizes.append(np.asarray(radii).size)
        return original(radii, centers, **keywords)

    monkeypatch.setattr(
        result_module,
        "_RECONSTRUCTION_BASIS_ELEMENTS",
        6,
        raising=False,
    )
    monkeypatch.setattr(
        result_module,
        "gaussian_radial_basis",
        recording_radial_basis,
    )

    geometry = DetectorGeometry.create((5, 5), rmax=2)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0, 1.0, 2.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0, 0.5, 0.25]]),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )

    assert result.sliced is not None
    assert max(radial_sizes) <= 2
    assert sum(radial_sizes) == 13


def test_result_arrays_are_owned_and_read_only() -> None:
    """Verify that the result arrays own their storage and reject
    changes through array indexing.
    """
    centers = np.array([0.0])
    coefficients = np.array([[1.0]])

    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=centers,
        legendre_orders=np.array([0]),
        coefficients=coefficients,
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )
    centers[:] = 2.0
    coefficients[:] = 2.0

    np.testing.assert_array_equal(result.radial_centers, [0.0])
    np.testing.assert_array_equal(result.coefficients, [[1.0]])
    arrays = (
        result.radii,
        result.radial_centers,
        result.legendre_orders,
        result.coefficients,
        result.harmonics,
        result.intensity,
        result.beta_orders,
        result.beta,
        result.sliced,
        result.sampled_input,
    )
    for values in arrays:
        assert values is not None
        assert not values.flags.writeable


def test_result_preserves_float64() -> None:
    """Check that the result retains double precision in its numerical output arrays."""
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0], dtype=np.float64),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]], dtype=np.float64),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry, dtype=np.float64),
        sampling="polar",
        dtype=np.float64,
    )

    for values in (
        result.radii,
        result.radial_centers,
        result.coefficients,
        result.harmonics,
        result.intensity,
        result.beta,
        result.sliced,
        result.sampled_input,
    ):
        assert values is not None
        assert values.dtype == np.float64


def test_result_requires_at_least_one_radial_center() -> None:
    """Reject an empty radial basis before attempting reconstruction."""
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    with pytest.raises(ValueError, match="nonempty"):
        build_result(
            geometry=geometry,
            radial_centers=np.array([]),
            legendre_orders=np.array([0]),
            coefficients=np.empty((1, 0)),
            fwhm=2.0,
            sampled_input=_sampled_input(geometry),
            sampling="polar",
        )


def test_result_uses_new_fitted_and_slice_field_names() -> None:
    """Check that the result exposes the fitted-input and sliced
    field names used by the public API.
    """
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )

    assert result.sampled_input.shape == (2, 2)
    assert result.sliced is not None
    assert result.sampling == "polar"
    assert not hasattr(result, "reconstructed")


def test_slice_progress_counts_only_pixels_inside_rmax() -> None:
    """Check that reconstruction progress counts only detector
    pixels inside the radius mask.
    """
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    increments: list[int] = []
    build_result(
        geometry=geometry,
        radial_centers=np.array([1.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
        lazy=False,
        advance=increments.append,
    )
    assert sum(increments) == 13


def test_result_protects_fitted_arrays_from_mutation() -> None:
    """Verify that later modifications to caller-owned fitted
    arrays leave the result unchanged.
    """
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    fi = np.ones((2, 2), dtype=np.float64)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        sampled_input=fi,
        sampling="polar",
    )
    fi[:] = 2.0
    np.testing.assert_array_equal(result.sampled_input, np.ones((2, 2)))


def test_result_slices_are_independently_cached() -> None:
    """Accessing one slice leaves the other pending."""
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        sampled_input=_sampled_input(geometry),
        sampling="polar",
    )
    assert result.sliced is result.sliced
    assert object.__getattribute__(result, "sliced_polar").value is None
    assert result.sliced_polar is result.sliced_polar
    assert result.sampled_input is not None


@pytest.mark.parametrize(
    ("keyword", "value", "error", "message"),
    [
        ("geometry", (3, 3), TypeError, "DetectorGeometry"),
        ("radial_centers", [[0.0]], ValueError, "one-dimensional"),
        ("radial_centers", [np.nan], ValueError, "finite"),
        ("legendre_orders", [1, 0], ValueError, "canonical"),
        ("legendre_orders", [0, 0], ValueError, "canonical"),
        ("legendre_orders", [1.0], TypeError, "integers"),
        ("coefficients", [1.0], ValueError, "shape"),
        ("coefficients", [[np.nan]], ValueError, "finite"),
        ("fwhm", 0.0, ValueError, "fwhm"),
        ("reconstruct", 1, TypeError, "reconstruct"),
        ("dtype", np.float16, TypeError, r"numpy\.float64"),
        ("sampling", "spherical", ValueError, "sampling"),
        ("sampling", 1, ValueError, "sampling"),
    ],
)
def test_invalid_result_input_is_rejected(
    keyword: str,
    value: object,
    error: type[Exception],
    message: str,
) -> None:
    """Reject invalid coefficient, order or radial-center data
    passed to the result builder.
    """
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    arguments: dict[str, object] = {
        "geometry": geometry,
        "radial_centers": np.array([0.0]),
        "legendre_orders": np.array([0]),
        "coefficients": np.array([[1.0]]),
        "fwhm": 2.0,
        "sampled_input": _sampled_input(geometry),
        "sampling": "polar",
    }
    arguments[keyword] = value

    with pytest.raises(error, match=message):
        build_result(**arguments)


@pytest.mark.parametrize(
    ("keyword", "value", "error", "message"),
    [
        ("sampled_input", np.ones((2, 3)), ValueError, "shape"),
        ("sampled_input", np.empty((0, 2)), ValueError, "one angle"),
        ("sampled_input", np.ones((1, 1, 1)), ValueError, "two-dimensional"),
        ("sampled_input", np.full((2, 2), np.nan), ValueError, "finite"),
    ],
)
def test_invalid_fitted_arrays_rejected(
    keyword: str,
    value: object,
    error: type[Exception],
    message: str,
) -> None:
    """Reject fitted-input arrays with invalid shape, type or non-finite values."""
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    arguments: dict[str, object] = {
        "geometry": geometry,
        "radial_centers": np.array([0.0]),
        "legendre_orders": np.array([0]),
        "coefficients": np.array([[1.0]]),
        "fwhm": 2.0,
        "sampled_input": _sampled_input(geometry),
        "sampling": "polar",
    }
    arguments[keyword] = value

    with pytest.raises(error, match=message):
        build_result(**arguments)


@pytest.mark.parametrize(("sampling", "n_theta"), [("polar", 8), ("cartesian", 180)])
def test_raw_polar_slice(sampling: str, n_theta: int) -> None:
    """Evaluate orders 1 and 2 directly, including the angular limit at r=0."""
    result = build_result(
        geometry=DetectorGeometry.create((5, 5), rmax=2),
        radial_centers=[1.0],
        legendre_orders=[1, 2],
        coefficients=[[2.0], [3.0]],
        fwhm=2.0,
        sampled_input=np.zeros((8 if sampling == "polar" else 5, 3)),
        sampling=sampling,
    )
    cosine = np.cos(np.arange(n_theta) * np.pi / n_theta)[:, None]
    expected = (2 * cosine + 3 * (3 * cosine**2 - 1) / 2) * [0.5, 1.0, 0.5]
    assert result.sliced_polar.shape == (n_theta, 3)
    assert not result.sliced_polar.flags.writeable
    np.testing.assert_allclose(result.sliced_polar, expected, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(result.sliced_polar[0, 1:], result.sliced[1::-1, 2])


@pytest.mark.parametrize("variance", [False, True])
def test_result_data_roundtrip(variance):
    import pickle
    from copy import deepcopy
    from dataclasses import asdict

    from pypbasex import PBasexBasis, tools

    model = (
        PBasexBasis((9, 9), legendre_orders=[0, 1], n_theta=12).prepare().factorize()
    )
    result = model.transform(np.eye(9), rcond=0.1)
    restored = pickle.loads(pickle.dumps(result))
    clone = deepcopy(result)
    data = asdict(result)
    assert not {"_model_ref", "_rcond", "_paired"}.intersection(data)
    for name in ("intensity", "beta", "beta_orders"):
        np.testing.assert_array_equal(data["_" + name], getattr(result, name))
        np.testing.assert_array_equal(getattr(restored, name), getattr(result, name))
    for name in (
        "original",
        "sampled_input",
        "sliced",
        "sliced_polar",
    ):
        expected = getattr(result, name)
        np.testing.assert_array_equal(data[name], expected)
        for other in (clone, restored):
            array = getattr(other, name)
            assert not array.flags.writeable
            assert not np.shares_memory(expected, array)
            np.testing.assert_array_equal(array, expected)
    weights = np.ones_like(result.harmonics)
    np.testing.assert_allclose(clone.adjoint(weights), result.adjoint(weights))
    reports = (
        (result.compute_uncertainty(), clone.compute_uncertainty())
        if variance
        else None
    )
    pair = tools.pecd.paired_process(result, clone, uncertainty=reports)
    np.testing.assert_allclose(
        pair.averaged_result.adjoint(weights), result.adjoint(weights)
    )
    with pytest.raises(ValueError, match="live transform model"):
        tools.pecd.paired_process(restored, result)
    if variance:
        report = pickle.loads(pickle.dumps(reports[0]))
        assert not report.harmonics_std.flags.writeable
        np.testing.assert_allclose(report.adjoint(weights), result.adjoint(weights))
    with pytest.raises(ValueError, match="live transform model"):
        restored.adjoint(weights)


def test_result_model_lifetime():
    import gc
    import weakref

    from pypbasex import PBasexBasis

    model = (
        PBasexBasis((9, 9), legendre_orders=[0, 1], n_theta=12).prepare().factorize()
    )
    ref = weakref.ref(model)
    result = model.transform(np.eye(9))
    noisy = result.compute_uncertainty()
    del model
    gc.collect()
    assert ref() is None
    with pytest.raises(ValueError, match="live transform model"):
        result.adjoint(result.harmonics)
    assert noisy.adjoint(result.harmonics).shape == (9, 9)


def test_removed_transform_options():
    from pypbasex import PBasexBasis

    model = PBasexBasis((9, 9)).prepare().factorize()
    for key, value in [
        ("variance", True),
        ("output", "full"),
        ("uncertainty_block_size", 2),
    ]:
        with pytest.raises(TypeError, match=key):
            model.transform(np.eye(9), **{key: value})
    assert not hasattr(model, "project_cartesian")


def test_restore_legacy_result_and_uncertainty_pickles() -> None:
    """Migrate 2.0.1 and 3.0.0 pickle layouts while rejecting truncated states."""
    import pickle
    from copy import deepcopy

    from pypbasex import PBasexBasis, PBasexResult
    from pypbasex.uncertainty import Uncertainty

    model = (
        PBasexBasis((9, 9), legendre_orders=[0, 1, 2], n_theta=12).prepare().factorize()
    )
    result = model.transform(np.eye(9), rcond=0.1)
    report = result.compute_uncertainty()
    state = list(result.__getstate__())
    # 2.0.1 layout: 16 fields (fitted_input at 8, uncertainty at 15, beta omits order 0).
    fitted_input = np.zeros_like(result.sampled_input)
    legacy_v2_state = (
        state[:6]
        + [result.beta_orders[1:].copy(), result.beta[1:].copy(), fitted_input]
        + state[8:14]
        + [report]
    )
    assert len(legacy_v2_state) == 16
    restored_v2 = PBasexResult.__new__(PBasexResult)
    restored_v2.__setstate__(legacy_v2_state)
    assert (
        restored_v2.original
        is restored_v2.sampled_input
        is restored_v2.sliced_polar
        is None
    )
    np.testing.assert_array_equal(restored_v2.beta_orders, [0, 1, 2])
    np.testing.assert_allclose(restored_v2.beta, result.beta)
    assert not restored_v2.beta.flags.writeable
    assert not hasattr(restored_v2, "uncertainty")
    assert deepcopy(restored_v2).sliced_polar is None
    assert pickle.loads(pickle.dumps(restored_v2)).sliced_polar is None

    # 3.0.0 layout with reconstruct=False: 19 fields with sliced and sliced_polar None.
    legacy_v3_state = legacy_v2_state.copy()
    legacy_v3_state[9] = None
    legacy_v3_state.extend((result.original.copy(), result.sampled_input.copy(), None))
    assert len(legacy_v3_state) == 19
    restored_v3 = PBasexResult.__new__(PBasexResult)
    restored_v3.__setstate__(legacy_v3_state)
    assert restored_v3.sliced is None
    assert restored_v3.sliced_polar is None
    np.testing.assert_array_equal(restored_v3.original, result.original)
    np.testing.assert_array_equal(restored_v3.sampled_input, result.sampled_input)
    np.testing.assert_allclose(restored_v3.beta, result.beta)

    # 2.0.1 Uncertainty layout: 11 fields omitting order 0 in beta_std/beta_cov.
    u_state = list(report.__getstate__())
    legacy_u_state = (
        u_state[:2]
        + [report.beta_std[1:].copy(), report.beta_cov[1:, 1:].copy()]
        + u_state[4:11]
    )
    assert len(legacy_u_state) == 11
    restored_u = Uncertainty.__new__(Uncertainty)
    restored_u.__setstate__(legacy_u_state)
    np.testing.assert_allclose(restored_u.beta_std, report.beta_std)
    np.testing.assert_allclose(restored_u.beta_cov, report.beta_cov)
    assert not restored_u.beta_std.flags.writeable
    assert not restored_u.beta_cov.flags.writeable

    # Truncated states that do not match a legacy layout still fail fast.
    bad = PBasexResult.__new__(PBasexResult)
    with pytest.raises(ValueError, match="missing required field"):
        bad.__setstate__(state[:10])
