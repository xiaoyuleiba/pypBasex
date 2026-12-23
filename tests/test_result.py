"""Tests for PBasexResult construction."""

import numpy as np
import pytest

import pypbasex.result as result_module
from pypbasex.geometry import DetectorGeometry
from pypbasex.result import build_result


def _fitted_input(
    geometry: DetectorGeometry,
    dtype: object = np.float64,
) -> np.ndarray:
    """Create unit-valued polar fitted input with two angle rows and
    every integer radius through rmax.
    """
    return np.ones((2, geometry.rmax + 1), dtype=dtype)


def test_result_keeps_fitted_input_without_calc_projection() -> None:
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
        fitted_input=_fitted_input(geometry),
        sampling="polar",
    )

    assert result.fitted_input.shape == (2, 2)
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
        fitted_input=_fitted_input(geometry),
        sampling="polar",
    )

    radial = np.exp(-4.0 * np.log(2.0) * (result.radii / 2.0) ** 2)
    np.testing.assert_allclose(result.harmonics, coefficients * radial)
    np.testing.assert_allclose(
        result.intensity,
        4.0 * np.pi * result.radii**2 * result.harmonics[0],
    )
    np.testing.assert_array_equal(result.beta_orders, [1])
    np.testing.assert_allclose(result.beta, [[0.5, 0.5, 0.5]])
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
        fitted_input=_fitted_input(geometry),
        sampling="polar",
    )

    np.testing.assert_array_equal(result.intensity, [0.0, 0.0])
    np.testing.assert_array_equal(result.beta, [[0.0, 0.0]])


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
        fitted_input=_fitted_input(geometry),
        sampling="polar",
    )

    assert result.intensity is None
    assert result.beta_orders is None
    assert result.beta is None


def test_zero_order_only_result_has_empty_beta_rows() -> None:
    """Check that a degree-zero result has an empty (0, n_radii) anisotropy array."""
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

    assert result.beta_orders is not None
    assert result.beta is not None
    assert result.beta_orders.shape == (0,)
    assert result.beta.shape == (0, 2)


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
        fitted_input=_fitted_input(geometry),
        sampling="polar",
        reconstruct=True,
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
        fitted_input=_fitted_input(geometry),
        sampling="polar",
        reconstruct=True,
    )

    assert result.sliced is not None
    assert radial_sizes[0] == 3
    assert max(radial_sizes[1:]) <= 2
    assert sum(radial_sizes[1:]) == 13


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
        fitted_input=_fitted_input(geometry),
        sampling="polar",
        reconstruct=True,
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
        result.fitted_input,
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
        fitted_input=_fitted_input(geometry, dtype=np.float64),
        sampling="polar",
        reconstruct=True,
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
        result.fitted_input,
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
            fitted_input=_fitted_input(geometry),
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
        fitted_input=_fitted_input(geometry),
        sampling="polar",
    )

    assert result.fitted_input.shape == (2, 2)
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
        fitted_input=_fitted_input(geometry),
        sampling="polar",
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
        fitted_input=fi,
        sampling="polar",
    )
    fi[:] = 2.0
    np.testing.assert_array_equal(result.fitted_input, np.ones((2, 2)))


def test_result_can_skip_slice() -> None:
    """Check that opting out of reconstruction still returns an
    inversion result with no slice.
    """
    geometry = DetectorGeometry.create((3, 3), rmax=1)
    result = build_result(
        geometry=geometry,
        radial_centers=np.array([0.0]),
        legendre_orders=np.array([0]),
        coefficients=np.array([[1.0]]),
        fwhm=2.0,
        fitted_input=_fitted_input(geometry),
        sampling="polar",
        reconstruct=False,
    )
    assert result.sliced is None
    assert result.fitted_input is not None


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
        "fitted_input": _fitted_input(geometry),
        "sampling": "polar",
    }
    arguments[keyword] = value

    with pytest.raises(error, match=message):
        build_result(**arguments)


@pytest.mark.parametrize(
    ("keyword", "value", "error", "message"),
    [
        ("sampled_input", np.ones((1, 1, 1)), ValueError, "two-dimensional"),
        ("sampled_input", np.full((2, 2), np.nan), ValueError, "finite"),
        ("sampled_input", np.ones((2, 3)), ValueError, "shape"),
        ("fitted_input", np.empty((0, 2)), ValueError, "one angle"),
        ("fitted_input", np.ones((1, 1, 1)), ValueError, "two-dimensional"),
        ("fitted_input", np.full((2, 2), np.nan), ValueError, "finite"),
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
        "fitted_input": _fitted_input(geometry),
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
        fitted_input=np.zeros((8 if sampling == "polar" else 5, 3)),
        sampling=sampling,
    )
    cosine = np.cos(np.arange(n_theta) * np.pi / n_theta)[:, None]
    expected = (2 * cosine + 3 * (3 * cosine**2 - 1) / 2) * [0.5, 1.0, 0.5]
    assert result.sliced_polar.shape == (n_theta, 3)
    assert not result.sliced_polar.flags.writeable
    np.testing.assert_allclose(result.sliced_polar, expected, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(result.sliced_polar[0, 1:], result.sliced[1::-1, 2])


@pytest.mark.parametrize("output", ["full", "spectra"])
@pytest.mark.parametrize("variance", [False, True])
def test_result_data_roundtrip(output, variance):
    import pickle
    from copy import deepcopy
    from dataclasses import asdict

    from pypbasex import PBasexBasis, tools

    model = (
        PBasexBasis((9, 9), legendre_orders=[0, 1], n_theta=12).prepare().factorize()
    )
    result = model.transform(np.eye(9), output=output, variance=variance, rcond=0.1)
    restored = pickle.loads(pickle.dumps(result))
    clone = deepcopy(result)
    data = asdict(result)
    assert not any(name.startswith("_") for name in data)
    for name in ("original", "fitted_input", "sampled_input", "sliced", "sliced_polar"):
        expected = getattr(result, name)
        np.testing.assert_array_equal(data[name], expected)
        for other in (clone, restored):
            array = getattr(other, name)
            assert not array.flags.writeable
            assert not np.shares_memory(expected, array)
            np.testing.assert_array_equal(array, expected)
    weights = np.ones_like(result.harmonics)
    np.testing.assert_allclose(clone.adjoint(weights), result.adjoint(weights))
    pair = tools.pecd.paired_process(result, clone, variance=variance)
    np.testing.assert_allclose(
        pair.averaged_result.adjoint(weights), result.adjoint(weights)
    )
    with pytest.raises(ValueError, match="live transform model"):
        tools.pecd.paired_process(restored, result)
    if variance:
        assert not restored.uncertainty.harmonics_std.flags.writeable
        np.testing.assert_allclose(restored.adjoint(weights), result.adjoint(weights))
    else:
        with pytest.raises(ValueError, match="live transform model"):
            restored.adjoint(weights)


@pytest.mark.parametrize("output", ["full", "spectra"])
def test_result_model_lifetime(output):
    import gc
    import weakref

    from pypbasex import PBasexBasis

    model = (
        PBasexBasis((9, 9), legendre_orders=[0, 1], n_theta=12).prepare().factorize()
    )
    ref = weakref.ref(model)
    result = model.transform(np.eye(9), output=output)
    noisy = model.transform(np.eye(9), variance=True)
    del model
    gc.collect()
    if output == "spectra":
        assert ref() is not None
        assert result.fitted_input.shape == (12, 5)
        gc.collect()
    assert ref() is None
    with pytest.raises(ValueError, match="live transform model"):
        result.adjoint(result.harmonics)
    assert noisy.adjoint(noisy.harmonics).shape == (9, 9)


def test_legacy_result_positional_uncertainty():
    from pypbasex import PBasexBasis, PBasexResult

    model = (
        PBasexBasis((9, 9), legendre_orders=[0, 1], n_theta=12).prepare().factorize()
    )
    r = model.transform(np.eye(9), variance=True)
    args = (
        r.radii,
        r.radial_centers,
        r.legendre_orders,
        r.coefficients,
        r.harmonics,
        r.intensity,
        r.beta_orders,
        r.beta,
        r.fitted_input,
        r.sliced,
        r.sampling,
        r.image_shape,
        r.origin,
        r.rmax,
        r.axis_convention,
        r.uncertainty,
    )
    legacy = PBasexResult(*args)
    assert legacy.uncertainty is r.uncertainty
    assert legacy.original is legacy.sampled_input is legacy.sliced_polar is None
    with pytest.raises(TypeError):
        PBasexResult(*args, r.original)
