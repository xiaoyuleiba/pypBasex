from collections.abc import Sequence
from dataclasses import fields

import numpy as np
import pytest

from pypbasex import PBasex, PBasexResult, pbasex_transform
from pypbasex.geometry import DetectorGeometry
from pypbasex.projection import project_basis_point


def synthetic_projected_image(
    *,
    image_shape: tuple[int, int],
    radial_centers: np.ndarray,
    legendre_orders: np.ndarray,
    coefficients: np.ndarray,
    fwhm: float,
    projection_step: float,
) -> np.ndarray:
    geometry = DetectorGeometry.create(image_shape)
    rows, columns = np.indices(image_shape, dtype=np.float64)
    x = columns - geometry.origin[1]
    y = geometry.origin[0] - rows
    radii = np.hypot(x, y)
    cosine = np.zeros_like(radii)
    np.divide(y, radii, out=cosine, where=radii > 0.0)
    image = np.zeros(image_shape, dtype=np.float64)
    for row in range(image_shape[0]):
        for column in range(image_shape[1]):
            for order_index, order in enumerate(legendre_orders):
                for center_index, center in enumerate(radial_centers):
                    image[row, column] += coefficients[
                        order_index, center_index
                    ] * project_basis_point(
                        radii[row, column],
                        cosine[row, column],
                        center,
                        int(order),
                        fwhm=fwhm,
                        projection_step=projection_step,
                    )
    return image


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
        radial_step=1,
        projection_step=0.05,
        sampling="cartesian",
    )

    assert isinstance(result, PBasexResult)
    np.testing.assert_allclose(result.coefficients, coefficients, atol=2e-9)
    assert result.harmonics[1, 1] > 0.0


def test_default_polar_transform_recovers_known_even_coefficients() -> None:
    coefficients = np.array([[1.0, 0.1], [0.3, -0.05]])
    image = synthetic_projected_image(
        image_shape=(5, 5),
        radial_centers=np.array([0.0, 2.0]),
        legendre_orders=np.array([0, 2]),
        coefficients=coefficients,
        fwhm=2.0,
        projection_step=0.05,
    )

    result = pbasex_transform(
        image,
        legendre_orders=[0, 2],
        rmax=2,
        n_theta=8,
        projection_step=0.05,
        sampling="polar",
    )

    np.testing.assert_allclose(result.coefficients, coefficients, atol=0.04)


def test_pbasex_instance_reuses_its_in_memory_factorization() -> None:
    transform = PBasex((5, 5), rmax=1, n_theta=4, radial_step=1)
    factors = transform.factors

    first = transform.transform(np.ones((5, 5)))
    second = transform.transform(np.ones((5, 5)), rcond=0.1)

    assert first.coefficients.shape == (2, 2)
    assert second.coefficients.shape == (2, 2)
    assert transform.factors is factors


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
    assert transform.factors.weights.size == 8


def test_polar_weighted_fit_masks_a_corrupted_solver_sample() -> None:
    coefficients = np.array([[1.0, -0.2, 0.1]])
    image = synthetic_projected_image(
        image_shape=(5, 5),
        radial_centers=np.array([0.0, 1.0, 2.0]),
        legendre_orders=np.array([0]),
        coefficients=coefficients,
        fwhm=2.0,
        projection_step=0.05,
    )
    image[0, 2] += 100.0
    weights = np.ones((2, 3))
    weights[0, 2] = 0.0

    unweighted = pbasex_transform(
        image,
        legendre_orders=[0],
        rmax=2,
        n_theta=2,
        radial_step=1,
        projection_step=0.05,
        sampling="polar",
    )
    weighted = pbasex_transform(
        image,
        legendre_orders=[0],
        rmax=2,
        n_theta=2,
        radial_step=1,
        projection_step=0.05,
        sampling="polar",
        weights=weights,
    )

    assert np.max(np.abs(unweighted.coefficients - coefficients)) > 1.0
    np.testing.assert_allclose(weighted.coefficients, coefficients, atol=1e-12)


def test_cartesian_weights_outside_valid_radius_do_not_enter_svd() -> None:
    geometry = DetectorGeometry.create((5, 5), rmax=2)
    weights = np.zeros((5, 3))
    rows, columns = np.indices(weights.shape)
    physical_x = columns
    physical_y = geometry.origin[0] - rows
    valid = np.hypot(physical_x, physical_y) <= geometry.rmax
    weights[valid] = 1.0
    weights[~valid] = np.nan

    transform = PBasex(
        (5, 5),
        rmax=2,
        legendre_orders=[0],
        sampling="cartesian",
        weights=weights,
    )

    assert transform.factors.weights.size == np.count_nonzero(valid)
    np.testing.assert_array_equal(transform.factors.weights, 1.0)
    np.testing.assert_array_equal(transform.weights[~valid], 0.0)


def test_transform_can_reconstruct_a_full_cartesian_slice() -> None:
    transform = PBasex(
        (5, 5),
        rmax=1,
        n_theta=4,
        legendre_orders=[0],
    )

    result = transform.transform(np.ones((5, 5)), reconstruct=True)

    assert result.reconstructed is not None
    assert result.reconstructed.shape == (5, 5)


def test_transform_preserves_float32_through_all_stages() -> None:
    transform = PBasex(
        (5, 5),
        rmax=1,
        n_theta=4,
        legendre_orders=[0],
        dtype=np.float32,
    )

    result = transform.transform(np.ones((5, 5), dtype=np.float32))

    assert transform.factors.u.dtype == np.float32
    assert transform.factors.s.dtype == np.float32
    assert transform.factors.vh.dtype == np.float32
    assert result.coefficients.dtype == np.float32
    assert result.harmonics.dtype == np.float32


def test_public_configuration_uses_canonical_orders_and_solver_shape() -> None:
    transform = PBasex(
        (5, 5),
        rmax=1,
        n_theta=3,
        legendre_orders=[2, 0, 2],
    )

    np.testing.assert_array_equal(transform.legendre_orders, [0, 2])
    np.testing.assert_array_equal(transform.radial_centers, [0.0, 1.0])
    assert transform.weights.shape == (3, 2)
    assert transform.factors.u.shape[0] == 6
    assert transform.sampling == "polar"


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("sampling", "cartesian"),
        ("legendre_orders", np.array([0])),
        ("radial_centers", np.array([0.0])),
        ("weights", np.ones((4, 2))),
        ("factors", None),
    ],
)
def test_pbasex_configuration_cannot_be_reassigned(
    attribute: str,
    value: object,
) -> None:
    transform = PBasex(
        (5, 5),
        rmax=1,
        n_theta=4,
        legendre_orders=[0],
    )

    with pytest.raises(AttributeError, match="immutable"):
        setattr(transform, attribute, value)


@pytest.mark.parametrize("sampling", ["polar", "cartesian"])
def test_pbasex_sampling_grid_arrays_cannot_be_modified(sampling: str) -> None:
    transform = PBasex(
        (5, 5),
        rmax=1,
        n_theta=4,
        legendre_orders=[0],
        sampling=sampling,
    )

    for field in fields(transform._grid):
        values = getattr(transform._grid, field.name)
        with pytest.raises(ValueError, match="read-only"):
            values.flat[0] = values.flat[0]


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"sampling": "diagonal"}, ValueError, "sampling"),
        ({"n_theta": True}, TypeError, "n_theta"),
        ({"n_theta": 0}, ValueError, "n_theta"),
        ({"projection_step": 0.0}, ValueError, "projection_step"),
        ({"projection_cutoff": np.inf}, ValueError, "projection_cutoff"),
        ({"weights": np.ones((2, 2))}, ValueError, "weights"),
        (
            {"weights": np.array([[1.0, -1.0]] * 4)},
            ValueError,
            "nonnegative",
        ),
        ({"weights": np.zeros((4, 2))}, ValueError, "positive"),
        ({"dtype": np.float16}, TypeError, r"numpy\.float32 or numpy\.float64"),
    ],
)
def test_invalid_transform_configuration_is_rejected(
    arguments: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    defaults: dict[str, object] = {
        "image_shape": (5, 5),
        "rmax": 1,
        "n_theta": 4,
        "legendre_orders": [0],
    }
    defaults.update(arguments)

    with pytest.raises(error, match=message):
        PBasex(**defaults)


@pytest.mark.parametrize(
    ("image", "keywords", "error", "message"),
    [
        (np.ones((3, 3)), {}, ValueError, "shape"),
        (np.full((5, 5), np.nan), {}, ValueError, "finite"),
        (np.ones((5, 5)), {"rcond": -1.0}, ValueError, "rcond"),
        (np.ones((5, 5)), {"reconstruct": 1}, TypeError, "reconstruct"),
    ],
)
def test_invalid_transform_call_is_rejected(
    image: np.ndarray,
    keywords: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    transform = PBasex(
        (5, 5),
        rmax=1,
        n_theta=4,
        legendre_orders=[0],
    )

    with pytest.raises(error, match=message):
        transform.transform(image, **keywords)


@pytest.mark.parametrize("image", [np.ones(5), np.ones((2, 2, 1))])
def test_one_shot_input_must_be_two_dimensional(image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        pbasex_transform(image)


def test_image_shape_annotation_accepts_a_sequence() -> None:
    image_shape: Sequence[int] = [5, 5]

    transform = PBasex(
        image_shape,
        rmax=1,
        n_theta=4,
        legendre_orders=[0],
    )

    assert transform.geometry.image_shape == (5, 5)
