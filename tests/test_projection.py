from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_legendre

from pypbasex.projection import (
    project_basis_point,
    project_cartesian_block,
    project_polar_block,
)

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
        gaussian = np.exp(-_GAUSSIAN_EXPONENT * ((radius - radial_center) / fwhm) ** 2)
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


def test_cartesian_projection_block_pairs_each_point_with_all_centers() -> None:
    radii = np.array([1.0, 2.0])
    cosine = np.array([0.5, -0.25])
    centers = np.array([0.0, 2.0, 4.0])

    block = project_cartesian_block(
        radii=radii,
        detector_cosine=cosine,
        centers=centers,
        legendre_order=1,
        projection_step=0.05,
    )

    assert block.shape == (2, 3)
    for point in range(2):
        for center in range(3):
            np.testing.assert_allclose(
                block[point, center],
                project_basis_point(
                    radii[point],
                    cosine[point],
                    centers[center],
                    1,
                    projection_step=0.05,
                ),
            )


@pytest.mark.parametrize(
    ("radii", "cosine", "centers", "message"),
    [
        ([[1.0]], [0.5], [1.0], "one-dimensional"),
        ([1.0], [[0.5]], [1.0], "one-dimensional"),
        ([1.0], [0.5], [[1.0]], "one-dimensional"),
        ([1.0, 2.0], [0.5], [1.0], "same length"),
        ([np.nan], [0.5], [1.0], "finite"),
        ([-1.0], [0.5], [1.0], "nonnegative"),
        ([1.0], [1.1], [1.0], "from -1 through 1"),
        ([1.0], [0.5], [-1.0], "nonnegative"),
    ],
)
def test_invalid_cartesian_projection_vectors_are_rejected(
    radii: object,
    cosine: object,
    centers: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        project_cartesian_block(
            radii=radii,
            detector_cosine=cosine,
            centers=centers,
            legendre_order=0,
        )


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
