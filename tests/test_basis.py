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
