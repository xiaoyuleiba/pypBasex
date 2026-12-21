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
    """Compute a scalar projection reference with adaptive quadrature and
    symmetric line- of-sight integration.
    """
    cutoff_radius = radial_center + fwhm * np.sqrt(
        projection_cutoff / _GAUSSIAN_EXPONENT
    )
    if detector_radius >= cutoff_radius:
        return 0.0
    maximum_u = np.sqrt(cutoff_radius**2 - detector_radius**2)

    def integrand(line_of_sight: float) -> float:
        """Evaluate the Gaussian-Legendre reference integrand at a
        line-of-sight coordinate in pixels.
        """
        radius = np.hypot(detector_radius, line_of_sight)
        cosine = 0.0 if radius == 0.0 else detector_radius * detector_cosine / radius
        gaussian = np.exp(-_GAUSSIAN_EXPONENT * ((radius - radial_center) / fwhm) ** 2)
        return float(gaussian * eval_legendre(legendre_order, cosine))

    value, _ = quad(integrand, 0.0, maximum_u, epsabs=1e-12, epsrel=1e-12)
    return 2.0 * value


def fixed_step_reference(
    detector_radius: float,
    detector_cosine: float,
    radial_center: float,
    legendre_order: int,
    *,
    fwhm: float,
    projection_step: float,
    projection_cutoff: float,
    dtype: object,
) -> float:
    """Reproduce the specified endpoint-preserving fixed-step quadrature."""
    resolved_dtype = np.dtype(dtype)
    cutoff_radius = radial_center + fwhm * np.sqrt(
        projection_cutoff / _GAUSSIAN_EXPONENT
    )
    if detector_radius >= cutoff_radius:
        return 0.0
    maximum_u = np.sqrt(cutoff_radius**2 - detector_radius**2)
    line_of_sight = np.arange(
        0.0,
        maximum_u,
        projection_step,
        dtype=resolved_dtype,
    )
    line_of_sight = np.append(
        line_of_sight,
        resolved_dtype.type(maximum_u),
    )
    radius = np.hypot(resolved_dtype.type(detector_radius), line_of_sight)
    cosine = np.zeros_like(radius)
    np.divide(
        resolved_dtype.type(detector_radius * detector_cosine),
        radius,
        out=cosine,
        where=radius > 0.0,
    )
    gaussian = np.exp(
        -resolved_dtype.type(_GAUSSIAN_EXPONENT)
        * ((radius - resolved_dtype.type(radial_center)) / resolved_dtype.type(fwhm))
        ** 2
    )
    angular = eval_legendre(legendre_order, cosine).astype(
        resolved_dtype,
        copy=False,
    )
    return float(
        resolved_dtype.type(2.0) * np.trapezoid(gaussian * angular, x=line_of_sight)
    )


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
    """Compare fixed-step projection with an independent
    adaptive quadrature reference.
    """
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
    """Evaluate a point beyond the radial support and require
    its projection to be zero.
    """
    value = project_basis_point(
        detector_radius=20.0,
        detector_cosine=0.5,
        radial_center=1.0,
        legendre_order=0,
    )

    assert value == 0.0


def test_float32_projection_preserves_fixed_step_arithmetic() -> None:
    """The optimized kernel must retain the established float32 convention."""
    arguments = {
        "detector_radius": 16.436779950377197,
        "detector_cosine": -0.9598605818412227,
        "radial_center": 17.31452657488423,
        "legendre_order": 6,
        "fwhm": 2.0,
        "projection_step": 0.03,
        "projection_cutoff": 10.0,
        "dtype": np.float32,
    }
    expected = fixed_step_reference(**arguments)
    actual = project_basis_point(**arguments)
    assert actual == expected


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_projection_obeys_top_bottom_legendre_parity(order: int) -> None:
    """Check top-bottom sign changes for odd degrees and
    reflection invariance for even degrees.
    """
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
    """Compare polar block indices against scalar projections in
    (angle, radius, center) order.
    """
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
    """Compare each Cartesian point and radial center with the
    corresponding scalar projection.
    """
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


def test_block_results_match_pointwise_public_api() -> None:
    """Block functions must produce same results as per-point public API."""
    radii = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    cosine = np.array([1.0, 0.5, -0.5], dtype=np.float64)
    centers = np.array([0.0, 1.5, 3.0], dtype=np.float64)

    block_polar = project_polar_block(
        radii,
        cosine,
        centers,
        legendre_order=2,
        projection_step=0.05,
        dtype=np.float64,
    )
    tolerance = 8 * np.finfo(np.float64).eps
    for a, cos_val in enumerate(cosine):
        for r, rad_val in enumerate(radii):
            for c, cen_val in enumerate(centers):
                pt = project_basis_point(
                    float(rad_val),
                    float(cos_val),
                    float(cen_val),
                    2,
                    projection_step=0.05,
                    dtype=np.float64,
                )
                np.testing.assert_allclose(
                    block_polar[a, r, c],
                    pt,
                    rtol=tolerance,
                    atol=tolerance,
                )

    radii_1d = np.array([1.0, 2.0], dtype=np.float64)
    cosine_1d = np.array([0.5, -0.25], dtype=np.float64)
    block_cart = project_cartesian_block(
        radii_1d,
        cosine_1d,
        centers,
        legendre_order=2,
        projection_step=0.05,
        dtype=np.float64,
    )
    for p, (rad_val, cos_val) in enumerate(zip(radii_1d, cosine_1d, strict=True)):
        for c, cen_val in enumerate(centers):
            pt = project_basis_point(
                float(rad_val),
                float(cos_val),
                float(cen_val),
                2,
                projection_step=0.05,
                dtype=np.float64,
            )
            np.testing.assert_allclose(
                block_cart[p, c],
                pt,
                rtol=tolerance,
                atol=tolerance,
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
    """Reject inconsistent point-vector lengths, invalid cosine
    ranges or invalid radial data.
    """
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
    """Reject unsupported widths, quadrature steps, cutoffs or
    other projection parameters.
    """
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


# ── Multi-center chunked kernel tests ────────────────────────────────────


def test_chunked_kernel_matches_pointwise_for_large_centers() -> None:
    """Chunked and pointwise kernels agree to floating-point precision."""
    from pypbasex.projection import _CENTER_CHUNK_SIZE

    n_centers = _CENTER_CHUNK_SIZE * 3 + 7  # > 2 chunks, not evenly divisible
    centers = np.linspace(0.0, 10.0, n_centers, dtype=np.float64)
    radii = np.array([0.0, 1.0, 2.5], dtype=np.float64)
    cosine = np.array([1.0, 0.5, -0.5], dtype=np.float64)

    block_polar = project_polar_block(
        radii,
        cosine,
        centers,
        legendre_order=2,
        projection_step=0.05,
        dtype=np.float64,
    )
    tolerance = 8 * np.finfo(np.float64).eps
    for a, cos_val in enumerate(cosine):
        for r, rad_val in enumerate(radii):
            for c, cen_val in enumerate(centers):
                pt = project_basis_point(
                    float(rad_val),
                    float(cos_val),
                    float(cen_val),
                    2,
                    projection_step=0.05,
                    dtype=np.float64,
                )
                np.testing.assert_allclose(
                    block_polar[a, r, c],
                    pt,
                    rtol=tolerance,
                    atol=tolerance,
                )

    radii_1d = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    cosine_1d = np.array([0.5, -0.25, 0.8], dtype=np.float64)
    block_cart = project_cartesian_block(
        radii_1d,
        cosine_1d,
        centers,
        legendre_order=2,
        projection_step=0.05,
        dtype=np.float64,
    )
    for p, (rad_val, cos_val) in enumerate(zip(radii_1d, cosine_1d, strict=True)):
        for c, cen_val in enumerate(centers):
            pt = project_basis_point(
                float(rad_val),
                float(cos_val),
                float(cen_val),
                2,
                projection_step=0.05,
                dtype=np.float64,
            )
            np.testing.assert_allclose(
                block_cart[p, c],
                pt,
                rtol=tolerance,
                atol=tolerance,
            )


def test_block_functions_never_call_single_point_kernel(
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    """Block functions must NOT call _project_basis_point_kernel per center."""
    from pypbasex import projection as pmod

    call_count = 0
    original = pmod._project_basis_point_kernel

    def counting_kernel(**kwargs: object) -> float:
        """Count calls to the scalar kernel while allowing it to
        complete the reference calculation.
        """
        nonlocal call_count
        call_count += 1
        return original(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pmod, "_project_basis_point_kernel", counting_kernel)

    centers = np.linspace(0, 5, 10, dtype=np.float64)
    radii = np.array([0.5, 1.5], dtype=np.float64)
    cosine = np.array([0.8, 0.3], dtype=np.float64)

    # Polar block should call the chunk kernel
    project_polar_block(radii, cosine, centers, 1, projection_step=0.1)
    assert call_count == 0, (
        f"project_polar_block called single-point kernel {call_count} times"
    )

    # Cartesian block has the same requirement
    project_cartesian_block(radii, cosine, centers, 1, projection_step=0.1)
    assert call_count == 0, (
        f"project_cartesian_block called single-point kernel {call_count} times"
    )


def test_multi_center_kernel_vectorizes_legendre_evaluation(
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    """One point and one center chunk use at most two Legendre evaluations."""
    from pypbasex import projection as pmod

    call_count = 0
    original = pmod.eval_legendre

    def counting_eval_legendre(*args: object, **kwargs: object) -> object:
        """Count Legendre evaluations and delegate to SciPy's
        actual polynomial implementation.
        """
        nonlocal call_count
        call_count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(pmod, "eval_legendre", counting_eval_legendre)
    project_cartesian_block(
        np.array([0.5]),
        np.array([0.8]),
        np.linspace(0.0, 5.0, 32),
        2,
        projection_step=0.1,
    )
    assert call_count <= 2


def test_chunked_kernel_float32_equivalence() -> None:
    """Chunked kernel produces identical results in float32 vs float64
    (within float32 tolerance)."""
    centers = np.array([0.0, 2.0, 4.0, 6.0, 8.0], dtype=np.float32)
    radii = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    cosine = np.array([1.0, 0.5, -0.5], dtype=np.float32)

    block_f32 = project_polar_block(
        radii,
        cosine,
        centers,
        legendre_order=1,
        projection_step=0.1,
        dtype=np.float32,
    )
    block_f64 = project_polar_block(
        radii.astype(np.float64),
        cosine.astype(np.float64),
        centers.astype(np.float64),
        legendre_order=1,
        projection_step=0.1,
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        block_f32,
        block_f64.astype(np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_chunked_kernel_odd_order_sign_preserved() -> None:
    """Chunked kernel preserves Legendre odd/even parity."""
    centers = np.linspace(0, 5, 3, dtype=np.float64)
    # cos=+1 (top) and cos=-1 (bottom)
    radii = np.array([1.0], dtype=np.float64)
    cosine = np.array([1.0, -1.0], dtype=np.float64)

    for order in range(4):
        block = project_polar_block(
            radii,
            cosine,
            centers,
            legendre_order=order,
            projection_step=0.05,
            dtype=np.float64,
        )
        if order % 2 == 1:
            # Odd order: top = -bottom
            np.testing.assert_allclose(
                block[0],
                -block[1],
                rtol=0,
                atol=1e-15,
            )
        else:
            # Even order: top = bottom
            np.testing.assert_allclose(
                block[0],
                block[1],
                rtol=0,
                atol=1e-15,
            )


@pytest.mark.parametrize("degree", range(5))
def test_polar_angular_polynomial(degree):
    """Compare all 180 angles with direct quadrature on short angular grids."""
    cosine = np.cos(np.arange(180) * np.pi / 180)
    radii = np.array([0.0, 1.0, 3.5, 8.0, 9.0])
    centers = np.array([0.0, 2.0, 6.0, 8.0])
    actual = project_polar_block(radii, cosine, centers, degree)
    direct = np.concatenate(
        [
            project_polar_block(radii, part, centers, degree)
            for part in np.array_split(cosine, 12)
        ]
    )
    np.testing.assert_allclose(actual, direct, atol=2e-14, rtol=2e-14)
