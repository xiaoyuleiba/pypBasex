"""Audit the polar paths against the independent dense 2004 reference."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from reference_paper import (
    ANGLES,
    CENTERS,
    RADII,
    SIGMA,
    abel,
    design,
    discrete_design,
    distribution,
    observables,
    sample,
    solve,
)

from pypbasex import PBasexBasis
from pypbasex.geometry import polar_sampling_grid
from pypbasex.projection import project_basis_point, project_polar_block
from pypbasex.result import build_result
from pypbasex.sampling import sample_polar_image

WIDTH = 2 * np.sqrt(SIGMA * np.log(2))
FINE = dict(projection_step=0.025, projection_cutoff=40.0)


@pytest.fixture(scope="module")
def reference():
    return design()


def relative(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def test_gaussian_and_cutoff():
    for r in RADII:
        exact = np.sqrt(np.pi * SIGMA) * np.exp(-r * r / SIGMA)
        assert_allclose(abel(r, 0, 0, 0), exact, rtol=1e-12)
        assert_allclose(
            project_basis_point(r, 1, 0, 0, fwhm=WIDTH, **FINE), exact, rtol=1e-12
        )
    # The default numerical projection is identically zero outside support.
    assert project_basis_point(4, 1, 0, 0) == 0
    assert np.sqrt(np.pi / np.log(2)) * 2.0**-16 > 0


def test_matrix(reference):
    for opts, limit in [({}, 1e-4), (FINE, 2e-6)]:
        matrix = np.concatenate(
            [
                project_polar_block(
                    RADII, np.cos(ANGLES), CENTERS, degree, fwhm=WIDTH, **opts
                ).reshape(80, 3)
                for degree in range(5)
            ],
            axis=1,
        )
        print(
            "matrix", opts, relative(matrix, reference), np.max(abs(matrix - reference))
        )
        assert relative(matrix, reference) < limit
    print("condition", np.linalg.cond(reference))


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("fine", [False, True])
def test_paper_pipeline(reference, compressed, fine):
    y, x = np.mgrid[4:-5:-1, -4:5]
    image = 10 + 0.15 * y + 0.02 * x**2 + 0.03 * x * y + np.cos(np.hypot(x, y))
    data = sample(image)
    basis = PBasexBasis(
        image.shape,
        legendre_orders=list(range(5)),
        n_theta=16,
        fwhm=WIDTH,
        **(FINE if fine else {}),
    ).prepare(compressed=compressed)
    grid = polar_sampling_grid(basis.geometry, n_theta=16)
    actual = sample_polar_image(image, grid).ravel()
    assert_allclose(actual, data, rtol=0, atol=3e-14)
    model = basis.factorize()
    for cut in (0, 0.05):
        c = solve(reference, data, cut)
        result = model.transform(image, rcond=cut)
        h, spectrum, beta = observables(c)
        sliced = np.zeros_like(image)
        for i, j in np.ndindex(image.shape):
            r = np.hypot(x[i, j], y[i, j])
            if r <= 4:
                sliced[i, j] = distribution(c, r, y[i, j] / r if r else 0)
        pairs = [
            (result.coefficients, c),
            (model._native_fit(result).ravel(), reference @ c.ravel()),
            (result.harmonics, h),
            (result.intensity, 4 * np.pi * RADII**2 * h[0]),
            (result.intensity / result.intensity.max(), spectrum),
            (result.beta[1:], beta),
            (result.sliced, sliced),
        ]
        errors = [relative(a, b) for a, b in pairs]
        print("pipeline", compressed, fine, cut, np.max(abs(actual - data)), *errors)
        assert max(errors) < (1e-5 if fine else 2e-4)


def test_origin_convergence():
    exact = abel(0, 0, 2, 0)
    for step in (0.1, 0.05, 0.025, 0.0125):
        value = project_basis_point(
            0, 1, 2, 0, fwhm=WIDTH, projection_step=step, projection_cutoff=40
        )
        leading = step**2 * np.exp(-2) / 3
        print("origin", step, exact - value)
        assert_allclose(exact - value, leading, rtol=2e-4)


def test_discrete_fit():
    matrix = discrete_design()
    image = np.random.default_rng(2004).normal(size=(9, 9))
    data = sample(image)
    for compressed in (False, True):
        basis = PBasexBasis(
            image.shape, legendre_orders=list(range(5)), n_theta=16, fwhm=WIDTH
        ).prepare(compressed=compressed)
        for weights in (
            np.ones((16, 5)),
            np.broadcast_to(RADII, (16, 5)),
            1 + np.sin(ANGLES[:, None]) + RADII,
        ):
            model = basis.factorize(weights=weights)
            w = weights.ravel()
            weighted = w[:, None] * matrix
            for cut in (0, 0.05):
                c = solve(weighted, w * data, cut)
                result = model.transform(image, rcond=cut)
                error = relative(result.coefficients, c)
                print("discrete", compressed, cut, error)
                assert error < 1e-12
                assert_allclose(
                    model._native_fit(result).ravel(),
                    matrix @ c.ravel(),
                    atol=1e-12,
                    rtol=1e-12,
                )


def test_known_angular_distribution():
    for isotropic in (1, 0):
        result = build_result(
            geometry=PBasexBasis((9, 9), legendre_orders=[0, 1, 2]).geometry,
            radial_centers=[2],
            legendre_orders=[0, 1, 2],
            coefficients=[[isotropic], [0.1], [-0.5]],
            fwhm=WIDTH,
            sampled_input=np.zeros((16, 5)),
            sampling="polar",
        )
        radial = np.exp(-((RADII - 2) ** 2) / SIGMA)
        assert_allclose(
            result.intensity, 4 * np.pi * RADII**2 * radial * isotropic, rtol=1e-14
        )
        assert_allclose(
            result.beta[1:], np.tile([[0.1], [-0.5]], (1, 5)) * isotropic, rtol=1e-14
        )
        assert_allclose(
            result.sliced[[2, 6], 4], [isotropic - 0.4, isotropic - 0.6], atol=1e-14
        )
