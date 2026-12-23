"""Propagate independent Poisson exposures through a signed difference."""

import numpy as np

from pypbasex import PBasexBasis

rng = np.random.default_rng(42)
signal = rng.poisson(30, (17, 17)).astype(float)
background = rng.poisson(50, signal.shape).astype(float)
a = 0.5
model = (
    PBasexBasis(signal.shape, legendre_orders=[0, 2], n_theta=24).prepare().factorize()
)
result = model.transform(signal - a * background, variance=False)
weights = np.zeros_like(result.harmonics)
weights[0, 2:6] = 4 * np.pi * result.radii[2:6] ** 2
gradient = result.adjoint(weights)
value = np.sum(weights * result.harmonics)
pixel_variance = signal + a**2 * background
sd = np.sqrt(np.sum(gradient**2 * pixel_variance))
print(f"Yield [2, 5] px = {value:.6f}, SD = {sd:.6f}")
