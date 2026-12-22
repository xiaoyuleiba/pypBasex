import numpy as np

from pypbasex import PBasexBasis

row, col = np.indices((21, 21))
r2 = (row - 10) ** 2 + (col - 10) ** 2
rng = np.random.default_rng(3132)
on = rng.poisson(4000 * np.exp(-r2 / 32) + 25)
off = rng.poisson(100, size=on.shape)
scale = 0.25
image = on - scale * off
variance = on + scale**2 * off

basis = PBasexBasis(on.shape, legendre_orders=[0, 1, 2, 3, 4])
model = basis.prepare().factorize()
result = model.transform(image, variance=variance, reconstruct=False)
u = result.uncertainty

a = np.zeros_like(result.harmonics)
a[0, 4:9] = 4 * np.pi * result.radii[4:9] ** 2
peak = np.sum(a * result.harmonics)
peak_std = np.sqrt(u.linear_variance(a))
print(f"Yield [4, 8] px = {peak:.1f}, SD = {peak_std:.1f}")

b = np.zeros_like(a)
b[1] = a[0]
covariance = u.linear_covariance(a, b)
gradient = u.adjoint(a)
np.testing.assert_allclose(peak, np.sum(result.intensity[4:9]))
np.testing.assert_allclose(peak_std**2, np.sum(variance * gradient**2))

q, q_std = result.normalized_combination({1: 2, 3: -0.5})
if u.beta_valid[6]:
    print(f"Q(6) = {q[6]:.5f}, SD = {q_std[6]:.5f}")
