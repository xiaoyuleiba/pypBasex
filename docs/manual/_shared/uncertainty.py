import numpy as np

from pypbasex import PBasexBasis

model = PBasexBasis((21, 21), legendre_orders=[0, 1, 2, 3, 4]).prepare().factorize()
counts = np.random.default_rng(3132).poisson(1000, (21, 21))
result = model.transform(counts, variance="poisson", reconstruct=False)
u = result.uncertainty
pecd, pecd_std = result.normalized_combination({1: 2, 3: -0.5})
a = np.zeros_like(result.harmonics)
a[0, 4:9] = 4 * np.pi * result.radii[4:9] ** 2
peak = np.sum(a * result.harmonics)
peak_std = np.sqrt(u.linear_variance(a))
b = np.roll(a, 1, axis=0)
covariance = u.linear_covariance(a, b)
gradient = u.adjoint(a)
