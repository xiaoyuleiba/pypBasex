# Polar QR and repeated uncertainty propagation

This branch adds opt-in acceleration for experiments that use a fixed detector
geometry. The example assumes independent, nonnegative detector counts.

```python
from pypbasex import PBasexBasis

basis = PBasexBasis(counts.shape, legendre_orders=[0, 1, 2, 3, 4])
model = basis.prepare(compressed=True).factorize()

for image in frames:
    result = model.transform(
        image,
        output="spectra",
        variance="poisson",
        variance_cache_bytes=4 << 30,
    )
    spectrum = result.intensity
    errors = result.uncertainty.intensity_std

model.clear_variance_cache()
```

## Choosing settings

* Pass `compressed=True` on the first `prepare()` call. It requires accelerated
  polar sampling, at least 16 angles and Legendre orders through four. The
  default preparation remains available for comparison and other geometries.
  Saving a compressed basis or model expands it into the existing artifact
  format. A reloaded model therefore uses native rows.
* `output="spectra"` skips both image calculations until the corresponding
  fields are read. `reconstruct=False` keeps `sliced` at None even on access.
  A pending fitted image retains a reference to its model. For disk-backed
  models preserve the artifact until the image has been evaluated.
* For one frame, omit `variance_cache_bytes`. For a scan, pass the same
  positive budget on every call and reuse one model. The default zero budget
  uses streaming propagation. If the packed kernel exceeds the budget the
  calculation also streams. The cap covers the kernel alone. Allow additional
  memory for interpolation stencils, scratch arrays, results and the SVD.
  Changing rcond rebuilds a requested kernel. Call `clear_variance_cache()`
  to free it early. The model keeps its interpolation stencil.
* Use an explicit variance array when Poisson counts do not describe the
  input, for example after background subtraction. The same-radius cache never
  replaces the full adjoint used for cross-radius linear statistics.

## Numerical method

For each projected order, the angular factors are polynomials in the detector
cosine. Take the union of all powers of matching parity up to every selected
order, then orthonormalize their sampled columns by reduced QR. Multiply the
shifted moment coefficients by the transpose of Q before assembling CSR
blocks. With T equal to Q Kronecker I on radii, the discarded squared
residual is independent of the fitted coefficients because the design is in
the range of T. This also holds for radial weights and radial masks. Angularly
varying weights request an expanded, weighted SVD. The relative cutoff uses
the original number of fitted samples. The adjoint restores native rows via T
before applying weights and the transpose of the cubic sampling operation.

The model caches the folded cubic interpolation stencil. The optional
covariance cache stores pixelwise products of pairs of sensitivities for
each radius. For L orders, R radii and P effective pixels, its size is
8 R P L(L+1)/2 bytes. For a centered odd detector P includes the center
column and one side. Every new frame supplies fresh pixel variances and
the beta Jacobian is recomputed from its harmonics.

## Timing in milliseconds

Baseline `bf6dacc` and candidate `7913395` ran in separate processes on a
shared AMD EPYC 9V74 CPU with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and
joblib 1.5.3. BLAS and OpenMP thread counts were set to one. The library
can still use its own worker pool for the transpose filter. Timings depend
on machine load. Preparation, factorization, first frame and kernel build
are single runs. Other entries are medians. Use these numbers as a local
comparison only.

The input is a deterministic three-ring synthetic detector image with odd
and even angular terms and Poisson noise (seed 42). Both versions use orders
0 through 4, 180 angles, radial step 2 px, FWHM 2 px and float64. The
baseline spectra call uses `reconstruct=False` and still builds the fitted
input. The candidate additionally requests `output="spectra"`. Full calls
produce both images. All Poisson timings include inversion and omit both
image outputs on the candidate. Cache build follows stencil warmup.

| Operation | 129 original | 129 QR | 257 original | 257 QR | 513 original | 513 QR |
|---|---:|---:|---:|---:|---:|---:|
| Prepare | 77.888 | 16.394 | 98.028 | 83.088 | 631.797 | 585.976 |
| Factorize | 434.688 | 15.009 | 1284.981 | 44.327 | 10512.110 | 453.983 |
| First spectrum | 5.716 | 18.403 | 17.313 | 22.909 | 62.262 | 88.566 |
| Spectrum (9) | 5.723 | 0.846 | 15.762 | 2.518 | 68.770 | 17.644 |
| Full (3) | 11.701 | 9.941 | 67.501 | 37.720 | 393.147 | 363.587 |
| Poisson, streaming (3) | 208.387 | 261.306 | 1443.769 | 1164.473 | 9908.032 | 7348.708 |
| Poisson, build kernel | n/a | 285.895 | n/a | 1633.961 | n/a | 17882.472 |
| Poisson, reuse (5) | n/a | 6.269 | n/a | 37.623 | n/a | 294.688 |

The packed kernels use 62.4, 489.4 and 3877.6 MiB respectively. Cold
construction can be more expensive than streaming an individual frame.
The full slice calculation still evaluates Gaussian functions at each
detector pixel.

## Numerical differences

Each column reports the relative Euclidean norm of the difference from
the baseline, flattening arrays. Odd denotes the stacked first and third
harmonics. The integrated statistic is the variance of the sum of first
harmonics between 0.25 and 0.33 times the detector width in pixels
(integer endpoints, upper excluded). The benchmark also checks pointwise
agreement and compares the reused kernel with streaming covariance.
These are implementation comparisons on synthetic data, not estimates
of experimental accuracy.

| Quantity | 129 | 257 | 513 |
|---|---:|---:|---:|
| coefficients | 1.494e-14 | 2.412e-14 | 2.855e-14 |
| harmonics | 1.250e-14 | 1.796e-14 | 2.337e-14 |
| beta | 8.660e-13 | 8.019e-13 | 2.552e-12 |
| intensity | 2.057e-15 | 4.241e-15 | 5.061e-15 |
| sliced | 3.850e-15 | 4.969e-15 | 6.546e-15 |
| fitted_input | 3.196e-15 | 3.144e-15 | 3.719e-15 |
| harmonics_std | 5.562e-15 | 3.493e-15 | 7.827e-15 |
| intensity_std | 1.475e-15 | 2.155e-15 | 1.480e-15 |
| beta_std | 3.081e-13 | 4.213e-13 | 7.341e-12 |
| harmonics_cov | 1.583e-14 | 1.089e-14 | 1.928e-14 |
| beta_cov | 8.677e-13 | 1.060e-12 | 1.776e-11 |
| odd_variance | 1.789e-15 | 9.468e-16 | 5.751e-16 |
| odd | 5.591e-14 | 1.385e-13 | 6.643e-14 |

## Reproduction

Run at the branch root with the same Python environment for both commands.
The 513 case alone requires more than 4 GiB of available memory.
The baseline commit must be available locally.

```bash
work=$(mktemp -d)
git archive bf6dacc src | tar -x -C "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="$work/src" python benchmarks/benchmark_polar_qr.py baseline "$work" 129 257 513
PYTHONPATH="$PWD/src" python benchmarks/benchmark_polar_qr.py fast "$work" 129 257 513
```
