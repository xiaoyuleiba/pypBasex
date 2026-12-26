# Polar QR and repeated uncertainty propagation

These measurements describe the original QR implementation. The packed
covariance kernel has since been removed. The current checkout streams detector
sensitivities and preserves angular QR rows in saved artifacts.

```python
from pypbasex import PBasexBasis

basis = PBasexBasis(counts.shape, legendre_orders=[0, 1, 2, 3, 4])
model = basis.prepare().factorize()
for image in frames:
    result = model.transform(image)
    errors = result.compute_uncertainty()
    spectrum = result.intensity
    sigma = errors.intensity_std
```

## Local check of the revised API

A single run on Python 3.14.4 used a 1199 × 1199 centered image with
`np.random.default_rng(0).poisson(100, (1199, 1199))`, orders 0 through 4,
180 angles, FWHM 6 px, radial step 4 px and the default QR selection.
BLAS thread limits were set to one. The transpose filter can use its own
worker pool. These are single observations, not median timings.

| Operation | Seconds |
|---|---:|
| Prepare | 0.869 |
| Factorize | 0.249 |
| First transform of raw counts | 0.153 |
| Native polar projection | 0.001 |
| Save model | 0.330 |
| Load, transform and verify polar projection | 0.213 |
| Separate streaming uncertainty after accessing beta | 23.850 |

The model occupied 33.41 MiB on disk with default NPY factors. Both models
retained U of shape (3000, 755). Peak process RSS was 529.3 MiB with both
models present. No packed sensitivity products were retained.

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

The model caches the folded cubic interpolation stencil. The historical
covariance cache stored pixelwise products of pairs of sensitivities for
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

## Development checkout recheck

The preceding historical table describes 7913395. The following run uses
bf6dacc and the working tree based on 138f373, including original detector
retention and tools. To distinguish uncommitted sources, the SHA256 of
`find src/pypbasex -name '*.py' | sort | xargs shasum -a 256 | shasum -a 256`
is `df58fa69aa13b9c44d0879ad1c826555eafdea013daf169b28eedf1cbfb4cd18`.
Environment: macOS arm64, Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1,
joblib 1.5.3. Also export `VECLIB_MAXIMUM_THREADS=1` on this host.
Baseline uses the legacy Poisson string and the candidate uses True.

| Operation (ms) | 129 old | 129 QR | 257 old | 257 QR | 513 old | 513 QR |
|---|---:|---:|---:|---:|---:|---:|
| Prepare | 11.391 | 9.324 | 47.482 | 40.576 | 235.117 | 191.751 |
| Factorize | 103.361 | 5.814 | 511.644 | 20.917 | 2778.044 | 101.798 |
| First | 5.287 | 8.825 | 11.952 | 16.829 | 41.512 | 35.567 |
| Warm | 3.446 | .668 | 12.044 | 2.025 | 40.883 | 6.994 |
| Full | 6.001 | 2.952 | 26.789 | 16.733 | 136.603 | 105.530 |
| Streaming | 127.069 | 111.807 | 708.386 | 663.515 | 2734.685 | 2686.544 |
| Kernel build | n/a | 125.634 | n/a | 743.009 | n/a | 3933.850 |
| Kernel reuse | n/a | 3.349 | n/a | 21.204 | n/a | 166.303 |

All three comparisons passed. At 513 px relative norm errors were
3.76e−14 for harmonics, 3.71e−14 for their covariance, 2.65e−11 for
beta covariance and 1.73e−15 for integrated odd variance.

### Memory and post-processing

Run these separately from the repository root on macOS or Linux.

```sh
uv run python benchmarks/benchmark_result_memory.py --size 65
uv run python benchmarks/benchmark_tools.py
uv run python benchmarks/benchmark_model_lifecycle.py --smoke --sampling both --repeats 1
```

For a 65 × 65 detector, cumulative peak RSS (MiB) reached 82.38 at QR
construction, 89.44 after a full fit, 89.45 after one spectral result,
95.14 after 100 and 111.28 after pairing. Live traced allocations for
1, 10 and 100 retained spectral results were 2.64, 3.42 and 11.24 MiB.
First fitted-image access took 0.107 ms. Clearing the kernel reduced live
traced memory from 10.96 to 2.86 MiB. RSS is a high-water mark and cannot
show release. Tracing excludes some native allocations and affects timing.
After saving expanded rows, loading took 15.13 ms and the first spectral
fit took 4.68 ms. Warm loaded and QR fits took 0.75 and 0.69 ms.
Separate median timings without tracing for energy, LPECD and pairing
were 0.0041, 0.0081 and 1.5002 ms without variance and 0.0048, 0.0244
and 1.7580 ms with variance. Input fits are excluded.
