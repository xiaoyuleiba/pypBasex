# Exact uncertainty propagation on the default polar grid

## Work per image

A Monte Carlo trial projects one detector realization through the nominal
solver. With 100 trials the Gaussian relative sampling SE of an empirical
standard deviation is approximately 7.11%. At 1199 by 1199 and orders 0
through 4, exact pointwise propagation evaluates 3000 distinct detector
sensitivities. Each is one row of T reshaped into a detector image. The
two cubic spline recursions alone visit 8,625,606,000 double values in
total, before counting the forward and backward passes inside a recursion.
The 100 nominal calls sample two sides using 200 prefilters. Their output
includes the fitted native projection on every call, which has its own
cost. A fixed ratio of run times cannot be inferred from these counts.

The earlier measurements in [the validation report](uncertainty.md) used
32 angles, 29 px center spacing and FWHM, and a 0.5 px quadrature step.
The table below uses 180 angles in [0, pi), 600 radii, 301 centers,
2 px spacing and FWHM, a 0.1 px quadrature step, cutoff 10, origin
(599,599), unit residual weights, float64, rcond 0, no slice and no
progress reporter. The last radial center is 599 px. No extra singular
values are discarded. Both timings use the same saved factors.

## Changes

1. The left singular factor has 108000 by 1505 double entries
   (1,300,320,000 bytes). At two radii per batch, the old loop traversed
   it 300 times. The new loop batches the sample-space products separately.
   A 64 MiB target fits 77 columns, rounded down to 70 for whole batches
   of 10 columns. This gives 14 radii per product,
   43 traversals in total, and 12 radii in the last product.
2. The detector stage still uses only two radii at a time. Ordering the
   columns by radius then degree gives contiguous degree vectors for Gram
   products. Shared pixels are combined before variance weighting.
3. For at least 65536 pixels, up to six threads process independent lines
   of each spline pass in 16 stripes. A barrier separates axes. Every
   recursion sees the whole line, including the correct endpoint weights.
   Small images avoid the thread pool. CPU scheduling and BLAS thread
   counts can affect speed.
4. Model preparation uses the polynomial identity
   $P_l(ct)=c^{l\bmod2}\sum_{j=0}^{\lfloor l/2\rfloor}a_j(t)c^{2j}$
   where $c=\cos\theta$ and $t=r/\sqrt{r^2+z^2}$, with the existing
   origin convention. Every quadrature weight, endpoint and Gaussian
   factor is independent of c. Lagrange evaluation in c squared therefore
   recovers all 180 angles using 1, 1, 2, 2 and 3 integrals per
   radius-center pair respectively. This changes floating-point evaluation
   order at basis construction. It preserves the polynomial degree, all
   angular rows and the integration rule. The optimization applies to
   float64 polar grids of at least 16 angles and degrees up to 4.
   Other cases use the existing direct integrator.

The SVD workspace target covers a single sample-space product. Coefficient,
mode, sparse and detector arrays are additional. An explicit detector
batch larger than this target takes precedence. No detector-to-harmonics
matrix is cached. Repeated calls perform the full propagation again.

## Reproduction

Use separate processes and a fresh output directory. The saved model is
about 1.8 GiB. The first command saves the model once. The second computes
the original loop. The last checks the two results, including beta NaNs.

```sh
uv run python benchmarks/benchmark_default_uncertainty.py prepare
uv run python benchmarks/benchmark_default_uncertainty.py reference
uv run python benchmarks/benchmark_default_uncertainty.py optimized
```

The script writes results under build/default-uncertainty and prints
cProfile statistics. Each process warms the model, measures the mean of
five nominal calls and simulates 100 independent Poisson images with mean
100 counts per pixel, seed 123. MC time includes random generation and a
sample SD. Analytical timing includes nominal inversion and profiler
overhead. The optimized repeat runs without profiling. RSS is the process
high water mark including the saved model and preceding work. Preparation
RSS measures the parent and excludes worker peaks.

## Measurements on Apple M1, 8 CPU cores and 16 GiB

Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1. Preparing the basis with four
workers took 20.913 s. Assembly and factorization took 58.223 s. The
parent peak through factorization was 3239.84 MiB. These one-time timings
exclude saving and loading. The initial attempt with direct quadrature
at every angle was interrupted before completion, so no preparation
speedup is inferred. The reference propagation used a snapshot of the
original module on the same new model. The reproduction script retains
the reference loop and shares the adjoint primitives.

| Measurement | Original loop | Optimized loop |
| --- | ---: | ---: |
| Mean nominal fit, 5 calls (s) | 0.39267 | 0.20419 |
| 100 nominal Poisson draws and fits (s) | 27.737 | 25.637 |
| Analytical fit with profiler (s) | 127.489 | 40.797 |
| Repeated analytical fit without profiler (s) | unmeasured | 39.844 |
| Peak through MC (MiB) | 2400.95 | 2396.41 |
| Peak through first analytical fit (MiB) | 3283.27 | 2702.69 |

The timed analytical paths differ by a factor of 3.125. The optimized
repeat was 1.55 times the duration of its 100-trial MC comparison.
Nominal calls use the same code in both processes. Their time variation
does not measure a nominal solver speedup. Memory values are observed
RSS including memory-mapped factors, subject to page residency.

Before optimization cProfile attributed 75.563 s (59.3%) to SciPy spline
filtering, 25.018 s (19.6%) to the adjoint's own operations including
dense SVD products, 21.609 s (17.0%) to the propagation loop's own
operations including weighting and Gram products, and 4.330 s (3.4%)
to sparse scatter. The remainder includes the nominal fit and setup.
After optimization, 43 dense sample products took 6.169 s and sparse
scatter took 4.304 s. Threaded filter times overlap, so summing worker
times is inappropriate.

Across all 3000 harmonics and 15000 same-radius covariance entries, the
nominal H values were identical, maximum relative SD change was
1.445e−12 and maximum covariance change divided by the product of
reference marginal SDs was 2.889e−12. Maximum absolute beta covariance
change was 3.124e−13. All 457 valid radii matched. The test suite separately
checks all 180 angles against direct quadrature on a small radial grid,
and compares parallel and serial propagation for spatially varying
variances, a fractional center and an incomplete final batch.

A separate warmed process with the API default uncertainty_block_size=1
and no profiler took 44.399 s, peak RSS 2642.13 MiB. Its maximum relative
SD difference was 1.445e−12 and maximum scaled covariance difference was
2.889e−12. Use the optimized benchmark with --block 1 after the reference
run for that batching choice. The complete suite passed 626 tests. The
ten 5000-trial scenarios passed the original five-SE screen again.

## Mirror reuse for pointwise covariance

The timings above predate the mirror optimization. Run
`uv run python benchmarks/benchmark_mirror_uncertainty.py build/perf/model`
with the saved default polar model to isolate this change. The script uses
independent Poisson draws with seed 42 and column means increasing linearly
from 5 to 200. It warms up the nominal transform, then runs the full and
folded domains once each with two radii per batch and no reconstruction.

For width $2m+1$ and origin column $m$, left and right samples enter the
fit with identical weights. Reflection preserves the row coordinate, including
for odd harmonics. Their sensitivities agree in exact arithmetic, so each
pair contributes the sum of independent variances times one outer product.
The half-domain transpose spline has an extra endpoint at column $m$.
Halving the input there and doubling its output standard deviation cancels
the two changes to the endpoint weights. The center pixel contributes once.
The full operator remains available for arbitrary linear statistics.

On the 1199 by 1199 model one full run took 49.474 s and the folded run took
29.251 s. Maximum covariance changes scaled by the product of marginal SDs
were 9.21e-14 for harmonics and 7.94e-14 for beta. Interpolation coordinates
on opposite sides can round differently. The comparison checks all entries
with rtol 1e-10 and atol 1e-12, including matching NaNs.

### Experimental center sensitivities

`uv run python benchmarks/benchmark_center_uncertainty.py` compares applying
the adjoint at Gaussian centers first with applying it at output radii.
The 257 by 257 experiment uses 48 angles, orders 0 through 4, and three
runs per configuration. The center array alone takes 82.20 MiB at spacing
2 and 41.73 MiB at spacing 4. With the default 1199 by 1199 model it would
require 719400 times 1505 doubles (8.07 GiB). This implementation is confined
to the benchmark to preserve bounded detector batches in production.
