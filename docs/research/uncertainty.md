# Statistical uncertainty from detector pixels

The [2013 experiment](https://www.nature.com/articles/ncomms3132) describes
Poisson pixel statistics and inversion propagation in captions 2 and 4.
The [camphor study](https://pubmed.ncbi.nlm.nih.gov/16999476/) provides
experimental context. The [2004 method](https://doi.org/10.1063/1.1807578)
motivates the basis. The derivation below follows this package's estimator
independently of any unpublished procedure.

## Using the API

Run [the complete example](../manual/_shared/uncertainty.py). With a prepared
model, use `result = model.transform(x)` and then
`u = result.compute_uncertainty()` for
independent event counts. The estimator uses observed counts, including
zeros, with no floor. Omit the second call to skip propagation.

For independent Poisson exposures compute the two reports `ul` and `ur`, then
call `tools.pecd.paired_process(left, right, uncertainty=(ul, ur))`.
Each frame is normalized by its own sum N. The first-order covariance of the
normalized pixels p is $(\mathrm{diag}(p)-pp^T)/N$. For normalized harmonic
covariances C_L and C_R, the half-sum and half-difference each have covariance
$(C_L+C_R)/4$ and their cross-covariance is $(C_L-C_R)/4$.

For L fitted degrees and R radii in pixels, `u` exposes

| Field | Shape | Units |
| --- | --- | --- |
| harmonics_std | L,R | H |
| harmonics_cov | L,L,R | H squared |
| intensity_std | R | yield per radial pixel, $4\pi r^2\sigma_0$ |
| beta_std | L,R | dimensionless |
| beta_cov | L,L,R | dimensionless |
| beta_valid | R | Boolean |
| beta_snr | R | dimensionless |

Arrays are read-only. Statistics accumulate in float64. Row labels follow `legendre_orders` or `beta_orders`. Without order
zero only harmonic and linear outputs are available. For fixed angle theta
from physical +y, contract H with $P_l(\cos\theta)$ for a PAD, and contract
its covariance on both sides with the same vector. For a normalized PAD
include the constant 1 and use beta covariance for the nonconstant terms.

## Linear map and memory

Use row-major flattening. Let F be the separable cubic spline prefilter,
E the average of the two cubic evaluations, M the native selection and
W the diagonal residual multipliers. Coordinates use x = column − cx and
y = cy − row. Polar rows have radius fastest. Cartesian samples start at
ceil(cx), reflect around cx, and retain the valid disk. Both then apply
the saved fit-radius mask. With $W B=U S V^T$ on selected rows and radial
Gaussian matrix G of shape (centers, radii),

$$T=(I_L\otimes G^T)V S^+ U^T W M E F,\qquad h=Tx.$$

The shared solver helper retains only $s_i>s_0\max(\mathrm{rcond},
\epsilon\max(m,n))$ for m rows and n basis columns. All other reciprocals
are zero. Supplying variances leaves W unchanged. Native fitted projections
and optional slices are parallel outputs outside the path to H.

The adjoint scatters both halves into spline coefficients, summing repeated
indices. An outside coordinate contributes zero. In-range cubic stencils
mirror across endpoints, including for SciPy constant mode. On a line,
$F^{-1}$ has interior rows (1,4,1)/6 and endpoint rows (4,2)/6 in
inward order. Diagonal D with half endpoint weights symmetrizes this
matrix, giving $F^T=D F D^{-1}$, applied on both axes in reverse order.
Singleton axes are identities. Only the stencil is sparse. The recursive
filter carries nonlocal contributions before squaring any sensitivity.

For detector variances v, each same-radius block is the Gram matrix of
rows of $T\,\mathrm{diag}(\sqrt v)$. For arrays a,b shaped exactly like H,
`u.adjoint(a)` returns $g_a=T^Ta$ in detector shape.
`u.linear_covariance(a,b)` returns $\sum_i v_i g_{ai}g_{bi}$, and
`u.linear_variance(a)` uses b=a. Use unit weights at selected indices to
obtain individual cross-radius entries. An integrated ratio A/B uses
gradient $(a-(A/B)b)/B$ for A and B formed by two weighted sums. Check B
before evaluating. For external correlated noise use $g_a^T\Sigma_x g_b$
with an external covariance operator.

For N pixels, k singular modes and block size p radii, the leading work
is $O(RL[k(n+m)+32m+N]+RL^2N)$, plus basis and small ratio operations.
Additional storage scales as $O(32m+N+pL(N+m+k+n)+RL^2)$ plus the radial
basis, bounded float32 conversion buffers and the separate sample batch
described in the [performance note](uncertainty-performance.md). The uncertainty report keeps references
to SVD factors, a sparse scatter matrix and its own variance copy.
`block_size=1` bounds the default batch to one radius.
Increasing it can improve throughput at higher memory cost. The model
reuses its sampling stencil across calls. No full detector covariance or persisted
dense T is required. The impulse oracle is reserved for tiny detectors.

## Ratios and scope

For $b_l=H_l/H_0$ use rows $J_l=(e_l-b_l e_0)^T/H_0$ and $JCJ^T$
for same-radius covariance C. For $Q=w^TH/H_0$ the gradient is
$(w-Qe_0)/H_0$. Thus `u.normalized_combination({1:2, 3:-0.5})`
returns dimensionless Q and SD arrays of length R for one PECD convention.
The variance is $4V_1+0.25V_3-2C^{(b)}_{13}$. Keys are fitted degrees.
Negative quadratic forms within 64 float64 eps times the sum of absolute
contributions round to zero. Larger negative values raise ArithmeticError.

Linear propagation is exact for the specified model up to floating-point
error. Ratios use a first-order approximation when $H_0$ is finite and
nonzero. The order-zero beta row is fixed at one with zero uncertainty.
Other bins have NaN higher-order beta uncertainties and NaN Q and SD.
The reported denominator signal-to-noise ratio $|H_0|/\sigma_0$ lets callers
apply their own threshold. Nominal higher-order beta retains its historical zero at exact
zero. Ill-conditioned retained modes can amplify rounding and noise.

CCD or CMOS grayscale requires calibrated gain and readout noise.
Independent contributions can enter v. External Gaussian smoothing,
resampling, dividing by measured total counts or estimating a common
background from the same frame can correlate pixels. A variance image
cannot encode those correlations. Re-run the full experiment in simulation
when the center, calibration, background, polarization purity, laser
intensity, total normalization or energy axis is estimated or fluctuates.
Statistical bars exclude these systematic effects and reconstruction bias.

## Reproduction

From the repository root, use Python 3.14 for the measured environment.
Only plotting requires optional Matplotlib. Benchmarks use Unix peak RSS.

```sh
uv sync --dev --locked
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python docs/manual/_shared/uncertainty.py
uv run python benchmarks/validate_uncertainty.py
(
  uv run python benchmarks/benchmark_uncertainty.py 11 1
  uv run python benchmarks/benchmark_uncertainty.py 201 1
  uv run python benchmarks/benchmark_uncertainty.py 201 4
  uv run python benchmarks/benchmark_uncertainty.py 1199 2
) | grep '^{' > build/uncertainty/timing.jsonl
uv run --with matplotlib==3.11.2 python benchmarks/plot_uncertainty.py
```

Generated NPZ tables, timing JSON lines and shell, radial, scaling and
benchmark PNGs live in ignored build/uncertainty. Each NPZ stores detector
means and variances, truth and fitted expectations, sampled means, SDs,
covariances, pulls, biases and MSE. Ratio fields include unmasked empirical
SDs and validity separately. The difference case has no ratio analysis.

## Measured validation

Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1, macOS arm64. Baseline 602 tests,
final 620 passed. The 9 by 9 impulse oracle applies the nominal transform
to each of 81 unit images. Tests compare weighted, masked fits, fractional
centers, boundary sampling and full adjoint dot products. Absolute and
relative tolerances are 2e−12 for float64 and 3e−5 for float32 to allow
different accumulation order and intermediate rounding. Sampling alone
uses absolute tolerance 2e−13 in double precision.

Each scenario restarts NumPy default_rng(3132) for 5,000 independent draws.
Scenarios can share random streams. Projection uses build_calc_projection
on 21 by 21 pixels, a unit-peak Gaussian at 6 px with FWHM 2 px, step 0.1 px
along the line of sight and exponent cutoff 10. Angular multipliers in
degree order 0 through 4 are (1,0.22,0.35,−0.16,0.10), whose anisotropic
absolute sum is below one. Even sets odd terms to zero, isotropic drops
all anisotropy, and difference subtracts independent opposite odd signs.
Gaussian uses variance 50 + row-major pixel index. Default amplitude 1000,
24 polar angles, radial spacing 2 px, origin (10,10), rmax 10, rcond 0.
Cartesian uses (10.25,9.7) and rmax 9. Truncation uses rcond 0.15.
All realizations use ordinary inversion. Predictions use known variances.

| Scenario | H0 SD at 6 px | MC SD | 5%, median, 95% of analytical/MC minus one (%) |
| --- | ---: | ---: | --- |
| Isotropic | 1.83521 | 1.80327 | −1.09, 0.04, 1.44 |
| Even | 1.78588 | 1.77175 | −1.08, 0.37, 1.66 |
| Chiral | 1.78663 | 1.75306 | −1.53, −0.08, 1.97 |
| Difference | 2.52562 | 2.48771 | −1.95, 0.03, 1.93 |
| Gaussian | 0.39784 | 0.39681 | −1.53, 0.06, 1.45 |
| Amplitude 0.1 | 0.01787 | 0.01791 | −1.51, −0.08, 2.02 |
| Amplitude 10 | 0.17866 | 0.17943 | −1.65, 0.06, 1.28 |
| Amplitude 100000 | 17.86634 | 17.50616 | −1.46, 0.14, 2.07 |
| Cartesian | 1.80986 | 1.78975 | −1.50, −0.08, 1.02 |
| Truncated | 1.57637 | 1.57269 | −1.30, 0.11, 0.88 |

The Gaussian relative SE of a sample SD is about 1%. For each of 545
harmonics the script standardizes the mean squared fluctuation about the
known estimator expectation using its empirical fourth moment. The
five-SE screen allows for multiple comparisons (normal approximation,
union bound about 0.00032, no independence between bins required).
Maximum observed absolute statistic 2.980. This is a diagnostic for finite
samples. Chiral peak H0 pulls had mean −0.0165, SD 0.9812 and 95.46%
inside ±1.96 around the estimator expectation. Peak C13 was −1.753 versus
−1.638 empirical. Maximum absolute covariance discrepancy divided by the
product of predicted SDs across all cases was 0.0645.

At the chiral peak beta SDs were (0.002852,0.004031,0.004571,0.005427)
versus (0.002860,0.004055,0.004585,0.005489). PECD SD was 0.006406 versus
0.006401. Removing harmonic cross terms gave 0.006257 and freezing H0
gave 0.006466. Under truncation these four values were 0.003153,
0.003210, 0.003514 and 0.003261. The diagonal approximation changed
direction. At amplitude 0.1 and radius 8 px, 18.72% of denominators
crossed or reached zero relative to their expected sign. The unscreened
delta SD 3.901 missed the empirical 188.64. No realizations were removed.

For amplitudes 10, 1000, 100000 the peak H0 sample means were
9.9815, 998.132, 99816.08. Mean b1 was 0.21969, 0.22005, 0.22002 and
PECD sample SD 0.06455, 0.006401, 0.0006557. These follow the expected
linear mean, square-root harmonic SD and inverse square-root ratio SD
scalings. For 100 extra plug-in frames per level the mean and sample SD
of predicted H0 SD divided by true-model SD were 0.9889 ± 0.0817 at
amplitude 0.1 and 1.00001 ± 0.00092 at 1000. The plug-in variance is
linear in counts. Its square root need not be unbiased.

At 6 px raising rcond from 0 to 0.15 moved H0 bias from −1.838 to
−70.678 while decreasing variance from 3.192 to 2.485. MSE against
physical truth, bias squared plus variance, rose from 6.572 to 4997.885
(empirical 6.562 and 4998.191).

## Timing and memory

The following timings predate the optimization. See the
[default-grid benchmark](uncertainty-performance.md) for the current
implementation, two-stage batching and comparison on identical SVD factors.

Single wall-clock observations in seconds, separate process per row.
RSS covers the entire process including model preparation and MC.
Each polar model uses degrees 0 through 4, 32 angles, projection step
0.5 px and radial step equal to FWHM (2, 5, 29 px for the three sizes).
The uniform input is 100 counts per pixel. Analytical times include
nominal inversion. Repeat reuses the same model and image. MC100 includes
100 Poisson draws with seed 123, nominal fits and a sample SD.
All runs skip the slice. Some runs overlapped other validation work.

| Side px | Block | Prepare + SVD | Nominal | Analytical | Repeat | MC100 | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 1 | 0.0511 | 0.000734 | 0.00206 | 0.00191 | 0.0296 | 63.56 |
| 201 | 1 | 1.013 | 0.00249 | 0.501 | 0.515 | 0.500 | 95.98 |
| 201 | 4 | 1.021 | 0.00381 | 0.453 | 0.456 | 0.443 | 100.23 |
| 1199 | 2 | 15.519 | 0.06036 | 124.387 | 110.310 | 15.322 | 1006.45 |

The large case evaluated all 3,000 harmonic entries. Its 10 simultaneous
detector sensitivities alone require about 110 MiB. A dense T would
require 34.50 GB. The medium case shows the measured block tradeoff.
The large test uses a coarse basis to control SVD cost. It does not
measure default angular or radial resolution. MC100 has approximately
7.1% relative SD sampling error under Gaussian noise.

## Change inventory

- src/pypbasex/model.py, solver.py, result.py and uncertainty.py implement
  the API, shared cutoff and detector adjoint.
- tests/test_uncertainty.py covers impulses, statistics and model reuse.
- benchmarks/validate_uncertainty.py, benchmark_uncertainty.py and
  plot_uncertainty.py produce the numerical and graphical artifacts.
- docs/manual/{en,zh,ja}/{api-model,api-result,references}.rst and
  docs/manual/_shared/uncertainty.py document usage alongside this report.

The Gaussian and difference trials in `benchmarks/validate_uncertainty.py`
exercise the internal linear operator through `_transform`. Their supplied
variance maps are test inputs only. The public API accepts booleans.
