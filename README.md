# pypBasex

[![PyPI version](https://img.shields.io/pypi/v/pypbasex?label=PyPI)](https://pypi.org/project/pypbasex/)
[![Python versions](https://img.shields.io/pypi/pyversions/pypbasex)](https://pypi.org/project/pypbasex/)
[![Documentation](https://img.shields.io/readthedocs/pypbasex)](https://pypbasex.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/xiaoyuleiba/pypBasex/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25195082-blue)](https://doi.org/10.5281/zenodo.25195082)

`pypBasex` is a Python implementation of the pBasex charged-particle image
inversion method introduced by García, Nahon, and Powis (2004),
DOI [`10.1063/1.1807578`](https://doi.org/10.1063/1.1807578).

It provides an explicit two-stage workflow separating basis preparation from
factorization and image inversion:

* **`PBasexBasis`** validates detector geometry and basis parameters, computes
  sparse CSR projected Gaussian-radial / Legendre-angular basis matrices (with
  polar or right-half Cartesian sampling), and saves/loads reusable basis
  artifacts.
* **`PBasex`** is an immutable, weighted economy-SVD model created via
  `PBasexBasis.factorize()` (including Legendre-order and radial subsets) or
  loaded from disk. It transforms detector images into `PBasexResult` objects
  and supports on-demand full-detector forward projection via `project_cartesian()`.

## Installation

`pypBasex` requires Python 3.10 or newer, with NumPy 2.0+, SciPy 1.13+, and
joblib 1.4+.

```bash
pip install pypbasex
```

or, with `uv`:

```bash
uv add pypbasex
```

## User Manual

HTML and downloadable PDF manuals in English, 简体中文, and 日本語 are available at
[https://pypbasex.readthedocs.io/](https://pypbasex.readthedocs.io/)

Each edition follows a VMI image through sampling, fitting, and reconstruction,
with a numerical walkthrough, reproducible ordinary VMI and PECD examples, and
the full API reference.

## Choosing a workflow

Existing 2.0.1 `float64` models and bases load directly.

| Task | API |
|---|---|
| Full inversion | `model.transform(image)` |
| Repeated polar fits | `basis.prepare(compressed=True)` before factorization |
| Spectra without slices | `model.transform(image, output="spectra", reconstruct=False)` |
| Independent raw counts | `model.transform(image, variance=True)` |
| Repeated Poisson fits | Set `variance_cache_bytes` per call, release with `model.clear_variance_cache()` |
| Signed data with external noise | `result.adjoint(weights)` with the model alive |
| Detector projection | `model.project_cartesian(result)` or `use_fitting=True` for polar previews |
| Direct integration at fractional Cartesian reflections | `model.project(result)` |
| Calibrated energy | `tools.energy_spectrum(result, k)` |
| Single or paired helicities | `tools.pecd.lpecd(result)` or `tools.pecd.paired_process(left, right)` |

* [3.0.0 timings, accuracy and memory](https://github.com/xiaoyuleiba/pypBasex/blob/main/docs/research/3.0-performance.md)
* [Energy and unequal-exposure PECD example](https://github.com/xiaoyuleiba/pypBasex/blob/main/docs/manual/examples/spectra.py)
* [QR accuracy, memory budgets and timings](https://github.com/xiaoyuleiba/pypBasex/blob/main/docs/research/polar-qr-benchmark.md)
* [Independent Poisson trials for PECD](https://github.com/xiaoyuleiba/pypBasex/blob/main/docs/research/pecd-uncertainty.md)
* [Equation checks against García, Nahon and Powis (2004)](https://github.com/xiaoyuleiba/pypBasex/blob/main/docs/research/paper-equivalence.md)

## Quick Start

```python
import numpy as np
from pypbasex import PBasexBasis

# Synthetic counts on a 41 by 41 detector centered at (row, column) = (20, 20).
row, col = np.indices((41, 41))
r2 = (row - 20) ** 2 + (col - 20) ** 2
counts = np.random.default_rng(3132).poisson(2000 * np.exp(-r2 / 72))

basis = PBasexBasis(
    counts.shape, legendre_orders=[0, 2, 4], sampling="polar"
).prepare()
model = basis.factorize(legendre_orders=[0, 2])
result = model.transform(counts)

print(result.harmonics.shape)  # (2, 21) for orders 0, 2 and radii 0 through 20
radial_yield = result.intensity
central_slice = result.sliced
fitted_detector = model.project_cartesian(result)
preview = model.project_cartesian(result, use_fitting=True, n_jobs=2)
```

For polar models, the default computes the VMI image from the fitted
coefficients. The preview uses cubic interpolation of the angular coefficients
of `result.fitted_input` between integer radii. Cartesian models always reuse
their fitted half-image, interpolating fractional reflections linearly.
Both modes return the full detector shape, with zeros outside `rmax`.

Reuse the model for images with the same geometry and fit settings. To
save and reload the basis and model, choose fresh destination directories.
Both `save()` and `load()` accept strings and `pathlib.Path` objects.

```python
from pathlib import Path

from pypbasex import PBasex

basis.save("vmi-basis")
model.save("vmi-model")
basis = PBasexBasis.load(Path("vmi-basis"))
model = PBasex.load(Path("vmi-model"))
```

## Kinetic energy spectrum

For a fit including Legendre order zero, use a positive calibration coefficient
in eV/px². The spectrum retains the original samples at energies `k * r**2`.

```python
from pypbasex import tools

result = model.transform(counts, variance=True)
es = tools.energy_spectrum(result, k=1e-4, variance=True)
energy_eV, yield_per_eV, sd_per_eV = es.pKE, es.spectrum, es.std
```

By default, `energy_spectrum()` returns only `pKE` and `spectrum`.
Requesting `variance=True` raises `ValueError` if the fit lacks uncertainty.
The standard deviation assumes an exact calibration coefficient.

Omit `normalization` or pass `None` to keep the original density. Use
`normalization="minmax"` to map the minimum to 0 and maximum to 1, or
`normalization="area"` for a unit trapezoidal integral over `pKE`.
Both modes divide `std` by the absolute value of the normalization divisor,
treating the normalization parameters as fixed. This excludes noise in the
estimated minimum, range or integral and their covariance with each bin.
A minmax peak can have nonzero reported SD. Paired PECD propagates exposure
total fluctuations separately.

## Paired PECD measurements

Use one model and the same `rcond` for both exposures. Include order zero.
Both results must have identical `legendre_orders`, even when selecting a subset
for LPECD. Gaps are allowed.
Each transform retains a read-only copy of the detector image in `original`.

```python
from pypbasex import tools

model = PBasexBasis(counts.shape, legendre_orders=[0, 1, 2, 3]).prepare(
    compressed=True
).factorize()
rng = np.random.default_rng(42)
mu = 2000 * np.exp(-r2 / 72)
asymmetry = 0.1 * (20 - row) / 20
lcp_counts = rng.poisson(mu * (1 + asymmetry))
rcp_counts = rng.poisson(0.5 * mu * (1 - asymmetry))
left = model.transform(lcp_counts, variance=True)
right = model.transform(rcp_counts, variance=True)
pair = tools.pecd.paired_process(left, right, variance=True)
lpecd, lpecd_std, orders = pair.lpecd_result
for degree, beta, sd in zip(pair.odd_orders, pair.odd_beta, pair.odd_beta_std):
    print(degree, beta, sd)
```

`even_orders` labels the even harmonic rows. `even_beta_orders` excludes zero.
`odd_orders` labels both odd harmonics and odd beta. Each standard deviation
array follows the same row order as its corresponding values.

`pair.lpecd_result` is an `LPECDResult`. Unpack it as above or read
`pair.lpecd_result.lpecd` and `pair.lpecd_result.lpecd_std`. The latter defaults to `None`.
For both APIs, `calc_order` on the result is a read-only integer array of the
degrees used, in the requested order. By default it lists every fitted odd
degree in fit order. For fits including orders 1 and 3, select these two with

```python
pair = tools.pecd.paired_process(left, right, variance=True, calc_order=[1, 3])
values, sd, orders = pair.lpecd_result
```

`calc_order` follows the selection rules of `tools.pecd.lpecd` below.
Only the weighted sum and its propagated standard deviation use the selected
rows and covariance submatrix. All other fields retain the full fit.

By default, `lpecd` combines fitted odd beta rows at each radius with weights
`2, -1/2, 1/4, -5/32, ...` for degrees `1, 3, 5, 7, ...`.
`lpecd_std` includes the covariance between degrees when propagation is enabled.
Both arrays are dimensionless and have shape `(rmax + 1,)`.

`lcp_total` and `rcp_total` store the full detector sums. The corresponding
`lcp_normalized` and `rcp_normalized` images each sum to one. The tool inverts
their half-sum and half-difference (LCP minus RCP), then divides the odd
difference harmonics by the average isotropic harmonic. Standard deviations
include fluctuations of both totals and assume independent exposures.

### Select odd orders for LPECD

Omit `calc_order` or pass `None` to include all fitted odd orders, including
when the fit skips degrees. For a fit containing orders 0, 1 and 3, you can
also select degrees 1 and 3 in either order.

```python
full = tools.pecd.lpecd(left)
single = tools.pecd.lpecd(left, [1, 3])
values, sd, orders = tools.pecd.lpecd(left, [3, 1], variance=True)
```

Only a `PBasexResult` is accepted. Passing a `PECDResult` raises `TypeError`.
To select a subset, supply a nonempty list or 1D NumPy integer array of
distinct fitted odd orders. Each weight is evaluated independently. The returned
named tuple contains `(lpecd, lpecd_std, calc_order)`. The SD defaults to `None`.
Requesting propagation without input uncertainty raises `ValueError`.

## Pixel uncertainty and integrated yields

For the independent event counts above, propagate the observed counts as
pixel variances. Integrate the yield over radii 4 through 8 px using the
order-zero row of `harmonics`. The variance of this sum includes correlations
between radii that share detector pixels.

```python
result = model.transform(counts, variance=True, reconstruct=False)
u = result.uncertainty
a = np.zeros_like(result.harmonics)
a[0, 4:9] = 4 * np.pi * result.radii[4:9] ** 2
yield_sum = result.intensity[4:9].sum()
yield_sd = np.sqrt(u.linear_variance(a))
print(f"Yield = {yield_sum:.1f}, SD = {yield_sd:.1f}")
```

`variance` accepts only booleans. Use `True` for independent raw counts and
`False` (the default) to skip propagation. For ratio estimates, `u.beta_snr` reports
the order-zero signal-to-noise ratio by radius so you can select an analysis
threshold. First-order ratio standard deviations can be too small at low
signal-to-noise ratios.

The worked examples cover integrated radial bands, background subtraction,
detector gradients, and normalized combinations in
[English](https://pypbasex.readthedocs.io/en/stable/uncertainty.html),
[简体中文](https://pypbasex.readthedocs.io/zh-cn/stable/uncertainty.html), and
[日本語](https://pypbasex.readthedocs.io/ja/stable/uncertainty.html).

## Key Features

* **Atomic persistence and integrity**: `save()` publishes basis and model
  artifacts atomically. `load()` verifies the format version and SHA-256
  digests, ignores unrelated directory entries, and exposes loaded arrays
  as read-only.
  `PBasex.save()` supports both memory-mappable `compression="uncompressed"`
  (`.npy`, default) and `compression="compressed"` (`.npz`).
* **Analytical uncertainty propagation**: `PBasex.transform(variance=...)`
  propagates independent Poisson noise from raw counts
  through the fixed linear inversion into `PBasexResult.uncertainty`, exposing
  same-radius covariances, `beta_snr`, `normalized_combination()`, and exact
  cross-radius linear variances via detector-space adjoints.
  For signed data, keep the model alive and use `result.adjoint(weights)`
  with `variance=False` to propagate external pixel variances. See the
  [background subtraction example](https://github.com/xiaoyuleiba/pypBasex/blob/main/docs/manual/examples/background.py).
* **Precision**: computation and saved bases and models require `float64`.
  Regenerate older `float32` artifacts from the original configuration.
  Input images may still use other real numeric dtypes and are converted to
  `float64`.
* **Polar acceleration and angular QR compression**: `prepare(acceleration=True)`
  is the default, sharing shifted radial moments for polar grids with at least
  16 angles and orders 0 through 4. Opt in to `prepare(compressed=True)` on
  first preparation to orthonormalize the angular basis via thin QR and shrink
  SVD factorization and memory usage while preserving the minimum-norm solution.
* **Kinetic energy and PECD tools**: `pypbasex.tools.energy_spectrum()` converts
  calibrated radial yields to counts per eV with optional normalization, while
  `pypbasex.tools.pecd.lpecd()` and `paired_process()` compute single- and
  paired-exposure PECD observables with full covariance propagation.
* **Parallel execution**: `PBasexBasis.prepare()` and `PBasex.project_cartesian()` accept
  Joblib `n_jobs` (`1` or `None` for serial execution, `-1` for all available
  CPUs). Basis preparation and direct projection use processes. Interpolation
  uses threads. Exact Cartesian reflection is a copy.
* **Zero-dependency progress reporting**: `prepare()`, `factorize()`,
  `transform()`, and `project_cartesian()` default to `progress="auto"`, updating a
  single status line in interactive terminals and Jupyter notebooks while
  staying silent when output is redirected (`True` or `False` overrides).
* **Numerical stability and bounded memory**: minimum-norm numerical-rank SVD
  inversion with configurable `rcond` in `float64`, sparse CSR basis storage,
  and blockwise Cartesian slice reconstruction. See the
  [User Manual](https://pypbasex.readthedocs.io/) for detector geometry, rank
  identifiability (such as `radial_step=1` under polar sampling), and memory
  budgeting.

## Repository Layout

* `src/pypbasex/`: Python package source
* `tests/`: pytest test suite
* `benchmarks/`: performance and lifecycle benchmarks
* `docs/manual/`: trilingual Sphinx user manual and reproducible examples
* `docs/research/`: technical notes on pBasex representations, resampling, and projection methods

## Development

```bash
uv sync --dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```

## Citation and Archiving

Every GitHub release of `pypBasex` is archived on Zenodo, which assigns a DOI
to each version and a concept DOI that always resolves to the latest version:

* All versions (concept DOI):
  [10.5281/zenodo.25195082](https://doi.org/10.5281/zenodo.25195082)
* v3.0.0: [10.5281/zenodo.25581821](https://doi.org/10.5281/zenodo.25581821)
* v2.0.1: [10.5281/zenodo.25533498](https://doi.org/10.5281/zenodo.25533498)
* v2.0.0: [10.5281/zenodo.25527673](https://doi.org/10.5281/zenodo.25527673)
* v1.0.2: [10.5281/zenodo.25324660](https://doi.org/10.5281/zenodo.25324660)
* v1.0.1: [10.5281/zenodo.25299603](https://doi.org/10.5281/zenodo.25299603)
* v1.0.0: [10.5281/zenodo.25195083](https://doi.org/10.5281/zenodo.25195083)

The DOI badge at the top of this page links to the latest archived release.
Citation metadata is provided in
[`CITATION.cff`](https://github.com/xiaoyuleiba/pypBasex/blob/main/CITATION.cff);
GitHub's "Cite this repository" button renders it in APA and BibTeX formats.

If you use `pypBasex` in published work, please cite both the archived software
version you used and the original pBasex method paper:

```bibtex
@software{pypbasex,
  author    = {xiaoyuleiba},
  title     = {pypBasex: A Python implementation of the pBasex image inversion method},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v3.0.0},
  doi       = {10.5281/zenodo.25581821},
  url       = {https://doi.org/10.5281/zenodo.25581821}
}
```

> G. A. García, L. Nahon, and I. Powis, "Two-dimensional charged particle image
> inversion using a polar basis function expansion," *Rev. Sci. Instrum.* **75**,
> 4989–4996 (2004). https://doi.org/10.1063/1.1807578

## License

`pypBasex` is released under the
[MIT License](https://github.com/xiaoyuleiba/pypBasex/blob/main/LICENSE). The
license applies to all files in this repository, including source code, tests,
benchmarks, and documentation. Third-party works are referenced by citation
only and are not redistributed here. Contributions submitted through pull
requests are accepted under the same MIT License.

## Disclaimer

`pypBasex` is research software provided free of charge and "as is", without
warranty of any kind. Numerical results depend on the input data, detector
geometry, basis configuration, and regularization choices, and may be inaccurate
or unsuitable for a particular purpose. Users are solely responsible for
validating all results before relying on them. The authors and copyright holders
accept no liability for any results obtained with this software or for any
consequences of its use; see the
[LICENSE](https://github.com/xiaoyuleiba/pypBasex/blob/main/LICENSE) for the
full terms.
