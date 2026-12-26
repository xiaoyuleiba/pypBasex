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
  projected Gaussian-radial / Legendre-angular basis matrices (with polar or
  right-half Cartesian sampling), and saves/loads reusable basis directories.
* **`PBasex`** is an immutable, weighted economy-SVD model created via
  `PBasexBasis.factorize()` (supporting Legendre-order and radial subsets) or
  loaded from disk. It transforms detector images into `PBasexResult` objects
  and evaluates full-detector or polar forward projections via `project()`.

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

Each edition covers detector coordinates and image preparation, the physical
projection and inverse model, analysis workflows, analytical uncertainty
propagation and exact numerical formulations, guided ordinary VMI, PECD,
kinetic-energy, and step-by-step matrix walkthrough examples, and the complete
API reference.

## Choosing a workflow

Existing 2.0.1 and 3.0.0 `float64` models and bases (native schemas 2 and 4)
load directly. Default polar QR artifacts (schemas 3 and 5) require 4.0.0 or
newer; pass `compressed=False` on first preparation to write native artifacts
readable by earlier releases.

| Task | API |
|---|---|
| Standard inversion | `model.transform(image)` |
| Polar angular QR acceleration | `basis.prepare()` (enabled automatically on supported polar grids) |
| Radial harmonics only | `model.transform(image).harmonics` |
| Independent Poisson uncertainty | `u = result.compute_uncertainty()` |
| Signed data with external variances | `result.adjoint(weights)` (with `model` alive) |
| Forward projection and preview | `model.project(result)` or `use_fitting=True` |
| Calibrated kinetic-energy spectrum | `tools.energy_spectrum(result, k)` |
| Single-exposure or paired PECD | `tools.pecd.lpecd(result)` or `tools.pecd.paired_process(left, right)` |

* [Energy and unequal-exposure PECD example](https://github.com/xiaoyuleiba/pypBasex/blob/main/docs/manual/examples/spectra.py)
* [Historical 3.0.0 timings, accuracy and memory baseline](https://github.com/xiaoyuleiba/pypBasex/blob/main/docs/research/3.0-performance.md)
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
fitted_detector = model.project(result)
fitted_polar = model.project(result, mode="polared")
preview = model.project(result, use_fitting=True)
```

`transform()` solves for the basis coefficients and evaluates radial profiles
and central slices on first access. When Legendre order 0 is fitted,
`beta_orders` matches `legendre_orders` with `beta[0]` fixed at 1; if order 0
is omitted, accessing `intensity`, `beta`, `beta_orders`, or their uncertainty
fields raises `ValueError` while `harmonics` and both central slices remain
available. Access result and report fields by attribute name, and unpack
individual arrays along axis 0 in fitted order (for example,
`h0, h2 = result.harmonics` for orders `[0, 2]`).

`model.project(result)` evaluates the forward projection on the Cartesian
detector grid (`mode="cartesian"`, default) or on a polar angle-by-radius grid
(`mode="polared"`, using 180 angles for Cartesian models). Direct basis
projection (`use_fitting=False`, default) is recommended for quantitative
residual checks; `use_fitting=True` resamples the native fit (radial cubic
splines from polar data, or bilinear interpolation from Cartesian data to polar
coordinates) for faster visual previews.

Reuse one factorized model across images sharing the same detector geometry and
fit settings. To save and reload bases or models, pass a fresh destination
directory (as a `str` or `pathlib.Path`):

```python
from pathlib import Path

from pypbasex import PBasex

basis.save("vmi-basis")
model.save("vmi-model")
basis = PBasexBasis.load(Path("vmi-basis"))
model = PBasex.load(Path("vmi-model"))
```

## Kinetic energy spectrum

For a fit including Legendre order 0 and a zero-offset quadratic calibration
`E = k * r**2` (`k` in eV/px²), `tools.energy_spectrum()` converts the radial
yield to counts per unit kinetic energy while preserving the integer radius
grid:

```python
from pypbasex import tools

result = model.transform(counts)
u = result.compute_uncertainty()
es = tools.energy_spectrum(result, k=1e-4, uncertainty=u)
energy_eV, yield_per_eV, sd_per_eV = es
```

Without `uncertainty`, `energy_spectrum()` returns `EnergySpectrum` (`pKE` and
`spectrum`); passing the uncertainty report from the same inversion returns
`EnergySpectrumWithStd` including pointwise `std` (treating `k` as exact).

Omit `normalization` (or pass `None`) for the unnormalized density, use
`normalization="minmax"` to map the range to `[0, 1]`, or use
`normalization="area"` for a unit trapezoidal integral over `pKE`. Both
normalization modes treat the shift and divisor as fixed constants and scale
`std` by the absolute divisor, excluding fluctuations of the estimated minimum,
range, or integral (so a minmax peak mapped to 1 can still carry a nonzero
standard deviation).

## Paired PECD measurements

Invert both circular-polarization exposures with the same active model,
identical `rcond`, and identical `legendre_orders` (including order 0; gaps in
fitted orders are allowed). Each result retains a read-only copy of its input
image in `original`:

```python
from pypbasex import tools

model = PBasexBasis(counts.shape, legendre_orders=[0, 1, 2, 3]).prepare().factorize()
rng = np.random.default_rng(42)
mu = 2000 * np.exp(-r2 / 72)
asymmetry = 0.1 * (20 - row) / 20
lcp_counts = rng.poisson(mu * (1 + asymmetry))
rcp_counts = rng.poisson(0.5 * mu * (1 - asymmetry))
left = model.transform(lcp_counts)
right = model.transform(rcp_counts)
reports = left.compute_uncertainty(), right.compute_uncertainty()
pair = tools.pecd.paired_process(left, right, uncertainty=reports)
lpecd, lpecd_std, orders = pair.lpecd_result
for degree, beta, sd in zip(pair.odd_orders, pair.odd_beta, pair.odd_beta_std):
    print(degree, beta, sd)
```

`even_orders` labels the even harmonic rows, `even_beta_orders` excludes order
0, and `odd_orders` labels both odd harmonics and odd anisotropy ratios; every
standard deviation array matches the row order of its corresponding values.

Passing `uncertainty=(left_u, right_u)` in `(LCP, RCP)` order returns
`PECDResultWithStd` (with `LPECDResultWithStd` in `pair.lpecd_result`,
`odd_beta_cov`, and derived reports in `pair.averaged_uncertainty` and
`pair.diff_uncertainty`), propagating both total-count fluctuations and
half-sum/half-difference cross-covariance for independent exposures. Omitting
`uncertainty` returns `PECDResult` (whose `lpecd_result` unpacks as
`values, orders`). To combine only a subset of fitted odd orders in LPECD while
retaining the full fit on all other fields, pass `calc_order`:

```python
pair = tools.pecd.paired_process(left, right, uncertainty=reports, calc_order=[1, 3])
values, sd, orders = pair.lpecd_result
```

By default, LPECD combines all fitted odd `beta` rows at each radius with
weights `2, -1/2, 1/4, -5/32, ...` for degrees `1, 3, 5, 7, ...`, including
cross-order covariances when uncertainty propagation is enabled. Internally,
`paired_process()` normalizes each exposure by its full-detector total
(`lcp_total`, `rcp_total`), inverts the half-sum and half-difference (LCP minus
RCP), and divides the odd difference harmonics by the average isotropic
harmonic.

### Selecting odd orders for single-exposure LPECD

For a single `PBasexResult`, `tools.pecd.lpecd()` includes all fitted odd
orders by default or any nonempty sequence of distinct fitted odd orders via
`calc_order` (passing a `PECDResult` raises `TypeError`):

```python
full = tools.pecd.lpecd(left)
single = tools.pecd.lpecd(left, [1, 3])
values, sd, orders = tools.pecd.lpecd(left, [3, 1], uncertainty=reports[0])
```

The returned named tuple is `(lpecd, calc_order)` by default or
`(lpecd, lpecd_std, calc_order)` when `uncertainty` is provided.

## Pixel uncertainty and integrated yields

For independent raw Poisson counts, `result.compute_uncertainty()` propagates
pixel variances into a separate `Uncertainty` report. Integrating yields across
a radial band (here radii 4 through 8 px) via `u.linear_variance()` accounts
for all cross-radius correlations introduced by shared detector pixels:

```python
result = model.transform(counts)
u = result.compute_uncertainty()
intensity_std = u.intensity_std
beta_std = u.beta_std
harmonics_std = u.harmonics_std
a = np.zeros_like(result.harmonics)
a[0, 4:9] = 4 * np.pi * result.radii[4:9] ** 2
yield_sum = result.intensity[4:9].sum()
yield_sd = np.sqrt(u.linear_variance(a))
print(f"Yield = {yield_sum:.1f}, SD = {yield_sd:.1f}")
```

Keep the parent `model` alive while computing the report. For anisotropy
ratios, `u.beta_snr` reports the order-0 signal-to-noise ratio at each radius
so you can apply an analysis-specific threshold, as first-order ratio standard
deviations can underestimate uncertainty at low SNR.

Worked examples covering integrated radial bands, background subtraction,
detector gradients, and normalized combinations are documented in the User
Manual in
[English](https://pypbasex.readthedocs.io/en/stable/uncertainty.html),
[简体中文](https://pypbasex.readthedocs.io/zh-cn/stable/uncertainty.html), and
[日本語](https://pypbasex.readthedocs.io/ja/stable/uncertainty.html).

## Key Features

* **Explicit persistence and validation**: `save()` writes basis and model
  directories cleanly without overwriting existing paths, and `load()` verifies
  format version and integrity while returning read-only arrays. `PBasex.save()`
  supports both `compression="uncompressed"` (`.npy`, default) and
  `compression="compressed"` (`.npz`).
* **Analytical uncertainty propagation**: `result.compute_uncertainty()`
  propagates independent Poisson noise from raw counts through the fixed linear
  inversion into a separate report with same-radius covariances, `beta_snr`,
  `normalized_combination()`, and exact cross-radius linear variances via
  detector-space adjoints. For signed or background-subtracted data, keep the
  model alive and use `result.adjoint(weights)` to propagate external pixel
  variances (see the
  [background subtraction example](https://github.com/xiaoyuleiba/pypBasex/blob/main/docs/manual/examples/background.py)).
* **Double-precision core**: Computation and saved artifacts use `float64`;
  input detector images of other real numeric dtypes are converted to `float64`
  automatically.
* **Exact polar acceleration and angular QR compression**: On polar grids with
  at least 16 angles and Legendre orders in 0 through 4, `prepare()` shares
  shifted radial moments (`acceleration=True`) and applies thin angular QR
  compression (`compressed="auto"`) by default, reducing SVD cost without
  changing the discrete least-squares solution. Saved polar bases and models
  retain the compressed QR representation; pass `compressed=False` for native
  sampling rows.
* **Kinetic energy and PECD tools**: `pypbasex.tools.energy_spectrum()` converts
  calibrated radial yields to counts per eV with optional normalization, while
  `pypbasex.tools.pecd.lpecd()` and `paired_process()` compute single- and
  paired-exposure PECD observables with full covariance propagation.
* **Parallel execution and progress reporting**: `PBasexBasis.prepare()` and
  `PBasex.project()` accept `n_jobs` (`1` or `None` for serial execution, `-1`
  for all available CPUs). All long-running methods default to
  `progress="auto"`, updating a single status line in interactive terminals and
  Jupyter notebooks while staying silent when redirected.
* **Static typing**: Ships a PEP 561 `py.typed` marker with typed public APIs
  and distinct return types for plain versus uncertainty-propagated results.
* **Numerical stability**: Minimum-norm truncated SVD inversion with
  configurable `rcond` in `float64`, sparse CSR basis storage, and blockwise
  slice reconstruction. See the
  [User Manual](https://pypbasex.readthedocs.io/) for detector geometry,
  uncertainty propagation, and exact numerical formulations.

## Repository Layout

* `src/pypbasex/`: Python package source
* `tests/`: pytest test suite
* `benchmarks/`: performance and lifecycle benchmarks
* `docs/manual/`: trilingual Sphinx user manual and worked examples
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
version you used and the original pBasex method paper. The 4.0.0 example
uses the concept DOI pending its version-specific archive.

```bibtex
@software{pypbasex,
  author    = {xiaoyuleiba},
  title     = {pypBasex: A Python implementation of the pBasex image inversion method},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v4.0.0},
  doi       = {10.5281/zenodo.25195082},
  url       = {https://doi.org/10.5281/zenodo.25195082}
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
