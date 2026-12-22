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
  and supports on-demand full-detector forward projection via `project()`.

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
```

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

## Pixel uncertainty and integrated yields

For the independent event counts above, propagate the observed counts as
pixel variances. Integrate the yield over radii 4 through 8 px using the
order-zero row of `harmonics`. The variance of this sum includes correlations
between radii that share detector pixels.

```python
result = model.transform(counts, variance="poisson", reconstruct=False)
u = result.uncertainty
a = np.zeros_like(result.harmonics)
a[0, 4:9] = 4 * np.pi * result.radii[4:9] ** 2
yield_sum = result.intensity[4:9].sum()
yield_sd = np.sqrt(u.linear_variance(a))
print(f"Yield = {yield_sum:.1f}, SD = {yield_sd:.1f}")
```

For independent Poisson exposures `on` and `off` with a fixed exposure ratio
`a_scale`, pass `image = on - a_scale * off` and
`variance = on + a_scale**2 * off`. Poisson mode uses pixel values directly
and cannot infer preprocessing. For ratio estimates, `u.beta_snr` reports
the order-zero signal-to-noise ratio by radius so you can select an analysis
threshold. First-order ratio standard deviations can be too small at low
signal-to-noise ratios.

The worked example covers background subtraction, detector gradients, and
normalized combinations in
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
  propagates independent pixel variances (or raw counts via `"poisson"`)
  through the fixed linear inversion into `PBasexResult.uncertainty`, exposing
  same-radius covariances, `beta_snr`, `normalized_combination()`, and exact
  cross-radius linear variances via detector-space adjoints.
* **Precision**: computation and saved bases and models require `float64`.
  Regenerate older `float32` artifacts from the original configuration.
  Input images may still use other real numeric dtypes and are converted to
  `float64`.
* **Polar acceleration**: `prepare(acceleration=True)` is the default.
  For at least 16 angles and orders 0 through 4, multiple orders share
  radial moments and single-order parallel jobs use adaptive blocks.
  Use `acceleration=False` on a fresh basis for standard per-order evaluation.
  Other configurations use the standard path. Rounding may differ.
* **Parallel execution**: `PBasexBasis.prepare()` and `PBasex.project()` accept
  Joblib `n_jobs` (`1` or `None` for serial execution, `-1` for all available
  CPUs) for multi-process projected-basis generation and full-detector forward
  projection.
* **Zero-dependency progress reporting**: `prepare()`, `factorize()`,
  `transform()`, and `project()` default to `progress="auto"`, updating a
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
  version   = {v2.0.1},
  doi       = {10.5281/zenodo.25533498},
  url       = {https://doi.org/10.5281/zenodo.25533498}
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
