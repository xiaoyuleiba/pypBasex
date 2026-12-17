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

`pypBasex` requires Python 3.10 or newer.

```bash
pip install pypbasex
```

or, with `uv`:

```bash
uv add pypbasex
```

## User Manual

Online documentation (English, 简体中文, 日本語 — HTML and downloadable PDF):
[https://pypbasex.readthedocs.io/](https://pypbasex.readthedocs.io/)

Each edition follows a VMI image through sampling, fitting, and reconstruction,
with a numerical walkthrough, reproducible ordinary VMI and PECD examples, and
the full API reference.

## Quick Start

```python
from pathlib import Path

import numpy as np
import pypbasex

# Prepare a projected basis once
basis = pypbasex.PBasexBasis(
    image_shape=(1000, 1000),
    legendre_orders=[0, 1, 2, 3, 4, 5, 6],
    sampling="polar",
).prepare(n_jobs=-1, progress="auto")

# Save the basis for later reuse
Path("artifacts").mkdir(exist_ok=True)
basis.save("artifacts/vmi_1000_polar_basis")

# Factorize — create one or more independent models from the same basis
model = basis.factorize(
    legendre_orders=[0, 2, 4, 6],
    radial_center_range=(0.0, 300.0),
    fit_radius=(20.0, 300.0),
    progress="auto",
)

# Save the factorized model
model.save("artifacts/vmi_1000_model")

# Transform a detector image
image = np.zeros((1000, 1000), dtype=np.float64)  # replace with your detector image
result = model.transform(
    image,
    reconstruct=True,
    progress="auto",
)

fitted_input = result.fitted_input
sliced = result.sliced
calc_projection = model.project(result, n_jobs=4, progress="auto")

# Load saved artifacts later
basis = pypbasex.PBasexBasis.load("artifacts/vmi_1000_polar_basis")
model = pypbasex.PBasex.load("artifacts/vmi_1000_model")
```

## Key Features

* **Atomic persistence and integrity**: `save()` publishes basis and model
  artifacts atomically. `load()` verifies the format version and SHA-256
  digests, ignores unrelated directory entries, and exposes loaded arrays
  as read-only.
  `PBasex.save()` supports both memory-mappable `compression="uncompressed"`
  (`.npy`, default) and `compression="compressed"` (`.npz`).
* **Parallel execution**: `PBasexBasis.prepare()` and `PBasex.project()` accept
  Joblib `n_jobs` (`1` or `None` for serial execution, `-1` for all available
  CPUs) for multi-process projected-basis generation and full-detector forward
  projection.
* **Zero-dependency progress reporting**: `prepare()`, `factorize()`,
  `transform()`, and `project()` default to `progress="auto"`, updating a
  single status line in interactive terminals and Jupyter notebooks while
  staying silent when output is redirected (`True` or `False` overrides).
* **Numerical stability and bounded memory**: minimum-norm numerical-rank SVD
  inversion with configurable `rcond` and `dtype`, sparse CSR basis storage,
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
  version   = {v1.0.2},
  doi       = {10.5281/zenodo.25324660},
  url       = {https://doi.org/10.5281/zenodo.25324660}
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
