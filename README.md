# pypBasex

[![PyPI version](https://img.shields.io/pypi/v/pypbasex)](https://pypi.org/project/pypbasex/)
[![Python versions](https://img.shields.io/pypi/pyversions/pypbasex)](https://pypi.org/project/pypbasex/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/xiaoyuleiba/pypBasex/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25195082.svg)](https://doi.org/10.5281/zenodo.25195082)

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

## User manual

[English](docs/manual/en/index.rst) · [简体中文](docs/manual/zh/index.rst) ·
[日本語](docs/manual/ja/index.rst) · [Build instructions](docs/manual/README.md)

Each edition follows a VMI image through sampling, fitting, and reconstruction,
with a numerical walkthrough and reproducible ordinary VMI and PECD examples.

## Quick Start

```python
import numpy as np
import pypbasex

# Prepare a projected basis once
basis = pypbasex.PBasexBasis(
    image_shape=(1000, 1000),
    legendre_orders=[0, 1, 2, 3, 4, 5, 6],
    sampling="polar",
).prepare(n_jobs=-1, progress="auto")

# Save the basis for later reuse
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

## Persistence and Integrity

Saved basis and model artifacts are published atomically and checked for format
version and SHA-256 content integrity on load, raising explicit errors if files
are corrupted or incompatible. Unrelated entries in the artifact directory (such
as OS metadata files) are ignored, and all loaded arrays are read-only.

`PBasex.save()` defaults to `compression="uncompressed"` (memory-mappable
`.npy` SVD factors); `compression="compressed"` (`.npz`) is also supported when
smaller on-disk artifacts are preferred.

## Parallel Execution

Joblib is installed as a runtime dependency alongside NumPy and SciPy.

* Pass `n_jobs > 1` to `PBasexBasis.prepare()` for parallel projected-basis
  generation through a global queue of cost-balanced center-column tasks
  spanning all requested Legendre orders.
* Pass `n_jobs > 1` to `PBasex.project()` for coordinate-block process
  parallelism in direct full-detector forward projection.

`n_jobs=None` and `n_jobs=1` run serially. Negative values follow Joblib
semantics, so `n_jobs=-1` uses all available CPUs. The Cartesian
integer-reflection fast path may stay serial because it only copies indexed
values.

## Progress Reporting

`prepare()`, `factorize()`, `transform()`, and `project()` default to
`progress="auto"`. They update a single plain-text status line in interactive
terminals and Jupyter notebooks, and stay silent when output is redirected.
Pass `progress=True` to force output or `progress=False` to disable it.
Progress reporting uses only the Python standard library.

```python
basis.prepare(progress="auto")
model = basis.factorize(progress="auto")
result = model.transform(image, reconstruct=True, progress="auto")
```

Preparation reports completed projected columns; factorization reports elapsed
time with `remaining time cannot be estimated` because the SVD runs as one
blocking operation; transform reports determinate progress through forward
projection evaluation and optional inverse-slice reconstruction.

## Numerical and Resource Limits

`PBasexBasis` defaults to `radial_step=2`. For the default Legendre orders
`[0, 2]`, let `n_r = rmax + 1` and let `n_k` be the number of radial centers.
Each nonzero polar radius supplies at most two projected angular modes, while
the `r = 0` rows describe a single detector coordinate. With explicit
`radial_step=1`, `n_k = n_r`, so the design matrix has `2 * n_r` columns but
rank at most `2 * n_r - 1`; in that case the solver returns the numerical-rank
minimum-norm solution. Other order sets can span a different number of
projected angular modes. Use the Cartesian backend or a coarser `radial_step`
when individually identifiable coefficients are required.

For polar construction, let `n_l` be the number of Legendre orders. The dense
design matrix has `m = n_theta * n_r` rows and `n = n_l * n_k` columns. One
matrix occupies `m * n * dtype.itemsize` bytes, and factorization materializes
several arrays of that scale in addition to SVD workspace. Reuse `PBasex`, and
reduce `rmax`, `n_theta`, the number of Legendre orders, or the computation
`dtype` when budgeting memory. Requested Cartesian reconstruction evaluates
basis functions in bounded pixel blocks rather than materializing the full
`(n_centers, N * N)` radial array, where `N` is the square image side length.

## Repository Layout

* `src/pypbasex/`: Python package source
* `tests/`: pytest test suite
* `benchmarks/`: performance and lifecycle benchmarks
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
  version   = {v1.0.0},
  doi       = {10.5281/zenodo.25195083},
  url       = {https://doi.org/10.5281/zenodo.25195083}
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
