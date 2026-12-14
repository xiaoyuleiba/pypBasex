# pypBasex

[![PyPI version](https://img.shields.io/pypi/v/pypbasex.svg)](https://pypi.org/project/pypbasex/)
[![Python versions](https://img.shields.io/pypi/pyversions/pypbasex.svg)](https://pypi.org/project/pypbasex/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/xiaoyuleiba/pypBasex/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25195082.svg)](https://doi.org/10.5281/zenodo.25195082)

`pypBasex` is a research project for a Python implementation of the pBasex
charged-particle image inversion method described by García, Nahon, and Powis
(2004), DOI [`10.1063/1.1807578`](https://doi.org/10.1063/1.1807578).

The package currently implements `PBasexBasis` (configuration, sparse CSR projected
basis preparation, explicit persistence) and `PBasex` (factorized model for image
transform, explicit persistence), along with validated detector geometry, Gaussian
radial and Legendre angular bases, fixed-step line-of-sight projection, polar and
right-half Cartesian sampling, weighted economy-SVD inversion, radial result
construction, and subset factorization. Process-wide caches and one-shot convenience
functions have been superseded by the explicit basis-model lifecycle.

Basis artifacts use schema version 2; model artifacts use schema version 3.
Persistence uses atomic publication, canonical JSON (no NaN/Inf), SHA-256
content digests, safe relative paths, and exact expected-file-set
validation.  All published arrays are frozen read-only.  The default model
compression is `"uncompressed"` (memory-mappable `.npy`); `"compressed"`
(`.npz`) is available but not yet the default pending a benchmark report
satisfying the documented thresholds.

## Installation

pypBasex requires Python 3.10 or newer.

```bash
pip install pypbasex
```

or, with uv:

```bash
uv add pypbasex
```

## Runtime Dependencies and Parallel Execution

Joblib is installed as a normal runtime dependency alongside NumPy and SciPy.
Pass `n_jobs > 1` to `PBasexBasis.prepare()` for parallel projected-basis
generation through one global queue of disjoint center-column tasks spanning all
requested Legendre orders.
Pass `n_jobs > 1` to `PBasex.project()` for coordinate-block process parallelism
in direct full-detector projection.

`n_jobs=None` and `n_jobs=1` use the serial path. Negative values follow Joblib
worker-count semantics, so `n_jobs=-1` requests all available CPUs. The
Cartesian integer-reflection fast path may remain serial because it only copies
indexed values.

## Progress Reporting

`prepare()`, `factorize()`, and `transform()` default to `progress="auto"`. They
update one plain-text status line in Jupyter and interactive terminals and remain
silent when output is redirected. Pass `progress=True` to force output or
`progress=False` to disable it. Progress reporting uses the Python standard
library and does not require a notebook widget package.

```python
basis.prepare(progress="auto")
model = basis.factorize(progress="auto")
result = model.transform(image, reconstruct=True, progress="auto")
```

Preparation reports completed projected columns; factorization reports elapsed
time with `remaining time cannot be estimated` because the SVD runs as one
blocking operation; transform reports determinate progress through forward
projection evaluation and optional inverse-slice reconstruction.

## Known Bounded Deferrals

* **PyAbel adapter (`src/pypbasex/pyabel.py`)**: The core design
  specifies a PyAbel adapter and `PYPBASEX_C_REFERENCE_DIR` external
  regression hook.  These are deferred pending availability of the
  required external reference data and a locked PyAbel version
  compatibility target.  Tests will skip when the optional
  dependencies are absent.
* **Compressed model default**: Compressed SVD factors (`.npz`) are
  supported but not the default (`"uncompressed"`).  A committed
  canonical benchmark report satisfying the release-rule thresholds
  in `docs/superpowers/specs/2026-07-23-explicit-basis-model-lifecycle-design.md`
  must be produced before changing the default.  A smoke benchmark
  (`--smoke`) is available for CI but its results are non-authoritative.
* **Canonical benchmark**: Has NOT been run.  The smoke path is
  CI-tested via `tests/test_benchmark.py`.  Pass `--run-large` to
  execute the full multi-GiB benchmark.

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

# Factorize — create one or more independent models
model = basis.factorize(
    legendre_orders=[0, 2, 4, 6],
    radial_center_range=(0.0, 300.0),
    fit_radius=(20.0, 300.0),
    progress="auto",
)

# Save the model
model.save("artifacts/vmi_1000_model")

# Transform an image
image: np.ndarray  # your (1000, 1000) detector image
result = model.transform(
    image,
    reconstruct=True,
    progress="auto",
)

fitted_input = result.fitted_input
sliced = result.sliced
calc_projection = model.project(result, n_jobs=4, progress="auto")

# Load saved artifacts
basis = pypbasex.PBasexBasis.load("artifacts/vmi_1000_polar_basis")
model = pypbasex.PBasex.load("artifacts/vmi_1000_model")
```

## Numerical and resource limits

The public transform defaults to `radial_step=2`. For the default Legendre orders
`[0, 2]`, let \(n_r=r_{\max}+1\) and let \(n_k\) be the number of radial centers.
Each nonzero polar radius supplies at most two projected angular modes, while the
\(r=0\) rows describe one detector coordinate. With explicit `radial_step=1`,
\(n_k=n_r\), so the design has \(2n_r\) columns but rank at most \(2n_r-1\).
That configuration returns the numerical-rank minimum-norm solution. Other order
sets can span a different number of projected angular modes. Use the Cartesian
backend or a coarser radial step when individually identifiable coefficients are
required.

For polar construction, let \(n_l\) be the number of Legendre orders. The dense
design matrix has \(m=n_\theta n_r\) rows and \(n=n_l n_k\) columns. One matrix occupies
`m * n * dtype.itemsize` bytes, and construction materializes several arrays of
that scale in addition to SVD workspace. Reuse `PBasex`, and reduce `rmax`,
`n_theta`, the order count, or the computation dtype when budgeting memory.
Requested Cartesian reconstruction evaluates basis functions in bounded pixel
blocks rather than materializing the full `(n_centers, N * N)` radial array, where
\(N\) is the square image side length.

## Layout

* `src/pypbasex/`: Python package
* `tests/`: pytest suite
* `paper/`: LaTeX manuscript and bibliography
* `docs/`: design and implementation records

## Development

```bash
uv sync --dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper/main.tex
```

## Citation and Archiving

Every GitHub release of pypBasex is archived on Zenodo, which assigns a DOI to
each version and a concept DOI that always resolves to the latest version:

* All versions (concept DOI):
  [10.5281/zenodo.25195082](https://doi.org/10.5281/zenodo.25195082)
* v1.0.0: [10.5281/zenodo.25195083](https://doi.org/10.5281/zenodo.25195083)

The DOI badge at the top of this page links to the latest archived release. Citation
metadata is provided in [`CITATION.cff`](https://github.com/xiaoyuleiba/pypBasex/blob/main/CITATION.cff); GitHub's
"Cite this repository" button renders it in APA and BibTeX formats.

If you use pypBasex in published work, please cite both the archived software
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

pypBasex is released under the [MIT License](https://github.com/xiaoyuleiba/pypBasex/blob/main/LICENSE). The license applies to all
files in this repository, including source code, tests, benchmarks, and
documentation. Third-party works are referenced by citation only and are not
redistributed here. Contributions submitted through pull requests are accepted
under the same MIT License.

## Disclaimer

pypBasex is research software provided free of charge and "as is", without
warranty of any kind. Numerical results depend on the input data, detector
geometry, basis configuration, and regularization choices, and may be inaccurate
or unsuitable for a particular purpose. Users are solely responsible for
validating all results before relying on them. The authors and copyright holders
accept no liability for any results obtained with this software or for any
consequences of its use; see the [LICENSE](https://github.com/xiaoyuleiba/pypBasex/blob/main/LICENSE) for the full terms.
