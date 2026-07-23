# pypBasex

`pypBasex` is a research project for a Python implementation of the pBasex
charged-particle image inversion method described by García, Nahon, and Powis
(2004), DOI [`10.1063/1.1807578`](https://doi.org/10.1063/1.1807578).

The package currently implements validated detector geometry, Gaussian radial and
Legendre angular bases, fixed-step line-of-sight projection, polar and right-half
Cartesian sampling, weighted economy-SVD inversion, radial result construction,
and in-memory one-shot and repeated transforms. Process and disk caching, optional
parallel basis generation, PyAbel integration, and external regression hooks
remain under staged implementation plans.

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
