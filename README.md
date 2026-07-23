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
