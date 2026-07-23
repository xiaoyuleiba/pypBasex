# pypBasex

`pypBasex` is a research project for a Python implementation of the pBasex
charged-particle image inversion method described by García, Nahon, and Powis
(2004), DOI [`10.1063/1.1807578`](https://doi.org/10.1063/1.1807578).

The package currently implements the validated detector geometry, Gaussian radial
basis, Legendre angular basis, and fixed-step line-of-sight projection specified
for the pBasex numerical core. Solver, cache, public transform, and PyAbel adapter
work remains under staged implementation plans.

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
