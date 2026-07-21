# pypBasex

`pypBasex` is a research project for a Python implementation of the pBasex
charged-particle image inversion method described by García, Nahon, and Powis
(2004), DOI [`10.1063/1.1807578`](https://doi.org/10.1063/1.1807578).

The repository currently contains an importable package scaffold and a LaTeX
workspace. Numerical routines will be added only after their interfaces,
conventions, and validation data are specified.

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
