# Repository Guidelines

## Project Structure & Module Organization

Python source lives in `src/pypbasex/`; keep public imports in that package and
place focused modules beside `__init__.py`. Tests live in `tests/` and mirror the
source module name, for example `src/pypbasex/basis.py` maps to
`tests/test_basis.py`. The LaTeX manuscript and BibTeX database are in `paper/`.
Design records are stored under `docs/superpowers/`. Generated environments,
builds, caches, and LaTeX output must remain untracked.

## Build, Test, and Development Commands

Use the Python version selected by `pyenv global` for local development. The
package supports Python 3.10 or newer (`requires-python = ">=3.10"`); do not use
syntax or standard-library features unavailable in Python 3.10.

* `uv sync --dev` creates `.venv` and installs locked development dependencies.
* `uv run pytest` runs the complete test suite.
* `uv run ruff check .` checks imports and Python lint rules.
* `uv run ruff format --check .` verifies formatting without changing files.
* `uv build` produces source and wheel distributions under `dist/`.
* `latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper/main.tex`
  compiles the manuscript into `paper/build/`.

## Coding Style & Naming Conventions

Use four-space indentation, type annotations for public APIs, and an 88-character
line limit. Ruff is authoritative for formatting and linting. Use `snake_case` for
modules, functions, and variables; `PascalCase` for classes; and `UPPER_CASE` for
constants. Keep numerical conventions explicit in names and docstrings, including
array shape, axis order, units, coordinate origin, and angular convention.

## Testing Guidelines

Pytest discovers `tests/test_*.py` and functions named `test_*`. Add focused unit
tests for each numerical primitive and regression tests against analytically known
or published reference cases. No numeric coverage threshold exists yet; every new
behavior and bug fix must include a test. Use tolerances deliberately with
`numpy.testing` once NumPy becomes a dependency.

## Commit & Pull Request Guidelines

Current history uses Conventional Commit prefixes such as `docs:`. Continue with
short imperative subjects such as `feat: add radial basis evaluation` or
`test: cover odd Legendre terms`. Pull requests must explain the numerical or
documentation change, list validation commands, link relevant issues or papers,
and include generated plots only when output changes require visual comparison.

## Research Data and Configuration

Do not commit credentials, local Zotero databases, virtual environments, generated
PDFs, or large experimental datasets. Record external data provenance and checksums
in documentation, then store only small, redistribution-safe fixtures in `tests/`.
