# Repository Guidelines

## Project Structure & Module Organization

Python source lives in `src/pypbasex/`; keep public imports in that package and
place focused modules beside `__init__.py`. Tests live in `tests/` and mirror the
source module name, for example `src/pypbasex/basis.py` maps to
`tests/test_basis.py`. Technical research notes are stored under
`docs/research/`. Generated environments, builds, and caches must remain
untracked.

## Build, Test, and Development Commands

Use the Python version selected by `pyenv global` for local development. The
package supports Python 3.10 or newer (`requires-python = ">=3.10"`); do not use
syntax or standard-library features unavailable in Python 3.10.

* `uv sync --dev` creates `.venv` and installs locked development dependencies.
* `uv run pytest` runs the complete test suite.
* `uv run ruff check .` checks imports and Python lint rules.
* `uv run ruff format --check .` verifies formatting without changing files.
* `uv build` produces source and wheel distributions under `dist/`.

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
`numpy.testing`.

## Commit & Pull Request Guidelines

Current history uses Conventional Commit prefixes such as `docs:`. Continue with
short imperative subjects such as `feat: add radial basis evaluation` or
`test: cover odd Legendre terms`. Pull requests must explain the numerical or
documentation change, list validation commands, link relevant issues or papers,
and include generated plots only when output changes require visual comparison.

## Release & Companion Metadata Synchronization

When updating supported Python versions, dependencies, documentation, or package
releases, synchronize all companion metadata and external status indicators as
part of the same workflow rather than leaving peripheral files stale:

* **Version bumps**: keep version strings aligned across `pyproject.toml`,
  `src/pypbasex/__init__.py` (`__version__`), `tests/test_package.py`,
  `CITATION.cff` (`version` and `date-released`), `uv.lock` (`uv lock`),
  `docs/manual/conf.py` (`release`), and `docs/manual/{en,zh,ja}/index.rst`.
* **Python & dependency support**: update PyPI classifiers in `pyproject.toml`,
  the CI matrix in `.github/workflows/ci.yml`, locked platform binary wheels in
  `uv.lock` (verified via `uv sync --dev --locked`), and metadata assertions in
  `tests/test_package.py`.
* **Post-release verification, badges & Zenodo DOI**: after publishing a GitHub
  Release, confirm that `Publish to PyPI` (`publish.yml`) succeeds and that all
  three Read the Docs projects (`pypbasex`, `pypbasex-zh`, `pypbasex-ja`) build
  HTML and PDF cleanly for `latest`, `stable`, and the newly tagged release
  `vX.Y.Z` (keep the native `Activate SemVer tags` automation rule enabled on
  all three projects so new SemVer tags enter the bottom-right Read the Docs
  Addons flyout automatically; use `docs/manual/rtd_versions.py` with the
  official Read the Docs API v3 to audit, activate, or verify flyout HTML and
  PDF downloads); inspect live `README.md` badge responses (use Shields.io URLs
  so badges render reliably on both GitHub Camo and direct surfaces like PyPI,
  and `curl -X PURGE` stale `camo.githubusercontent.com` badge URLs if cached);
  and query DataCite (`https://api.datacite.org/dois/10.5281/zenodo.25195082`)
  for the newly minted Zenodo version DOI to record it in `CITATION.cff`,
  `README.md`, and `docs/manual/{en,zh,ja}/references.rst`.

## Research Data and Configuration

Do not commit credentials, local Zotero databases, virtual environments, generated
PDFs, or large experimental datasets. Record external data provenance and checksums
in documentation, then store only small, redistribution-safe fixtures in `tests/`.
