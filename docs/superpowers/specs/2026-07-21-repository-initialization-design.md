# pypBasex Repository Initialization Design

## Goal

Initialize a private research repository for a Python implementation of the pBasex method associated with the local Zotero key `garciaTwodimensionalChargedParticle2004`. The initial repository will provide a maintainable Python package skeleton and a dedicated LaTeX workspace without claiming that the algorithm is implemented.

## Repository Layout

The repository uses a single root project:

```text
pypBasex/
├── src/pypbasex/
├── tests/
├── paper/
├── docs/
├── pyproject.toml
├── README.md
├── AGENTS.md
└── .gitignore
```

Python source follows the `src` layout so imports during tests use the installed package. `tests/` contains pytest tests. `paper/` contains the LaTeX manuscript and bibliography inputs. `docs/` stores project notes and approved designs.

## Tooling and Configuration

Read the active version from `pyenv global` and pass that interpreter constraint to `uv init`. Use `uv` for environment creation, dependency synchronization, command execution, and packaging. Configure pytest as the test runner and Ruff as the formatter and linter. Keep runtime dependencies empty until the numerical design is specified.

The root `.gitignore` will combine Python exclusions such as virtual environments, bytecode, caches, coverage output, and build artifacts with LaTeX exclusions such as auxiliary files, logs, generated PDFs, and synchronization files. Source `.tex`, `.bib`, figures, and intentional data inputs remain tracked.

## Initial Files and Behavior

Create an importable `pypbasex` package with a version constant and a smoke test that verifies the import. Add a concise README describing the research goal, repository layout, and verified setup commands. Add `paper/main.tex` as a minimal compilable manuscript entry point. The contributor guide will document only commands and conventions that exist in the initialized repository.

## Verification and Publication

Run dependency synchronization, tests, lint checks, formatting checks, package build, and a LaTeX compile when a compiler is available. Confirm ignored Python and LaTeX artifacts with `git check-ignore`. Commit the initialized files on `main`, create a private GitHub repository named `pypBasex`, add the remote, and push `main`. Before publishing, verify GitHub authentication and ensure no secrets or local Zotero data are staged.
