# pypBasex user manual

| Edition | Source | HTML | PDF |
| --- | --- | --- | --- |
| English | [en](en/index.rst) | `en/index.html` | `downloads/pypBasex-en.pdf` |
| 简体中文 | [zh](zh/index.rst) | `zh/index.html` | `downloads/pypBasex-zh.pdf` |
| 日本語 | [ja](ja/index.rst) | `ja/index.html` | `downloads/pypBasex-ja.pdf` |

All three editions share the same chapters, equations, and examples. Each PDF
contains its complete language edition.

## Building locally

Building the PDF editions requires XeLaTeX, `latexmk`, GNU Make,
`rsvg-convert`, and the DejaVu and Noto CJK fonts (for example, on
Debian/Ubuntu):

```sh
sudo apt install latexmk make texlive-xetex texlive-latex-extra \
  texlive-fonts-recommended texlive-lang-chinese librsvg2-bin \
  fonts-dejavu-core fonts-noto-cjk
```

From the repository root, install the documentation dependencies and run the
build script:

```sh
python -m pip install -r docs/manual/requirements.txt
python docs/manual/build.py --output _build/manual
```

Useful options:

- `--html-only` builds only the HTML site (without XeLaTeX PDFs).
- `--pdf-only` builds only the PDF files.
- `--locale {en,zh,ja}` builds a single language edition directly into `--output`
  (defaults to `READTHEDOCS_LANGUAGE` when running on Read the Docs).
- `--mathjax-archive PATH` reuses a local MathJax archive for offline HTML
  builds.

Preview the site locally with `python -m http.server --directory _build/manual`.

## Running the examples

To run the uncertainty propagation and background-subtraction examples from the
repository root (embedded in the [English](en/uncertainty.rst),
[Chinese](zh/uncertainty.rst), and [Japanese](ja/uncertainty.rst) chapters —
keep all three reference outputs synchronized if either script changes):

```sh
uv run python docs/manual/_shared/uncertainty.py
uv run python docs/manual/examples/background.py
```

To reproduce the ordinary VMI and PECD figures (`vmi.svg`, `pecd.svg`,
`vmi-errors.svg`, and `pecd-errors.svg`):

```sh
python -m pip install pypbasex matplotlib
MPLBACKEND=Agg python docs/manual/examples/workflows.py --output _build/figures
```

To run the standalone matrix walkthrough (producing its five SVG figures,
`.npz` array archives, and optional `angle-sweep.csv`):

```sh
python -m pip install numpy scipy matplotlib
MPLBACKEND=Agg python docs/manual/examples/matrix_walkthrough.py --angle-sweep --output _build/matrix-walkthrough
```

To run the energy-spectrum and paired-PECD example:

```sh
uv run --locked python docs/manual/examples/spectra.py
```

## Read the Docs

[`.readthedocs.yaml`](../../.readthedocs.yaml) builds one language edition per
Read the Docs project (selected automatically via `READTHEDOCS_LANGUAGE`) for
Read the Docs' native `Translations` setup (`en`, `zh-cn`, and `ja`), publishing
both the HTML site and the XeLaTeX PDF download in the Read the Docs flyout.
