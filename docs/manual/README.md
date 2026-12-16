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

- `--pdf-only` builds only the three PDF files.
- `--mathjax-archive PATH` reuses a local MathJax archive for offline HTML
  builds.

Preview the site locally with `python -m http.server --directory _build/manual`.

## Running the examples

To reproduce the ordinary VMI and PECD figures using `pypbasex`:

```sh
python -m pip install -e . matplotlib
MPLBACKEND=Agg python docs/manual/examples/workflows.py --output _build/figures
```

To run the standalone matrix walkthrough (producing its five SVG figures,
`.npz` array archives, and optional `angle-sweep.csv`):

```sh
python -m pip install numpy scipy matplotlib
MPLBACKEND=Agg python docs/manual/examples/matrix_walkthrough.py --angle-sweep --output _build/matrix-walkthrough
```

## Read the Docs

[`.readthedocs.yaml`](../../.readthedocs.yaml) installs the documentation
dependencies and runs `docs/manual/build.py` to publish the HTML site and all
three downloadable PDFs.
