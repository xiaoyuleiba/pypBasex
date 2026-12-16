# pypBasex documentation

| Edition | Sphinx source | Website | Download |
| --- | --- | --- | --- |
| English | [en](en/index.rst) | `en/index.html` | `downloads/pypBasex-en.pdf` |
| 简体中文 | [zh](zh/index.rst) | `zh/index.html` | `downloads/pypBasex-zh.pdf` |
| 日本語 | [ja](ja/index.rst) | `ja/index.html` | `downloads/pypBasex-ja.pdf` |

English is the source edition. The three editions have the same chapters,
equations and examples. Language switching opens the equivalent chapter.
Each PDF contains its entire language edition, including both examples.

## Build the site and PDFs

Install XeLaTeX, `latexmk`, GNU Make, `rsvg-convert`, and the DejaVu
and Noto CJK fonts. On Debian or Ubuntu, for example:

```sh
sudo apt install latexmk make texlive-xetex texlive-latex-extra \
  texlive-fonts-recommended texlive-lang-chinese librsvg2-bin \
  fonts-dejavu-core fonts-noto-cjk
```

Then run the following from the repository root, in a Python 3.12
virtual environment:

```sh
python -m pip install -r docs/manual/requirements.txt
python docs/manual/build.py --output _build/manual
```

PDFs use Sphinx's native `latexpdf` target: Sphinx writes LaTeX, then its
generated Makefile compiles it with XeLaTeX via `latexmk`. The figures
are embedded as vector PDFs; no browser or MathJax is needed for PDF.
To build all three PDFs without the HTML site, pass `--pdf-only`.
For just one edition or to retain its generated LaTeX source, for example:

```sh
python -m sphinx -M latexpdf docs/manual/zh _build/native/zh -W \
  -c docs/manual -D language=zh_CN
```

For English use `en`; for Japanese use `ja`, both as the directory name
and the value of `language`. The generated LaTeX and PDF are under the
build directory's `latex/` subdirectory.

HTML uses a pinned, checksum-verified MathJax archive. Specify
`--mathjax-archive PATH` to reuse a local copy for an offline build.
Open `_build/manual/index.html` or serve the directory with
`python -m http.server --directory _build/manual` to test search.

## Run the scientific examples

```sh
python -m pip install -e . matplotlib
MPLBACKEND=Agg python docs/manual/examples/workflows.py --output _build/figures
```

The standalone script is also downloadable on each edition's examples
page. It checks ordinary VMI radial-yield recovery and the signs and
values of both odd PECD orders around two synthetic shells. No experimental
files or numerical runs are needed to build the documentation itself.
The API reference imports this checkout and uses its source docstrings for the lower-level modules. The high-level API descriptions are maintained in all three languages.

### Inspect the matrix walkthrough

The matching chapter in each edition traces 199 × 199 detector images (outer ring diameter about 160 px) through
bilinear sampling, projected basis columns, thin SVD, and signed reconstruction.
Use the standalone teaching script to save every intermediate array:

```sh
python -m pip install numpy scipy matplotlib
MPLBACKEND=Agg python docs/manual/examples/matrix_walkthrough.py --angle-sweep --output _build/audit
```

The output includes five SVG figures, two NumPy `.npz` archives, and an optional angle-sweep CSV.
The figures are versioned for reproducible documentation builds; the arrays
are intermediate outputs and should not be committed.
The existing `workflows.py` examples exercise the library itself.

## Deploy on Read the Docs

[The repository configuration](../../.readthedocs.yaml) installs the
documentation dependencies and builds the complete site, including the
three PDFs at version-relative `downloads/` URLs. The PDFs are linked in
the documentation sidebar; this does not depend on the platform's
single-format downloads menu.

After pushing the review branch, import or select this repository in Read
the Docs, activate the review branch as a version, build it, and verify all
three editions and downloads from that build. Keep the project default
version unchanged during review. If this is a new project, do not advertise
its URL until the review build succeeds. No merge into `main` is needed to
build a branch. See [Read the Docs version management](https://docs.readthedocs.com/platform/stable/versions.html).
