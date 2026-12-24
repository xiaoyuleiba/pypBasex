"""Shared Sphinx configuration for the three manual editions."""

import os
import sys
from pathlib import Path

from sphinx.errors import ConfigError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
project = "pypBasex"
release = "4.0.0"
root_doc = "index"
extensions = [
    "sphinx.ext.mathjax",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinxcontrib.rsvgconverter",
]
latex_engine = "xelatex"
latex_docclass = {"manual": "report"}
latex_use_xindy = False
# Sphinx's report class uses a two-column index; long qualified API names
# need a full-width column in print.
LATEX_PREAMBLE = r"""
\setlength{\emergencystretch}{2em}
\setlength{\headheight}{13pt}
\addtolength{\topmargin}{-1pt}
\tracinglostchars=3
\usepackage{etoolbox}
\makeatletter
\patchcmd{\theindex}{\twocolumn[\@makeschapterhead{\indexname}]}%
  {\clearpage\@makeschapterhead{\indexname}}{}%
  {\PackageError{pypBasex}{Could not set a single-column index}{}}
\makeatother
"""
LATIN_FONTS = r"""
\IfFontExistsTF{DejaVu Serif}{
\setmainfont{DejaVu Serif}
\setsansfont{DejaVu Sans}
\setmonofont{DejaVu Sans Mono}
}{
% TeX Live can supply the font files without registering OS font families.
\setmainfont{DejaVuSerif}[Extension=.ttf, BoldFont=*-Bold,
    ItalicFont=*-Italic, BoldItalicFont=*-BoldItalic]
\setsansfont{DejaVuSans}[Extension=.ttf, BoldFont=*-Bold,
    ItalicFont=*-Oblique, BoldItalicFont=*-BoldOblique]
\setmonofont{DejaVuSansMono}[Extension=.ttf, BoldFont=*-Bold,
    ItalicFont=*-Oblique, BoldItalicFont=*-BoldOblique]
}
"""
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_typehints_format = "short"
autodoc_preserve_defaults = True
napoleon_use_ivar = True
locale_dirs = [str(HERE / "locale")]
html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 3,
    "style_external_links": True,
    "version_selector": False,
    "language_selector": False,
}
html_use_index = False
html_show_sourcelink = False
html_static_path = [str(HERE / "_static")]
templates_path = [str(HERE / "_templates")]
html_css_files = ["manual.css"]
mathjax_path = "mathjax/tex-svg.js"
mathjax3_config = {"svg": {"fontCache": "local"}}


def select_edition(app, config):
    """Select the manual edition from the Sphinx source-directory name.

    Require the language configured for en, zh or ja. Set edition-specific PDF
    options and navigation links for a local or Read the Docs build.
    """
    editions = {
        "en": "en",
        "zh": "zh_CN",
        "ja": "ja",
    }
    locale = Path(app.srcdir).name
    if locale not in editions:
        raise ConfigError(
            "Build from docs/manual/en, docs/manual/zh or docs/manual/ja."
        )
    expected_language = editions[locale]
    if config.language != expected_language:
        raise ConfigError(
            f"Use -D language={expected_language} for the {locale} manual."
        )
    config.latex_documents = [
        (
            "index",
            f"pypBasex-{locale}.tex",
            {
                "en": "pypBasex User Manual",
                "zh": "pypBasex 使用手册",
                "ja": "pypBasex ユーザーマニュアル",
            }[locale],
            {
                "en": "pypBasex contributors",
                "zh": "pypBasex 贡献者",
                "ja": "pypBasex 貢献者",
            }[locale],
            "manual",
        )
    ]
    config.latex_elements = {
        "papersize": "a4paper",
        "extraclassoptions": "oneside,openany",
        "pointsize": "10pt",
        "fncychap": "",
        "fontpkg": LATIN_FONTS,
        "preamble": LATEX_PREAMBLE,
    }
    if locale != "en":
        config.html_show_copyright = bool(config.copyright)
        region, contents, index = {
            "zh": ("SC", "目录", "索引"),
            "ja": ("JP", "目次", "索引"),
        }[locale]
        config.latex_elements.update(
            {
                "fontenc": r"\usepackage{xeCJK}",
                "fontpkg": LATIN_FONTS
                + rf"""
\setCJKmainfont{{Noto Serif CJK {region}}}
\setCJKsansfont{{Noto Sans CJK {region}}}
\setCJKmonofont{{Noto Sans CJK {region}}}
""",
                "fvset": r"\fvset{fontsize=\small,formatcom=\xeCJKVerbAddon}",
                "babel": "",
                "polyglossia": "",
                "preamble": LATEX_PREAMBLE
                + rf"""
\titleformat{{\chapter}}[display]{{\normalfont\huge\bfseries}}%
  {{第\thechapter 章}}{{20pt}}{{\Huge}}
\renewcommand{{\contentsname}}{{{contents}}}
\renewcommand{{\indexname}}{{{index}}}
""",
            }
        )
    if os.environ.get("READTHEDOCS", "").lower() == "true":
        rtd_version = os.environ.get("READTHEDOCS_VERSION", "latest")
        edition_prefixes = {
            "en": f"../../en/{rtd_version}/",
            "zh": f"../../zh-cn/{rtd_version}/",
            "ja": f"../../ja/{rtd_version}/",
        }
    else:
        edition_prefixes = {
            "en": "../en/",
            "zh": "../zh/",
            "ja": "../ja/",
        }
    config.html_context = {
        **config.html_context,
        "editions": {"en": "English", "zh": "简体中文", "ja": "日本語"},
        "edition": locale,
        "edition_prefixes": edition_prefixes,
    }


def use_localized_api_text(app, what, name, obj, options, lines):
    """Keep live API signatures where the page supplies translated descriptions.

    The Chinese and Japanese numerical references supply their own prose.
    The English numerical reference still uses the source docstrings.
    """
    if app.config.language in {"zh_CN", "ja"} and app.env.docname == "api-modules":
        lines.clear()
    elif name == "pypbasex.PBasexBasis" or name.startswith(
        ("pypbasex.PBasexBasis.", "pypbasex.PBasex.", "pypbasex.PBasexResult.")
    ):
        lines.clear()


def setup(app):
    """Register the locale and autodoc callbacks with the Sphinx application.

    Return extension metadata marking the callbacks safe for parallel builds.
    """
    app.connect("config-inited", select_edition)
    app.connect("autodoc-process-docstring", use_localized_api_text)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
