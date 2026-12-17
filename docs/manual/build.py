"""Build the Sphinx user manual locally (trilingual) or per Read the Docs locale."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
EDITIONS = {"en": "en", "zh": "zh_CN", "ja": "ja"}
RTD_LANGUAGE_TO_EDITION = {
    "en": "en",
    "zh": "zh",
    "zh-cn": "zh",
    "zh_cn": "zh",
    "zh-hans": "zh",
    "ja": "ja",
}
MATHJAX_URL = "https://registry.npmjs.org/mathjax/-/mathjax-3.2.2.tgz"
MATHJAX_SHA256 = "1b9c0a1c44df864e915690558e72adb9cc5203360daefd385084ced3b6c64c09"
MATHJAX_FILES = (
    "LICENSE",
    "es5/tex-svg.js",
    "es5/ui/menu.js",
    "es5/a11y/assistive-mml.js",
)


def resolve_locale(cli_locale: str | None) -> str | None:
    """Resolve a single target edition from CLI or READTHEDOCS_LANGUAGE, if set."""
    if cli_locale is not None:
        return cli_locale
    rtd_language = os.environ.get("READTHEDOCS_LANGUAGE", "").strip().lower()
    if not rtd_language:
        return None
    if rtd_language not in RTD_LANGUAGE_TO_EDITION:
        raise ValueError(
            f"Unsupported READTHEDOCS_LANGUAGE={rtd_language!r}; "
            "expected 'en', 'zh-cn', or 'ja'."
        )
    return RTD_LANGUAGE_TO_EDITION[rtd_language]


def get_mathjax(directory: Path, offline_archive: Path | None) -> None:
    """Unpack the pinned SVG math renderer and its license, not the full SDK."""
    if offline_archive is None:
        with urlopen(MATHJAX_URL, timeout=60) as response:
            archive = response.read()
    else:
        archive = offline_archive.read_bytes()
    if hashlib.sha256(archive).hexdigest() != MATHJAX_SHA256:
        raise ValueError("MathJax archive checksum mismatch.")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for name in MATHJAX_FILES:
            target = directory / name.removeprefix("es5/")
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = tar.extractfile(f"package/{name}")
            if extracted is None:
                raise ValueError(f"Missing {name} in MathJax archive.")
            with extracted as source:
                target.write_bytes(source.read())


def build_html(locale: str, destination: Path, doctrees: Path, assets: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sphinx",
            "-W",
            "-b",
            "html",
            "-D",
            f"language={EDITIONS[locale]}",
            "-c",
            str(HERE),
            "-d",
            str(doctrees),
            str(HERE / locale),
            str(destination),
        ],
        check=True,
    )
    shutil.copytree(assets, destination / "_static/mathjax", dirs_exist_ok=True)


def build_pdf(locale: str, destination: Path, work: Path) -> None:
    """Run Sphinx's standard latexpdf target, then publish the finished PDF."""
    env = os.environ.copy()
    env.setdefault("LATEXOPTS", "-interaction=nonstopmode -halt-on-error")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sphinx",
            "-M",
            "latexpdf",
            str(HERE / locale),
            str(work),
            "-W",
            "-D",
            f"language={EDITIONS[locale]}",
            "-c",
            str(HERE),
        ],
        check=True,
        env=env,
    )
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(work / "latex" / f"pypBasex-{locale}.pdf", destination)


def build_site(
    output: Path,
    offline_archive: Path | None = None,
    *,
    locale: str | None = None,
    html_only: bool = False,
    pdf_only: bool = False,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    single_edition = locale is not None
    locales = (locale,) if single_edition else tuple(EDITIONS)
    pdf_destination = output if pdf_only else output / "downloads"

    if not pdf_only and not single_edition:
        write_home(output)

    with TemporaryDirectory(prefix="pypbasex-docs-") as scratch:
        work = Path(scratch)
        assets = work / "mathjax"
        if not pdf_only:
            get_mathjax(assets, offline_archive)
        for current in locales:
            if not pdf_only:
                html_destination = output if single_edition else output / current
                build_html(
                    current,
                    html_destination,
                    work / current / "html-tree",
                    assets,
                )
            if not html_only:
                build_pdf(current, pdf_destination, work / current / "latex-build")


def write_home(output: Path) -> None:
    (output / "index.html").write_text(
        """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>pypBasex documentation</title>
<meta http-equiv="refresh" content="0;url=en/index.html">
<h1>pypBasex</h1>
<a href="en/index.html">English</a> · <a href="zh/index.html">简体中文</a> ·
<a href="ja/index.html">日本語</a></html>
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("_build/manual"))
    parser.add_argument(
        "--locale",
        choices=tuple(EDITIONS),
        help="Build a single edition directly into --output (defaults to "
        "READTHEDOCS_LANGUAGE when set, otherwise builds all three editions).",
    )
    parser.add_argument(
        "--mathjax-archive", type=Path, help="Use a local copy of the pinned archive."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--html-only", action="store_true", help="Build HTML without LaTeX PDFs."
    )
    mode.add_argument(
        "--pdf-only", action="store_true", help="Build PDFs without HTML or MathJax."
    )
    args = parser.parse_args()
    build_site(
        args.output.resolve(),
        args.mathjax_archive,
        locale=resolve_locale(args.locale),
        html_only=args.html_only,
        pdf_only=args.pdf_only,
    )


if __name__ == "__main__":
    main()
