"""Build the trilingual Sphinx site and its three downloadable PDF editions."""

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
MATHJAX_URL = "https://registry.npmjs.org/mathjax/-/mathjax-3.2.2.tgz"
MATHJAX_SHA256 = "1b9c0a1c44df864e915690558e72adb9cc5203360daefd385084ced3b6c64c09"
MATHJAX_FILES = (
    "LICENSE",
    "es5/tex-svg.js",
    "es5/ui/menu.js",
    "es5/a11y/assistive-mml.js",
)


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
            with tar.extractfile(f"package/{name}") as source:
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
    output: Path, offline_archive: Path | None = None, *, pdf_only: bool = False
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    downloads = output / "downloads"
    if not pdf_only:
        write_home(output)
    with TemporaryDirectory(prefix="pypbasex-docs-") as scratch:
        work = Path(scratch)
        assets = work / "mathjax"
        if not pdf_only:
            get_mathjax(assets, offline_archive)
        for locale in EDITIONS:
            if not pdf_only:
                build_html(locale, output / locale, work / locale / "html-tree", assets)
            build_pdf(locale, downloads, work / locale / "latex-build")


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
        "--mathjax-archive", type=Path, help="Use a local copy of the pinned archive."
    )
    parser.add_argument(
        "--pdf-only", action="store_true", help="Build PDFs without HTML or MathJax."
    )
    args = parser.parse_args()
    build_site(args.output.resolve(), args.mathjax_archive, pdf_only=args.pdf_only)


if __name__ == "__main__":
    main()
