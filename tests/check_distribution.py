"""Smoke-test a wheel or sdist installed into a fresh runtime-only environment."""

import re
import subprocess
import sys
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import pypbasex

root = Path(__file__).resolve().parents[1]
package_dir = Path(pypbasex.__file__).resolve().parent
assert package_dir.is_relative_to(Path(sys.prefix).resolve())
assert files("pypbasex").joinpath("py.typed").is_file()
assert not list(package_dir.rglob(".DS_Store"))
assert version("pypbasex") == pypbasex.__version__
assert f'version = "{pypbasex.__version__}"' in (root / "pyproject.toml").read_text()
blocks = re.findall(
    r"^```python\n(.*?)^```", (root / "README.md").read_text(), re.M | re.S
)
assert blocks
with TemporaryDirectory() as tmp:
    for script in [
        "examples/background.py",
        "examples/spectra.py",
        "_shared/uncertainty.py",
    ]:
        subprocess.run(
            [sys.executable, "-I", root / "docs/manual" / script],
            cwd=tmp,
            check=True,
            timeout=90,
        )
    subprocess.run(
        [sys.executable, "-I", "-c", "\n".join(blocks)], cwd=tmp, check=True, timeout=90
    )
