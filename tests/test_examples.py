"""Run the public examples against the installed package."""

import re
import subprocess
import sys
from pathlib import Path

import pytest


def test_readme(tmp_path):
    blocks = re.findall(
        r"^```python\n(.*?)^```",
        Path("README.md").read_text(encoding="utf-8"),
        re.M | re.S,
    )
    assert blocks
    subprocess.run(
        [sys.executable, "-c", "\n".join(blocks)], cwd=tmp_path, check=True, timeout=90
    )


@pytest.mark.parametrize(
    "script",
    ["examples/background.py", "_shared/uncertainty.py", "examples/spectra.py"],
)
def test_manual(script):
    subprocess.run([sys.executable, "docs/manual/" + script], check=True, timeout=60)
