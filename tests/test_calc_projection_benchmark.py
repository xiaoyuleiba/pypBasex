"""Smoke test for the parallel calc_projection benchmark CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "benchmark_calc_projection_parallel.py"
)


def test_calc_projection_parallel_benchmark_smoke(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--smoke",
            "--repeats",
            "1",
            "--workers",
            "1",
            "2",
            "--json",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text())
    assert payload["authoritative"] is False
    assert set(payload["cases"]) == {"polar", "cartesian_subpixel"}
    for case in payload["cases"].values():
        assert set(case["timings"]) == {"1", "2"}
        assert case["equivalent"]["2"] is True
