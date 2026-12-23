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
    """Run the projection CLI smoke case and verify the JSON for polar
    and subpixel Cartesian workloads.
    """
    source = SCRIPT.read_text()
    assert (
        "model.project_cartesian(result, n_jobs=worker_count, progress=False)" in source
    )
    assert "def _project_coordinate_block" not in source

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

    polar = payload["cases"]["polar"]
    cart = payload["cases"]["cartesian_subpixel"]

    # Both cases must have timing, equivalent, speedup, and RSS fields
    for case in (polar, cart):
        assert set(case["timings"]) == {"1", "2"}, f"timings: {case['timings'].keys()}"
        assert case["equivalent"]["1"] is True
        assert case["equivalent"]["2"] is True
        assert "speedup" in case
        assert "1" in case["speedup"]
        assert "2" in case["speedup"]
        assert "rss_ratio" in case
        assert "1" in case["rss_ratio"]
        assert "2" in case["rss_ratio"]
        assert "peak_rss_native" in case

    # Cartesian subpixel must have fractional column origin and use interpolation
    cart_cfg = cart["cfg"]
    assert cart_cfg["sampling"] == "cartesian"
    cart_origin = tuple(cart_cfg["origin"])
    assert cart_origin[1] != float(int(cart_origin[1])), (
        "Cartesian origin column must be subpixel"
    )
    cart_reg = cart["regression"]
    assert cart_reg["origin_column_is_subpixel"] is True
    assert cart_reg["uses_interpolation"] is True, (
        "Cartesian subpixel case must use interpolation"
    )
