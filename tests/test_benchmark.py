"""Tests for the benchmark script CLI and smoke run."""

import json
import subprocess
import sys
from pathlib import Path

BENCHMARK_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "benchmark_model_lifecycle.py"
)


def test_benchmark_smoke_cli(tmp_path: Path) -> None:
    """Smoke benchmark CLI with --smoke --sampling both --repeats 1."""
    result = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK_SCRIPT),
            "--smoke",
            "--sampling",
            "both",
            "--repeats",
            "1",
            "--json",
            str(tmp_path / "smoke_results.json"),
            "--tmp-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"benchmark failed: {result.stderr}"

    # Parse JSON output
    json_path = tmp_path / "smoke_results.json"
    assert json_path.is_file()
    with open(json_path) as f:
        data = json.load(f)

    # Both backends
    assert "polar" in data
    assert "cartesian" in data

    for backend in ("polar", "cartesian"):
        case = data[backend]
        assert case["sampling"] == backend
        # Numerical equivalence
        eq = case.get("numerical_equivalence", {})
        assert eq.get("in_memory_vs_loaded_coefficients_match") is True
        # Finite timing
        for phase in (
            "basis_save",
            "basis_load_meta",
            "basis_load_first_order",
            "basis_load_reuse",
        ):
            v = case.get(phase, {})
            if isinstance(v, dict):
                ms = v.get("median_s")
                if ms is None:
                    ms = (
                        v.get("timing", {}).get("median_s")
                        if isinstance(v.get("timing"), dict)
                        else None
                    )
                assert ms is None or (isinstance(ms, (int, float)) and ms >= 0), (
                    f"phase {phase}: {ms}"
                )
        # System info
        sys_info = case.get("system", {})
        assert isinstance(sys_info.get("platform"), str)


def test_benchmark_help() -> None:
    """Benchmark --help exits 0."""
    result = subprocess.run(
        [sys.executable, str(BENCHMARK_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert "--smoke" in result.stdout
    assert "--run-large" in result.stdout
    assert "--repeats" in result.stdout
    assert "--json" in result.stdout
