"""Tests for the parallel prepare scheduling benchmark."""

import json
import subprocess
import sys
from pathlib import Path

BENCHMARK_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "benchmark_prepare_global_queue.py"
)


def _run_prepare_benchmark(
    tmp_path: Path,
    *,
    repeats: int,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the prepare CLI smoke case with two workers and the requested repeats.

    Return the completed subprocess and the path of its expected JSON report.
    """
    output_path = tmp_path / "prepare-smoke.json"
    result = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK_SCRIPT),
            "--smoke",
            "--workers",
            "2",
            "--repeats",
            str(repeats),
            "--phase",
            "test",
            "--json",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return result, output_path


def test_prepare_benchmark_smoke_supports_multiple_repeats(tmp_path: Path) -> None:
    """Check that the JSON report includes multiple timing runs
    for each requested worker count.
    """
    result, output_path = _run_prepare_benchmark(tmp_path, repeats=2)

    assert result.returncode == 0, result.stderr
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    run = payload["runs"]["2"]
    assert len(run["wall_seconds"]) == 2
    assert run["task_count"] == 32
    assert run["worker_count_observed"] == 2
    assert run["worker_finish_spread_seconds"] >= 0.0


def test_prepare_benchmark_rejects_nonpositive_repeats(tmp_path: Path) -> None:
    """Verify that the repeat-count parser rejects a
    nonpositive argument with a CLI error.
    """
    result, output_path = _run_prepare_benchmark(tmp_path, repeats=0)

    assert result.returncode != 0
    assert "repeats must be positive" in result.stderr
    assert not output_path.exists()
