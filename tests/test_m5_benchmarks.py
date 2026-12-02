from __future__ import annotations

from pathlib import Path

import pytest
from benchmarks.m5.runner import run_benchmark, run_episode, summarize, wilson_interval


@pytest.mark.parametrize("successes,trials", [(0, 10), (5, 10), (10, 10)])
def test_wilson_interval_is_bounded(successes: int, trials: int) -> None:
    low, high = wilson_interval(successes, trials)
    assert 0.0 <= low <= high <= 1.0


def test_direct_baseline_uses_one_adapter_call_without_gateway(tmp_path: Path) -> None:
    row = run_episode(
        policy_name="direct_single_call",
        seed=123,
        success_probability=0.0,
        max_calls=3,
        checkpoint=tmp_path / "unused.pt",
    )
    assert row["calls"] == 1
    assert row["status"] == "REJECTED"
    assert row["task_success"] is False


def test_fixed_budget_wrapper_uses_all_calls_even_after_success(tmp_path: Path) -> None:
    row = run_episode(
        policy_name="fixed_budget_wrapper",
        seed=123,
        success_probability=1.0,
        max_calls=3,
        checkpoint=tmp_path / "unused.pt",
    )
    assert row["calls"] == 3
    assert row["status"] == "ACCEPTED"
    assert row["task_success"] is True


def test_summary_reports_success_interval_and_resource_metrics() -> None:
    rows = [
        {
            "status": "ACCEPTED",
            "task_success": True,
            "calls": 1,
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
            "simulated_model_latency_ms": 1.0,
            "wall_latency_ms": 2.0,
        },
        {
            "status": "REJECTED",
            "task_success": False,
            "calls": 2,
            "prompt_tokens": 6,
            "completion_tokens": 8,
            "total_tokens": 14,
            "simulated_model_latency_ms": 2.0,
            "wall_latency_ms": 4.0,
        },
    ]
    result = summarize(rows)
    assert result["success_rate"] == 0.5
    assert result["mean_calls"] == 1.5
    assert result["mean_total_tokens"] == 10.5
    assert result["p95_wall_latency_ms"] is not None


def test_full_benchmark_writes_machine_readable_outputs(tmp_path: Path) -> None:
    checkpoint = Path(__file__).parents[1] / "artifacts" / "m4" / "ppo_simulator.pt"
    report = run_benchmark(
        seeds=[1, 2, 3, 4],
        probabilities=(0.35,),
        max_calls=3,
        checkpoint=checkpoint,
        output_dir=tmp_path,
    )
    assert report["status"] == "synthetic_simulator_only"
    assert set(report["policies"]) == {
        "direct_single_call",
        "fixed_budget_wrapper",
        "rule_based",
        "ppo",
    }
    assert (tmp_path / "report.json").is_file()
    assert (tmp_path / "episodes.csv").is_file()
