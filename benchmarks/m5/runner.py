"""Reproducible paired-policy benchmark on a synthetic LLM outcome simulator.

This benchmark measures controller trade-offs under a transparent Bernoulli
success model. It does not measure semantic quality or real provider pricing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from experiments.m4.simulated_environment import SimulatedTaskAdapter, SyntheticOracleEvaluator

from benchmarks.m5.policies import FixedBudgetWrapperPolicy
from cranium.controller.baseline import ProvisionalBaselinePolicy
from cranium.controller.ppo import PPOPolicy
from cranium.evaluation import ResponseEvaluator
from cranium.gateway import CraniumGateway
from cranium.types import (
    EvaluationResult,
    IncomingRequest,
    ModelResponse,
    OutgoingModelRequest,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "artifacts" / "m4" / "ppo_simulator.pt"
DEFAULT_RESULTS = ROOT / "benchmarks" / "m5" / "results"


class CountingSyntheticAdapter(SimulatedTaskAdapter):
    """Simulator adapter that exposes aggregate resource counters for measurement."""

    def __init__(self, success_probability: float, seed: int) -> None:
        super().__init__(success_probability=success_probability, seed=seed)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_model_latency_ms = 0.0

    def execute_call(self, request: OutgoingModelRequest) -> ModelResponse:
        response = super().execute_call(request)
        # The base simulator reports a deterministic 1 ms latency; sleep here so
        # wall-clock measurements include the configured synthetic model delay.
        time.sleep(response.latency_ms / 1000.0)
        self.prompt_tokens += int(response.token_usage.get("prompt_tokens", 0))
        self.completion_tokens += int(response.token_usage.get("completion_tokens", 0))
        self.total_model_latency_ms += float(response.latency_ms)
        return response


class BenchmarkOracleEvaluator(ResponseEvaluator):
    """Benchmark-only evaluator; reads synthetic ground truth from the simulator."""

    def __init__(self) -> None:
        self._delegate = SyntheticOracleEvaluator()

    def evaluate(
        self, response: ModelResponse, criteria: dict[str, Any] | None = None
    ) -> EvaluationResult:
        return self._delegate.evaluate(response, criteria)


def wilson_interval(
    successes: int, trials: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials**2))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def _make_policy(policy_name: str, checkpoint: Path):
    if policy_name == "fixed_budget_wrapper":
        return FixedBudgetWrapperPolicy()
    if policy_name == "rule_based":
        return ProvisionalBaselinePolicy(default_model="sim-model", max_tokens=128)
    if policy_name == "ppo":
        if not checkpoint.is_file():
            raise FileNotFoundError(f"PPO checkpoint not found: {checkpoint}")
        policy = PPOPolicy.load(checkpoint, device="cpu", collect_rollouts=False)
        policy.set_training(False, collect_rollouts=False)
        return policy
    raise ValueError(f"Unknown policy: {policy_name}")


def run_episode(
    *,
    policy_name: str,
    seed: int,
    success_probability: float,
    max_calls: int,
    checkpoint: Path,
    policy_instance=None,
) -> dict[str, Any]:
    """Run one request-scoped episode and return one row of measurements."""
    adapter = CountingSyntheticAdapter(success_probability, seed)
    evaluator = BenchmarkOracleEvaluator()
    started = time.perf_counter()

    if policy_name == "direct_single_call":
        # Direct baseline invokes the same adapter endpoint without Gateway,
        # policy evaluation, retries, request budgets, or telemetry orchestration.
        direct_request = OutgoingModelRequest(
            call_id=f"m5-direct-{seed}",
            request_id=f"m5-direct-request-{seed}",
            model_id="sim-model",
            prompt="Synthetic benchmark task: produce a valid result.",
            temperature=0.0,
            max_tokens=128,
            timeout_seconds=5.0,
        )
        direct_response = adapter.execute_call(direct_request)
        evaluation = evaluator.evaluate(direct_response)
        status = "ACCEPTED" if evaluation.accepted else "REJECTED"
        calls_made = 1
    else:
        policy = (
            policy_instance
            if policy_instance is not None
            else _make_policy(policy_name, checkpoint)
        )
        gateway = CraniumGateway(
            adapter=adapter,
            policy=policy,
            evaluator=evaluator,
            max_loop_iterations=max_calls + 2,
        )
        try:
            response = gateway.process(
                IncomingRequest(
                    prompt="Synthetic benchmark task: produce a valid result.",
                    caller_id=f"m5-{policy_name}",
                    max_permitted_calls=max_calls,
                    timeout_seconds=5.0,
                    max_cumulative_tokens=10_000,
                    allowed_models=["sim-model"],
                    metadata={"benchmark": "m5_synthetic_only", "policy": policy_name},
                )
            )
        finally:
            gateway.shutdown(wait=True)
        evaluation = response.latest_evaluation
        status = response.status
        calls_made = response.calls_made

    wall_latency_ms = (time.perf_counter() - started) * 1000.0
    task_success = bool(
        status == "ACCEPTED"
        and evaluation is not None
        and evaluation.metrics.get("simulated_task_success") is True
    )
    return {
        "policy": policy_name,
        "seed": seed,
        "success_probability": success_probability,
        "status": status,
        "task_success": task_success,
        "calls": calls_made,
        "prompt_tokens": adapter.prompt_tokens,
        "completion_tokens": adapter.completion_tokens,
        "total_tokens": adapter.prompt_tokens + adapter.completion_tokens,
        "simulated_model_latency_ms": adapter.total_model_latency_ms,
        "wall_latency_ms": wall_latency_ms,
    }


def _bootstrap_paired_delta(
    baseline_rows: list[dict[str, Any]],
    ppo_rows: list[dict[str, Any]],
    *,
    seed: int,
    replicates: int = 2000,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for PPO-minus-baseline success-rate difference."""
    import random

    base_by_seed = {row["seed"]: bool(row["task_success"]) for row in baseline_rows}
    ppo_by_seed = {row["seed"]: bool(row["task_success"]) for row in ppo_rows}
    common = sorted(set(base_by_seed) & set(ppo_by_seed))
    if not common:
        raise ValueError("Paired comparison requires common episode seeds")
    paired_deltas = [int(ppo_by_seed[item]) - int(base_by_seed[item]) for item in common]
    observed = statistics.mean(paired_deltas)
    rng = random.Random(seed)
    estimates = []
    count = len(paired_deltas)
    for _ in range(replicates):
        sample = [paired_deltas[rng.randrange(count)] for _ in range(count)]
        estimates.append(statistics.mean(sample))
    low = _percentile(estimates, 0.025)
    high = _percentile(estimates, 0.975)
    assert low is not None and high is not None
    return observed, low, high


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot summarize an empty result set")
    successes = sum(bool(row["task_success"]) for row in rows)
    interval = wilson_interval(successes, len(rows))
    statuses = [row["status"] for row in rows]
    wall = [float(row["wall_latency_ms"]) for row in rows]
    return {
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows),
        "success_rate_wilson_95_ci": [interval[0], interval[1]],
        "accepted_rate": sum(status == "ACCEPTED" for status in statuses) / len(rows),
        "rejected_rate": sum(status == "REJECTED" for status in statuses) / len(rows),
        "error_rate": sum(status == "ERROR" for status in statuses) / len(rows),
        "mean_calls": statistics.mean(row["calls"] for row in rows),
        "mean_prompt_tokens": statistics.mean(row["prompt_tokens"] for row in rows),
        "mean_completion_tokens": statistics.mean(row["completion_tokens"] for row in rows),
        "mean_total_tokens": statistics.mean(row["total_tokens"] for row in rows),
        "mean_simulated_model_latency_ms": statistics.mean(
            row["simulated_model_latency_ms"] for row in rows
        ),
        "mean_wall_latency_ms": statistics.mean(wall),
        "p50_wall_latency_ms": _percentile(wall, 0.50),
        "p95_wall_latency_ms": _percentile(wall, 0.95),
    }


def run_benchmark(
    *,
    seeds: list[int],
    probabilities: tuple[float, ...],
    max_calls: int,
    checkpoint: Path,
    output_dir: Path,
) -> dict[str, Any]:
    policies = ("direct_single_call", "fixed_budget_wrapper", "rule_based", "ppo")
    all_rows: list[dict[str, Any]] = []
    scenario_results: dict[str, Any] = {}
    for probability_index, probability in enumerate(probabilities):
        rows_by_policy: dict[str, list[dict[str, Any]]] = {}
        for policy_name in policies:
            # PPO checkpoint is loaded once per condition, not once per episode.
            policy_instance = (
                None
                if policy_name == "direct_single_call"
                else _make_policy(policy_name, checkpoint)
            )
            rows = [
                run_episode(
                    policy_name=policy_name,
                    seed=episode_seed,
                    success_probability=probability,
                    max_calls=max_calls,
                    checkpoint=checkpoint,
                    policy_instance=policy_instance,
                )
                for episode_seed in seeds
            ]
            rows_by_policy[policy_name] = rows
            all_rows.extend(rows)
        comparison: dict[str, Any] = {}
        ppo_rows = rows_by_policy["ppo"]
        for baseline_name in policies[:-1]:
            delta = _bootstrap_paired_delta(
                rows_by_policy[baseline_name],
                ppo_rows,
                seed=91_000 + probability_index,
            )
            comparison[f"ppo_minus_{baseline_name}_success_rate"] = {
                "paired_delta": delta[0],
                "bootstrap_95_ci": [delta[1], delta[2]],
            }
        scenario_results[f"success_probability_{probability:.2f}"] = {
            "synthetic_success_probability": probability,
            "policies": {
                policy_name: summarize(rows) for policy_name, rows in rows_by_policy.items()
            },
            "paired_ppo_comparisons": comparison,
        }

    report = {
        "benchmark": "project_cranium_m5_synthetic_controller_comparison",
        "status": "synthetic_simulator_only",
        "warning": (
            "These results measure controller behavior in a seeded Bernoulli simulator. "
            "They do not measure semantic quality, real Gemini behavior, real API costs, "
            "or production performance. The evaluator reads synthetic ground truth."
        ),
        "reproducibility": {
            "episode_seeds": [seeds[0], seeds[-1]] if seeds else [],
            "episode_count_per_policy_per_scenario": len(seeds),
            "common_random_numbers": True,
            "max_calls": max_calls,
            "probabilities": list(probabilities),
            "paired_bootstrap_replicates": 2000,
        },
        "policies": list(policies),
        "scenarios": scenario_results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        if all_rows:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=70_000)
    parser.add_argument("--max-calls", type=int, default=3)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.max_calls < 1:
        parser.error("--max-calls must be positive")
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    report = run_benchmark(
        seeds=seeds,
        probabilities=(0.15, 0.35, 0.65),
        max_calls=args.max_calls,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
