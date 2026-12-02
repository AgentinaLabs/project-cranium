"""Train and evaluate the M4 PPO policy in a synthetic, non-production task simulator."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from cranium.controller.baseline import ProvisionalBaselinePolicy
from cranium.controller.ppo import PPOConfig, PPOPolicy, PPOTrainer
from experiments.m4.simulated_environment import run_episode

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "m4" / "results"
CHECKPOINT = ROOT / "artifacts" / "m4" / "ppo_simulator.pt"


def evaluate(policy, seeds: list[int], success_probability: float) -> dict[str, float]:
    successes = 0
    calls = 0
    rewards: list[float] = []
    for seed in seeds:
        response, reward = run_episode(
            policy,
            seed=seed,
            success_probability=success_probability,
        )
        successes += int(response.status == "ACCEPTED")
        calls += response.calls_made
        rewards.append(reward)
    count = max(1, len(seeds))
    return {
        "episodes": float(len(seeds)),
        "success_rate": successes / count,
        "average_calls": calls / count,
        "average_terminal_reward": sum(rewards) / count,
    }


def evaluate_baseline(seeds: list[int], success_probability: float) -> dict[str, float]:
    successes = 0
    calls = 0
    rewards: list[float] = []
    for seed in seeds:
        policy = ProvisionalBaselinePolicy(default_model="sim-model", max_tokens=128)
        response, reward = run_episode(
            policy,
            seed=seed,
            success_probability=success_probability,
        )
        successes += int(response.status == "ACCEPTED")
        calls += response.calls_made
        rewards.append(reward)
    count = max(1, len(seeds))
    return {
        "episodes": float(len(seeds)),
        "success_rate": successes / count,
        "average_calls": calls / count,
        "average_terminal_reward": sum(rewards) / count,
    }


def main() -> None:
    random.seed(7)
    torch.manual_seed(7)
    config = PPOConfig(
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        update_epochs=4,
        minibatch_size=64,
        hidden_size=64,
    )
    policy = PPOPolicy(
        default_model="sim-model",
        max_tokens=128,
        config=config,
        seed=7,
        collect_rollouts=True,
    )
    trainer = PPOTrainer(config)

    training_episodes = 1200
    update_interval = 64
    for episode_index in range(training_episodes):
        run_episode(
            policy,
            seed=10_000 + episode_index,
            success_probability=0.35,
        )
        if (episode_index + 1) % update_interval == 0:
            trainer.update(policy)
    if policy.completed_episodes:
        trainer.update(policy)

    policy.save(CHECKPOINT)
    policy.set_training(False, collect_rollouts=False)

    test_seeds = list(range(50_000, 50_500))
    comparisons = {}
    for probability in (0.15, 0.35, 0.65):
        comparisons[f"success_probability_{probability:.2f}"] = {
            "ppo": evaluate(policy, test_seeds, success_probability=probability),
            "rule_based_baseline": evaluate_baseline(test_seeds, success_probability=probability),
        }
    report = {
        "experiment": "m4_ppo_synthetic_simulator",
        "warning": (
            "Synthetic Bernoulli success oracle only. These results do not measure real LLM "
            "semantic quality, provider behavior, or production effectiveness."
        ),
        "seed": 7,
        "training_episodes": training_episodes,
        "training_success_probability": 0.35,
        "test_seed_range": [test_seeds[0], test_seeds[-1]],
        "comparisons": comparisons,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "policy_training_steps": policy.training_steps,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
