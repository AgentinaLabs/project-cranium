"""Explicitly gated, answerability-labelled on-policy PPO training experiment.

This experiment is intentionally separate from the synthetic M4 trainer and
from the M5 comparative benchmark. It is not executed on import. A live run
requires a provider key, a specific model, a caller-specified worst-case call
cap, --confirm-live-run, --acknowledge-narrow-task-set, and an explicit JSON
reward profile. The current 12-task constructed answerability set is too small
for general-purpose claims; this runner is an engineering bridge, not a
validated real-task training recipe.

The PPO rollout is collected in memory by the policy during a real Cranium
Gateway episode. An independent gold-answer/abstention evaluator labels the
outcome; a request-bound RewardVector is then scalarized using the supplied
profile. Infrastructure failures and constraint violations discard the live
rollout instead of receiving an invented task reward. Historical JSONL
trajectories are not replayed into PPO because behavior log-probabilities,
values and action masks are intentionally absent from the privacy-minimized
trajectory schema.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from benchmarks.m5.live_runner import (
    ANSWERABILITY_EVALUATOR_VERSION,
    AnswerabilityEvaluator,
    BenchmarkTask,
    MeteredAdapter,
    RunCallBudget,
    answer_contract_suffix,
    load_task_dataset,
    select_tasks,
)

from cranium.adapters.registry import create_provider_adapter, get_provider_spec
from cranium.dataset import write_labeled_episode_dataset
from cranium.gateway import CraniumGateway
from cranium.reward import (
    EpisodeCostMetrics,
    MeasurementQuality,
    OutcomeAssessment,
    OutcomeStatus,
    RewardUnavailableError,
    RewardWeights,
    build_reward_vector,
)
from cranium.trajectory import EpisodeTrajectory, JsonlTrajectorySink
from cranium.types import IncomingRequest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = ROOT / "experiments" / "m4" / "live_runs"
_REWARD_PROFILE_FIELDS = {
    "task_utility",
    "provider_attempts",
    "tokens",
    "latency",
    "provider_cost",
    "allow_estimated_tokens",
    "allow_estimated_provider_cost",
}


def load_reward_profile(path: Path) -> RewardWeights:
    """Load a fully explicit scalarization profile; no project defaults exist."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Reward profile must be a JSON object")
    missing = sorted(_REWARD_PROFILE_FIELDS - set(payload))
    unknown = sorted(set(payload) - _REWARD_PROFILE_FIELDS)
    if missing:
        raise ValueError(f"Reward profile is missing explicit fields: {missing}")
    if unknown:
        raise ValueError(f"Reward profile contains unsupported fields: {unknown}")
    return RewardWeights(**payload)


def build_episode_cost_metrics(trajectory: EpisodeTrajectory) -> EpisodeCostMetrics:
    """Reconstruct non-zero-filled episode resource metrics from schema-v2 data."""
    if trajectory.schema_version < 2:
        raise ValueError("Live PPO training requires trajectory schema version 2 or newer")
    if trajectory.provider_attempts is None or trajectory.call_budget is None:
        raise ValueError("Trajectory lacks provider-attempt or call-budget provenance")

    model_call_actions = sum(step.action == "CALL_MODEL" for step in trajectory.steps)
    response_by_call: dict[str, dict[str, Any]] = {}
    response_without_id = False
    conflicting_duplicate = False
    for step in trajectory.steps:
        response = step.response
        if not isinstance(response, dict):
            continue
        call_id = response.get("call_id")
        if isinstance(call_id, str) and call_id:
            previous = response_by_call.get(call_id)
            if previous is not None and previous != response:
                conflicting_duplicate = True
            else:
                response_by_call[call_id] = response
        else:
            response_without_id = True

    # The ACCEPT_RESPONSE step may repeat the last response; de-duplicate by call ID.
    records = [item.get("token_usage") for item in response_by_call.values()]
    unknown_usage = (
        response_without_id
        or conflicting_duplicate
        or trajectory.provider_attempts > len(response_by_call)
        or len(response_by_call) != trajectory.calls_made
        or any(not isinstance(record, dict) or bool(record.get("is_unknown")) for record in records)
    )
    estimated_usage = any(
        isinstance(record, dict) and bool(record.get("is_estimated")) for record in records
    )
    total_tokens: int | None
    if unknown_usage:
        total_tokens = None
        token_quality = MeasurementQuality.UNKNOWN
    else:
        counts = [record.get("total_tokens") for record in records if isinstance(record, dict)]
        if any(
            isinstance(count, bool) or not isinstance(count, int) or count < 0 for count in counts
        ):
            total_tokens = None
            token_quality = MeasurementQuality.UNKNOWN
        else:
            total_tokens = sum(counts)
            token_quality = (
                MeasurementQuality.ESTIMATED if estimated_usage else MeasurementQuality.EXACT
            )

    return EpisodeCostMetrics(
        model_call_actions=model_call_actions,
        provider_attempts=trajectory.provider_attempts,
        successful_responses=trajectory.calls_made,
        call_budget=trajectory.call_budget,
        total_tokens=total_tokens,
        token_measurement=token_quality,
        token_budget=trajectory.token_budget,
        elapsed_ms=max(0.0, trajectory.elapsed_seconds * 1000.0),
        deadline_ms=trajectory.deadline_ms,
        provider_cost=None,
        provider_cost_measurement=MeasurementQuality.UNKNOWN,
        provider_cost_currency=None,
        provider_cost_budget=None,
    )


def assess_episode_outcome(
    *,
    task: BenchmarkTask,
    trajectory: EpisodeTrajectory,
    gateway_status: str,
    latest_evaluation: Any,
) -> OutcomeAssessment:
    """Produce a gold-label outcome, excluding infrastructure/constraint failures."""
    infrastructure_errors = {
        "CallExecutionError",
        "CallTimeoutError",
        "InvalidPolicyDecision",
        "AcceptanceInvariantViolation",
        "RequestIdMismatch",
    }
    constraint_errors = {
        "TokenBudgetExceededError",
        "CallLimitExceededError",
        "RequestDeadlineExceeded",
    }
    constraint_reasons = {
        "token_budget_exceeded",
        "call_limit_exceeded",
        "request_deadline_exceeded",
        "loop_limit",
    }
    infrastructure_reasons = {
        "policy_exception",
        "invalid_policy_decision",
        "acceptance_invariant_violation",
        "call_request_mismatch",
        "call_timeout",
        "call_execution_failed",
        "evaluation_exception",
    }
    error_types = {step.error_type for step in trajectory.steps if step.error_type}
    unknown_errors = error_types - infrastructure_errors - constraint_errors
    terminal_reason = trajectory.terminal_reason_code
    normal_terminal_reasons = {"accepted", "rejected_by_policy"}
    unknown_terminal_reason = terminal_reason not in (
        infrastructure_reasons | constraint_reasons | normal_terminal_reasons
    )
    inconsistent_accepted_status = gateway_status == "ACCEPTED" and (
        latest_evaluation is None or latest_evaluation.accepted is not True
    )
    if (
        gateway_status == "ERROR"
        or gateway_status not in {"ACCEPTED", "REJECTED"}
        or inconsistent_accepted_status
        or bool(error_types & infrastructure_errors)
        or bool(unknown_errors)
        or terminal_reason in infrastructure_reasons
        or unknown_terminal_reason
    ):
        status = OutcomeStatus.INFRASTRUCTURE_FAILURE
        utility = None
        code = "provider_or_gateway_infrastructure_failure"
    elif bool(error_types & constraint_errors) or terminal_reason in constraint_reasons:
        status = OutcomeStatus.CONSTRAINT_VIOLATION
        utility = None
        code = "execution_constraint_violation"
    else:
        status = OutcomeStatus.DETERMINATE
        # An intermediate accepted evaluation is not task success unless the
        # gateway actually delivered the evaluator-approved response.
        delivered_and_approved = (
            gateway_status == "ACCEPTED"
            and latest_evaluation is not None
            and latest_evaluation.accepted is True
        )
        utility = 1.0 if delivered_and_approved else 0.0
        code = "gold_evaluator_success" if utility == 1.0 else "gold_evaluator_unsuccessful"

    return OutcomeAssessment(
        trajectory_id=trajectory.trajectory_id,
        task_id=task.task_id,
        status=status,
        task_utility=utility,
        evaluator_id="M5.AnswerabilityEvaluator",
        evaluator_version=ANSWERABILITY_EVALUATOR_VERSION,
        independent_of_policy=True,
        outcome_code=code,
        request_id=trajectory.request_id,
    )


def _append_jsonl(path: Path, item: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(dict(item), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        )
        handle.write("\n")


def _run_episode(
    *,
    task: BenchmarkTask,
    epoch: int,
    model_id: str,
    provider: str,
    policy: Any,
    budget: RunCallBudget,
    trajectory_sink: JsonlTrajectorySink,
    max_calls_per_task: int,
    max_cumulative_tokens: int,
    timeout_seconds: float,
    max_output_tokens: int,
    output_dir: Path,
    reward_weights: RewardWeights,
) -> dict[str, Any]:
    request_id = f"m4live-{epoch}-{task.task_id}-{uuid4().hex[:8]}"
    metered = MeteredAdapter(create_provider_adapter(provider), budget)
    evaluator = AnswerabilityEvaluator(task)
    gateway = CraniumGateway(
        adapter=metered,
        policy=policy,
        evaluator=evaluator,
        max_loop_iterations=max_calls_per_task + 2,
        trajectory_sink=trajectory_sink,
    )
    try:
        try:
            response = gateway.process(
                IncomingRequest(
                    prompt=task.prompt + answer_contract_suffix(),
                    caller_id="m4-live-ppo-training",
                    request_id=request_id,
                    max_permitted_calls=max_calls_per_task,
                    timeout_seconds=timeout_seconds * max_calls_per_task + 5.0,
                    max_cumulative_tokens=max_cumulative_tokens,
                    allowed_models=[model_id],
                    metadata={"experiment": "m4_live_ppo_training", "task_id": task.task_id},
                )
            )
        except Exception:
            # Do not leave a partially collected rollout attached to the policy
            # if an unexpected exception escapes the ordinary gateway result path.
            policy.discard_pending_episode(request_id=request_id)
            raise
    finally:
        gateway.shutdown(wait=True)

    trajectory = response.trajectory
    if trajectory is None:
        policy.discard_pending_episode(request_id=request_id)
        raise RuntimeError("Gateway returned no trajectory; pending PPO rollout was discarded")

    outcome = assess_episode_outcome(
        task=task,
        trajectory=trajectory,
        gateway_status=response.status,
        latest_evaluation=response.latest_evaluation,
    )
    costs = build_episode_cost_metrics(trajectory)
    reward_vector = build_reward_vector(outcome, costs)
    _append_jsonl(output_dir / "outcomes.jsonl", outcome.to_dict())
    _append_jsonl(output_dir / "reward_vectors.jsonl", reward_vector.to_dict())

    scalar_reward: float | None = None
    training_status = "excluded"
    exclusion_reason = reward_vector.exclusion_code
    if reward_vector.training_eligible:
        try:
            scalar_reward = policy.finish_episode_from_reward_vector(
                reward_vector,
                reward_weights,
                request_id=request_id,
            )
            training_status = "eligible_rollout_completed"
            exclusion_reason = None
        except RewardUnavailableError as exc:
            policy.discard_pending_episode(request_id=request_id)
            exclusion_reason = str(exc)
        except Exception:
            policy.discard_pending_episode(request_id=request_id)
            raise
    else:
        policy.discard_pending_episode(request_id=request_id)

    return {
        "epoch": epoch,
        "task_id": task.task_id,
        "request_id": request_id,
        "trajectory_id": trajectory.trajectory_id,
        "gateway_status": response.status,
        "outcome_status": outcome.status.value,
        "task_utility": outcome.task_utility,
        "provider_attempts": costs.provider_attempts,
        "successful_responses": costs.successful_responses,
        "total_tokens": costs.total_tokens,
        "token_measurement": costs.token_measurement.value,
        "elapsed_ms": costs.elapsed_ms,
        "training_status": training_status,
        "exclusion_reason": exclusion_reason,
        "scalar_reward": scalar_reward,
    }


def run_training(
    *,
    provider: str,
    model_id: str,
    tasks: list[BenchmarkTask],
    epochs: int,
    max_calls_per_task: int,
    max_cumulative_tokens: int,
    timeout_seconds: float,
    max_output_tokens: int,
    max_total_calls: int,
    episodes_per_update: int,
    reward_weights: RewardWeights,
    checkpoint_out: Path,
    checkpoint_in: Path | None,
    output_dir: Path,
    seed: int,
    dataset_id: str,
    dataset_sha256: str,
    dataset_file_name: str,
    dataset_task_count: int,
    split_provenance: dict[str, Any] | None = None,
    dataset_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch

    if not tasks or epochs < 1 or episodes_per_update < 1:
        raise ValueError("Tasks, epochs and episodes_per_update must be positive")
    worst_case_calls = len(tasks) * epochs * max_calls_per_task
    if max_total_calls < worst_case_calls:
        raise ValueError(
            f"max_total_calls={max_total_calls} is below worst-case provider attempts "
            f"{worst_case_calls}."
        )
    if reward_weights.provider_cost > 0:
        raise ValueError(
            "Live PPO training cannot scalarize provider_cost yet: exact per-episode "
            "billing reconciliation is not available in the gateway path. Set the "
            "provider_cost weight to 0 in the explicit reward profile."
        )

    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(
            f"Output directory must be an empty directory to prevent "
            f"mixing experiment runs: {output_dir}"
        )
    if checkpoint_out.exists():
        raise ValueError(
            f"Candidate checkpoint already exists; choose a new output path to avoid overwriting: "
            f"{checkpoint_out}"
        )
    if checkpoint_in is not None and checkpoint_out.resolve() == checkpoint_in.resolve():
        raise ValueError("checkpoint_out must not overwrite checkpoint_in")

    torch.manual_seed(seed)
    # Current Anthropic Messages API removed temperature; OpenAI model families
    # can also differ in whether the field is supported. Use an explicit setting
    # only for Gemini and leave native defaults for OpenAI/Anthropic.
    generation_temperature: float | None = 0.0 if provider == "gemini" else None
    if checkpoint_in is not None:
        from cranium.controller.ppo import PPOPolicy

        policy = PPOPolicy.load(checkpoint_in, device="cpu", collect_rollouts=True)
        policy.default_model = model_id
        policy.temperature = generation_temperature
        policy.max_tokens = max_output_tokens
        policy.set_training(True, collect_rollouts=True)
    else:
        from cranium.controller.ppo import PPOPolicy

        policy = PPOPolicy(
            default_model=model_id,
            temperature=generation_temperature,
            max_tokens=max_output_tokens,
            seed=seed,
            device="cpu",
            collect_rollouts=True,
        )
        policy.set_training(True, collect_rollouts=True)

    from cranium.controller.ppo import PPOTrainer

    trainer = PPOTrainer(policy.config)
    initial_training_steps = policy.training_steps
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_sink = JsonlTrajectorySink(output_dir / "trajectories.jsonl")
    budget = RunCallBudget(max_total_calls)
    rng = random.Random(seed)
    episode_rows: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []
    eligible_since_update = 0

    for epoch in range(1, epochs + 1):
        epoch_tasks = list(tasks)
        rng.shuffle(epoch_tasks)
        for task in epoch_tasks:
            row = _run_episode(
                task=task,
                epoch=epoch,
                model_id=model_id,
                provider=provider,
                policy=policy,
                budget=budget,
                trajectory_sink=trajectory_sink,
                max_calls_per_task=max_calls_per_task,
                max_cumulative_tokens=max_cumulative_tokens,
                timeout_seconds=timeout_seconds,
                max_output_tokens=max_output_tokens,
                output_dir=output_dir,
                reward_weights=reward_weights,
            )
            episode_rows.append(row)
            _append_jsonl(output_dir / "episodes.jsonl", row)
            if row["training_status"] == "eligible_rollout_completed":
                eligible_since_update += 1
            if eligible_since_update >= episodes_per_update:
                metrics = trainer.update(policy)
                update_record = {
                    "update_index": len(update_rows) + 1,
                    "episodes_since_previous_update": eligible_since_update,
                    "training_steps": policy.training_steps,
                    "metrics": metrics,
                }
                update_rows.append(update_record)
                _append_jsonl(output_dir / "updates.jsonl", update_record)
                eligible_since_update = 0
                policy.save(checkpoint_out)

    if policy.completed_episodes:
        metrics = trainer.update(policy)
        update_record = {
            "update_index": len(update_rows) + 1,
            "episodes_since_previous_update": eligible_since_update,
            "training_steps": policy.training_steps,
            "metrics": metrics,
        }
        update_rows.append(update_record)
        _append_jsonl(output_dir / "updates.jsonl", update_record)
    checkpoint_saved = policy.training_steps > initial_training_steps
    if checkpoint_saved:
        policy.save(checkpoint_out)

    dataset_summary = write_labeled_episode_dataset(
        trajectories_path=output_dir / "trajectories.jsonl",
        outcomes_path=output_dir / "outcomes.jsonl",
        output_dir=output_dir / "reward_dataset",
    )
    profile_record = {
        "provider": get_provider_spec(provider).provider_id,
        "model_id": model_id,
        "provider_api_version": "2026-10-21" if provider == "anthropic" else None,
        "temperature": generation_temperature,
        "temperature_mode": (
            "provider_default_parameter_omitted"
            if generation_temperature is None
            else "explicit_value"
        ),
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "dataset_file_name": dataset_file_name,
        "dataset_task_count": dataset_task_count,
        "dataset_provenance": dataset_provenance,
        "training_task_ids": sorted({task.task_id for task in tasks}),
        "split_provenance": split_provenance,
        "reward_weights": {
            "task_utility": reward_weights.task_utility,
            "provider_attempts": reward_weights.provider_attempts,
            "tokens": reward_weights.tokens,
            "latency": reward_weights.latency,
            "provider_cost": reward_weights.provider_cost,
            "allow_estimated_tokens": reward_weights.allow_estimated_tokens,
            "allow_estimated_provider_cost": reward_weights.allow_estimated_provider_cost,
        },
        "episodes_requested": len(tasks) * epochs,
        "episodes_completed": len(episode_rows),
        "training_eligible_episodes": sum(
            row["training_status"] == "eligible_rollout_completed" for row in episode_rows
        ),
        "provider_attempts": budget.used,
        "provider_attempts_cap": max_total_calls,
        "ppo_training_steps": policy.training_steps,
        "checkpoint_out": str(checkpoint_out) if checkpoint_saved else None,
        "checkpoint_saved": checkpoint_saved,
        "checkpoint_save_note": (
            None
            if checkpoint_saved
            else "No eligible PPO update occurred; no candidate checkpoint was written."
        ),
        "dataset_summary": dataset_summary.to_dict(),
        "limitations": [
            "The current constructed answerability task set is narrow and may overfit.",
            "PPO rewards are terminal-only at episode level in this initial implementation.",
            (
                "Provider cost is not included in scalar reward because exact "
                "per-episode billing is unavailable."
            ),
            (
                "Token weights require exact token usage; unknown/estimated usage "
                "episodes are excluded when the profile cannot scalarize them."
            ),
            "This experiment is not evidence of superiority over rule-based or direct baselines.",
        ],
    }
    (output_dir / "training_run.json").write_text(
        json.dumps(profile_record, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return profile_record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("gemini", "openai", "anthropic"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--task-file", type=Path, default=ROOT / "benchmarks" / "m5" / "live_tasks.json"
    )
    parser.add_argument("--task-ids", default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "validation", "test"), default=None)
    parser.add_argument(
        "--allow-unpartitioned-task-selection",
        action="store_true",
        help=(
            "Explicitly allow task-ID training without a frozen split manifest (development only)."
        ),
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-calls-per-task", type=int, default=3)
    parser.add_argument("--max-cumulative-tokens", type=int, default=2048)
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--max-total-calls", type=int, required=True)
    parser.add_argument("--episodes-per-update", type=int, default=4)
    parser.add_argument("--reward-profile", type=Path, required=True)
    parser.add_argument("--checkpoint-in", type=Path, default=None)
    parser.add_argument(
        "--checkpoint-out", type=Path, default=ROOT / "artifacts" / "m4" / "ppo_live_candidate.pt"
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--confirm-live-run", action="store_true")
    parser.add_argument("--acknowledge-narrow-task-set", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.confirm_live_run:
        parser.error("Live PPO training is disabled unless --confirm-live-run is supplied.")
    if not args.acknowledge_narrow_task_set:
        parser.error(
            "The current 12-task dataset is narrow. Review the limitations and pass "
            "--acknowledge-narrow-task-set to continue."
        )

    spec = get_provider_spec(args.provider)
    import os

    if not os.getenv(spec.api_key_env) and not (
        args.provider == "gemini" and os.getenv("GOOGLE_API_KEY")
    ):
        parser.error(f"Set {spec.api_key_env} in the local process environment.")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be finite and positive.")
    if args.epochs < 1 or args.max_calls_per_task < 1 or args.max_output_tokens < 1:
        parser.error("Epoch, call and output-token limits must be positive.")
    if args.max_cumulative_tokens < 1 or args.episodes_per_update < 1:
        parser.error("Token budget and episodes-per-update must be positive.")

    split_provenance = None
    try:
        reward_weights = load_reward_profile(args.reward_profile)
        task_dataset = load_task_dataset(args.task_file)
        if args.split_manifest is not None:
            if args.split != "train":
                parser.error(
                    "Live PPO training may only consume the train split; validation and test "
                    "splits must remain held out."
                )
            if args.task_ids is not None:
                parser.error("Use either --task-ids or --split-manifest/--split, not both.")
            from benchmarks.m5.split_dataset import resolve_split

            selected_ids, split_provenance = resolve_split(
                args.split_manifest, task_dataset, args.split
            )
        else:
            if args.split is not None:
                parser.error("--split requires --split-manifest.")
            if args.task_ids is None:
                parser.error("Supply --task-ids or --split-manifest with --split train.")
            if not args.allow_unpartitioned_task_selection:
                parser.error(
                    "Training from explicit --task-ids without a frozen split manifest is "
                    "disabled by default; pass --allow-unpartitioned-task-selection only "
                    "for development/debugging."
                )
            selected_ids = tuple(item.strip() for item in args.task_ids.split(",") if item.strip())
        tasks = select_tasks(list(task_dataset.tasks), tuple(selected_ids))
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(f"Training configuration is invalid: {type(exc).__name__}: {exc}")

    worst_case_calls = len(tasks) * args.epochs * args.max_calls_per_task
    if args.max_total_calls < worst_case_calls:
        parser.error(
            f"Worst-case request cap is {worst_case_calls}; increase --max-total-calls "
            "or reduce tasks/epochs/calls."
        )
    if args.output_dir is None:
        args.output_dir = DEFAULT_OUTPUT_ROOT / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    preflight = None
    try:
        preflight = create_provider_adapter(args.provider)
        if not preflight.supports_model(args.model):
            parser.error(f"Model '{args.model}' is not accepted by the {args.provider} adapter.")
    except SystemExit:
        raise
    except Exception as exc:
        parser.error(f"Provider preflight failed ({type(exc).__name__}): {exc}")
    finally:
        if preflight is not None:
            preflight.close()

    profile = run_training(
        provider=args.provider,
        model_id=args.model,
        tasks=tasks,
        epochs=args.epochs,
        max_calls_per_task=args.max_calls_per_task,
        max_cumulative_tokens=args.max_cumulative_tokens,
        timeout_seconds=args.timeout_seconds,
        max_output_tokens=args.max_output_tokens,
        max_total_calls=args.max_total_calls,
        episodes_per_update=args.episodes_per_update,
        reward_weights=reward_weights,
        checkpoint_out=args.checkpoint_out,
        checkpoint_in=args.checkpoint_in,
        output_dir=args.output_dir,
        seed=args.seed,
        dataset_id=task_dataset.dataset_id,
        dataset_sha256=task_dataset.sha256,
        dataset_file_name=task_dataset.file_name,
        dataset_task_count=len(task_dataset.tasks),
        split_provenance=split_provenance,
        dataset_provenance=task_dataset.provenance,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "checkpoint_out": str(args.checkpoint_out),
                "provider_attempts": profile["provider_attempts"],
                "training_eligible_episodes": profile["training_eligible_episodes"],
                "ppo_training_steps": profile["ppo_training_steps"],
                "dataset_summary": profile["dataset_summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
