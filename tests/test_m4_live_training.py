from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.m5.live_runner import ANSWERABILITY_EVALUATOR_VERSION, BenchmarkTask
from experiments.m4.train_ppo_live import (
    assess_episode_outcome,
    build_parser,
    load_reward_profile,
)

from cranium.reward import OutcomeStatus
from cranium.trajectory import EpisodeTrajectory, TrajectoryStep
from cranium.types import EvaluationResult


def _task() -> BenchmarkTask:
    return BenchmarkTask(
        task_id="unit-task",
        category="test",
        prompt="Return the known answer.",
        gold_answer="yes",
    )


def _trajectory(
    *,
    final_status: str = "ACCEPTED",
    terminal_reason_code: str = "accepted",
    error_type: str | None = None,
) -> EpisodeTrajectory:
    step = TrajectoryStep(
        step_index=1,
        recorded_at="2026-12-02T00:00:00+00:00",
        observation=None,
        action="ACCEPT_RESPONSE",
        policy_id="test-policy",
        policy_version="test-1",
        decision_metadata_keys=(),
        execution_status="accepted" if final_status == "ACCEPTED" else "rejected_by_policy",
        call=None,
        response=None,
        evaluation=None,
        resources_after=None,
        duration_ms=1.0,
        error_type=error_type,
        terminal=True,
    )
    return EpisodeTrajectory(
        trajectory_id="trajectory-1",
        request_id="request-1",
        policy_id="test-policy",
        policy_version="test-1",
        started_at="2026-12-02T00:00:00+00:00",
        completed_at="2026-12-02T00:00:01+00:00",
        final_status=final_status,
        terminal_reason_code=terminal_reason_code,
        calls_made=1,
        elapsed_seconds=1.0,
        steps=(step,),
        provider_attempts=1,
        call_budget=3,
        token_budget=512,
        deadline_ms=10_000.0,
        schema_version=2,
    )


def _accepted_evaluation() -> EvaluationResult:
    return EvaluationResult(
        evaluation_id="eval-1",
        score=1.0,
        accepted=True,
        evaluator_name="CraniumAnswerabilityEvaluator",
    )


def test_task_utility_requires_gateway_delivery_not_only_intermediate_evaluation():
    outcome = assess_episode_outcome(
        task=_task(),
        trajectory=_trajectory(final_status="REJECTED", terminal_reason_code="rejected_by_policy"),
        gateway_status="REJECTED",
        latest_evaluation=_accepted_evaluation(),
    )

    assert outcome.status is OutcomeStatus.DETERMINATE
    assert outcome.task_utility == 0.0
    assert outcome.outcome_code == "gold_evaluator_unsuccessful"


def test_delivered_independently_approved_response_receives_success_utility():
    outcome = assess_episode_outcome(
        task=_task(),
        trajectory=_trajectory(),
        gateway_status="ACCEPTED",
        latest_evaluation=_accepted_evaluation(),
    )

    assert outcome.status is OutcomeStatus.DETERMINATE
    assert outcome.task_utility == 1.0
    assert outcome.evaluator_version == ANSWERABILITY_EVALUATOR_VERSION


def test_unrecognised_execution_error_is_excluded_as_infrastructure_failure():
    outcome = assess_episode_outcome(
        task=_task(),
        trajectory=_trajectory(
            final_status="ERROR",
            terminal_reason_code="policy_exception",
            error_type="UnexpectedRuntimeError",
        ),
        gateway_status="ERROR",
        latest_evaluation=None,
    )

    assert outcome.status is OutcomeStatus.INFRASTRUCTURE_FAILURE
    assert outcome.task_utility is None


def test_loop_limit_is_excluded_as_constraint_violation():
    outcome = assess_episode_outcome(
        task=_task(),
        trajectory=_trajectory(final_status="REJECTED", terminal_reason_code="loop_limit"),
        gateway_status="REJECTED",
        latest_evaluation=None,
    )

    assert outcome.status is OutcomeStatus.CONSTRAINT_VIOLATION
    assert outcome.task_utility is None


def test_reward_profile_requires_all_explicit_fields(tmp_path: Path):
    path = tmp_path / "reward.json"
    path.write_text(
        json.dumps(
            {
                "task_utility": 1.0,
                "provider_attempts": 0.0,
                "tokens": 0.0,
                "latency": 0.0,
                "provider_cost": 0.0,
                "allow_estimated_tokens": False,
                "allow_estimated_provider_cost": False,
            }
        ),
        encoding="utf-8",
    )

    weights = load_reward_profile(path)
    assert weights.task_utility == 1.0
    assert weights.provider_cost == 0.0


def test_reward_profile_rejects_unspecified_fields(tmp_path: Path):
    path = tmp_path / "reward.json"
    path.write_text('{"task_utility": 1.0}', encoding="utf-8")

    with pytest.raises(ValueError, match="missing explicit fields"):
        load_reward_profile(path)


def test_live_ppo_cli_accepts_custom_task_dataset():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--provider",
            "gemini",
            "--model",
            "gemini-test-model",
            "--task-file",
            "custom_tasks.json",
            "--task-ids",
            "custom-task-01",
            "--allow-unpartitioned-task-selection",
            "--max-total-calls",
            "3",
            "--reward-profile",
            "reward.json",
        ]
    )

    assert args.task_file == Path("custom_tasks.json")


def test_live_ppo_cli_accepts_train_split_manifest():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--provider",
            "gemini",
            "--model",
            "gemini-test-model",
            "--task-file",
            "tasks.json",
            "--split-manifest",
            "split_manifest.json",
            "--split",
            "train",
            "--max-total-calls",
            "21",
            "--reward-profile",
            "reward.json",
        ]
    )

    assert args.task_ids is None
    assert args.split_manifest == Path("split_manifest.json")
    assert args.split == "train"
