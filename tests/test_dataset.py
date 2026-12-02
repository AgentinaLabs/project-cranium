from __future__ import annotations

import json

import pytest

from cranium.dataset import (
    DatasetIntegrityError,
    build_labeled_episode_dataset,
    write_labeled_episode_dataset,
)


def _trajectory(*, trajectory_id="traj-1", provider_attempts=1, usage=None):
    usage = usage or {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "is_estimated": False,
        "is_unknown": False,
    }
    return {
        "schema_version": 2,
        "trajectory_id": trajectory_id,
        "request_id": "req-1",
        "policy": {"id": "rule", "version": "1"},
        "final_status": "ACCEPTED",
        "terminal_reason_code": "accepted",
        "calls_made": 1,
        "successful_responses": 1,
        "provider_attempts": provider_attempts,
        "call_budget": 3,
        "token_budget": 512,
        "deadline_ms": 30000,
        "elapsed_seconds": 1.25,
        "steps": [
            {
                "action": "CALL_MODEL",
                "response": {"call_id": "call-1", "token_usage": usage},
            },
            {"action": "ACCEPT_RESPONSE", "response": None},
        ],
    }


def _outcome(trajectory_id="traj-1", *, independent=True):
    return {
        "trajectory_id": trajectory_id,
        "task_id": "math-1",
        "status": "determinate",
        "task_utility": 1.0,
        "evaluator_id": "gold-answer",
        "evaluator_version": "1.0",
        "independent_of_policy": independent,
        "outcome_code": "exact_match",
    }


def test_dataset_join_builds_reward_vector_and_manifest_inputs():
    rows, summary = build_labeled_episode_dataset([_trajectory()], [_outcome()])
    assert len(rows) == 1
    assert rows[0]["training_eligible"] is True
    assert rows[0]["reward_vector"]["task_utility"] == 1.0
    assert rows[0]["costs"]["provider_attempts"] == 1
    assert rows[0]["offline_replay_eligible"] is False
    assert summary["training_eligible_records"] == 1


def test_unknown_token_usage_is_not_zero_filled():
    unknown = {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "is_estimated": False,
        "is_unknown": True,
    }
    rows, _ = build_labeled_episode_dataset([_trajectory(usage=unknown)], [_outcome()])
    assert rows[0]["costs"]["total_tokens"] is None
    assert rows[0]["costs"]["token_measurement"] == "unknown"


def test_provider_attempt_without_response_makes_token_usage_unknown():
    row = _trajectory(provider_attempts=2)
    row["successful_responses"] = 1
    row["calls_made"] = 1
    # Both attempts must be represented as CALL_MODEL policy decisions because
    # Cranium owns retries; the first dispatch failed without returning usage.
    successful_step = row["steps"][0]
    row["steps"] = [
        {
            "action": "CALL_MODEL",
            "execution_status": "call_failed",
            "response": None,
        },
        successful_step,
        {"action": "ACCEPT_RESPONSE", "response": None},
    ]
    rows, _ = build_labeled_episode_dataset([row], [_outcome()])
    assert rows[0]["costs"]["total_tokens"] is None
    assert rows[0]["costs"]["token_measurement"] == "unknown"


def test_non_independent_assessment_is_excluded():
    rows, _ = build_labeled_episode_dataset([_trajectory()], [_outcome(independent=False)])
    assert rows[0]["training_eligible"] is False
    assert rows[0]["exclusion_code"] == "outcome_not_independent_of_policy"


def test_legacy_trajectory_is_retained_but_excluded():
    row = _trajectory()
    row["schema_version"] = 1
    row.pop("provider_attempts")
    rows, _ = build_labeled_episode_dataset([row], [_outcome()])
    assert rows[0]["training_eligible"] is False
    assert rows[0]["exclusion_code"] == "legacy_trajectory_schema"


def test_duplicate_trajectory_ids_are_rejected():
    with pytest.raises(DatasetIntegrityError, match="Duplicate trajectory_id"):
        build_labeled_episode_dataset([_trajectory(), _trajectory()], [_outcome()])


def test_writer_creates_dataset_and_manifest(tmp_path):
    trajectory_path = tmp_path / "trajectories.jsonl"
    outcome_path = tmp_path / "outcomes.jsonl"
    trajectory_path.write_text(json.dumps(_trajectory()) + "\n", encoding="utf-8")
    outcome_path.write_text(json.dumps(_outcome()) + "\n", encoding="utf-8")
    output_dir = tmp_path / "dataset"
    write_labeled_episode_dataset(
        trajectories_path=trajectory_path,
        outcomes_path=outcome_path,
        output_dir=output_dir,
    )
    assert (output_dir / "reward_labelled_episodes.jsonl").is_file()
    assert (output_dir / "manifest.json").is_file()


def test_versioned_estimated_provider_cost_is_joined():
    cost = {
        "trajectory_id": "traj-1",
        "provider_cost": 0.00012,
        "measurement": "estimated",
        "currency": "USD",
        "source_id": "provider-pricing-page",
        "source_version": "2026-12-02",
        "provider_cost_budget": 0.01,
    }
    rows, _ = build_labeled_episode_dataset([_trajectory()], [_outcome()], [cost])
    assert rows[0]["costs"]["provider_cost"] == 0.00012
    assert rows[0]["costs"]["provider_cost_measurement"] == "estimated"
    assert rows[0]["reward_vector"]["provider_cost_currency"] == "USD"


def test_mismatched_outcome_request_id_is_rejected():
    label = _outcome() | {"request_id": "some-other-request"}
    with pytest.raises(DatasetIntegrityError, match="request_id does not match"):
        build_labeled_episode_dataset([_trajectory()], [label])


def test_missing_outcome_request_id_is_bound_from_matching_trajectory():
    rows, _ = build_labeled_episode_dataset([_trajectory()], [_outcome()])
    assert rows[0]["request_id"] == "req-1"
    assert rows[0]["reward_vector"]["request_id"] == "req-1"


def test_repeated_terminal_response_is_deduplicated_by_call_id():
    row = _trajectory()
    repeated = {
        "call_id": "call-1",
        "token_usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "is_estimated": False,
            "is_unknown": False,
        },
    }
    row["steps"].append({"action": "ACCEPT_RESPONSE", "response": repeated})
    row["steps"][0]["response"] = repeated

    rows, _ = build_labeled_episode_dataset([row], [_outcome()])

    assert rows[0]["costs"]["total_tokens"] == 15
    assert rows[0]["costs"]["token_measurement"] == "exact"


def test_conflicting_duplicate_response_usage_remains_unknown():
    row = _trajectory()
    row["steps"].append(
        {
            "action": "ACCEPT_RESPONSE",
            "response": {
                "call_id": "call-1",
                "token_usage": {
                    "prompt_tokens": 99,
                    "completion_tokens": 5,
                    "total_tokens": 104,
                    "is_estimated": False,
                    "is_unknown": False,
                },
            },
        }
    )
    row["steps"][0]["response"]["call_id"] = "call-1"

    rows, _ = build_labeled_episode_dataset([row], [_outcome()])

    assert rows[0]["costs"]["total_tokens"] is None
    assert rows[0]["costs"]["token_measurement"] == "unknown"


def test_writer_refuses_to_overwrite_non_empty_output_directory(tmp_path):
    trajectory_path = tmp_path / "trajectories.jsonl"
    outcome_path = tmp_path / "outcomes.jsonl"
    trajectory_path.write_text(json.dumps(_trajectory()) + "\n", encoding="utf-8")
    outcome_path.write_text(json.dumps(_outcome()) + "\n", encoding="utf-8")
    output_dir = tmp_path / "dataset"
    output_dir.mkdir()
    existing = output_dir / "previous-run.txt"
    existing.write_text("keep this file", encoding="utf-8")

    with pytest.raises(DatasetIntegrityError, match="must be empty"):
        write_labeled_episode_dataset(
            trajectories_path=trajectory_path,
            outcomes_path=outcome_path,
            output_dir=output_dir,
        )

    assert existing.read_text(encoding="utf-8") == "keep this file"
