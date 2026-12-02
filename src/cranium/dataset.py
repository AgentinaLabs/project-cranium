"""Build audited, reward-labelled episode datasets from Cranium JSONL records.

The builder joins privacy-minimized gateway trajectories with independently
created OutcomeAssessment labels. It preserves unknown measurements and excluded
rows. It does not turn historical trajectories into PPO rollouts: PPO requires
on-policy log-probabilities/values that are intentionally not persisted in the
privacy-minimized gateway trajectory schema.

CLI::

    python -m cranium.dataset \
        --trajectories artifacts/trajectories/episodes.jsonl \
        --outcomes artifacts/labels/outcomes.jsonl \
        --output-dir artifacts/datasets/reward-labelled-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cranium.reward import (
    EpisodeCostMetrics,
    MeasurementQuality,
    OutcomeAssessment,
    OutcomeStatus,
    ProviderCostAssessment,
    RewardVector,
    build_reward_vector,
)

DATASET_SCHEMA_VERSION = 1
BUILDER_VERSION = "0.1.0"


class DatasetIntegrityError(ValueError):
    """Raised when JSONL inputs contain ambiguous or invalid identities."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetIntegrityError(
                    f"Invalid JSON in {path} at line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(item, dict):
                raise DatasetIntegrityError(
                    f"Expected a JSON object in {path} at line {line_number}"
                )
            records.append(item)
    return records


def _unique_index(
    records: Iterable[dict[str, Any]], key: str, source: str
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records, start=1):
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise DatasetIntegrityError(f"{source} record {index} has no valid {key}")
        if value in indexed:
            raise DatasetIntegrityError(f"Duplicate {key} in {source}: {value}")
        indexed[value] = record
    return indexed


def _assessment_from_dict(item: dict[str, Any]) -> OutcomeAssessment:
    try:
        payload = dict(item)
        status = payload.get("status")
        if isinstance(status, str):
            payload["status"] = OutcomeStatus(status)
        return OutcomeAssessment(**payload)
    except (TypeError, ValueError) as exc:
        raise DatasetIntegrityError(f"Invalid outcome assessment: {exc}") from exc


def _provider_cost_from_dict(item: dict[str, Any]) -> ProviderCostAssessment:
    try:
        payload = dict(item)
        measurement = payload.get("measurement")
        if isinstance(measurement, str):
            payload["measurement"] = MeasurementQuality(measurement)
        return ProviderCostAssessment(**payload)
    except (TypeError, ValueError) as exc:
        raise DatasetIntegrityError(f"Invalid provider-cost assessment: {exc}") from exc


def _token_measurement(trajectory: dict[str, Any]) -> tuple[int | None, MeasurementQuality]:
    attempts = trajectory.get("provider_attempts")
    successes = trajectory.get("successful_responses", trajectory.get("calls_made"))
    if not isinstance(attempts, int) or isinstance(attempts, bool):
        return None, MeasurementQuality.UNKNOWN
    if not isinstance(successes, int) or isinstance(successes, bool):
        return None, MeasurementQuality.UNKNOWN
    if attempts < successes or attempts < 0 or successes < 0:
        raise DatasetIntegrityError(
            "Trajectory provider_attempts/successful_responses are inconsistent"
        )
    # A timed-out/failed attempt may have consumed tokens even when no response
    # was returned. Never treat those provider-side units as zero.
    if attempts > successes:
        return None, MeasurementQuality.UNKNOWN

    # A completed response is recorded on its CALL_MODEL step and can be
    # repeated on the terminal ACCEPT_RESPONSE step. De-duplicate by call_id;
    # otherwise accepted episodes would appear to have more responses than the
    # gateway actually received and their token usage would be marked unknown.
    response_by_call: dict[str, dict[str, Any]] = {}
    response_without_id = False
    conflicting_duplicate = False
    for step in trajectory.get("steps", []):
        if not isinstance(step, dict):
            continue
        response = step.get("response")
        if not isinstance(response, dict):
            continue
        call_id = response.get("call_id")
        usage = response.get("token_usage")
        if not isinstance(call_id, str) or not call_id.strip() or not isinstance(usage, dict):
            response_without_id = True
            continue
        previous = response_by_call.get(call_id)
        if previous is not None and previous != usage:
            conflicting_duplicate = True
        else:
            response_by_call[call_id] = usage

    if successes == 0 and attempts == 0:
        return 0, MeasurementQuality.EXACT
    if response_without_id or conflicting_duplicate or len(response_by_call) != successes:
        return None, MeasurementQuality.UNKNOWN

    total = 0
    estimated = False
    for usage in response_by_call.values():
        if usage.get("is_unknown") is True:
            return None, MeasurementQuality.UNKNOWN
        value = usage.get("total_tokens")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None, MeasurementQuality.UNKNOWN
        total += value
        estimated = estimated or usage.get("is_estimated") is True
    return total, MeasurementQuality.ESTIMATED if estimated else MeasurementQuality.EXACT


def _costs_from_trajectory(
    trajectory: dict[str, Any],
    provider_cost: ProviderCostAssessment | None = None,
) -> EpisodeCostMetrics | None:
    provider_attempts = trajectory.get("provider_attempts")
    call_budget = trajectory.get("call_budget")
    successful = trajectory.get("successful_responses", trajectory.get("calls_made"))
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in (provider_attempts, successful)
    ):
        return None
    if isinstance(call_budget, bool) or not isinstance(call_budget, int) or call_budget < 1:
        return None
    steps = trajectory.get("steps")
    if not isinstance(steps, list):
        return None
    model_call_actions = sum(
        1 for step in steps if isinstance(step, dict) and step.get("action") == "CALL_MODEL"
    )
    if provider_attempts > model_call_actions:
        raise DatasetIntegrityError(
            "Trajectory provider attempts exceed CALL_MODEL policy decisions"
        )
    total_tokens, token_quality = _token_measurement(trajectory)
    elapsed_seconds = trajectory.get("elapsed_seconds")
    if (
        isinstance(elapsed_seconds, bool)
        or not isinstance(elapsed_seconds, (int, float))
        or not math.isfinite(float(elapsed_seconds))
        or elapsed_seconds < 0
    ):
        return None
    token_budget = trajectory.get("token_budget")
    if token_budget is not None and (
        isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 1
    ):
        token_budget = None
    deadline_ms = trajectory.get("deadline_ms")
    if deadline_ms is not None and (
        isinstance(deadline_ms, bool)
        or not isinstance(deadline_ms, (int, float))
        or not math.isfinite(float(deadline_ms))
        or deadline_ms <= 0
    ):
        deadline_ms = None
    return EpisodeCostMetrics(
        model_call_actions=model_call_actions,
        provider_attempts=provider_attempts,
        successful_responses=successful,
        call_budget=call_budget,
        total_tokens=total_tokens,
        token_measurement=token_quality,
        token_budget=token_budget,
        elapsed_ms=float(elapsed_seconds) * 1000.0,
        deadline_ms=float(deadline_ms) if deadline_ms is not None else None,
        provider_cost=(provider_cost.provider_cost if provider_cost else None),
        provider_cost_measurement=(
            provider_cost.measurement if provider_cost else MeasurementQuality.UNKNOWN
        ),
        provider_cost_currency=(provider_cost.currency if provider_cost else None),
        provider_cost_budget=(provider_cost.provider_cost_budget if provider_cost else None),
    )


@dataclass(frozen=True)
class DatasetBuildSummary:
    schema_version: int
    builder_version: str
    created_at: str
    trajectory_records: int
    outcome_records: int
    matched_records: int
    training_eligible_records: int
    excluded_records: int
    missing_outcome_records: int
    orphan_outcome_records: int
    excluded_by_code: dict[str, int]
    trajectory_file_sha256: str
    outcome_file_sha256: str
    output_records: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "builder_version": self.builder_version,
            "created_at": self.created_at,
            "trajectory_records": self.trajectory_records,
            "outcome_records": self.outcome_records,
            "matched_records": self.matched_records,
            "training_eligible_records": self.training_eligible_records,
            "excluded_records": self.excluded_records,
            "missing_outcome_records": self.missing_outcome_records,
            "orphan_outcome_records": self.orphan_outcome_records,
            "excluded_by_code": self.excluded_by_code,
            "trajectory_file_sha256": self.trajectory_file_sha256,
            "outcome_file_sha256": self.outcome_file_sha256,
            "output_records": self.output_records,
            "important_boundary": (
                "This is a reward-labelled episode dataset for auditing/analysis. It is not an "
                "offline PPO replay dataset; persisted trajectories do not contain policy "
                "log-probabilities, value estimates, or action masks. PPO updates require "
                "current on-policy rollouts and the explicit reward handoff API."
            ),
        }


def build_labeled_episode_dataset(
    trajectory_records: Iterable[dict[str, Any]],
    outcome_records: Iterable[dict[str, Any]],
    provider_cost_records: Iterable[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join trajectories with independent labels and derive reward vectors.

    Legacy schema-v1 trajectories and any record without the v2 provider-attempt
    and resource-budget fields are retained as excluded diagnostic rows. No
    missing/unknown resource measurement is coerced to zero.
    """
    trajectories = list(trajectory_records)
    outcomes = list(outcome_records)
    provider_costs = list(provider_cost_records)
    trajectory_index = _unique_index(trajectories, "trajectory_id", "trajectory")
    outcome_index = _unique_index(outcomes, "trajectory_id", "outcome")
    provider_cost_index = _unique_index(provider_costs, "trajectory_id", "provider-cost")
    labels = {key: _assessment_from_dict(value) for key, value in outcome_index.items()}
    cost_labels = {
        key: _provider_cost_from_dict(value) for key, value in provider_cost_index.items()
    }
    output: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    eligible_count = 0
    matched_count = 0
    missing_labels = 0

    for trajectory_id, trajectory in trajectory_index.items():
        base = {
            "dataset_schema_version": DATASET_SCHEMA_VERSION,
            "trajectory_id": trajectory_id,
            "request_id": trajectory.get("request_id"),
            "policy": trajectory.get("policy"),
            "trajectory_schema_version": trajectory.get("schema_version"),
            "trajectory_status": trajectory.get("final_status"),
            "terminal_reason_code": trajectory.get("terminal_reason_code"),
            "transition_count": len(trajectory.get("steps", []))
            if isinstance(trajectory.get("steps"), list)
            else None,
            "ppo_training_mode": "current_on_policy_rollout_only",
            "offline_replay_eligible": False,
        }
        assessment = labels.get(trajectory_id)
        if assessment is None:
            missing_labels += 1
            excluded["missing_outcome_assessment"] += 1
            output.append(
                base
                | {
                    "outcome": None,
                    "costs": None,
                    "provider_cost_assessment": (
                        cost_labels[trajectory_id].to_dict()
                        if trajectory_id in cost_labels
                        else None
                    ),
                    "reward_vector": None,
                    "training_eligible": False,
                    "exclusion_code": "missing_outcome_assessment",
                }
            )
            continue

        matched_count += 1
        if assessment.task_id.strip() == "":
            raise DatasetIntegrityError(f"Outcome label {trajectory_id} has an empty task_id")
        trajectory_request_id = trajectory.get("request_id")
        if assessment.request_id is not None and assessment.request_id != trajectory_request_id:
            raise DatasetIntegrityError(
                f"Outcome request_id does not match trajectory {trajectory_id}"
            )
        if (
            assessment.request_id is None
            and isinstance(trajectory_request_id, str)
            and trajectory_request_id
        ):
            assessment = replace(assessment, request_id=trajectory_request_id)
        schema_version = trajectory.get("schema_version", 0)
        if isinstance(schema_version, bool) or not isinstance(schema_version, int):
            schema_version = 0
        if schema_version < 2:
            excluded["legacy_trajectory_schema"] += 1
            output.append(
                base
                | {
                    "outcome": assessment.to_dict(),
                    "costs": None,
                    "provider_cost_assessment": (
                        cost_labels[trajectory_id].to_dict()
                        if trajectory_id in cost_labels
                        else None
                    ),
                    "reward_vector": None,
                    "training_eligible": False,
                    "exclusion_code": "legacy_trajectory_schema",
                }
            )
            continue

        costs = _costs_from_trajectory(trajectory, cost_labels.get(trajectory_id))
        if costs is None:
            excluded["incomplete_resource_measurements"] += 1
            output.append(
                base
                | {
                    "outcome": assessment.to_dict(),
                    "costs": None,
                    "provider_cost_assessment": (
                        cost_labels[trajectory_id].to_dict()
                        if trajectory_id in cost_labels
                        else None
                    ),
                    "reward_vector": None,
                    "training_eligible": False,
                    "exclusion_code": "incomplete_resource_measurements",
                }
            )
            continue
        vector: RewardVector = build_reward_vector(assessment, costs)
        if vector.training_eligible:
            eligible_count += 1
        else:
            excluded[vector.exclusion_code or "reward_vector_excluded"] += 1
        output.append(
            base
            | {
                "outcome": assessment.to_dict(),
                "costs": costs.to_dict(),
                "provider_cost_assessment": (
                    cost_labels[trajectory_id].to_dict() if trajectory_id in cost_labels else None
                ),
                "reward_vector": vector.to_dict(),
                "training_eligible": vector.training_eligible,
                "exclusion_code": vector.exclusion_code,
            }
        )

    orphan_outcomes = sorted(set(outcome_index) - set(trajectory_index))
    orphan_costs = sorted(set(provider_cost_index) - set(trajectory_index))
    summary = {
        "trajectory_records": len(trajectories),
        "outcome_records": len(outcomes),
        "provider_cost_records": len(provider_costs),
        "matched_provider_cost_records": len(set(provider_cost_index) & set(trajectory_index)),
        "matched_records": matched_count,
        "training_eligible_records": eligible_count,
        "excluded_records": len(output) - eligible_count,
        "missing_outcome_records": missing_labels,
        "orphan_outcome_records": len(orphan_outcomes),
        "orphan_outcome_trajectory_ids": orphan_outcomes,
        "orphan_provider_cost_records": len(orphan_costs),
        "orphan_provider_cost_trajectory_ids": orphan_costs,
        "excluded_by_code": dict(sorted(excluded.items())),
    }
    return output, summary


def write_labeled_episode_dataset(
    *,
    trajectories_path: str | Path,
    outcomes_path: str | Path,
    output_dir: str | Path,
    provider_costs_path: str | Path | None = None,
) -> DatasetBuildSummary:
    """Read JSONL inputs and write an auditable JSONL dataset plus manifest."""
    trajectories_file = Path(trajectories_path)
    outcomes_file = Path(outcomes_path)
    destination = Path(output_dir)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise DatasetIntegrityError(
            f"Output directory must be empty to prevent accidental overwrite: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    trajectory_records = _read_jsonl(trajectories_file)
    outcome_records = _read_jsonl(outcomes_file)
    cost_file = Path(provider_costs_path) if provider_costs_path is not None else None
    provider_cost_records = _read_jsonl(cost_file) if cost_file is not None else []
    output, counts = build_labeled_episode_dataset(
        trajectory_records, outcome_records, provider_cost_records
    )
    dataset_path = destination / "reward_labelled_episodes.jsonl"
    with dataset_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in output:
            handle.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            )
            handle.write("\n")

    summary = DatasetBuildSummary(
        schema_version=DATASET_SCHEMA_VERSION,
        builder_version=BUILDER_VERSION,
        created_at=datetime.now(UTC).isoformat(),
        trajectory_records=counts["trajectory_records"],
        outcome_records=counts["outcome_records"],
        matched_records=counts["matched_records"],
        training_eligible_records=counts["training_eligible_records"],
        excluded_records=counts["excluded_records"],
        missing_outcome_records=counts["missing_outcome_records"],
        orphan_outcome_records=counts["orphan_outcome_records"],
        excluded_by_code=counts["excluded_by_code"],
        trajectory_file_sha256=_sha256(trajectories_file),
        outcome_file_sha256=_sha256(outcomes_file),
        output_records=len(output),
    )
    manifest = summary.to_dict() | {
        "provider_costs_file_sha256": _sha256(cost_file) if cost_file is not None else None,
        "provider_costs_file": cost_file.name if cost_file is not None else None,
        "dataset_file": dataset_path.name,
        "dataset_file_sha256": _sha256(dataset_path),
        "orphan_outcome_trajectory_ids": counts["orphan_outcome_trajectory_ids"],
        "provider_cost_records": counts["provider_cost_records"],
        "matched_provider_cost_records": counts["matched_provider_cost_records"],
        "orphan_provider_cost_records": counts["orphan_provider_cost_records"],
        "orphan_provider_cost_trajectory_ids": counts["orphan_provider_cost_trajectory_ids"],
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--provider-costs", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.trajectories, args.outcomes, args.provider_costs):
        if path is not None and not path.is_file():
            parser.error(f"Input file does not exist: {path}")
    summary = write_labeled_episode_dataset(
        trajectories_path=args.trajectories,
        outcomes_path=args.outcomes,
        output_dir=args.output_dir,
        provider_costs_path=args.provider_costs,
    )
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()
