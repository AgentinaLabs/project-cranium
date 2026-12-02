from __future__ import annotations

import pytest
from benchmarks.m6.analyze_runs import (
    ReportCompatibilityError,
    build_matched_comparison,
)


def _report(provider: str, first_success: bool = True) -> dict:
    results = [
        {
            "strategy": "direct_single_call",
            "task_id": "task-a",
            "task_success": first_success,
            "task_outcome_class": "determinate",
        },
        {
            "strategy": "direct_single_call",
            "task_id": "task-b",
            "task_success": False,
            "task_outcome_class": "determinate",
        },
        {
            "strategy": "cranium_rule",
            "task_id": "task-a",
            "task_success": True,
            "task_outcome_class": "determinate",
        },
        {
            "strategy": "cranium_rule",
            "task_id": "task-b",
            "task_success": True,
            "task_outcome_class": "determinate",
        },
    ]
    return {
        "status": "live_provider_completed",
        "provider": provider,
        "model_id": f"{provider}-test-model",
        "benchmark": "cranium_m6_cross_provider",
        "task_dataset": "cranium-answerability-tasks-v1.1",
        "evaluator_version": "cranium-answerability-evaluator-v1.1",
        "configuration": {
            "task_dataset_sha256": "same-dataset-hash",
            "strategies": ["direct_single_call", "cranium_rule"],
            "max_calls_per_task": 3,
            "max_cumulative_tokens": 2048,
            "timeout_seconds_per_call": 45.0,
            "max_output_tokens": 128,
            "temperature": None,
            "temperature_mode": "provider_default_parameter_omitted",
            "m6_protocol_version": "m6-protocol-1.3",
            "max_total_calls_cap": 8,
        },
        "seed": 20261202,
        "strategy_order_by_task": {
            "task-a": ["direct_single_call", "cranium_rule"],
            "task-b": ["cranium_rule", "direct_single_call"],
        },
        "summary_by_strategy": {},
        "results": results,
    }


def test_matched_comparison_requires_same_dataset_and_configuration():
    comparison = build_matched_comparison([_report("provider-a"), _report("provider-b", False)])

    assert comparison["task_ids"] == ["task-a", "task-b"]
    assert len(comparison["paired_task_success_differences"]) == 2
    first = comparison["paired_task_success_differences"][0]
    assert first["interpretation"] == (
        "exploratory_paired_statistics_not_a_causal_or_superiority_claim"
    )
    assert first["paired_outcome_counts"] == {
        "comparison_provider_wins": 0,
        "reference_provider_wins": 0,
        "paired_ties": 2,
        "both_success": 2,
        "both_failure": 0,
    }
    assert first["exact_mcnemar_p_value"] == 1.0
    assert first["holm_adjusted_p_value"] == 1.0
    assert first["paired_bootstrap_95_percent_interval"] is not None
    assert first["sample_size_warning"] == (
        "fewer_than_30_matched_determinate_tasks_exploratory_only"
    )

    direct = next(
        row
        for row in comparison["paired_task_success_differences"]
        if row["strategy"] == "direct_single_call"
    )
    assert direct["task_level_differences"] == {"task-a": -1, "task-b": 0}
    assert direct["paired_outcome_counts"] == {
        "comparison_provider_wins": 0,
        "reference_provider_wins": 1,
        "paired_ties": 1,
        "both_success": 0,
        "both_failure": 1,
    }
    assert direct["exact_mcnemar_p_value"] == 1.0


def test_matched_comparison_rejects_different_dataset_hashes():
    left = _report("provider-a")
    right = _report("provider-b")
    right["configuration"]["task_dataset_sha256"] = "different"

    with pytest.raises(ReportCompatibilityError, match="different task dataset content"):
        build_matched_comparison([left, right])


def test_matched_comparison_rejects_different_budget_settings():
    left = _report("provider-a")
    right = _report("provider-b")
    right["configuration"]["max_calls_per_task"] = 2

    with pytest.raises(ReportCompatibilityError, match="max_calls_per_task"):
        build_matched_comparison([left, right])


def test_matched_comparison_rejects_different_strategy_order_seed():
    left = _report("provider-a")
    right = _report("provider-b")
    right["seed"] = 77

    with pytest.raises(ReportCompatibilityError, match="same strategy-order seed"):
        build_matched_comparison([left, right])


def test_matched_comparison_rejects_duplicate_provider_runs():
    with pytest.raises(ReportCompatibilityError, match="different provider"):
        build_matched_comparison([_report("provider-a"), _report("provider-a")])


def test_matched_comparison_rejects_sampling_mode_mismatch():
    left = _report("provider-a")
    right = _report("provider-b")
    right["configuration"]["temperature_mode"] = "explicit_value"

    with pytest.raises(ReportCompatibilityError, match="temperature_mode"):
        build_matched_comparison([left, right])


def test_matched_comparison_excludes_infrastructure_and_constraint_rows_from_quality_delta():
    left = _report("provider-a")
    right = _report("provider-b")
    right["results"][1]["task_outcome_class"] = "infrastructure_failure"
    right["results"][1]["task_success"] = False

    comparison = build_matched_comparison([left, right])
    direct = next(
        row
        for row in comparison["paired_task_success_differences"]
        if row["strategy"] == "direct_single_call"
    )

    assert direct["candidate_tasks"] == 2
    assert direct["matched_determinate_tasks"] == 1
    assert direct["task_level_differences"] == {"task-a": 0}
    assert direct["excluded_task_classes"]["comparison_provider"]["infrastructure_failure"] == 1


def test_matched_comparison_requires_identical_split_manifest_provenance():
    left = _report("provider-a")
    right = _report("provider-b")
    split = {
        "split_id": "pilot-seed-1",
        "split_name": "test",
        "manifest_sha256": "same-manifest",
        "source_dataset_sha256": "same-dataset-hash",
        "task_ids": ["task-a", "task-b"],
    }
    left["split_provenance"] = dict(split)
    right["split_provenance"] = dict(split)
    right["split_provenance"]["manifest_sha256"] = "different-manifest"

    with pytest.raises(ReportCompatibilityError, match="different split provenance"):
        build_matched_comparison([left, right])


def test_matched_comparison_rejects_split_and_non_split_report_mixing():
    left = _report("provider-a")
    right = _report("provider-b")
    left["split_provenance"] = {
        "split_id": "pilot-seed-1",
        "split_name": "test",
        "manifest_sha256": "same-manifest",
        "source_dataset_sha256": "same-dataset-hash",
        "task_ids": ["task-a", "task-b"],
    }

    with pytest.raises(ReportCompatibilityError, match="mix split-manifest"):
        build_matched_comparison([left, right])


def test_matched_comparison_accepts_and_preserves_identical_split_provenance():
    left = _report("provider-a")
    right = _report("provider-b")
    split = {
        "split_id": "pilot-seed-1",
        "split_name": "test",
        "manifest_sha256": "same-manifest",
        "source_dataset_sha256": "same-dataset-hash",
        "task_ids": ["task-a", "task-b"],
    }
    left["split_provenance"] = dict(split)
    right["split_provenance"] = dict(split)

    comparison = build_matched_comparison([left, right])

    assert comparison["split_provenance"] == split
    assert comparison["schema_version"] == "1.2"


def test_matched_comparison_rejects_different_evaluator_versions():
    left = _report("provider-a")
    right = _report("provider-b")
    right["evaluator_version"] = "cranium-answerability-evaluator-v1.0"

    with pytest.raises(ReportCompatibilityError, match="different evaluator versions"):
        build_matched_comparison([left, right])
