"""Build exploratory paired statistical comparisons from completed M5/M6 reports.

This tool consumes completed report.json files and never calls providers. It
refuses incompatible datasets/configurations and reports paired differences,
exact McNemar tests, deterministic bootstrap intervals and Holm-adjusted
p-values. These exploratory statistics do not establish causal effects or
provider superiority. Model capability matching remains a study-design duty.

Example::

    python -m benchmarks.m6.analyze_runs \
        --reports benchmarks/m6/gemini/run/report.json \
                  benchmarks/m6/openai/run/report.json \
                  benchmarks/m6/anthropic/run/report.json \
        --output-dir benchmarks/m6/comparisons/first_matched_pilot
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

_MATCHED_CONFIGURATION_FIELDS = (
    "max_calls_per_task",
    "max_cumulative_tokens",
    "timeout_seconds_per_call",
    "max_output_tokens",
    "temperature",
    "temperature_mode",
    "m6_protocol_version",
    "max_total_calls_cap",
)


BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95
STATISTICS_SEED_VERSION = "cranium-m6-bootstrap-v1"


class ReportCompatibilityError(ValueError):
    """Raised when provider reports do not represent a matched experiment."""


def _exact_mcnemar_p_value(comparison_wins: int, reference_wins: int) -> float:
    """Two-sided exact McNemar p-value using the conditional binomial test."""
    discordant = comparison_wins + reference_wins
    if discordant == 0:
        return 1.0
    lower_tail_count = sum(
        math.comb(discordant, value) for value in range(min(comparison_wins, reference_wins) + 1)
    )
    lower_tail_probability = float(Fraction(lower_tail_count, 2**discordant))
    return min(1.0, 2.0 * lower_tail_probability)


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm family-wise adjusted p-values in their original order."""
    if not p_values:
        return []
    for value in p_values:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("p-values must be finite numbers in [0, 1]")
    ordered = sorted(enumerate(p_values), key=lambda item: (item[1], item[0]))
    adjusted = [0.0] * len(p_values)
    running_maximum = 0.0
    total = len(p_values)
    for rank, (original_index, p_value) in enumerate(ordered):
        candidate = min(1.0, (total - rank) * p_value)
        running_maximum = max(running_maximum, candidate)
        adjusted[original_index] = running_maximum
    return adjusted


def _linear_quantile(sorted_values: Sequence[float], quantile: float) -> float:
    """Calculate a linearly interpolated quantile from an already sorted sample."""
    if not sorted_values:
        raise ValueError("Cannot calculate a quantile from an empty sample")
    position = (len(sorted_values) - 1) * quantile
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return float(sorted_values[lower_index])
    fraction = position - lower_index
    lower = sorted_values[lower_index]
    upper = sorted_values[upper_index]
    return float(lower + fraction * (upper - lower))


def _paired_bootstrap_interval(
    differences: Sequence[int],
    *,
    seed_material: str,
) -> dict[str, float] | None:
    """Task-level percentile interval for the mean paired binary-outcome delta.

    Tasks, not provider calls or strategies, are resampled as the paired unit.
    The interval is exploratory; it is not a substitute for a powered study.
    """
    if len(differences) < 2:
        return None
    seed_digest = hashlib.sha256(f"{STATISTICS_SEED_VERSION}:{seed_material}".encode()).digest()
    rng = random.Random(int.from_bytes(seed_digest[:8], "big"))
    sample_size = len(differences)
    bootstrap_means: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        total = sum(rng.choice(differences) for _ in range(sample_size))
        bootstrap_means.append(total / sample_size)
    bootstrap_means.sort()
    alpha = 1.0 - BOOTSTRAP_CONFIDENCE_LEVEL
    return {
        "lower": _linear_quantile(bootstrap_means, alpha / 2.0),
        "upper": _linear_quantile(bootstrap_means, 1.0 - alpha / 2.0),
    }


def _read_report(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read report {path}: {type(exc).__name__}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Report {path} must contain a JSON object")
    if payload.get("status") != "live_provider_completed":
        raise ValueError(f"Report {path} is not marked live_provider_completed")
    for key in ("provider", "model_id", "task_dataset", "configuration", "results"):
        if key not in payload:
            raise ValueError(f"Report {path} is missing '{key}'")
    if not isinstance(payload["configuration"], dict) or not isinstance(payload["results"], list):
        raise ValueError(f"Report {path} has invalid configuration/results fields")
    return payload


def _task_ids(report: Mapping[str, Any]) -> tuple[str, ...]:
    ids = sorted(
        {
            str(row.get("task_id"))
            for row in report["results"]
            if isinstance(row, dict) and isinstance(row.get("task_id"), str)
        }
    )
    if not ids:
        raise ReportCompatibilityError("A provider report contains no task result rows")
    return tuple(ids)


def _strategy_ids(report: Mapping[str, Any]) -> tuple[str, ...]:
    strategies = tuple(sorted(str(item) for item in report["configuration"].get("strategies", [])))
    if not strategies:
        raise ReportCompatibilityError("A provider report contains no configured strategies")
    return strategies


def _result_index(report: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for row in report["results"]:
        if not isinstance(row, dict):
            raise ReportCompatibilityError("Report result rows must be JSON objects")
        task_id = row.get("task_id")
        strategy = row.get("strategy")
        if not isinstance(task_id, str) or not isinstance(strategy, str):
            raise ReportCompatibilityError("Each result row requires string task_id and strategy")
        key = (strategy, task_id)
        if key in indexed:
            raise ReportCompatibilityError(f"Duplicate result row for {key}")
        if not isinstance(row.get("task_success"), bool):
            raise ReportCompatibilityError(f"Result row {key} requires boolean task_success")
        outcome_class = row.get("task_outcome_class")
        if outcome_class not in {"determinate", "infrastructure_failure", "constraint_violation"}:
            raise ReportCompatibilityError(f"Result row {key} requires a valid task_outcome_class")
        indexed[key] = row
    return indexed


def build_matched_comparison(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Validate protocol matching and produce descriptive cross-provider results."""
    if len(reports) < 2:
        raise ValueError("At least two completed provider reports are required")

    providers = [str(report["provider"]) for report in reports]
    if len(providers) != len(set(providers)):
        raise ReportCompatibilityError("Each report must represent a different provider")

    reference = reports[0]
    reference_evaluator = reference.get("evaluator_version")
    if not isinstance(reference_evaluator, str) or not reference_evaluator.strip():
        raise ReportCompatibilityError("Provider reports must include evaluator_version")
    reference_config = reference["configuration"]
    reference_tasks = _task_ids(reference)
    reference_strategies = _strategy_ids(reference)
    reference_dataset_hash = reference_config.get("task_dataset_sha256")
    if not isinstance(reference_dataset_hash, str) or not reference_dataset_hash:
        raise ReportCompatibilityError("Reports must include task_dataset_sha256")
    reference_split = reference.get("split_provenance")
    if reference_split is not None:
        if not isinstance(reference_split, dict):
            raise ReportCompatibilityError("Split provenance must be a JSON object")
        if reference_split.get("source_dataset_sha256") != reference_dataset_hash:
            raise ReportCompatibilityError(
                "Split provenance source hash does not match the benchmark dataset hash"
            )
        manifest_hash = reference_split.get("manifest_sha256")
        split_name = reference_split.get("split_name")
        split_id = reference_split.get("split_id")
        split_task_ids = reference_split.get("task_ids")
        if not all(
            isinstance(value, str) and value for value in (manifest_hash, split_name, split_id)
        ):
            raise ReportCompatibilityError(
                "Split provenance is missing its manifest/split identity"
            )
        if (
            not isinstance(split_task_ids, list)
            or any(not isinstance(task_id, str) for task_id in split_task_ids)
            or tuple(sorted(split_task_ids)) != reference_tasks
        ):
            raise ReportCompatibilityError(
                "Split provenance task IDs do not match the provider result task IDs"
            )

    indexed_by_provider: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for report in reports:
        if report.get("evaluator_version") != reference_evaluator:
            raise ReportCompatibilityError("Provider reports use different evaluator versions")
        if report["task_dataset"] != reference["task_dataset"]:
            raise ReportCompatibilityError("Provider reports use different task dataset IDs")
        config = report["configuration"]
        if config.get("task_dataset_sha256") != reference_dataset_hash:
            raise ReportCompatibilityError("Provider reports use different task dataset content")
        if _task_ids(report) != reference_tasks:
            raise ReportCompatibilityError("Provider reports use different task ID sets")
        split_provenance = report.get("split_provenance")
        if (split_provenance is None) != (reference_split is None):
            raise ReportCompatibilityError(
                "Provider reports mix split-manifest and non-split task selections"
            )
        if reference_split is not None:
            if not isinstance(split_provenance, dict):
                raise ReportCompatibilityError("Split provenance must be a JSON object")
            for field in ("split_id", "split_name", "manifest_sha256", "source_dataset_sha256"):
                if split_provenance.get(field) != reference_split.get(field):
                    raise ReportCompatibilityError(
                        f"Provider reports use different split provenance: {field}"
                    )
            if (
                not isinstance(split_provenance.get("task_ids"), list)
                or any(
                    not isinstance(task_id, str) for task_id in split_provenance.get("task_ids", [])
                )
                or tuple(sorted(split_provenance["task_ids"])) != reference_tasks
            ):
                raise ReportCompatibilityError(
                    "Split provenance task IDs do not match the provider result task IDs"
                )
        if _strategy_ids(report) != reference_strategies:
            raise ReportCompatibilityError("Provider reports use different strategy sets")
        for field in _MATCHED_CONFIGURATION_FIELDS:
            if config.get(field) != reference_config.get(field):
                raise ReportCompatibilityError(
                    f"Provider reports have mismatched benchmark configuration: {field}"
                )
        if report.get("seed") != reference.get("seed"):
            raise ReportCompatibilityError("Provider reports must use the same strategy-order seed")
        if report.get("strategy_order_by_task") != reference.get("strategy_order_by_task"):
            raise ReportCompatibilityError(
                "Provider reports must use the same per-task strategy order"
            )
        indexed = _result_index(report)
        expected_keys = {
            (strategy, task_id) for strategy in reference_strategies for task_id in reference_tasks
        }
        if set(indexed) != expected_keys:
            missing = sorted(expected_keys - set(indexed))
            extra = sorted(set(indexed) - expected_keys)
            raise ReportCompatibilityError(
                f"Provider {report['provider']} has incomplete result coverage; "
                f"missing={missing}, extra={extra}"
            )
        indexed_by_provider[str(report["provider"])] = indexed

    provider_summaries: list[dict[str, Any]] = []
    for report in reports:
        provider = str(report["provider"])
        strategy_rows = report.get("summary_by_strategy", {})
        indexed = indexed_by_provider[provider]
        strategy_coverage: dict[str, dict[str, int]] = {}
        for strategy in reference_strategies:
            strategy_rows_indexed = [indexed[(strategy, task_id)] for task_id in reference_tasks]
            strategy_coverage[strategy] = {
                outcome_class: sum(
                    row["task_outcome_class"] == outcome_class for row in strategy_rows_indexed
                )
                for outcome_class in (
                    "determinate",
                    "infrastructure_failure",
                    "constraint_violation",
                )
            }
        provider_summaries.append(
            {
                "provider": provider,
                "model_id": report["model_id"],
                "benchmark": report.get("benchmark"),
                "completed_at_utc": report.get("completed_at_utc"),
                "strategies": {
                    strategy: strategy_rows.get(strategy, {}) for strategy in reference_strategies
                },
                "outcome_coverage_by_strategy": strategy_coverage,
                "pricing": {
                    "input_price_per_million": report["configuration"].get(
                        "input_price_per_million"
                    ),
                    "output_price_per_million": report["configuration"].get(
                        "output_price_per_million"
                    ),
                    "currency": report["configuration"].get("price_currency"),
                    "price_schedule_id": report["configuration"].get("price_schedule_id"),
                },
            }
        )

    paired_differences: list[dict[str, Any]] = []
    for strategy in reference_strategies:
        for left_index, left_provider in enumerate(providers):
            for right_provider in providers[left_index + 1 :]:
                left = indexed_by_provider[left_provider]
                right = indexed_by_provider[right_provider]
                scored_task_ids = [
                    task_id
                    for task_id in reference_tasks
                    if left[(strategy, task_id)]["task_outcome_class"] == "determinate"
                    and right[(strategy, task_id)]["task_outcome_class"] == "determinate"
                ]
                differences = {
                    task_id: int(right[(strategy, task_id)]["task_success"])
                    - int(left[(strategy, task_id)]["task_success"])
                    for task_id in scored_task_ids
                }
                difference_values = list(differences.values())
                comparison_wins = sum(value == 1 for value in difference_values)
                reference_wins = sum(value == -1 for value in difference_values)
                paired_ties = sum(value == 0 for value in difference_values)
                both_success = sum(
                    left[(strategy, task_id)]["task_success"]
                    and right[(strategy, task_id)]["task_success"]
                    for task_id in scored_task_ids
                )
                both_failure = sum(
                    not left[(strategy, task_id)]["task_success"]
                    and not right[(strategy, task_id)]["task_success"]
                    for task_id in scored_task_ids
                )
                seed_material = "|".join(
                    [strategy, left_provider, right_provider, *scored_task_ids]
                )
                bootstrap_interval = _paired_bootstrap_interval(
                    difference_values, seed_material=seed_material
                )
                excluded_task_classes = {
                    "reference_provider": {
                        outcome_class: sum(
                            left[(strategy, task_id)]["task_outcome_class"] == outcome_class
                            for task_id in reference_tasks
                        )
                        for outcome_class in ("infrastructure_failure", "constraint_violation")
                    },
                    "comparison_provider": {
                        outcome_class: sum(
                            right[(strategy, task_id)]["task_outcome_class"] == outcome_class
                            for task_id in reference_tasks
                        )
                        for outcome_class in ("infrastructure_failure", "constraint_violation")
                    },
                }
                paired_differences.append(
                    {
                        "strategy": strategy,
                        "reference_provider": left_provider,
                        "comparison_provider": right_provider,
                        "candidate_tasks": len(reference_tasks),
                        "matched_determinate_tasks": len(differences),
                        "excluded_task_classes": excluded_task_classes,
                        "mean_task_success_difference": (
                            sum(difference_values) / len(difference_values)
                            if difference_values
                            else None
                        ),
                        "paired_outcome_counts": {
                            "comparison_provider_wins": comparison_wins,
                            "reference_provider_wins": reference_wins,
                            "paired_ties": paired_ties,
                            "both_success": both_success,
                            "both_failure": both_failure,
                        },
                        "exact_mcnemar_p_value": _exact_mcnemar_p_value(
                            comparison_wins, reference_wins
                        ),
                        "holm_adjusted_p_value": None,
                        "paired_bootstrap_95_percent_interval": bootstrap_interval,
                        "sample_size_warning": (
                            "fewer_than_30_matched_determinate_tasks_exploratory_only"
                            if len(difference_values) < 30
                            else None
                        ),
                        "bootstrap_replicates": (
                            BOOTSTRAP_REPLICATES if bootstrap_interval is not None else 0
                        ),
                        "bootstrap_seed_version": STATISTICS_SEED_VERSION,
                        "task_level_differences": differences,
                        "interpretation": (
                            "exploratory_paired_statistics_not_a_causal_or_superiority_claim"
                        ),
                    }
                )

    adjusted_p_values = _holm_adjust([row["exact_mcnemar_p_value"] for row in paired_differences])
    for row, adjusted_p_value in zip(paired_differences, adjusted_p_values, strict=True):
        row["holm_adjusted_p_value"] = adjusted_p_value

    return {
        "schema_version": "1.2",
        "analysis_id": "cranium-m6-matched-exploratory-statistical-comparison",
        "statistical_analysis": {
            "paired_effect": "comparison_provider_success_minus_reference_provider_success",
            "exact_test": "two_sided_exact_mcnemar_conditional_binomial_test",
            "confidence_interval": "task_level_nonparametric_percentile_bootstrap",
            "confidence_level": BOOTSTRAP_CONFIDENCE_LEVEL,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed_version": STATISTICS_SEED_VERSION,
            "multiple_comparison_correction": (
                "holm_bonferroni_across_all_provider_pair_by_strategy_tests"
            ),
            "small_sample_warning_threshold": 30,
            "interpretation": "exploratory_only; no causal or superiority claim",
        },
        "created_at_utc": datetime.now(UTC).isoformat(),
        "task_dataset": reference["task_dataset"],
        "task_dataset_sha256": reference_dataset_hash,
        "evaluator_version": reference_evaluator,
        "split_provenance": reference_split,
        "task_ids": list(reference_tasks),
        "strategies": list(reference_strategies),
        "matched_configuration": {
            field: reference_config.get(field) for field in _MATCHED_CONFIGURATION_FIELDS
        },
        "strategy_order_seed": reference.get("seed"),
        "providers": provider_summaries,
        "paired_task_success_differences": paired_differences,
        "limitations": [
            (
                "Paired task-success differences include only tasks with determinate "
                "outcomes for both providers; infrastructure failures and constraint "
                "violations are shown separately."
            ),
            (
                "Paired tests and bootstrap intervals are exploratory; the current "
                "small constructed task set is not a powered confirmatory study."
            ),
            (
                "Exact McNemar tests assume independent task units; clustered or "
                "category-dependent tasks may violate that assumption."
            ),
            (
                "Holm adjustment controls the family-wise error rate for the reported "
                "provider-pair-by-strategy tests but does not repair design or sampling "
                "limitations."
            ),
            "Comparison is not causal and does not establish provider superiority.",
            "Provider model IDs may not be capability-matched even when tasks and budgets match.",
            (
                "Small constructed answerability tasks do not measure broad semantic "
                "quality or calibration."
            ),
            (
                "Provider-specific pricing, cached-token rates, and actual invoices "
                "require separate reconciliation."
            ),
            "Model versions and provider service conditions can change between run dates.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    reports = [_read_report(path) for path in args.reports]
    comparison = build_matched_comparison(reports)
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error(
            f"Output directory must be an empty directory to prevent "
            f"overwriting prior analysis: {args.output_dir}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "matched_comparison.json"
    json_path.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    csv_path = args.output_dir / "paired_task_success_differences.csv"
    rows = comparison["paired_task_success_differences"]
    fieldnames = [
        "strategy",
        "reference_provider",
        "comparison_provider",
        "candidate_tasks",
        "matched_determinate_tasks",
        "excluded_task_classes",
        "mean_task_success_difference",
        "paired_outcome_counts",
        "exact_mcnemar_p_value",
        "holm_adjusted_p_value",
        "paired_bootstrap_95_percent_interval",
        "sample_size_warning",
        "bootstrap_replicates",
        "bootstrap_seed_version",
        "task_level_differences",
        "interpretation",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                row
                | {
                    "paired_outcome_counts": json.dumps(
                        row["paired_outcome_counts"], sort_keys=True
                    ),
                    "paired_bootstrap_95_percent_interval": json.dumps(
                        row["paired_bootstrap_95_percent_interval"], sort_keys=True
                    ),
                    "task_level_differences": json.dumps(
                        row["task_level_differences"], sort_keys=True
                    ),
                }
            )
    print(json.dumps({"json": str(json_path), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
