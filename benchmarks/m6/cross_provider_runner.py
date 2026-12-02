"""Provider-agnostic M6 live benchmark runner.

Run the same fixed answerability tasks and four controller strategies against
Gemini, OpenAI Responses, or Anthropic Messages. Every provider run requires an
explicit model ID, a locally configured provider API key, a caller-specified
maximum request cap, and --confirm-live-run. This module performs no API calls
when imported.

Examples (from the repository root)::

    python -m benchmarks.m6.cross_provider_runner --provider openai \\
        --model gpt-example --max-total-calls 30 --confirm-live-run

    python -m benchmarks.m6.cross_provider_runner --provider anthropic \\
        --model claude-example --max-total-calls 30 --confirm-live-run

Use the exact model IDs enabled for the selected provider account. Do not pass
API keys on the command line; use OPENAI_API_KEY, ANTHROPIC_API_KEY, or
GEMINI_API_KEY in the process environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.m5.live_runner import (
    DEFAULT_PPO_CHECKPOINT,
    DEFAULT_STRATEGIES,
    DEFAULT_TASK_IDS,
    load_task_dataset,
    run_live_benchmark,
    select_tasks,
    worst_case_calls,
    write_live_run_artifacts,
)
from cranium.adapters.base import ModelAdapter
from cranium.adapters.registry import (
    create_provider_adapter,
    get_provider_spec,
    provider_names,
)

ROOT = Path(__file__).resolve().parents[2]


def _provider_adapter(provider: str) -> tuple[Callable[[], ModelAdapter], str]:
    """Resolve a lazy provider adapter factory without making a network request."""
    get_provider_spec(provider)
    return lambda: create_provider_adapter(provider), provider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=provider_names(), required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--task-file", type=Path, default=ROOT / "benchmarks" / "m5" / "live_tasks.json"
    )
    parser.add_argument("--task-ids", default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "validation", "test"), default=None)
    parser.add_argument("--strategies", default=",".join(DEFAULT_STRATEGIES))
    parser.add_argument("--max-calls-per-task", type=int, default=3)
    parser.add_argument("--max-cumulative-tokens", type=int, default=2048)
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--max-total-calls", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_PPO_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--input-price-per-million", type=float, default=None)
    parser.add_argument("--output-price-per-million", type=float, default=None)
    parser.add_argument("--price-currency", default="USD")
    parser.add_argument("--price-schedule-id", default=None)
    parser.add_argument("--save-responses", action="store_true")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--confirm-live-run", action="store_true")
    return parser


def run_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Validate all local prerequisites and execute one provider's bounded run."""
    if not args.confirm_live_run:
        parser.error("Live calls are disabled by default; pass --confirm-live-run explicitly.")

    provider_spec = get_provider_spec(args.provider)
    provider_id = provider_spec.provider_id
    key_env = provider_spec.api_key_env
    model_env = provider_spec.model_env
    model_id = (args.model or os.getenv(model_env) or "").strip()
    if not model_id:
        parser.error(f"Supply --model or set {model_env}.")
    if not os.getenv(key_env):
        parser.error(f"Set {key_env} in the local environment; never pass keys as CLI arguments.")

    if args.max_calls_per_task < 1 or args.max_output_tokens < 1:
        parser.error("Call and output-token limits must be positive.")
    if args.max_cumulative_tokens < 1:
        parser.error("--max-cumulative-tokens must be positive.")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be finite and positive.")
    if not isinstance(args.price_currency, str) or not args.price_currency.strip():
        parser.error("--price-currency must be non-empty.")
    if (args.input_price_per_million is None) != (args.output_price_per_million is None):
        parser.error("Provide both input and output token prices or neither.")
    if args.input_price_per_million is not None:
        if not args.price_schedule_id:
            parser.error("--price-schedule-id is required when estimating provider cost.")
        if any(
            not math.isfinite(value) or value < 0
            for value in (args.input_price_per_million, args.output_price_per_million)
        ):
            parser.error("Token prices must be finite and non-negative.")

    strategies = tuple(item.strip() for item in args.strategies.split(",") if item.strip())
    split_provenance = None
    try:
        task_dataset = load_task_dataset(args.task_file)
        if args.split_manifest is not None:
            if args.split is None:
                parser.error("--split is required when --split-manifest is supplied.")
            if args.task_ids is not None:
                parser.error("Use either --task-ids or --split-manifest/--split, not both.")
            from benchmarks.m5.split_dataset import resolve_split

            requested_ids, split_provenance = resolve_split(
                args.split_manifest, task_dataset, args.split
            )
        else:
            if args.split is not None:
                parser.error("--split requires --split-manifest.")
            requested_ids = (
                DEFAULT_TASK_IDS
                if args.task_ids is None
                else tuple(item.strip() for item in args.task_ids.split(",") if item.strip())
            )
        tasks = select_tasks(list(task_dataset.tasks), tuple(requested_ids))
        required_calls = worst_case_calls(len(tasks), strategies, args.max_calls_per_task)
    except (ValueError, OSError) as exc:
        parser.error(f"Task dataset is invalid: {type(exc).__name__}: {exc}")
    if args.max_total_calls < required_calls:
        parser.error(
            f"--max-total-calls={args.max_total_calls} is below the computed worst-case "
            f"request budget of {required_calls}."
        )
    if "ppo" in strategies and not args.checkpoint.is_file():
        parser.error(f"PPO checkpoint not found: {args.checkpoint}")

    output_dir = args.output_dir or (
        ROOT / "benchmarks" / "m6" / args.provider / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error(
            f"Output directory must be an empty directory to prevent "
            f"mixing provider runs: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        adapter_factory, adapter_name = _provider_adapter(args.provider)
        preflight = adapter_factory()
        try:
            if not preflight.supports_model(model_id):
                parser.error(
                    f"Model '{model_id}' is not accepted by the {args.provider} adapter. "
                    "Use an exact model ID supported by the provider adapter."
                )
        finally:
            preflight.close()
    except SystemExit:
        raise
    except Exception as exc:
        parser.error(f"{args.provider} adapter preflight failed ({type(exc).__name__}): {exc}")

    if "ppo" in strategies:
        try:
            from cranium.controller.ppo import PPOPolicy

            policy = PPOPolicy.load(args.checkpoint, device="cpu", collect_rollouts=False)
            del policy
        except Exception as exc:
            parser.error(f"PPO checkpoint preflight failed ({type(exc).__name__}): {exc}")

    report = run_live_benchmark(
        tasks=tasks,
        strategies=strategies,
        model_id=model_id,
        max_calls_per_task=args.max_calls_per_task,
        max_cumulative_tokens=args.max_cumulative_tokens,
        timeout_seconds=args.timeout_seconds,
        max_output_tokens=args.max_output_tokens,
        checkpoint=args.checkpoint,
        max_total_calls=args.max_total_calls,
        adapter_factory=adapter_factory,
        seed=args.seed,
        input_price_per_million=args.input_price_per_million,
        output_price_per_million=args.output_price_per_million,
        price_currency=args.price_currency,
        price_schedule_id=args.price_schedule_id,
        save_responses=args.save_responses,
        provider_id=provider_id,
        benchmark_id="cranium_m6_cross_provider",
        dataset_id=task_dataset.dataset_id,
        dataset_sha256=task_dataset.sha256,
        dataset_file_name=task_dataset.file_name,
        dataset_provenance=task_dataset.provenance,
        # Omit sampling parameters across providers. The latest Anthropic Messages
        # API removed them; the provider-native defaults may differ across vendors.
        temperature=None,
    )
    report["provider_adapter"] = adapter_name
    if split_provenance is not None:
        report["split_provenance"] = split_provenance
    report["configuration"]["m6_protocol_version"] = "m6-protocol-1.3"
    report["cross_provider_protocol"] = {
        "protocol_version": "m6-protocol-1.3",
        "provider_api_version": ("2026-10-21" if provider_id == "anthropic_messages_api" else None),
        "task_dataset": report["task_dataset"],
        "task_ids": [task.task_id for task in tasks],
        "split_provenance": split_provenance,
        "strategies": list(strategies),
        "same_task_set_across_provider_runs": True,
        "temperature": None,
        "temperature_mode": "provider_default_parameter_omitted",
        "sampling_defaults_note": (
            "Sampling parameters are omitted for every strategy. Provider-native defaults "
            "may differ, so this is not a claim of identical sampling distributions."
        ),
        "pricing_note": (
            "Single input/output token prices are estimates only. Provider-specific cached-token "
            "rates and post-run billing reconciliation must be analysed separately."
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report["configuration"]["provider_key_env_name"] = key_env
    report["configuration"]["provider_api_version"] = (
        "2026-10-21" if provider_id == "anthropic_messages_api" else None
    )
    artifacts = write_live_run_artifacts(report, output_dir)
    report["artifacts"] = artifacts
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    if report.get("results"):
        fieldnames = [
            key
            for key in report["results"][0]
            if key not in {"attempts", "evaluation_metrics", "response_text", "trajectory_record"}
        ]
        with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in report["results"]:
                writer.writerow({key: value for key, value in row.items() if key in fieldnames})

    return report


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    report = run_from_args(args, parser)
    print(
        json.dumps(
            {
                "provider": report["provider"],
                "model_id": report["model_id"],
                "actual_calls_attempted": report["configuration"]["actual_calls_attempted"],
                "summary_by_strategy": report["summary_by_strategy"],
                "artifacts": report.get("artifacts", {}),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
