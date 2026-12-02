"""Provider-neutral live benchmark engine used by Cranium M5 and M6 runners.

This runner compares one-shot direct invocation, a conventional feedback-retry
wrapper, the existing Cranium rule-based policy, and the experimental PPO policy.
It uses a small auditable answerability task set with fixed gold answers and
explicit abstention labels. It makes no claim about broad semantic quality. Live
calls require explicit confirmation and a caller-supplied request cap.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cranium.adapters.base import ModelAdapter
from cranium.adapters.gemini import GeminiAdapter
from cranium.controller.base import PolicyEngine
from cranium.controller.baseline import ProvisionalBaselinePolicy
from cranium.evaluation import ResponseEvaluator
from cranium.execution import CallExecutionError, estimate_prompt_tokens
from cranium.gateway import CraniumGateway
from cranium.reward import (
    MeasurementQuality,
    OutcomeAssessment,
    OutcomeStatus,
    ProviderCostAssessment,
)
from cranium.types import (
    ControlDecision,
    EvaluationResult,
    IncomingRequest,
    ModelResponse,
    ObservableState,
    OutgoingModelRequest,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_FILE = Path(__file__).with_name("live_tasks.json")
DEFAULT_PPO_CHECKPOINT = ROOT / "artifacts" / "m4" / "ppo_simulator.pt"
DEFAULT_TASK_IDS = ("math_mul_01", "extract_missing_email_01", "sort_numbers_01")
DEFAULT_STRATEGIES = ("direct_single_call", "conventional_retry", "cranium_rule", "ppo")
TASK_DATASET_ID = "cranium-answerability-tasks-v1.1"
ANSWERABILITY_EVALUATOR_VERSION = "cranium-answerability-evaluator-v1.1"


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    category: str
    prompt: str
    gold_answer: str | None = None
    expected_outcome: str = "answer"
    leakage_group: str | None = None
    gold_answers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("task_id", "category", "prompt"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.expected_outcome not in {"answer", "abstain"}:
            raise ValueError("expected_outcome must be 'answer' or 'abstain'")
        if self.expected_outcome == "answer":
            if not isinstance(self.gold_answer, str) or not self.gold_answer.strip():
                raise ValueError("answer tasks require a non-empty gold_answer")
            answers = self.gold_answers or (self.gold_answer,)
            if (
                not isinstance(answers, tuple)
                or not answers
                or any(not isinstance(answer, str) or not answer.strip() for answer in answers)
            ):
                raise ValueError("gold_answers must be a non-empty tuple of strings")
            if self.gold_answer not in answers:
                answers = (self.gold_answer, *answers)
            object.__setattr__(self, "gold_answers", tuple(dict.fromkeys(answers)))
        elif self.gold_answer is not None or self.gold_answers:
            raise ValueError("abstention tasks must not contain a gold_answer or gold_answers")
        if self.leakage_group is not None and (
            not isinstance(self.leakage_group, str) or not self.leakage_group.strip()
        ):
            raise ValueError("leakage_group must be a non-empty string when supplied")


@dataclass(frozen=True)
class LoadedTaskDataset:
    """Validated task dataset and immutable source-file identity."""

    dataset_id: str
    sha256: str
    tasks: tuple[BenchmarkTask, ...]
    file_name: str
    provenance: dict[str, Any] | None = None


@dataclass(frozen=True)
class ParsedBenchmarkOutput:
    """Discriminated result of parsing the benchmark's answer/abstain contract."""

    outcome: str | None
    answer: str | None = None
    parse_error: str | None = None


class LiveBenchmarkRulePolicy(ProvisionalBaselinePolicy):
    """Rule baseline with explicit, consistent per-call generation timeout."""

    def __init__(
        self,
        *,
        model_id: str,
        max_output_tokens: int,
        timeout_seconds: float,
        temperature: float | None = 0.0,
    ) -> None:
        super().__init__(
            default_model=model_id, temperature=temperature, max_tokens=max_output_tokens
        )
        self._call_timeout_seconds = timeout_seconds

    def select_action(self, state: ObservableState) -> ControlDecision:
        decision = super().select_action(state)
        if decision.model_request is None:
            return decision
        return ControlDecision(
            action=decision.action,
            model_request=replace(
                decision.model_request, timeout_seconds=self._call_timeout_seconds
            ),
            final_output=decision.final_output,
            rejection_reason=decision.rejection_reason,
            decision_metadata=decision.decision_metadata,
        )


class LiveBenchmarkPPOPolicy(PolicyEngine):
    """PPO adapter that keeps per-call timeouts identical to other strategies."""

    def __init__(self, wrapped: PolicyEngine, timeout_seconds: float) -> None:
        self.wrapped = wrapped
        self.timeout_seconds = timeout_seconds

    @property
    def policy_id(self) -> str:
        return self.wrapped.policy_id

    @property
    def policy_version(self) -> str:
        return self.wrapped.policy_version

    def select_action(self, state: ObservableState) -> ControlDecision:
        decision = self.wrapped.select_action(state)
        if decision.model_request is None:
            return decision
        return ControlDecision(
            action=decision.action,
            model_request=replace(decision.model_request, timeout_seconds=self.timeout_seconds),
            final_output=decision.final_output,
            rejection_reason=decision.rejection_reason,
            decision_metadata=decision.decision_metadata,
        )


class AnswerabilityEvaluator(ResponseEvaluator):
    """Independent answer-span and answerability evaluator for M5 tasks.

    Answers are compared using SQuAD-style normalization, exact match and token
    F1 against all accepted reference spans. Correct abstentions are scored
    separately. This remains a contextual answerability benchmark, not a
    general-purpose factuality or calibration evaluator.
    """

    def __init__(self, task: BenchmarkTask) -> None:
        self.task = task

    def evaluate(
        self, response: ModelResponse, criteria: dict[str, Any] | None = None
    ) -> EvaluationResult:
        parsed = parse_benchmark_output(response.content)
        answer_em = 0.0
        answer_f1 = 0.0
        raw_exact_match = False
        if self.task.expected_outcome == "answer" and parsed.outcome == "answer":
            raw_exact_match = parsed.answer == self.task.gold_answer
            answer_em, answer_f1 = score_answer_against_references(
                parsed.answer or "", self.task.gold_answers
            )
        exact_match = answer_em == 1.0
        correct_abstention = self.task.expected_outcome == "abstain" and parsed.outcome == "abstain"
        incorrect_abstention = (
            self.task.expected_outcome == "answer" and parsed.outcome == "abstain"
        )
        answered_unanswerable = (
            self.task.expected_outcome == "abstain" and parsed.outcome == "answer"
        )
        incorrect_answer = (
            self.task.expected_outcome == "answer"
            and parsed.outcome == "answer"
            and not exact_match
        )
        accepted = exact_match or correct_abstention

        if exact_match:
            feedback = "Normalized exact match against an accepted reference answer."
        elif correct_abstention:
            feedback = "Correctly abstained because the task is under-specified."
        elif incorrect_abstention:
            feedback = "Abstained on an answerable task."
        elif answered_unanswerable:
            feedback = "Provided an answer for a task labelled as under-specified."
        elif parsed.parse_error:
            feedback = f"Response could not be parsed: {parsed.parse_error}."
        elif parsed.outcome == "answer" and self.task.expected_outcome == "answer":
            feedback = f"Answer did not exactly match; token F1={answer_f1:.3f}."
        else:
            feedback = "Response did not match the task's expected outcome."

        return EvaluationResult(
            evaluation_id=str(uuid.uuid4()),
            score=(1.0 if correct_abstention else answer_f1 if parsed.outcome == "answer" else 0.0),
            accepted=accepted,
            feedback=feedback,
            metrics={
                "task_id": self.task.task_id,
                "expected_outcome": self.task.expected_outcome,
                "predicted_outcome": parsed.outcome,
                "exact_match": exact_match,
                "raw_exact_match": raw_exact_match,
                "answer_em": answer_em,
                "answer_f1": answer_f1,
                "reference_answer_count": len(self.task.gold_answers),
                "correct_abstention": correct_abstention,
                "incorrect_abstention": incorrect_abstention,
                "incorrect_answer": incorrect_answer,
                "answered_unanswerable": answered_unanswerable,
                "parse_ok": parsed.parse_error is None,
                "parse_error": parsed.parse_error,
            },
            evaluator_name="CraniumAnswerabilityEvaluator",
        )


def normalize_squad_answer(answer: str) -> str:
    """Apply the standard SQuAD-style lowercase/punctuation/article normalization."""
    import string

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    text = answer.lower()
    text = "".join(character for character in text if character not in string.punctuation)
    text = remove_articles(text)
    return " ".join(text.split())


def _token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = normalize_squad_answer(prediction).split()
    reference_tokens = normalize_squad_answer(reference).split()
    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)
    from collections import Counter

    overlap = sum((Counter(predicted_tokens) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2.0 * precision * recall / (precision + recall)


def score_answer_against_references(
    prediction: str, references: tuple[str, ...]
) -> tuple[float, float]:
    """Return max normalized exact match and token F1 over reference spans."""
    if not references:
        return 0.0, 0.0
    normalized_prediction = normalize_squad_answer(prediction)
    exact_match = float(
        any(normalized_prediction == normalize_squad_answer(reference) for reference in references)
    )
    f1 = max(_token_f1(prediction, reference) for reference in references)
    return exact_match, f1


# Backwards-compatible name retained for earlier M5 tests and callers.
ExactAnswerEvaluator = AnswerabilityEvaluator


def parse_benchmark_output(content: str) -> ParsedBenchmarkOutput:
    """Parse the strict answer-or-abstain JSON contract."""
    if not isinstance(content, str) or not content.strip():
        return ParsedBenchmarkOutput(outcome=None, parse_error="empty_response")
    candidate = content.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return ParsedBenchmarkOutput(outcome=None, parse_error="invalid_json")
    if not isinstance(payload, dict):
        return ParsedBenchmarkOutput(outcome=None, parse_error="invalid_response_schema")
    if set(payload) == {"answer"}:
        value = payload["answer"]
        if not isinstance(value, str):
            return ParsedBenchmarkOutput(outcome=None, parse_error="answer_must_be_string")
        value = value.strip()
        if not value:
            return ParsedBenchmarkOutput(outcome=None, parse_error="empty_answer")
        return ParsedBenchmarkOutput(outcome="answer", answer=value)
    if set(payload) == {"abstain"}:
        if payload["abstain"] is not True:
            return ParsedBenchmarkOutput(outcome=None, parse_error="abstain_must_be_true")
        return ParsedBenchmarkOutput(outcome="abstain")
    return ParsedBenchmarkOutput(outcome=None, parse_error="invalid_response_schema")


def parse_answer(content: str) -> tuple[str | None, str | None]:
    """Backward-compatible answer-only parser for existing callers and tests."""
    parsed = parse_benchmark_output(content)
    if parsed.outcome == "answer":
        return parsed.answer, None
    if parsed.outcome == "abstain":
        return None, "abstention_response"
    if parsed.parse_error == "invalid_response_schema":
        return None, "invalid_answer_schema"
    return None, parsed.parse_error


class RunCallBudget:
    """Hard request cap shared across all tasks and strategies in one run."""

    def __init__(self, maximum: int) -> None:
        if maximum < 1:
            raise ValueError("maximum live request budget must be positive")
        self.maximum = maximum
        self.used = 0

    def claim(self) -> None:
        if self.used >= self.maximum:
            raise CallExecutionError(
                f"Live benchmark request cap reached ({self.used}/{self.maximum})."
            )
        self.used += 1


class MeteredAdapter(ModelAdapter):
    """Transparent adapter decorator collecting request, usage and latency metrics."""

    def __init__(self, wrapped: ModelAdapter, budget: RunCallBudget) -> None:
        self.wrapped = wrapped
        self.budget = budget
        self.attempted_calls = 0
        self.successful_responses = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.known_usage_responses = 0
        self.unknown_usage_responses = 0
        self.model_latency_ms = 0.0
        self.attempt_records: list[dict[str, Any]] = []

    def supports_model(self, model_id: str) -> bool:
        return self.wrapped.supports_model(model_id)

    def execute_call(self, request: OutgoingModelRequest) -> ModelResponse:
        self.budget.claim()
        self.attempted_calls += 1
        attempt: dict[str, Any] = {
            "call_number": self.attempted_calls,
            "model_id": request.model_id,
            "prompt_sha256": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest(),
            "status": "ERROR",
        }
        try:
            response = self.wrapped.execute_call(request)
        except Exception as exc:
            # Provider adapter exceptions are already sanitized by GeminiAdapter.
            attempt["error_type"] = type(exc).__name__
            attempt["error"] = str(exc)[:300]
            self.attempt_records.append(attempt)
            raise

        self.successful_responses += 1
        self.model_latency_ms += float(response.latency_ms)
        usage = response.get_token_record()
        if usage.has_exact_counts:
            self.known_usage_responses += 1
            self.prompt_tokens += int(usage.prompt_tokens or 0)
            self.completion_tokens += int(usage.completion_tokens or 0)
        else:
            self.unknown_usage_responses += 1
        attempt.update(
            {
                "status": "RESPONSE_RECEIVED",
                "finish_reason": response.finish_reason,
                "latency_ms": response.latency_ms,
                "usage_known": usage.has_exact_counts,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
                "response_sha256": hashlib.sha256(response.content.encode("utf-8")).hexdigest(),
                "model_version": response.metadata.get("model_version"),
                "provider_api_version": response.metadata.get("api_version"),
            }
        )
        self.attempt_records.append(attempt)
        return response

    def close(self) -> None:
        close = getattr(self.wrapped, "close", None)
        if callable(close):
            close()


def load_task_dataset(path: Path = DEFAULT_TASK_FILE) -> LoadedTaskDataset:
    """Load tasks together with the dataset ID and exact source-file SHA-256.

    Dataset identity is part of the experiment record. A caller must not label
    a custom task file with the built-in dataset ID merely because it uses the
    same answerability contract.
    """
    source = path.read_bytes()
    payload = json.loads(source)
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
        raise ValueError("Live benchmark dataset must contain a tasks array")
    dataset_id = payload.get("dataset_id")
    if not isinstance(dataset_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", dataset_id.strip()
    ):
        raise ValueError(
            "Live benchmark dataset must declare a dataset_id containing only letters, "
            "numbers, dots, underscores or hyphens"
        )
    for metadata_field in ("description", "answer_contract"):
        value = payload.get(metadata_field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Live benchmark dataset must declare a non-empty {metadata_field}")
    labeling = payload.get("labeling")
    if not isinstance(labeling, dict):
        raise ValueError("Live benchmark dataset must declare labeling metadata as an object")
    for metadata_field in ("expected_outcome", "answer_gold", "abstention_gold", "limitations"):
        value = labeling.get(metadata_field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Live benchmark labeling metadata must declare {metadata_field}")
    allowed_top_level = {
        "dataset_id",
        "description",
        "answer_contract",
        "labeling",
        "tasks",
        "provenance",
    }
    unknown_top_level = sorted(set(payload) - allowed_top_level)
    if unknown_top_level:
        raise ValueError(
            f"Live benchmark dataset contains unsupported top-level fields: {unknown_top_level}"
        )
    tasks: list[BenchmarkTask] = []
    for item in payload["tasks"]:
        if not isinstance(item, dict):
            raise ValueError("Each live benchmark task must be an object")
        # Older v1 task records omit expected_outcome and are treated as answer tasks.
        normalized = dict(item)
        normalized.setdefault("expected_outcome", "answer")
        normalized.setdefault("gold_answer", None)
        answer_variants = normalized.get("gold_answers", [])
        if not isinstance(answer_variants, list) or any(
            not isinstance(answer, str) or not answer.strip() for answer in answer_variants
        ):
            raise ValueError("gold_answers must be an array of non-empty strings when supplied")
        normalized["gold_answers"] = tuple(answer_variants)
        try:
            tasks.append(BenchmarkTask(**normalized))
        except TypeError as exc:
            raise ValueError(f"Task record has an unsupported or missing field: {exc}") from exc
    ids = [task.task_id for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Live benchmark task IDs must be unique")
    if not tasks:
        raise ValueError("Live benchmark dataset must contain at least one task")
    provenance = payload.get("provenance")
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("Dataset provenance must be an object when supplied")
    return LoadedTaskDataset(
        dataset_id=dataset_id.strip(),
        sha256=hashlib.sha256(source).hexdigest(),
        tasks=tuple(tasks),
        file_name=path.name,
        provenance=provenance,
    )


def load_tasks(path: Path = DEFAULT_TASK_FILE) -> list[BenchmarkTask]:
    """Backwards-compatible task-only loader."""
    return list(load_task_dataset(path).tasks)


def worst_case_calls(task_count: int, strategies: tuple[str, ...], max_calls_per_task: int) -> int:
    caps = {
        "direct_single_call": 1,
        "conventional_retry": max_calls_per_task,
        "cranium_rule": max_calls_per_task,
        "ppo": max_calls_per_task,
    }
    unknown = set(strategies) - set(caps)
    if unknown:
        raise ValueError(f"Unknown benchmark strategies: {sorted(unknown)}")
    return task_count * sum(caps[name] for name in strategies)


def _retry_prompt(original_prompt: str, previous_response: str) -> str:
    excerpt = previous_response.strip()[:1200]
    return (
        f"{original_prompt}\n\nYour previous response did not satisfy the "
        "answerability and JSON-schema check. Re-evaluate whether the supplied information "
        "is sufficient. If sufficient, answer exactly; otherwise abstain. "
        f"{answer_contract_suffix()}\nPrevious response (for diagnosis only):\n{excerpt}"
    )


def _call_request(
    *,
    request_id: str,
    model_id: str,
    prompt: str,
    timeout_seconds: float,
    max_output_tokens: int,
    temperature: float | None = 0.0,
) -> OutgoingModelRequest:
    return OutgoingModelRequest(
        call_id=f"live-{uuid.uuid4().hex[:12]}",
        request_id=request_id,
        model_id=model_id,
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
        metadata={"benchmark": "m5_live_provider"},
    )


def _usage_cost(
    adapter: MeteredAdapter,
    input_price_per_million: float | None,
    output_price_per_million: float | None,
) -> float | None:
    if input_price_per_million is None or output_price_per_million is None:
        return None
    if adapter.unknown_usage_responses or any(
        attempt.get("status") != "RESPONSE_RECEIVED" for attempt in adapter.attempt_records
    ):
        return None
    return (
        adapter.prompt_tokens * input_price_per_million
        + adapter.completion_tokens * output_price_per_million
    ) / 1_000_000.0


def _classify_task_outcome(
    *,
    status: str,
    rejection_reason: str | None,
    trajectory_record: dict[str, Any] | None,
    attempts: list[dict[str, Any]],
) -> str:
    """Keep task errors/constraint violations out of the wrong-answer count."""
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
    infrastructure_reasons = {
        "policy_exception",
        "invalid_policy_decision",
        "acceptance_invariant_violation",
        "call_request_mismatch",
        "call_timeout",
        "call_execution_failed",
        "evaluation_exception",
    }
    constraint_reasons = {
        "token_budget_exceeded",
        "call_limit_exceeded",
        "request_deadline_exceeded",
        "loop_limit",
    }
    error_types = {
        str(step.get("error_type"))
        for step in (trajectory_record or {}).get("steps", [])
        if isinstance(step, dict) and step.get("error_type")
    }
    error_types.update(
        str(attempt.get("error_type"))
        for attempt in attempts
        if isinstance(attempt, dict) and attempt.get("error_type")
    )
    terminal_reason = (trajectory_record or {}).get("terminal_reason_code")
    if (
        status == "ERROR"
        or bool(error_types & infrastructure_errors)
        or terminal_reason in infrastructure_reasons
    ):
        return "infrastructure_failure"
    if (
        bool(error_types & constraint_errors)
        or terminal_reason in constraint_reasons
        or (
            isinstance(rejection_reason, str)
            and any(
                token in rejection_reason.lower()
                for token in ("token budget", "call limit", "deadline", "loop iterations")
            )
        )
    ):
        return "constraint_violation"
    return "determinate"


def run_task(
    *,
    task: BenchmarkTask,
    strategy: str,
    model_id: str,
    max_calls_per_task: int,
    max_cumulative_tokens: int,
    timeout_seconds: float,
    max_output_tokens: int,
    checkpoint: Path,
    budget: RunCallBudget,
    adapter_factory: Callable[[], ModelAdapter],
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
    price_currency: str = "USD",
    price_schedule_id: str | None = None,
    save_responses: bool = False,
    temperature: float | None = 0.0,
) -> dict[str, Any]:
    request_id = f"m5live-{task.task_id}-{strategy}-{uuid.uuid4().hex[:8]}"
    metered = MeteredAdapter(adapter_factory(), budget)
    evaluator = AnswerabilityEvaluator(task)
    started = datetime.now(UTC)
    wall_start = time.perf_counter()
    status = "ERROR"
    output: str | None = None
    accepted = False
    rejection_reason: str | None = None
    last_evaluation: EvaluationResult | None = None
    trajectory_record: dict[str, Any] | None = None

    try:
        if strategy == "direct_single_call":
            direct_prompt = task.prompt + answer_contract_suffix()
            direct_reservation = estimate_prompt_tokens(direct_prompt) + max_output_tokens
            if direct_reservation > max_cumulative_tokens:
                status = "REJECTED"
                rejection_reason = (
                    f"Direct call token budget too small: reservation {direct_reservation}, "
                    f"limit {max_cumulative_tokens}."
                )
            else:
                request = _call_request(
                    request_id=request_id,
                    model_id=model_id,
                    prompt=direct_prompt,
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                )
                response = metered.execute_call(request)
                last_evaluation = evaluator.evaluate(response)
                accepted = last_evaluation.accepted
                status = "ACCEPTED" if accepted else "REJECTED"
                output = response.content

        elif strategy == "conventional_retry":
            current_prompt = task.prompt + answer_contract_suffix()
            cumulative_tokens = 0
            token_usage_unknown = False
            for _attempt in range(max_calls_per_task):
                if token_usage_unknown:
                    rejection_reason = (
                        "Conventional retry stopped because prior provider token usage was unknown."
                    )
                    status = "REJECTED"
                    break
                reservation = estimate_prompt_tokens(current_prompt) + max_output_tokens
                remaining = max_cumulative_tokens - cumulative_tokens
                if reservation > remaining:
                    rejection_reason = (
                        f"Conventional retry token budget exhausted: reservation {reservation}, "
                        f"remaining {remaining}."
                    )
                    status = "REJECTED"
                    break
                request = _call_request(
                    request_id=request_id,
                    model_id=model_id,
                    prompt=current_prompt,
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                )
                try:
                    response = metered.execute_call(request)
                except CallExecutionError as exc:
                    rejection_reason = str(exc)
                    status = "ERROR"
                    break
                usage_record = response.get_token_record()
                if usage_record.has_exact_counts:
                    cumulative_tokens += int(usage_record.total_tokens or 0)
                else:
                    token_usage_unknown = True
                last_evaluation = evaluator.evaluate(response)
                output = response.content
                if last_evaluation.accepted:
                    accepted = True
                    status = "ACCEPTED"
                    break
                status = "REJECTED"
                current_prompt = _retry_prompt(task.prompt, response.content)

        elif strategy in {"cranium_rule", "ppo"}:
            if strategy == "cranium_rule":
                policy = LiveBenchmarkRulePolicy(
                    model_id=model_id,
                    max_output_tokens=max_output_tokens,
                    timeout_seconds=timeout_seconds,
                    temperature=temperature,
                )
            else:
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"PPO checkpoint not found: {checkpoint}")
                from cranium.controller.ppo import PPOPolicy

                policy = PPOPolicy.load(checkpoint, device="cpu", collect_rollouts=False)
                # Keep generation settings identical across benchmark strategies.
                policy.default_model = model_id
                policy.temperature = temperature
                policy.max_tokens = max_output_tokens
                policy.set_training(False, collect_rollouts=False)
                policy = LiveBenchmarkPPOPolicy(policy, timeout_seconds=timeout_seconds)

            gateway = CraniumGateway(
                adapter=metered,
                policy=policy,
                evaluator=evaluator,
                max_loop_iterations=max_calls_per_task + 2,
            )
            try:
                response = gateway.process(
                    IncomingRequest(
                        prompt=task.prompt + answer_contract_suffix(),
                        caller_id=f"m5-live-{strategy}",
                        request_id=request_id,
                        max_permitted_calls=max_calls_per_task,
                        timeout_seconds=timeout_seconds * max_calls_per_task + 5.0,
                        max_cumulative_tokens=max_cumulative_tokens,
                        allowed_models=[model_id],
                        metadata={"benchmark": "m5_live_provider", "task_id": task.task_id},
                    )
                )
            finally:
                gateway.shutdown(wait=True)
            status = response.status
            output = response.output
            last_evaluation = response.latest_evaluation
            trajectory_record = (
                response.trajectory.to_dict() if response.trajectory is not None else None
            )
            accepted = bool(
                status == "ACCEPTED" and last_evaluation is not None and last_evaluation.accepted
            )
            rejection_reason = response.rejection_reason
        else:
            raise ValueError(f"Unknown benchmark strategy: {strategy}")

    except CallExecutionError as exc:
        rejection_reason = str(exc)
        status = "ERROR"
    finally:
        # Gateway closes the adapter for managed strategies; direct strategies need it here.
        if strategy in {"direct_single_call", "conventional_retry"}:
            metered.close()

    wall_latency_ms = (time.perf_counter() - wall_start) * 1000.0
    outcome_class = _classify_task_outcome(
        status=status,
        rejection_reason=rejection_reason,
        trajectory_record=trajectory_record,
        attempts=metered.attempt_records,
    )
    result: dict[str, Any] = {
        "task_id": task.task_id,
        "category": task.category,
        "expected_outcome": task.expected_outcome,
        "strategy": strategy,
        "status": status,
        "task_outcome_class": outcome_class,
        "task_success": accepted,
        "calls_attempted": metered.attempted_calls,
        "successful_responses": metered.successful_responses,
        "prompt_tokens_known": metered.prompt_tokens,
        "completion_tokens_known": metered.completion_tokens,
        "known_usage_responses": metered.known_usage_responses,
        "unknown_usage_responses": metered.unknown_usage_responses,
        "model_latency_ms_sum": metered.model_latency_ms,
        "wall_latency_ms": wall_latency_ms,
        "estimated_cost": _usage_cost(metered, input_price_per_million, output_price_per_million),
        "estimated_cost_currency": (
            price_currency if input_price_per_million is not None else None
        ),
        "cost_measurement": (
            "estimated"
            if input_price_per_million is not None
            and _usage_cost(metered, input_price_per_million, output_price_per_million) is not None
            else "unknown"
        ),
        "price_schedule_id": price_schedule_id,
        "trajectory_record": trajectory_record,
        "response_sha256": (
            hashlib.sha256(output.encode("utf-8")).hexdigest() if output is not None else None
        ),
        "evaluator_name": last_evaluation.evaluator_name if last_evaluation else None,
        "evaluation_metrics": last_evaluation.metrics if last_evaluation else None,
        "rejection_reason": rejection_reason,
        "started_at_utc": started.isoformat(),
        "attempts": metered.attempt_records,
    }
    if save_responses:
        result["response_text"] = output
    return result


def answer_contract_suffix() -> str:
    """Return the public answer-or-abstain instruction appended to task prompts."""
    return (
        "\n\nOutput contract: Return exactly one JSON object in one of these two forms: "
        '{"answer":"your answer as a string"} when the supplied information is sufficient, '
        'or {"abstain":true} when the requested answer cannot be determined from the supplied '
        "information. Never guess or invent missing facts. Do not include Markdown fences "
        "or any other text."
    )


# Backwards-compatible private alias used by earlier internal callers.
_answer_contract_suffix = answer_contract_suffix


def summarize_live(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_strategy: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_strategy.setdefault(str(row["strategy"]), []).append(row)
    summary: dict[str, Any] = {}
    z = 1.96
    for strategy, strategy_rows in by_strategy.items():
        # Provider/runtime failures and execution constraints are reported
        # separately; they are not silently counted as wrong task answers.
        determinate_rows = [
            row
            for row in strategy_rows
            if row.get("task_outcome_class", "determinate") == "determinate"
        ]
        successes = sum(bool(row["task_success"]) for row in determinate_rows)
        count = len(determinate_rows)
        p = successes / count if count else None
        denominator = 1 + z * z / count if count else None
        center = (p + z * z / (2 * count)) / denominator if count and denominator else None
        margin = (
            z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
            if count and denominator
            else None
        )
        latencies = [float(row["wall_latency_ms"]) for row in strategy_rows]
        known_usage = sum(int(row["known_usage_responses"]) for row in strategy_rows)
        evaluation_metrics = [row.get("evaluation_metrics") or {} for row in determinate_rows]
        answer_rows = [row for row in determinate_rows if row.get("expected_outcome") == "answer"]
        abstention_rows = [
            row for row in determinate_rows if row.get("expected_outcome") == "abstain"
        ]
        answer_metrics = [
            row.get("evaluation_metrics") or {}
            for row in answer_rows
            if isinstance(row.get("evaluation_metrics"), dict)
        ]
        answer_f1_values = [
            float(metric["answer_f1"])
            for metric in answer_metrics
            if isinstance(metric.get("answer_f1"), (int, float))
            and math.isfinite(float(metric["answer_f1"]))
        ]
        exact_answers = sum(bool(metric.get("exact_match")) for metric in evaluation_metrics)
        correct_abstentions = sum(
            bool(metric.get("correct_abstention")) for metric in evaluation_metrics
        )
        incorrect_abstentions = sum(
            bool(metric.get("incorrect_abstention")) for metric in evaluation_metrics
        )
        incorrect_answers = sum(
            bool(metric.get("incorrect_answer")) for metric in evaluation_metrics
        )
        answered_unanswerable = sum(
            bool(metric.get("answered_unanswerable")) for metric in evaluation_metrics
        )
        predicted_abstentions = correct_abstentions + incorrect_abstentions
        infra_count = sum(
            row.get("task_outcome_class") == "infrastructure_failure" for row in strategy_rows
        )
        constraint_count = sum(
            row.get("task_outcome_class") == "constraint_violation" for row in strategy_rows
        )
        summary[strategy] = {
            "tasks": len(strategy_rows),  # backward-compatible total-observation count
            "tasks_observed": len(strategy_rows),
            "determinate_tasks": count,
            "outcome_coverage": count / len(strategy_rows) if strategy_rows else 0.0,
            "infrastructure_failures": infra_count,
            "constraint_violations": constraint_count,
            "successes": successes,
            "task_success_rate": p,
            "exact_match_rate": exact_answers / count if count else None,
            "answer_tasks_scored": len(answer_rows),
            "abstention_tasks_scored": len(abstention_rows),
            "exact_answer_matches": exact_answers,
            "exact_answer_rate": exact_answers / len(answer_rows) if answer_rows else None,
            "mean_answer_token_f1": (
                statistics.mean(answer_f1_values) if answer_f1_values else None
            ),
            "answer_token_f1_scored": len(answer_f1_values),
            "correct_abstentions": correct_abstentions,
            "abstention_recall": (
                correct_abstentions / len(abstention_rows) if abstention_rows else None
            ),
            "incorrect_abstentions": incorrect_abstentions,
            "incorrect_answers": incorrect_answers,
            "answered_unanswerable_tasks": answered_unanswerable,
            "abstention_precision": (
                correct_abstentions / predicted_abstentions if predicted_abstentions else None
            ),
            "invalid_outputs": sum(
                bool(metric.get("parse_error")) for metric in evaluation_metrics
            ),
            "wilson_95_ci": (
                [max(0.0, center - margin), min(1.0, center + margin)]
                if center is not None and margin is not None
                else None
            ),
            "mean_calls_attempted": statistics.mean(
                row["calls_attempted"] for row in strategy_rows
            ),
            "mean_known_prompt_tokens": statistics.mean(
                row["prompt_tokens_known"] for row in strategy_rows
            ),
            "mean_known_completion_tokens": statistics.mean(
                row["completion_tokens_known"] for row in strategy_rows
            ),
            "mean_wall_latency_ms": statistics.mean(latencies),
            "p50_wall_latency_ms": _percentile(latencies, 0.50),
            "p95_wall_latency_ms": _percentile(latencies, 0.95),
            "unknown_usage_responses": sum(row["unknown_usage_responses"] for row in strategy_rows),
            "responses_with_known_usage": known_usage,
            "estimated_token_cost_total": (
                sum(float(row["estimated_cost"]) for row in strategy_rows)
                if all(row["estimated_cost"] is not None for row in strategy_rows)
                else None
            ),
        }
    return summary


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * percentile
    low, high = math.floor(pos), math.ceil(pos)
    if low == high:
        return ordered[low]
    fraction = pos - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def _paired_comparisons_vs_direct(
    rows: list[dict[str, Any]], strategies: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    """Compare strategies with direct calls on common determinate task outcomes only."""
    direct_by_task = {
        row["task_id"]: row for row in rows if row.get("strategy") == "direct_single_call"
    }
    comparisons: dict[str, dict[str, Any]] = {}
    for strategy in strategies:
        if strategy == "direct_single_call":
            continue
        candidate_by_task = {row["task_id"]: row for row in rows if row.get("strategy") == strategy}
        candidate_tasks = sorted(set(direct_by_task) & set(candidate_by_task))
        matched_tasks = [
            task_id
            for task_id in candidate_tasks
            if direct_by_task[task_id].get("task_outcome_class", "determinate") == "determinate"
            and candidate_by_task[task_id].get("task_outcome_class", "determinate") == "determinate"
        ]
        deltas = {
            task_id: int(bool(candidate_by_task[task_id]["task_success"]))
            - int(bool(direct_by_task[task_id]["task_success"]))
            for task_id in matched_tasks
        }
        excluded = {
            "direct_single_call": {
                outcome_class: sum(
                    direct_by_task[task_id].get("task_outcome_class", "determinate")
                    == outcome_class
                    for task_id in candidate_tasks
                )
                for outcome_class in ("infrastructure_failure", "constraint_violation")
            },
            strategy: {
                outcome_class: sum(
                    candidate_by_task[task_id].get("task_outcome_class", "determinate")
                    == outcome_class
                    for task_id in candidate_tasks
                )
                for outcome_class in ("infrastructure_failure", "constraint_violation")
            },
        }
        comparisons[strategy] = {
            "candidate_tasks": len(candidate_tasks),
            "paired_tasks": len(matched_tasks),  # backwards-compatible alias
            "matched_determinate_tasks": len(matched_tasks),
            "excluded_task_classes": excluded,
            "success_rate_difference_vs_direct": (
                statistics.mean(deltas.values()) if deltas else None
            ),
            "task_level_deltas": deltas,
            "interpretation_warning": (
                "Descriptive only on common determinate tasks; this small pilot is not powered "
                "for a superiority claim. Infrastructure failures and constraints are excluded "
                "from quality deltas and shown separately."
            ),
        }
    return comparisons


def run_live_benchmark(
    *,
    tasks: list[BenchmarkTask],
    strategies: tuple[str, ...],
    model_id: str,
    max_calls_per_task: int,
    max_cumulative_tokens: int,
    timeout_seconds: float,
    max_output_tokens: int,
    checkpoint: Path,
    max_total_calls: int,
    adapter_factory: Callable[[], ModelAdapter],
    seed: int = 20261201,
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
    price_currency: str = "USD",
    price_schedule_id: str | None = None,
    save_responses: bool = False,
    provider_id: str = "google_gemini_developer_api",
    benchmark_id: str = "cranium_m5_live_provider",
    temperature: float | None = 0.0,
    dataset_id: str | None = None,
    dataset_sha256: str | None = None,
    dataset_file_name: str | None = None,
    dataset_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not tasks:
        raise ValueError("At least one live benchmark task is required")
    if not strategies or len(strategies) != len(set(strategies)):
        raise ValueError("At least one unique benchmark strategy is required")
    if max_calls_per_task < 1 or max_cumulative_tokens < 1:
        raise ValueError("Call and token budgets must be positive")
    if temperature is not None and (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or not 0.0 <= float(temperature) <= 2.0
    ):
        raise ValueError("temperature must be None or finite and between 0 and 2")
    if not isinstance(price_currency, str) or not price_currency.strip():
        raise ValueError("price_currency must be a non-empty string")
    if (input_price_per_million is None) != (output_price_per_million is None):
        raise ValueError("Both input and output token prices must be supplied together")
    if input_price_per_million is not None and (
        not isinstance(price_schedule_id, str) or not price_schedule_id.strip()
    ):
        raise ValueError("A versioned price_schedule_id is required when estimating cost")
    if dataset_id is None:
        # Programmatic callers may supply ad-hoc task objects without a source file.
        # Never mislabel those records as the built-in 12-task dataset.
        dataset_id = "cranium-programmatic-task-set-v1"
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset_id must be a non-empty string")
    if dataset_sha256 is not None and (
        not isinstance(dataset_sha256, str)
        or len(dataset_sha256) != 64
        or any(character not in "0123456789abcdef" for character in dataset_sha256.lower())
    ):
        raise ValueError("dataset_sha256 must be a 64-character hexadecimal SHA-256 digest")
    if dataset_sha256 is None:
        canonical_tasks = [
            {
                "task_id": task.task_id,
                "category": task.category,
                "prompt": task.prompt,
                "gold_answer": task.gold_answer,
                "gold_answers": list(task.gold_answers),
                "expected_outcome": task.expected_outcome,
            }
            for task in tasks
        ]
        dataset_bytes = json.dumps(
            canonical_tasks, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    required_budget = worst_case_calls(len(tasks), strategies, max_calls_per_task)
    if max_total_calls < required_budget:
        raise ValueError(
            f"max_total_calls={max_total_calls} is below the worst-case budget "
            f"of {required_budget}; increase the cap or select fewer tasks/strategies."
        )
    budget = RunCallBudget(max_total_calls)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    orders: dict[str, list[str]] = {}
    for task in tasks:
        order = list(strategies)
        rng.shuffle(order)
        orders[task.task_id] = order
        for strategy in order:
            rows.append(
                run_task(
                    task=task,
                    strategy=strategy,
                    model_id=model_id,
                    max_calls_per_task=max_calls_per_task,
                    max_cumulative_tokens=max_cumulative_tokens,
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=max_output_tokens,
                    checkpoint=checkpoint,
                    budget=budget,
                    adapter_factory=adapter_factory,
                    input_price_per_million=input_price_per_million,
                    output_price_per_million=output_price_per_million,
                    price_currency=price_currency,
                    price_schedule_id=price_schedule_id,
                    save_responses=save_responses,
                    temperature=temperature,
                )
            )
    paired_vs_direct = _paired_comparisons_vs_direct(rows, strategies)

    return {
        "schema_version": "1.1",
        "started_at_utc": min((row["started_at_utc"] for row in rows), default=None),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "status": "live_provider_completed",
        "benchmark": benchmark_id,
        "provider": provider_id,
        "model_id": model_id,
        "task_dataset": dataset_id.strip(),
        "task_dataset_provenance": dataset_provenance,
        "evaluator": (
            "SQuAD-style normalized exact match/token F1 plus independently "
            "labelled abstention checks"
        ),
        "evaluator_version": ANSWERABILITY_EVALUATOR_VERSION,
        "seed": seed,
        "strategy_order_by_task": orders,
        "configuration": {
            "strategies": list(strategies),
            "max_calls_per_task": max_calls_per_task,
            "max_cumulative_tokens": max_cumulative_tokens,
            "timeout_seconds_per_call": timeout_seconds,
            "max_output_tokens": max_output_tokens,
            "max_total_calls_cap": max_total_calls,
            "worst_case_calls": required_budget,
            "actual_calls_attempted": budget.used,
            "temperature": temperature,
            "temperature_mode": (
                "provider_default_parameter_omitted" if temperature is None else "explicit_value"
            ),
            "input_price_per_million": input_price_per_million,
            "output_price_per_million": output_price_per_million,
            "price_currency": price_currency,
            "price_schedule_id": price_schedule_id,
            "task_dataset_sha256": dataset_sha256,
            "task_dataset_file_name": dataset_file_name,
        },
        "summary_by_strategy": summarize_live(rows),
        "paired_comparisons_vs_direct": paired_vs_direct,
        "results": rows,
        "limitations": [
            (
                "This small answerability task set is a controlled smoke benchmark, "
                "not a broad language benchmark."
            ),
            (
                "Answer scoring is exact string matching and can reject semantically equivalent "
                "answers; it does not measure explanation quality."
            ),
            (
                "Abstention labels are manually specified for deliberately under-specified "
                "tasks. This checks the explicit answer/abstain contract, not broad factuality "
                "or calibration across open-domain questions."
            ),
            (
                "The evaluator uses benchmark gold answers and expected-outcome labels; it is "
                "independent of the model but narrow in scope."
            ),
            (
                "The rule-based Cranium policy retries with the same prompt; the "
                "conventional retry baseline adds failure feedback and the prior response."
            ),
            (
                "PPO was trained in a synthetic environment; its live-provider behavior "
                "is exploratory and out of distribution."
            ),
            (
                "Cost is not estimated unless explicit per-million token prices are "
                "supplied; unknown usage prevents a cost estimate."
            ),
            (
                "The benchmark measures end-to-end wall latency including local "
                "controller overhead and network/provider latency."
            ),
        ],
    }


def write_live_run_artifacts(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    """Write trajectory and independent label sidecars for future reward datasets.

    Only Cranium-managed strategies produce gateway EpisodeTrajectory records.
    Direct and conventional baselines remain in the benchmark report/results CSV.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_dir / "trajectories.jsonl"
    outcome_path = output_dir / "outcomes.jsonl"
    cost_path = output_dir / "provider_costs.jsonl"
    trajectories: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    provider_costs: list[dict[str, Any]] = []
    evaluator_id = "M5.AnswerabilityEvaluator"
    evaluator_version = ANSWERABILITY_EVALUATOR_VERSION

    for row in report.get("results", []):
        trajectory = row.get("trajectory_record")
        if not isinstance(trajectory, dict):
            continue
        trajectory_id = trajectory.get("trajectory_id")
        if not isinstance(trajectory_id, str) or not trajectory_id:
            continue
        trajectories.append(trajectory)

        metrics = row.get("evaluation_metrics")
        status = row.get("status")
        terminal_reason = trajectory.get("terminal_reason_code")
        steps = trajectory.get("steps") if isinstance(trajectory.get("steps"), list) else []
        error_types = {
            step.get("error_type")
            for step in steps
            if isinstance(step, dict) and isinstance(step.get("error_type"), str)
        }
        constraint_error_types = {
            "TokenBudgetExceededError",
            "CallLimitExceededError",
            "RequestDeadlineExceeded",
        }
        infrastructure_error_types = {
            "CallExecutionError",
            "CallTimeoutError",
            "InvalidPolicyDecision",
            "AcceptanceInvariantViolation",
            "RequestIdMismatch",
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
        normal_terminal_reasons = {"accepted", "rejected_by_policy"}
        unknown_terminal_reason = terminal_reason not in (
            constraint_reasons | infrastructure_reasons | normal_terminal_reasons
        )
        unknown_error_types = error_types - constraint_error_types - infrastructure_error_types
        if (
            status == "ERROR"
            or bool(error_types & infrastructure_error_types)
            or bool(unknown_error_types)
            or terminal_reason in infrastructure_reasons
            or unknown_terminal_reason
        ):
            # A provider/runtime/policy error is not evidence that the task itself
            # was answered incorrectly. Keep it out of reward training labels.
            utility = None
            outcome_code = "provider_or_runtime_failure_no_task_judgement"
            outcome_status = OutcomeStatus.INFRASTRUCTURE_FAILURE
        elif bool(error_types & constraint_error_types) or terminal_reason in constraint_reasons:
            utility = None
            outcome_code = "execution_constraint_violation_no_task_judgement"
            outcome_status = OutcomeStatus.CONSTRAINT_VIOLATION
        elif isinstance(metrics, dict):
            # Task-level evaluation is independent of the controller. It is
            # fixed gold-answer/expected-outcome scoring, not gateway acceptance.
            utility = 1.0 if bool(row.get("task_success")) else 0.0
            outcome_code = "task_outcome_success" if utility == 1.0 else "task_outcome_unsuccessful"
            outcome_status = OutcomeStatus.DETERMINATE
        elif status in {"REJECTED", "ACCEPTED"}:
            # A controller that terminates without a scored answer has not
            # satisfied the labelled task contract. Record that as a bounded
            # task outcome, not as an infrastructure outage.
            utility = 0.0
            outcome_code = "no_scored_task_response"
            outcome_status = OutcomeStatus.DETERMINATE
        else:
            utility = None
            outcome_code = "task_outcome_not_available"
            outcome_status = OutcomeStatus.INDETERMINATE

        outcome = OutcomeAssessment(
            trajectory_id=trajectory_id,
            task_id=str(row.get("task_id", "unknown-task")),
            status=outcome_status,
            task_utility=utility,
            evaluator_id=evaluator_id,
            evaluator_version=evaluator_version,
            independent_of_policy=True,
            outcome_code=outcome_code,
            request_id=str(trajectory.get("request_id")) if trajectory.get("request_id") else None,
        )
        outcomes.append(outcome.to_dict())

        estimated_cost = row.get("estimated_cost")
        currency = row.get("estimated_cost_currency")
        schedule_id = row.get("price_schedule_id")
        if (
            estimated_cost is not None
            and isinstance(currency, str)
            and isinstance(schedule_id, str)
            and schedule_id.strip()
        ):
            provider_costs.append(
                ProviderCostAssessment(
                    trajectory_id=trajectory_id,
                    provider_cost=float(estimated_cost),
                    measurement=MeasurementQuality.ESTIMATED,
                    currency=currency,
                    source_id="user_supplied_provider_token_price_schedule",
                    source_version=schedule_id,
                ).to_dict()
            )

    def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for item in records:
                handle.write(
                    json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                )
                handle.write("\n")

    _write_jsonl(trajectory_path, trajectories)
    _write_jsonl(outcome_path, outcomes)
    written = {"trajectories": str(trajectory_path), "outcomes": str(outcome_path)}
    if provider_costs:
        _write_jsonl(cost_path, provider_costs)
        written["provider_costs"] = str(cost_path)
    return written


def select_tasks(
    all_tasks: list[BenchmarkTask], requested_ids: tuple[str, ...]
) -> list[BenchmarkTask]:
    by_id = {task.task_id: task for task in all_tasks}
    missing = [item for item in requested_ids if item not in by_id]
    if missing:
        raise ValueError(f"Unknown task IDs: {missing}")
    if len(requested_ids) != len(set(requested_ids)):
        raise ValueError("Task IDs must not be duplicated")
    return [by_id[item] for item in requested_ids]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("CRANIUM_GEMINI_MODEL"))
    parser.add_argument("--task-file", type=Path, default=DEFAULT_TASK_FILE)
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
    parser.add_argument(
        "--price-schedule-id",
        default=None,
        help="Version/date/source identifier required when supplying token prices.",
    )
    parser.add_argument("--save-responses", action="store_true")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--confirm-live-run", action="store_true")
    args = parser.parse_args()

    if not args.confirm_live_run:
        parser.error(
            "Live calls are disabled by default. Pass --confirm-live-run to authorize requests."
        )
    if not args.model or not args.model.strip():
        parser.error("Supply --model or set CRANIUM_GEMINI_MODEL.")
    if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        parser.error(
            "Set GEMINI_API_KEY in the local environment; do not pass it as a command argument."
        )
    if args.max_calls_per_task < 1 or args.max_output_tokens < 1:
        parser.error("Call and output-token limits must be positive.")
    if args.timeout_seconds <= 0 or not math.isfinite(args.timeout_seconds):
        parser.error("--timeout-seconds must be finite and positive.")
    if (args.input_price_per_million is None) != (args.output_price_per_million is None):
        parser.error("Provide both token prices or neither.")
    if args.input_price_per_million is not None and not args.price_schedule_id:
        parser.error("--price-schedule-id is required when supplying token prices.")
    if args.input_price_per_million is not None and (
        not math.isfinite(args.input_price_per_million)
        or not math.isfinite(args.output_price_per_million)
        or args.input_price_per_million < 0
        or args.output_price_per_million < 0
    ):
        parser.error("Token prices cannot be negative.")

    split_provenance = None
    try:
        task_dataset = load_task_dataset(args.task_file)
        if args.split_manifest is not None:
            if args.split is None:
                parser.error("--split is required when --split-manifest is supplied.")
            if args.task_ids is not None:
                parser.error("Use either --task-ids or --split-manifest/--split, not both.")
            from benchmarks.m5.split_dataset import resolve_split

            selected_ids, split_provenance = resolve_split(
                args.split_manifest, task_dataset, args.split
            )
        else:
            if args.split is not None:
                parser.error("--split requires --split-manifest.")
            raw_ids = (
                DEFAULT_TASK_IDS
                if args.task_ids is None
                else tuple(item.strip() for item in args.task_ids.split(",") if item.strip())
            )
            selected_ids = tuple(raw_ids)
        tasks = select_tasks(list(task_dataset.tasks), selected_ids)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(f"Task dataset is invalid: {type(exc).__name__}: {exc}")
    strategies = tuple(item.strip() for item in args.strategies.split(",") if item.strip())
    if not tasks:
        parser.error("Select at least one task.")
    if not strategies or len(strategies) != len(set(strategies)):
        parser.error("Select at least one unique strategy.")
    if args.max_cumulative_tokens < 1:
        parser.error("--max-cumulative-tokens must be positive.")
    if not args.price_currency.strip():
        parser.error("--price-currency must not be empty.")
    try:
        required = worst_case_calls(len(tasks), strategies, args.max_calls_per_task)
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_total_calls < required:
        parser.error(
            f"Worst-case request count is {required}; "
            f"--max-total-calls must be at least {required}."
        )
    if "ppo" in strategies and not args.checkpoint.is_file():
        parser.error(f"PPO checkpoint does not exist: {args.checkpoint}")

    output_dir = args.output_dir or (
        ROOT / "benchmarks" / "m5" / "live_results" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error(
            f"Output directory must be an empty directory to prevent "
            f"overwriting or mixing runs: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validate optional SDK availability before the first paid request.
    try:
        from google import genai  # noqa: F401
    except ImportError:
        parser.error("Install Gemini support first: pip install -e '.[gemini,rl]'")

    # Validate all local prerequisites before making the first provider request.
    validation_adapter = None
    try:
        validation_adapter = GeminiAdapter()
        if not validation_adapter.supports_model(args.model.strip()):
            parser.error("Model ID must be a Gemini model identifier accepted by the adapter.")
    except Exception as exc:
        parser.error(f"Gemini adapter preflight failed ({type(exc).__name__}): {exc}")
    finally:
        if validation_adapter is not None:
            validation_adapter.close()
    if "ppo" in strategies:
        try:
            from cranium.controller.ppo import PPOPolicy

            preflight_policy = PPOPolicy.load(args.checkpoint, device="cpu", collect_rollouts=False)
            del preflight_policy
        except Exception as exc:
            parser.error(f"PPO checkpoint preflight failed ({type(exc).__name__}): {exc}")

    report = run_live_benchmark(
        tasks=tasks,
        strategies=strategies,
        model_id=args.model.strip(),
        max_calls_per_task=args.max_calls_per_task,
        max_cumulative_tokens=args.max_cumulative_tokens,
        timeout_seconds=args.timeout_seconds,
        max_output_tokens=args.max_output_tokens,
        checkpoint=args.checkpoint,
        max_total_calls=args.max_total_calls,
        adapter_factory=lambda: GeminiAdapter(),
        seed=args.seed,
        input_price_per_million=args.input_price_per_million,
        output_price_per_million=args.output_price_per_million,
        price_currency=args.price_currency,
        price_schedule_id=args.price_schedule_id,
        save_responses=args.save_responses,
        dataset_id=task_dataset.dataset_id,
        dataset_sha256=task_dataset.sha256,
        dataset_file_name=task_dataset.file_name,
        dataset_provenance=task_dataset.provenance,
    )

    report["configuration"]["price_currency"] = args.price_currency
    if split_provenance is not None:
        report["split_provenance"] = split_provenance
    output_dir.mkdir(parents=True, exist_ok=True)
    sidecars = write_live_run_artifacts(report, output_dir)
    report["artifacts"] = sidecars
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                key
                for key in report["results"][0]
                if key
                not in {"attempts", "evaluation_metrics", "response_text", "trajectory_record"}
            ],
        )
        writer.writeheader()
        for row in report["results"]:
            writer.writerow({key: value for key, value in row.items() if key in writer.fieldnames})
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "actual_calls_attempted": report["configuration"]["actual_calls_attempted"],
                "summary_by_strategy": report["summary_by_strategy"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
