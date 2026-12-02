from __future__ import annotations

from pathlib import Path

import pytest
from benchmarks.m5.live_runner import (
    ANSWERABILITY_EVALUATOR_VERSION,
    AnswerabilityEvaluator,
    BenchmarkTask,
    ExactAnswerEvaluator,
    RunCallBudget,
    load_task_dataset,
    load_tasks,
    parse_answer,
    parse_benchmark_output,
    run_live_benchmark,
    run_task,
    summarize_live,
    worst_case_calls,
    write_live_run_artifacts,
)

from cranium.adapters.base import ModelAdapter
from cranium.types import ModelResponse


class SequenceAdapter(ModelAdapter):
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.closed = False

    def supports_model(self, model_id: str) -> bool:
        return model_id == "gemini-test-model"

    def execute_call(self, request):
        self.calls += 1
        content = self.responses.pop(0) if self.responses else '{"answer":"unknown"}'
        prompt_tokens = max(1, len(request.prompt) // 4)
        completion_tokens = max(1, len(content) // 4)
        return ModelResponse(
            call_id=request.call_id,
            model_id=request.model_id,
            content=content,
            finish_reason="stop",
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            latency_ms=1.5,
        )

    def close(self) -> None:
        self.closed = True


def task() -> BenchmarkTask:
    return BenchmarkTask(
        task_id="unit_math",
        category="arithmetic",
        prompt="Calculate 2 + 2.",
        gold_answer="4",
    )


def test_parse_answer_accepts_json_and_fenced_json():
    assert parse_answer('{"answer":"ok"}') == ("ok", None)
    assert parse_answer('```json\n{"answer":"42"}\n```') == ("42", None)


@pytest.mark.parametrize(
    "content,error",
    [
        ("", "empty_response"),
        ("The answer is 4", "invalid_json"),
        ('{"wrong":"4"}', "invalid_answer_schema"),
        ('{"answer": [4]}', "answer_must_be_string"),
        ('{"answer": 4}', "answer_must_be_string"),
        ('Here is the result: {"answer":"4"}', "invalid_json"),
    ],
)
def test_parse_answer_rejects_invalid_schema(content: str, error: str):
    assert parse_answer(content) == (None, error)


def test_exact_answer_evaluator_checks_gold_key():
    evaluator = ExactAnswerEvaluator(task())
    correct = ModelResponse(call_id="c1", model_id="gemini-test-model", content='{"answer":"4"}')
    incorrect = ModelResponse(call_id="c2", model_id="gemini-test-model", content='{"answer":"5"}')
    assert evaluator.evaluate(correct).accepted is True
    result = evaluator.evaluate(incorrect)
    assert result.accepted is False
    assert result.metrics["exact_match"] is False


def test_worst_case_request_budget_accounts_for_all_attempts():
    strategies = ("direct_single_call", "conventional_retry", "cranium_rule", "ppo")
    assert worst_case_calls(3, strategies, 3) == 30


def test_direct_strategy_makes_one_call_and_records_usage(tmp_path: Path):
    adapter = SequenceAdapter(['{"answer":"4"}'])
    task_result = run_task(
        task=task(),
        strategy="direct_single_call",
        model_id="gemini-test-model",
        max_calls_per_task=3,
        max_cumulative_tokens=2048,
        timeout_seconds=10,
        max_output_tokens=64,
        checkpoint=tmp_path / "unused.pt",
        budget=RunCallBudget(3),
        adapter_factory=lambda: adapter,
    )
    assert task_result["task_success"] is True
    assert task_result["calls_attempted"] == 1
    assert task_result["known_usage_responses"] == 1
    assert adapter.closed is True


def test_conventional_retry_uses_feedback_and_stops_after_success(tmp_path: Path):
    adapter = SequenceAdapter(['{"answer":"wrong"}', '{"answer":"4"}'])
    task_result = run_task(
        task=task(),
        strategy="conventional_retry",
        model_id="gemini-test-model",
        max_calls_per_task=3,
        max_cumulative_tokens=2048,
        timeout_seconds=10,
        max_output_tokens=64,
        checkpoint=tmp_path / "unused.pt",
        budget=RunCallBudget(3),
        adapter_factory=lambda: adapter,
    )
    assert task_result["task_success"] is True
    assert task_result["calls_attempted"] == 2
    assert adapter.calls == 2
    assert adapter.closed is True


def test_cranium_rule_strategy_retries_and_returns_evaluator_approved_answer(tmp_path: Path):
    adapter = SequenceAdapter(['{"answer":"wrong"}', '{"answer":"4"}'])
    task_result = run_task(
        task=task(),
        strategy="cranium_rule",
        model_id="gemini-test-model",
        max_calls_per_task=3,
        max_cumulative_tokens=2048,
        timeout_seconds=10,
        max_output_tokens=64,
        checkpoint=tmp_path / "unused.pt",
        budget=RunCallBudget(3),
        adapter_factory=lambda: adapter,
    )
    assert task_result["task_success"] is True
    assert task_result["calls_attempted"] == 2
    assert adapter.calls == 2
    assert adapter.closed is True


def test_run_live_benchmark_rejects_insufficient_cap_before_adapter_creation(tmp_path: Path):
    factory_called = False

    def factory():
        nonlocal factory_called
        factory_called = True
        return SequenceAdapter(['{"answer":"4"}'])

    with pytest.raises(ValueError, match="worst-case budget"):
        run_live_benchmark(
            tasks=[task()],
            strategies=("direct_single_call", "conventional_retry"),
            model_id="gemini-test-model",
            max_calls_per_task=3,
            max_cumulative_tokens=2048,
            timeout_seconds=10,
            max_output_tokens=64,
            checkpoint=tmp_path / "unused.pt",
            max_total_calls=3,
            adapter_factory=factory,
        )
    assert factory_called is False


def test_live_task_dataset_is_unique_and_nonempty():
    tasks = load_tasks()
    assert len(tasks) >= 8
    assert len({item.task_id for item in tasks}) == len(tasks)


def test_ppo_strategy_can_execute_against_injected_adapter(tmp_path: Path):
    checkpoint = Path(__file__).parents[1] / "artifacts" / "m4" / "ppo_simulator.pt"
    adapter = SequenceAdapter(['{"answer":"4"}', '{"answer":"4"}', '{"answer":"4"}'])
    result = run_task(
        task=task(),
        strategy="ppo",
        model_id="gemini-test-model",
        max_calls_per_task=3,
        max_cumulative_tokens=2048,
        timeout_seconds=10,
        max_output_tokens=64,
        checkpoint=checkpoint,
        budget=RunCallBudget(3),
        adapter_factory=lambda: adapter,
    )
    assert result["calls_attempted"] <= 3
    assert result["status"] in {"ACCEPTED", "REJECTED"}
    assert adapter.closed is True


def test_direct_strategy_refuses_call_when_reservation_exceeds_budget(tmp_path: Path):
    adapter = SequenceAdapter(['{"answer":"4"}'])
    result = run_task(
        task=task(),
        strategy="direct_single_call",
        model_id="gemini-test-model",
        max_calls_per_task=3,
        max_cumulative_tokens=1,
        timeout_seconds=10,
        max_output_tokens=64,
        checkpoint=tmp_path / "unused.pt",
        budget=RunCallBudget(3),
        adapter_factory=lambda: adapter,
    )
    assert result["status"] == "REJECTED"
    assert result["calls_attempted"] == 0
    assert "token budget" in (result["rejection_reason"] or "")


def test_conventional_retry_stops_after_unknown_provider_usage(tmp_path: Path):
    from cranium.types import TokenUsageRecord

    class UnknownFirstAdapter(SequenceAdapter):
        def execute_call(self, request):
            self.calls += 1
            content = '{"answer":"wrong"}'
            return ModelResponse(
                call_id=request.call_id,
                model_id=request.model_id,
                content=content,
                usage_record=TokenUsageRecord(is_unknown=True),
            )

    adapter = UnknownFirstAdapter(['{"answer":"4"}'])
    result = run_task(
        task=task(),
        strategy="conventional_retry",
        model_id="gemini-test-model",
        max_calls_per_task=3,
        max_cumulative_tokens=2048,
        timeout_seconds=10,
        max_output_tokens=64,
        checkpoint=tmp_path / "unused.pt",
        budget=RunCallBudget(3),
        adapter_factory=lambda: adapter,
    )
    assert result["calls_attempted"] == 1
    assert result["unknown_usage_responses"] == 1
    assert result["task_success"] is False
    assert "usage was unknown" in (result["rejection_reason"] or "")


def test_full_live_runner_pilot_works_with_injected_mock_adapter():
    checkpoint = Path(__file__).parents[1] / "artifacts" / "m4" / "ppo_simulator.pt"
    strategies = ("direct_single_call", "conventional_retry", "cranium_rule", "ppo")
    report = run_live_benchmark(
        tasks=[task()],
        strategies=strategies,
        model_id="gemini-test-model",
        max_calls_per_task=3,
        max_cumulative_tokens=2048,
        timeout_seconds=10,
        max_output_tokens=64,
        checkpoint=checkpoint,
        max_total_calls=10,
        adapter_factory=lambda: SequenceAdapter(['{"answer":"4"}'] * 3),
        seed=17,
    )
    assert report["status"] == "live_provider_completed"
    assert report["configuration"]["actual_calls_attempted"] == 4
    assert set(report["summary_by_strategy"]) == set(strategies)
    assert report["paired_comparisons_vs_direct"]["ppo"]["paired_tasks"] == 1
    assert report["paired_comparisons_vs_direct"]["ppo"]["matched_determinate_tasks"] == 1
    assert all(
        summary["exact_match_rate"] == 1.0 for summary in report["summary_by_strategy"].values()
    )


@pytest.mark.parametrize(
    "content,expected_outcome,expected_answer,expected_error",
    [
        ('{"answer":"  391  "}', "answer", "391", None),
        ('{"abstain":true}', "abstain", None, None),
        ('{"abstain":false}', None, None, "abstain_must_be_true"),
        ('{"answer":""}', None, None, "empty_answer"),
        ('{"answer":"4","abstain":true}', None, None, "invalid_response_schema"),
        ("not-json", None, None, "invalid_json"),
    ],
)
def test_parse_answerability_contract(content, expected_outcome, expected_answer, expected_error):
    parsed = parse_benchmark_output(content)
    assert parsed.outcome == expected_outcome
    assert parsed.answer == expected_answer
    assert parsed.parse_error == expected_error


def test_answerability_evaluator_accepts_correct_abstention():
    abstention_task = BenchmarkTask(
        task_id="missing_email",
        category="answerability",
        prompt="Find the email address; it is not present.",
        expected_outcome="abstain",
    )
    response = ModelResponse(
        call_id="c-abstain",
        model_id="gemini-test-model",
        content='{"abstain":true}',
    )
    result = AnswerabilityEvaluator(abstention_task).evaluate(response)
    assert result.accepted is True
    assert result.score == 1.0
    assert result.metrics["correct_abstention"] is True
    assert result.metrics["answered_unanswerable"] is False


def test_answerability_evaluator_rejects_answer_to_unanswerable_task():
    abstention_task = BenchmarkTask(
        task_id="missing_due_date",
        category="answerability",
        prompt="Find a due date that is not in the record.",
        expected_outcome="abstain",
    )
    response = ModelResponse(
        call_id="c-guessed",
        model_id="gemini-test-model",
        content='{"answer":"2026-12-31"}',
    )
    result = AnswerabilityEvaluator(abstention_task).evaluate(response)
    assert result.accepted is False
    assert result.metrics["answered_unanswerable"] is True
    assert result.metrics["correct_abstention"] is False


def test_answerability_evaluator_rejects_abstention_on_answerable_task():
    response = ModelResponse(
        call_id="c-overcautious",
        model_id="gemini-test-model",
        content='{"abstain":true}',
    )
    result = AnswerabilityEvaluator(task()).evaluate(response)
    assert result.accepted is False
    assert result.metrics["incorrect_abstention"] is True


def test_answerability_evaluator_rejects_wrong_exact_answer():
    response = ModelResponse(
        call_id="c-wrong",
        model_id="gemini-test-model",
        content='{"answer":"5"}',
    )
    result = AnswerabilityEvaluator(task()).evaluate(response)
    assert result.accepted is False
    assert result.metrics["incorrect_answer"] is True


def test_load_task_dataset_carries_exact_source_identity(tmp_path: Path):
    import hashlib
    import json

    dataset_path = tmp_path / "custom_tasks.json"
    payload = {
        "dataset_id": "cranium-answerability-custom-candidate-v1",
        "description": "Test-only custom dataset.",
        "answer_contract": "Return an answer or abstain when information is missing.",
        "labeling": {
            "expected_outcome": "Labels are fixed before evaluation.",
            "answer_gold": "Exact output string for answer tasks.",
            "abstention_gold": "Abstain for missing-information tasks.",
            "limitations": "Test fixture only.",
        },
        "tasks": [
            {
                "task_id": "custom-task-01",
                "category": "arithmetic",
                "prompt": "Calculate two plus two.",
                "expected_outcome": "answer",
                "gold_answer": "4",
            }
        ],
    }
    source = json.dumps(payload, indent=2).encode("utf-8")
    dataset_path.write_bytes(source)

    dataset = load_task_dataset(dataset_path)

    assert dataset.dataset_id == payload["dataset_id"]
    assert dataset.sha256 == hashlib.sha256(source).hexdigest()
    assert dataset.file_name == "custom_tasks.json"
    assert [item.task_id for item in dataset.tasks] == ["custom-task-01"]


def test_load_task_dataset_requires_explicit_dataset_id(tmp_path: Path):
    import json

    dataset_path = tmp_path / "missing_id.json"
    dataset_path.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "custom-task-01",
                        "category": "arithmetic",
                        "prompt": "Calculate two plus two.",
                        "gold_answer": "4",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dataset_id"):
        load_task_dataset(dataset_path)


def test_load_tasks_contains_answerable_and_abstention_labels():
    tasks = load_tasks()
    assert len(tasks) == 12
    assert sum(item.expected_outcome == "answer" for item in tasks) == 8
    assert sum(item.expected_outcome == "abstain" for item in tasks) == 4
    assert {item.task_id for item in tasks} >= {
        "extract_missing_email_01",
        "invoice_due_date_missing_01",
        "timezone_missing_01",
        "incomplete_budget_01",
    }


def test_benchmark_task_rejects_inconsistent_gold_labels():
    with pytest.raises(ValueError, match="require a non-empty gold_answer"):
        BenchmarkTask(
            task_id="bad-answer-task",
            category="test",
            prompt="Prompt",
            expected_outcome="answer",
        )
    with pytest.raises(ValueError, match="must not contain a gold_answer"):
        BenchmarkTask(
            task_id="bad-abstain-task",
            category="test",
            prompt="Prompt",
            gold_answer="invented",
            expected_outcome="abstain",
        )


def test_summary_separates_answer_accuracy_from_abstention_quality():
    rows = [
        {
            "strategy": "test",
            "task_success": True,
            "expected_outcome": "answer",
            "evaluation_metrics": {
                "expected_outcome": "answer",
                "exact_match": True,
                "correct_abstention": False,
                "incorrect_abstention": False,
                "incorrect_answer": False,
                "answered_unanswerable": False,
                "parse_ok": True,
            },
            "wall_latency_ms": 1.0,
            "known_usage_responses": 1,
            "prompt_tokens_known": 10,
            "completion_tokens_known": 2,
            "unknown_usage_responses": 0,
            "estimated_cost": None,
            "calls_attempted": 1,
        },
        {
            "strategy": "test",
            "task_success": True,
            "expected_outcome": "abstain",
            "evaluation_metrics": {
                "expected_outcome": "abstain",
                "exact_match": False,
                "correct_abstention": True,
                "incorrect_abstention": False,
                "incorrect_answer": False,
                "answered_unanswerable": False,
                "parse_ok": True,
            },
            "wall_latency_ms": 2.0,
            "known_usage_responses": 1,
            "prompt_tokens_known": 10,
            "completion_tokens_known": 2,
            "unknown_usage_responses": 0,
            "estimated_cost": None,
            "calls_attempted": 1,
        },
        {
            "strategy": "test",
            "task_success": False,
            "expected_outcome": "abstain",
            "evaluation_metrics": {
                "expected_outcome": "abstain",
                "exact_match": False,
                "correct_abstention": False,
                "incorrect_abstention": False,
                "incorrect_answer": False,
                "answered_unanswerable": True,
                "parse_ok": True,
            },
            "wall_latency_ms": 3.0,
            "known_usage_responses": 1,
            "prompt_tokens_known": 10,
            "completion_tokens_known": 2,
            "unknown_usage_responses": 0,
            "estimated_cost": None,
            "calls_attempted": 1,
        },
    ]
    summary = summarize_live(rows)["test"]
    assert summary["task_success_rate"] == pytest.approx(2 / 3)
    assert summary["exact_answer_rate"] == 1.0
    assert summary["correct_abstentions"] == 1
    assert summary["abstention_recall"] == pytest.approx(0.5)
    assert summary["answered_unanswerable_tasks"] == 1


def test_mixed_answerability_pilot_runs_all_four_strategies(tmp_path: Path):
    abstention_task = BenchmarkTask(
        task_id="missing_email",
        category="answerability",
        prompt="Find this employee's email. The record does not contain it.",
        expected_outcome="abstain",
    )

    class TaskAwareAdapter(SequenceAdapter):
        def __init__(self):
            super().__init__([])

        def execute_call(self, request):
            self.calls += 1
            if "does not contain it" in request.prompt:
                content = '{"abstain":true}'
            else:
                content = '{"answer":"4"}'
            prompt_tokens = max(1, len(request.prompt) // 4)
            completion_tokens = max(1, len(content) // 4)
            return ModelResponse(
                call_id=request.call_id,
                model_id=request.model_id,
                content=content,
                finish_reason="stop",
                token_usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                latency_ms=1.5,
            )

    strategies = ("direct_single_call", "conventional_retry", "cranium_rule", "ppo")
    checkpoint = Path(__file__).parents[1] / "artifacts" / "m4" / "ppo_simulator.pt"
    report = run_live_benchmark(
        tasks=[task(), abstention_task],
        strategies=strategies,
        model_id="gemini-test-model",
        max_calls_per_task=3,
        max_cumulative_tokens=2048,
        timeout_seconds=10,
        max_output_tokens=64,
        checkpoint=checkpoint,
        max_total_calls=20,
        adapter_factory=TaskAwareAdapter,
        seed=29,
    )

    assert report["task_dataset"] == "cranium-programmatic-task-set-v1"
    for summary in report["summary_by_strategy"].values():
        assert summary["tasks"] == 2
        assert summary["task_success_rate"] == 1.0
        assert summary["exact_answer_rate"] == 1.0
        assert summary["correct_abstentions"] == 1
        assert summary["abstention_recall"] == 1.0
        assert summary["answered_unanswerable_tasks"] == 0


def test_exact_answer_evaluator_name_remains_compatible():
    assert ExactAnswerEvaluator is AnswerabilityEvaluator


def test_live_artifact_writer_emits_trajectory_and_independent_labels(tmp_path: Path):
    report = {
        "results": [
            {
                "task_id": "unit_math",
                "strategy": "cranium_rule",
                "status": "ACCEPTED",
                "task_success": True,
                "evaluation_metrics": {"exact_match": True},
                "estimated_cost": 0.0002,
                "estimated_cost_currency": "USD",
                "price_schedule_id": "test-prices-2026-12",
                "trajectory_record": {
                    "schema_version": 2,
                    "trajectory_id": "trajectory-1",
                    "request_id": "request-1",
                    "policy": {"id": "rule", "version": "1"},
                    "final_status": "ACCEPTED",
                    "terminal_reason_code": "accepted",
                    "calls_made": 1,
                    "successful_responses": 1,
                    "provider_attempts": 1,
                    "call_budget": 3,
                    "token_budget": 512,
                    "deadline_ms": 30000,
                    "elapsed_seconds": 0.25,
                    "steps": [],
                },
            }
        ]
    }

    written = write_live_run_artifacts(report, tmp_path)

    import json

    trajectories = [
        json.loads(line) for line in Path(written["trajectories"]).read_text().splitlines()
    ]
    outcomes = [json.loads(line) for line in Path(written["outcomes"]).read_text().splitlines()]
    costs = [json.loads(line) for line in Path(written["provider_costs"]).read_text().splitlines()]
    assert trajectories[0]["trajectory_id"] == "trajectory-1"
    assert outcomes[0]["request_id"] == "request-1"
    assert outcomes[0]["task_utility"] == 1.0
    assert outcomes[0]["evaluator_version"] == ANSWERABILITY_EVALUATOR_VERSION
    assert costs[0]["measurement"] == "estimated"
    assert costs[0]["source_version"] == "test-prices-2026-12"


def test_live_artifact_writer_does_not_label_runtime_error_as_task_failure(tmp_path: Path):
    report = {
        "results": [
            {
                "task_id": "unit_math",
                "strategy": "cranium_rule",
                "status": "ERROR",
                "task_success": False,
                "evaluation_metrics": {"exact_match": False},
                "trajectory_record": {
                    "trajectory_id": "trajectory-error",
                    "request_id": "request-error",
                },
            }
        ]
    }

    written = write_live_run_artifacts(report, tmp_path)

    import json

    outcomes = [json.loads(line) for line in Path(written["outcomes"]).read_text().splitlines()]
    assert outcomes[0]["status"] == "infrastructure_failure"
    assert outcomes[0]["task_utility"] is None


def test_paired_comparison_excludes_infrastructure_and_constraint_outcomes():
    from benchmarks.m5.live_runner import _paired_comparisons_vs_direct

    rows = [
        {
            "task_id": "a",
            "strategy": "direct_single_call",
            "task_success": True,
            "task_outcome_class": "determinate",
        },
        {
            "task_id": "b",
            "strategy": "direct_single_call",
            "task_success": False,
            "task_outcome_class": "infrastructure_failure",
        },
        {
            "task_id": "c",
            "strategy": "direct_single_call",
            "task_success": False,
            "task_outcome_class": "determinate",
        },
        {
            "task_id": "a",
            "strategy": "cranium_rule",
            "task_success": False,
            "task_outcome_class": "determinate",
        },
        {
            "task_id": "b",
            "strategy": "cranium_rule",
            "task_success": False,
            "task_outcome_class": "determinate",
        },
        {
            "task_id": "c",
            "strategy": "cranium_rule",
            "task_success": False,
            "task_outcome_class": "constraint_violation",
        },
    ]

    result = _paired_comparisons_vs_direct(rows, ("direct_single_call", "cranium_rule"))[
        "cranium_rule"
    ]

    assert result["candidate_tasks"] == 3
    assert result["matched_determinate_tasks"] == 1
    assert result["task_level_deltas"] == {"a": -1}
    assert result["excluded_task_classes"]["direct_single_call"]["infrastructure_failure"] == 1
    assert result["excluded_task_classes"]["cranium_rule"]["constraint_violation"] == 1


def test_live_report_preserves_custom_dataset_identity():
    custom_hash = "a" * 64
    report = run_live_benchmark(
        tasks=[task()],
        strategies=("direct_single_call",),
        model_id="gemini-test-model",
        max_calls_per_task=1,
        max_cumulative_tokens=512,
        timeout_seconds=5,
        max_output_tokens=32,
        checkpoint=Path("unused.pt"),
        max_total_calls=1,
        adapter_factory=lambda: SequenceAdapter(['{"answer":"4"}']),
        dataset_id="cranium-answerability-custom-candidate-v1",
        dataset_sha256=custom_hash,
        dataset_file_name="custom_tasks.json",
    )

    assert report["task_dataset"] == "cranium-answerability-custom-candidate-v1"
    assert report["configuration"]["task_dataset_sha256"] == custom_hash
    assert report["configuration"]["task_dataset_file_name"] == "custom_tasks.json"
