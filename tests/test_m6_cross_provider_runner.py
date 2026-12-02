"""Offline tests for the M6 provider registry and common benchmark protocol."""

from __future__ import annotations

from benchmarks.m5.live_runner import BenchmarkTask, run_live_benchmark
from benchmarks.m6 import cross_provider_runner
from benchmarks.m6.cross_provider_runner import _provider_adapter, build_parser

from cranium.adapters.base import ModelAdapter
from cranium.adapters.registry import provider_names
from cranium.types import ModelResponse


class OneResponseAdapter(ModelAdapter):
    def __init__(self):
        self.closed = False
        self.requests = []

    def supports_model(self, model_id: str) -> bool:
        return model_id == "test-model"

    def execute_call(self, request):
        self.requests.append(request)
        return ModelResponse(
            call_id=request.call_id,
            model_id=request.model_id,
            content='{"answer":"4"}',
            token_usage={"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
            latency_ms=1.0,
        )

    def close(self):
        self.closed = True


def test_provider_registry_resolves_lazy_factories_without_credentials(monkeypatch):
    created = []

    class AdapterMarker:
        pass

    def fake_create_provider_adapter(provider):
        created.append(provider)
        return AdapterMarker()

    monkeypatch.setattr(
        cross_provider_runner,
        "create_provider_adapter",
        fake_create_provider_adapter,
    )

    gemini_factory, gemini_name = _provider_adapter("gemini")
    openai_factory, openai_name = _provider_adapter("openai")
    anthropic_factory, anthropic_name = _provider_adapter("anthropic")

    assert gemini_name == "gemini"
    assert openai_name == "openai"
    assert anthropic_name == "anthropic"
    assert callable(gemini_factory)
    assert callable(openai_factory)
    assert callable(anthropic_factory)
    assert created == []  # resolving a provider must not construct an SDK client
    assert isinstance(gemini_factory(), AdapterMarker)
    assert isinstance(openai_factory(), AdapterMarker)
    assert isinstance(anthropic_factory(), AdapterMarker)
    assert created == ["gemini", "openai", "anthropic"]
    assert set(provider_names()) == {"gemini", "openai", "anthropic"}


def test_cross_provider_cli_accepts_custom_task_dataset():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--provider",
            "openai",
            "--model",
            "gpt-test-model",
            "--task-file",
            "custom_tasks.json",
            "--max-total-calls",
            "10",
        ]
    )

    assert args.task_file == __import__("pathlib").Path("custom_tasks.json")


def test_cross_provider_cli_requires_explicit_provider_model_and_request_cap():
    parser = build_parser()
    args = parser.parse_args(
        ["--provider", "openai", "--model", "gpt-test-model", "--max-total-calls", "30"]
    )
    assert args.provider == "openai"
    assert args.model == "gpt-test-model"
    assert args.max_total_calls == 30
    assert args.confirm_live_run is False


def test_shared_benchmark_engine_records_provider_identity(tmp_path):
    adapters = []

    def adapter_factory():
        adapter = OneResponseAdapter()
        adapters.append(adapter)
        return adapter

    report = run_live_benchmark(
        tasks=[
            BenchmarkTask(
                task_id="unit-math",
                category="arithmetic",
                prompt="Calculate two plus two.",
                gold_answer="4",
            )
        ],
        strategies=("direct_single_call",),
        model_id="test-model",
        max_calls_per_task=1,
        max_cumulative_tokens=512,
        timeout_seconds=5.0,
        max_output_tokens=32,
        checkpoint=tmp_path / "not-used.pt",
        max_total_calls=1,
        adapter_factory=adapter_factory,
        temperature=None,
        provider_id="openai_responses_api",
        benchmark_id="cranium_m6_cross_provider",
    )
    assert report["provider"] == "openai_responses_api"
    assert report["benchmark"] == "cranium_m6_cross_provider"
    assert report["configuration"]["actual_calls_attempted"] == 1
    assert report["configuration"]["temperature"] is None
    assert report["configuration"]["temperature_mode"] == "provider_default_parameter_omitted"
    assert adapters[0].requests[0].temperature is None
    assert report["results"][0]["task_success"] is True
    assert report["results"][0]["task_outcome_class"] == "determinate"


def test_cross_provider_cli_accepts_split_manifest_selection():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--provider",
            "openai",
            "--model",
            "gpt-test-model",
            "--split-manifest",
            "split_manifest.json",
            "--split",
            "test",
            "--max-total-calls",
            "10",
        ]
    )

    assert args.task_ids is None
    assert args.split_manifest == __import__("pathlib").Path("split_manifest.json")
    assert args.split == "test"
