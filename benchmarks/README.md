# Benchmarks

This directory stores reproducible benchmark protocols, task sets, result records and comparison scripts.

## M5

- `m5/runner.py`: synthetic Bernoulli simulator benchmark. The results measure controller mechanics only, not semantic LLM quality.
- `m5/live_runner.py`: opt-in Gemini live-provider benchmark comparing direct invocation, conventional feedback retry, Cranium rule-based control and the experimental PPO policy.
- `m5/live_tasks.json`: small answerability task set with fixed answers and explicit abstention labels.

Live requests require explicit confirmation and a caller-specified maximum request count. See [`docs/engineering/m5_live_provider_benchmark.md`](../docs/engineering/m5_live_provider_benchmark.md) before running. Never commit API keys or benchmark credentials.

Benchmark results must be reproducible and must not present synthetic outcomes as live model measurements.
