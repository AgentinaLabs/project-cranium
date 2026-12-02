# M5 — Initial Benchmarking Infrastructure

**Status:** Synthetic benchmark harness implemented; live-provider benchmarking not yet performed.

## Purpose

Compare controller strategies under a controlled and reproducible environment before attempting provider-backed evaluation. The benchmark is deliberately limited to synthetic task outcomes; it is not evidence of real-world LLM quality.

## Compared methods

- Direct single-call baseline: invokes the same adapter directly once, bypassing the Cranium Gateway and its policy/retry orchestration.
- Fixed-budget wrapper: consumes all configured calls before considering the final response.
- Existing rule-based controller: retries failures and accepts the first evaluator-approved result.
- M4 PPO controller: deterministic policy inference from the saved synthetic-training checkpoint.

## Fairness controls

All strategies are evaluated on the same episode seed set in each synthetic-success-probability scenario. Each seed initializes the same Bernoulli outcome generator. Policy comparisons are therefore paired by episode seed. The report includes paired bootstrap confidence intervals for PPO-minus-baseline success-rate differences.

## Metrics

Success rate with Wilson 95% confidence interval; accepted/rejected/error rates; mean calls; prompt, completion and total tokens; simulated model latency; and measured end-to-end wall latency (mean, p50, p95).

No provider price is hard-coded. Cost is omitted because this stage has no live provider billing data.

## Limitations

The direct comparator invokes the same adapter and synthetic evaluator without using Gateway. This isolates the in-process orchestration and retry effects, but is not a live network/API comparison.

The simulator uses a synthetic Bernoulli oracle. The evaluator sees simulator ground truth, which is unavailable for actual provider outputs. The benchmark therefore evaluates controller mechanics and resource trade-offs, not semantic correctness. PPO was trained in this same family of synthetic environment; the evaluation seeds are held out, but this is not an out-of-distribution or live-provider test.

The PPO checkpoint's synthetic training history and architecture remain fixed. This benchmark does not retrain PPO and does not claim that PPO outperforms the rule baseline.

## Run

```bash
pip install -e '.[dev,rl]'
python -m benchmarks.m5.runner --episodes 500
```

Outputs: `benchmarks/m5/results/report.json` and `benchmarks/m5/results/episodes.csv`.

## Initial executed result (2026-12-01)

The executed run used 500 paired episode seeds per policy at simulator success probabilities 0.15, 0.35 and 0.65 (6,000 policy episodes total). The rule-based and PPO controllers produced identical success rates, mean call counts and token usage in every condition. PPO did not outperform the rule baseline, and its local wall-clock overhead was higher due to neural policy inference. The full metrics, confidence intervals and paired bootstrap comparisons are in `benchmarks/m5/RESULTS.md` and `benchmarks/m5/results/report.json`.

This remains a synthetic-only finding. It is not evidence about semantic answer quality or real provider performance.

## Live-provider follow-up

The opt-in Gemini live benchmark harness is implemented separately in `benchmarks/m5/live_runner.py`, with its task set in `benchmarks/m5/live_tasks.json`. It compares a one-shot direct call, a conventional feedback-retry application, Cranium's current rule policy, and the experimental synthetic-trained PPO policy. The evaluator checks exact JSON answer values against fixed task keys; it is intentionally narrow and is not a general semantic-quality metric.

The harness was implemented and tested with mock adapters; no M5 benchmark run against a live provider has been completed. A separate single-request Gemini smoke attempt later reached Google but returned HTTP 402 while AI Studio Prepay showed a ₹0.00 balance. The runner requires `--confirm-live-run`, a caller-provided `--max-total-calls`, local Gemini credentials and an enabled model ID. It stops retries when usage is unknown or the configured token reservation cannot be verified. See `m5_live_provider_benchmark.md` for the full protocol and limitations.
