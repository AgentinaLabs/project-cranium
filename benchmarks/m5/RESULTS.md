# M5 Synthetic Benchmark Results

**Run status:** Completed (synthetic simulator only).
**Run date:** 2026-12-01.
**Episodes:** 500 per policy per scenario; 6,000 total policy episodes.
**Seeds:** 70000–70499 reused across all policies within each scenario.
**Maximum calls:** 3.

## Results

| Synthetic success probability | Strategy | Success rate (Wilson 95% CI) | Mean calls | Mean total tokens | Mean wall latency (ms) | P95 wall latency (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 0.15 | Direct single call | 0.122 (0.096–0.154) | 1.000 | 20.756 | 1.123 | 1.144 |
| 0.15 | Fixed-budget wrapper | 0.164 (0.134–0.199) | 3.000 | 62.124 | 4.141 | 4.478 |
| 0.15 | Rule-based controller | 0.382 (0.340–0.425) | 2.622 | 54.298 | 3.711 | 4.658 |
| 0.15 | PPO controller | 0.382 (0.340–0.425) | 2.622 | 54.298 | 4.846 | 5.826 |
| 0.35 | Direct single call | 0.342 (0.302–0.385) | 1.000 | 20.316 | 1.106 | 1.172 |
| 0.35 | Fixed-budget wrapper | 0.378 (0.337–0.421) | 3.000 | 60.848 | 4.119 | 4.369 |
| 0.35 | Rule-based controller | 0.744 (0.704–0.780) | 2.070 | 41.982 | 2.981 | 4.336 |
| 0.35 | PPO controller | 0.744 (0.704–0.780) | 2.070 | 41.982 | 3.988 | 5.828 |
| 0.65 | Direct single call | 0.628 (0.585–0.669) | 1.000 | 19.744 | 1.126 | 1.158 |
| 0.65 | Fixed-budget wrapper | 0.644 (0.601–0.685) | 3.000 | 59.136 | 4.289 | 5.426 |
| 0.65 | Rule-based controller | 0.960 (0.939–0.974) | 1.476 | 29.076 | 2.302 | 4.289 |
| 0.65 | PPO controller | 0.960 (0.939–0.974) | 1.476 | 29.076 | 3.027 | 5.349 |

## Paired PPO comparisons

PPO-minus-baseline success-rate differences were computed using the same per-episode seeds, with 2,000 paired bootstrap resamples per comparison.

### Simulator probability 0.15
- `ppo_minus_direct_single_call_success_rate`: +0.260; bootstrap 95% CI [+0.222, +0.298].
- `ppo_minus_fixed_budget_wrapper_success_rate`: +0.218; bootstrap 95% CI [+0.184, +0.254].
- `ppo_minus_rule_based_success_rate`: +0.000; bootstrap 95% CI [+0.000, +0.000].

### Simulator probability 0.35
- `ppo_minus_direct_single_call_success_rate`: +0.402; bootstrap 95% CI [+0.362, +0.448].
- `ppo_minus_fixed_budget_wrapper_success_rate`: +0.366; bootstrap 95% CI [+0.324, +0.406].
- `ppo_minus_rule_based_success_rate`: +0.000; bootstrap 95% CI [+0.000, +0.000].

### Simulator probability 0.65
- `ppo_minus_direct_single_call_success_rate`: +0.332; bootstrap 95% CI [+0.290, +0.374].
- `ppo_minus_fixed_budget_wrapper_success_rate`: +0.316; bootstrap 95% CI [+0.276, +0.356].
- `ppo_minus_rule_based_success_rate`: +0.000; bootstrap 95% CI [+0.000, +0.000].

## Interpretation

1. The rule-based controller outperformed the direct single-call and fixed-budget baselines on synthetic success rate in all three tested conditions. It retries after a failed synthetic evaluation and stops after the first accepted response.
2. PPO exactly matched the rule-based controller on success rate, mean calls and token usage in all three conditions. The paired PPO-minus-rule success difference was zero in every condition. This run provides no evidence that PPO is better than the existing rule-based controller.
3. PPO wall latency was higher than the rule-based controller in this local run because neural policy inference adds controller overhead. Absolute wall times are environment-specific and should not be extrapolated to provider-backed traffic.
4. The fixed-budget wrapper deliberately spends all three calls and only evaluates the final response. It is a deliberately simple static comparator, not a recommended production strategy.

## Scope and limitations

- The adapter generates outcomes using a seeded Bernoulli simulator; the evaluator reads simulator ground truth.
- These scores are not semantic LLM answer quality and are not evidence of live Gemini effectiveness.
- The direct baseline uses the same adapter directly, bypassing Gateway and policy orchestration; this is not a real external HTTP/API performance test.
- The simulator reports a 1 ms model latency and sleeps for that duration. Wall latency includes local Python, controller and gateway overhead; machine/runtime conditions affect it.
- No real API cost is calculated because no live provider billing data or provider call was used.
- The PPO checkpoint was trained in the same simulator family. Held-out seeds prevent reuse of exact episodes, but this is not an out-of-distribution evaluation.
- A live provider benchmark still needs a fixed task set, an externally validated task evaluator, pinned provider/model versions, repeat controls, and provider price data.

## Reproduction

```bash
pip install -e '.[dev,rl]'
python -m benchmarks.m5.runner --episodes 500
```

Machine-readable files: `report.json` and `episodes.csv` in this directory.
