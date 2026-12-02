# M4 — Initial PPO Executive Controller

**Status:** Initial controller prototype implemented and trained in a synthetic simulator. Not approved for production use or real-provider policy deployment.

## Objective

Provide an executable, trainable controller behind Cranium's existing `PolicyEngine` boundary. This first M4 implementation intentionally limits learning to the three existing high-level actions:

- `CALL_MODEL`
- `ACCEPT_RESPONSE`
- `REJECT_REQUEST`

The model identifier, prompt strategy, temperature and output-token limit remain fixed configuration. The controller does not learn continuous or parameterized call settings in this stage.

## Implementation

- `src/cranium/controller/ppo.py` implements a PyTorch actor-critic network and clipped-surrogate PPO update.
- The policy encodes 12 observable features from `ObservableState`; it does not access model weights, hidden activations or private reasoning.
- A legal-action mask prevents accepting before an evaluator-approved response exists, calling after the request call limit is exhausted, calling when a token ceiling is exhausted, and calling when cumulative usage is unknown under an active token ceiling.
- The model request uses the first caller-allowed model and fixed configured inference parameters.
- PPO checkpoints are saved atomically and loaded using PyTorch's weights-only loading mode.
- PyTorch is an optional dependency: `pip install -e '.[rl]'`.

## Gateway safety hardening

The gateway independently validates acceptance. It returns `ERROR` if a policy tries to accept without an observed response, without an accepted evaluation, or with output text that differs from the evaluator-approved response. It also rejects a model request whose `request_id` differs from the active request.

These checks are defense-in-depth. The policy's action mask is not treated as the only safety boundary.

## Synthetic training environment

`experiments/m4/simulated_environment.py` provides a seeded simulator whose adapter produces Bernoulli success/failure outcomes. A simulator-only oracle evaluator reads the generated success flag. The experiment trains PPO over 1,200 episodes and evaluates it on 500 held-out random seeds at synthetic success probabilities 0.15, 0.35 and 0.65, alongside the deterministic rule-based baseline.

Terminal reward used for this prototype:

- accepted synthetic success: `1.0 - 0.08 * calls_made`
- rejected / unsuccessful episode: `-0.60 - 0.04 * calls_made`

This reward is a controlled simulator objective, not a validated real-world LLM utility function.

## Synthetic evaluation result

The fixed-seed evaluation used 500 held-out episodes at each of three simulator success
probabilities. PPO exactly matched the rule-based baseline on the reported aggregate
metrics in this run:

| Simulator success probability | Policy | Success rate | Average calls | Average terminal reward |
|---:|---|---:|---:|---:|
| 0.15 | PPO | 0.390 | 2.486 | -0.10168 |
| 0.15 | Rule baseline | 0.390 | 2.486 | -0.10168 |
| 0.35 | PPO | 0.724 | 2.032 | 0.42896 |
| 0.35 | Rule baseline | 0.724 | 2.032 | 0.42896 |
| 0.65 | PPO | 0.964 | 1.456 | 0.83024 |
| 0.65 | Rule baseline | 0.964 | 1.456 | 0.83024 |

This is evidence that the policy can be trained and executed through the gateway in the
synthetic environment. It is **not** evidence that PPO is better than the baseline; in
this experiment it did not outperform the baseline. Full machine-readable results are
stored in `experiments/m4/results/evaluation.json`.

## Important limitations

1. The synthetic oracle is unavailable for real provider outputs. It must never be used to evaluate actual Gemini responses.
2. The current production evaluator remains structural and cannot establish semantic correctness.
3. The trained synthetic checkpoint is not a production policy and must not be deployed against a real Gemini model as though it were trained on real task utility.
4. This controller learns only among three high-level actions. It does not select models, rewrite prompts, or tune generation parameters.
5. PPO training results are a code-path demonstration, not evidence that Cranium improves task quality, cost or latency over direct LLM use.
6. The M2A–M2E research workstream is intentionally skipped by project direction. The limited assumptions above are engineering choices for this initial prototype, not a claim that the full mathematical specification was approved.

## Run

Install the optional dependency and run the simulator:

```bash
pip install -e '.[rl]'
python -m experiments.m4.train_ppo_mock
```

The script writes its evaluation report under `experiments/m4/results/` and its synthetic checkpoint under `artifacts/m4/`.
