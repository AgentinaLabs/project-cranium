# M6 — Cross-Provider Adapters and Matched Benchmark Runner

**Implementation status:** OpenAI Responses and Anthropic Messages adapter source, offline contract tests, and a provider-agnostic benchmark CLI have been added. They have **not yet been tested, compiled, linted, or called against live providers** in this implementation-first build phase.

## 1. Adapter architecture

Both adapters implement the existing `cranium.adapters.base.ModelAdapter` contract:

- `OpenAIAdapter` uses the official OpenAI Python SDK Responses API.
- `AnthropicAdapter` uses the official Anthropic Python SDK Messages API.
- SDK imports are lazy: the core package can be imported without installing every provider SDK.
- Credentials are obtained from an explicit constructor argument or the provider's process environment variable.
- An injected SDK-compatible client is supported for later offline contract tests and remains caller-owned; only internally created clients are closed by the adapter.
- SDK retries are disabled (`max_retries=0`) so the Cranium controlled-call manager remains the source of provider-attempt accounting. The Gemini adapter also disables SDK automatic continuation so a single Cranium call cannot hide multiple provider requests.
- The gateway's per-call timeout is passed to each SDK client through `with_options`.
- Provider exception messages are not copied into Cranium errors; only safe exception class/status information is exposed.

## 2. Provider mapping

| Cranium request | OpenAI Responses API | Anthropic Messages API |
|---|---|---|
| Model ID | `model` | `model` |
| Prompt | `input` | user `messages` content |
| System instruction | `instructions` | `system` |
| Output limit | `max_output_tokens` | required `max_tokens` |
| Sampling parameters | `temperature` when supplied | Omitted for API version `2026-10-21`; explicit values are rejected |
| Stop sequences | Explicitly rejected when non-empty | `stop_sequences` |
| Privacy | `store=False` | No conversation persistence feature enabled by this adapter |
| Retry control | `max_retries=0` | `max_retries=0` |
| Timeout | per-call SDK client option | per-call SDK client option |

The OpenAI Responses API create contract currently does not expose the same stop-sequence field used by Cranium/Gemini/Anthropic. The adapter raises `CallExecutionError` for non-empty stop sequences rather than silently ignoring a requested generation constraint. The Responses API documents `max_output_tokens`, `temperature`, and `store`; OpenAI's SDK documents retry and timeout controls. [OpenAI Responses create](https://developers.openai.com/api/reference/python/resources/responses/methods/create) · [OpenAI Python SDK](https://developers.openai.com/api/reference/python).

Anthropic Messages API requires `max_tokens` and supports system prompts and `stop_sequences`. This adapter uses Anthropic Python SDK 2.x and explicitly sets Messages API version `2026-10-21`. That API version removes `temperature`, `top_p`, and `top_k`; the adapter rejects a non-None Cranium temperature rather than sending an invalid field. M6 omits sampling parameters for all providers and records that provider-native defaults may differ. Its usage object reports ordinary input, cache-creation input, and cache-read input separately. The adapter adds those three input components when all required usage fields are exposed; if schema fields are absent or token counts are invalid, it marks usage unknown rather than zero-filling. [Anthropic Messages create](https://platform.claude.com/docs/en/api/python/messages/create) · [Anthropic Python SDK](https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python).

## 3. Optional installation

Install all provider SDKs and the project development/RL dependencies:

```powershell
python -m pip install -e ".[providers,dev,rl]"
```

Install only one provider when preferred:

```powershell
python -m pip install -e ".[openai]"
python -m pip install -e ".[anthropic]"
```

The optional dependency ranges are declared in `pyproject.toml`. They do not install provider SDKs for users who only need the mock/core adapter.

## 4. Credentials

| Provider | Environment variable | Default model environment variable |
|---|---|---|
| Gemini | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `CRANIUM_GEMINI_MODEL` |
| OpenAI | `OPENAI_API_KEY` | `CRANIUM_OPENAI_MODEL` |
| Anthropic | `ANTHROPIC_API_KEY` | `CRANIUM_ANTHROPIC_MODEL` |

Set credentials locally in the current process environment. Never include keys in CLI arguments, source code, `.env` files committed to Git, telemetry, benchmark reports, or screenshots.

## 5. M6 matched benchmark runner

The runner is `benchmarks/m6/cross_provider_runner.py`. It reuses the fixed M5 answerability dataset, task evaluator, four strategy arms, token/call caps, output artifacts and paired task comparison logic. One provider is run per invocation; run separate invocations with the same task IDs and strategy configuration for matched provider comparisons.

OpenAI example:

```powershell
$env:OPENAI_API_KEY = "<configure securely in this local process>"
$env:CRANIUM_OPENAI_MODEL = "<enabled model id>"
python -m benchmarks.m6.cross_provider_runner `
  --provider openai `
  --max-total-calls 30 `
  --confirm-live-run
```

Anthropic example:

```powershell
$env:ANTHROPIC_API_KEY = "<configure securely in this local process>"
$env:CRANIUM_ANTHROPIC_MODEL = "<enabled model id>"
python -m benchmarks.m6.cross_provider_runner `
  --provider anthropic `
  --max-total-calls 30 `
  --confirm-live-run
```

Gemini can also be selected with `--provider gemini`. The default task selection uses three tasks (two answerable and one abstention task), four strategies, up to three calls per task, and a calculated worst-case cap of 30 provider attempts. The CLI refuses a cap below the computed worst case and requires `--confirm-live-run`. Do not use the synthetic PPO checkpoint as production policy; this is an exploratory comparison only.

Each run writes to `benchmarks/m6/<provider>/<UTC timestamp>/` unless `--output-dir` is specified. A non-empty output directory is rejected to avoid mixing runs. Artifacts include a full JSON report, compact CSV, privacy-minimized trajectory JSONL, independent outcome JSONL, and optional estimated provider-cost JSONL. Each result records `task_outcome_class` as `determinate`, `infrastructure_failure`, or `constraint_violation`; provider and infrastructure failures are reported separately from wrong-answer outcomes.

## 6. Cost, privacy and scientific limits

- `store=False` is sent to OpenAI Responses. Do not assume this alone is a complete data-retention policy; review provider account terms and organization settings.
- The Anthropic adapter does not enable provider prompt caching or server tools.
- Token counts are normalized for Cranium accounting. Anthropic cache tokens and OpenAI cached-input detail are surfaced in metadata; a single input-token price cannot necessarily represent cache creation/read/discounted rates. Any simple input/output token-price calculation is an estimate, not a billing reconciliation.
- Provider SDK timeouts terminate the client request wait but do not prove server-side generation cancellation or that no billable work occurred.
- Model names and release families are not capability-equivalent. Cross-provider experiments should choose models with roughly comparable task suitability and report exact model IDs/versions, protocol, date, budgets and pricing sources. M6 omits explicit sampling parameters for all providers, but provider-native defaults may differ; report this as a limitation rather than claiming identical sampling distributions.
- The M5 evaluator uses a small constructed set of exact-answer and explicit-abstention labels. It cannot support broad reasoning quality, factuality, calibration or provider superiority claims.
- M4 PPO was trained on a synthetic environment. Real-provider PPO results are exploratory and out of distribution.

## 7. Build status boundary

Adapter files and tests are present. No OpenAI/Anthropic credentials are required for module import, but the contract tests still need to be run in the next validation phase. No cross-provider live request or M6 generalization claim has been made.

## Dataset identity

The cross-provider runner accepts `--task-file` and records the declared dataset ID plus the SHA-256 of the exact file bytes in every provider report. The M6 analyzer requires matching task dataset IDs and hashes, so runs created from different edits or task-file versions cannot be silently compared as matched experiments. Use the same immutable dataset file for every provider in a comparison.


The M6 protocol version is now `m6-protocol-1.3`; it records the validated train/validation/test split-manifest provenance when a split is selected.

## Split-manifest provenance

The cross-provider runner accepts `--split-manifest <path> --split validation|test` (and can use `train` for explicitly exploratory diagnostics). It validates the manifest against the exact task file and records the manifest hash, source dataset hash, split name, and task IDs. Cross-provider reports should be paired only when they share the same manifest hash, selected task IDs, task file hash, and compatible protocol settings. The M6 protocol identifier is `m6-protocol-1.3`.
