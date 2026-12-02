# Provider smoke testing

**Status:** The single-request smoke runner is implemented but has not been tested or executed in the implementation-first build.

## Purpose

`examples/provider_smoke_test.py` performs one bounded model call through the Cranium gateway for Gemini, OpenAI Responses, or Anthropic Messages. It uses an independent sentinel evaluator and accepts only the exact response `CRANIUM_PROVIDER_SMOKE_OK`. It reports the provider/model, gateway status, call count, elapsed time, token metadata when available, and a pass/fail sentinel result. It does not print or persist the raw response body.

This check establishes only that one request traversed the adapter/gateway and produced the expected marker. It is not an answer-quality benchmark, cost study, reliability study, or provider-superiority comparison.

## Install

Install the SDK for the selected provider:

```powershell
python -m pip install -e ".[gemini,dev,rl]"
# or: python -m pip install -e ".[openai,dev,rl]"
# or: python -m pip install -e ".[anthropic,dev,rl]"
```

## Configure and run

Credentials are read from process environment variables. Do not pass API keys in arguments, source code, or screenshots.

Gemini:

```powershell
$env:GEMINI_API_KEY = "<set securely>"
$env:CRANIUM_GEMINI_MODEL = "<enabled model id>"
python -m examples.provider_smoke_test --provider gemini --confirm-live-run
```

OpenAI:

```powershell
$env:OPENAI_API_KEY = "<set securely>"
$env:CRANIUM_OPENAI_MODEL = "<enabled model id>"
python -m examples.provider_smoke_test --provider openai --confirm-live-run
```

Anthropic:

```powershell
$env:ANTHROPIC_API_KEY = "<set securely>"
$env:CRANIUM_ANTHROPIC_MODEL = "<enabled model id>"
python -m examples.provider_smoke_test --provider anthropic --confirm-live-run
```

An explicit `--model` may be supplied instead of the model environment variable. The timeout defaults to 45 seconds and can be changed with `--timeout-seconds` (maximum 180 seconds). The runner omits explicit sampling parameters for provider portability; native defaults may differ. Anthropic Messages API version `2026-10-21` does not accept temperature/top-p/top-k.

## Interpretation

A passing sentinel confirms only one live round trip, the gateway's one-call cap, the exact output check, and the usage metadata returned by the provider. It does not establish provider billing reconciliation, cancellation of timed-out server-side generation, answer quality, or comparative advantage. Confirm that the selected account is authorized and that any required billing setup is active before explicitly confirming a live run.
