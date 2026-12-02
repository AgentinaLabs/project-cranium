# Contributing to Project Cranium

Thanks for contributing. Project Cranium is an experimental, provider-neutral executive-control layer. Contributions should preserve the black-box model boundary, gateway-controlled execution, explicit resource limits, and evidence-based claims.

## Development setup

Use Python 3.12 or newer and a virtual environment. Install the dependencies needed for your change:

```powershell
python -m pip install -e ".[dev,rl]"
# Optional provider SDKs:
python -m pip install -e ".[gemini]"
python -m pip install -e ".[openai]"
python -m pip install -e ".[anthropic]"
# Or all providers:
python -m pip install -e ".[providers,dev,rl]"
```

## Validation commands

Run from the repository root after making changes:

```powershell
python -m pytest -q
python -m compileall -q src tests experiments benchmarks
python -m ruff check .
```

The GitHub Actions workflow is manually triggered and validates both Windows and Ubuntu. It does not make provider calls.

## Engineering expectations

- Keep provider SDK imports lazy so core/mock usage does not require every provider dependency.
- Disable hidden SDK retries when Cranium owns attempt accounting. Map timeouts and provider errors into safe, typed gateway errors.
- Do not put API keys, payment information, raw prompts, generated responses, or private evaluator feedback into source, telemetry, fixtures, or reports.
- Keep unknown token usage and provider cost unknown; never substitute zero. Mark estimates with a versioned source/schedule.
- Bind independent outcome labels to both trajectory ID and request ID. Do not use a policy's own acceptance decision as independent ground truth.
- Do not replay privacy-minimized trajectory JSONL as PPO experience; it lacks behavior log-probabilities, values, and action masks.
- Keep live experiments opt-in with an explicit request cap, distinct output directory, frozen dataset hash and recorded model/provider identifiers.
- Add offline contract tests for new behavior, but never include provider credentials in tests.
- Separate implementation, software verification, live-provider evidence and research claims in documentation.

## Pull requests

Describe the problem, design decision, compatibility impact, security/privacy consequences, tests added, tests actually run, and any provider calls/costs. Do not claim a test passed if it was not run. Include limitations and negative results.
