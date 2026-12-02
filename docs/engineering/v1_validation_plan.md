# Project Cranium V1 — Deferred Validation Plan

**Status:** Planning/handoff document. Commands below have not been run on the implementation-first build.

The implementation-first phase deliberately delivered source and tests without running them. Run this plan only when the project owner asks to enter the validation phase. Do not make live provider calls until the owner explicitly confirms the provider, model, billing state, data scope and maximum request cap.

## 1. Local offline validation

From a clean virtual environment at the repository root:

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[providers,dev,rl]"
python -m pytest -q --cov=cranium --cov-branch --cov-report=term-missing --cov-fail-under=80
python -m compileall -q src tests experiments benchmarks
python -m ruff check .
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist
```

Record Python version, OS, dependency lock/export, pytest result, compile result and Ruff result. The last previously verified M5 answerability snapshot had 148 tests; that historical count does not assert that the current build has the same test total or passes.

## 2. Optional dependency matrix

The GitHub Actions workflow includes an independent installation/import matrix for core-only, Gemini, OpenAI, Anthropic, all providers, RL, and the combined installation. It checks provider SDK and RL imports without making network/API calls. The matrix job must pass before release. Also check that lazy imports preserve core/mock use and that each supported installation works:

| Installation | What to inspect |
|---|---|
| `.[dev]` | Core gateway, mock adapter, reward and trajectory imports; provider SDKs absent |
| `.[gemini,dev,rl]` | Gemini adapter, PPO, M5 and M4 training modules |
| `.[openai,dev,rl]` | OpenAI Responses adapter contract and smoke CLI import |
| `.[anthropic,dev,rl]` | Anthropic Messages adapter contract and API-version parameter handling |
| `.[providers,dev,rl]` | Full cross-provider M6 path |

## 3. Windows and Linux regression

Run `python -m pytest -q`, `python -m compileall -q src tests experiments benchmarks`, and `python -m ruff check .` on Windows and Ubuntu. The workflow runs automatically on pushes to `main`/`cranium/**` and pull requests targeting `main`; it can also be triggered manually. It installs all optional provider SDKs, PPO, and development tools, runs the 80% coverage gate, compilation, Ruff, and wheel build on Ubuntu and Windows. The workflow performs offline checks only; it never uses provider credentials or calls a provider API. Retain the workflow run URL and commit SHA.

## 4. Provider smoke tests

A single smoke test makes one provider request through the gateway and accepts only `CRANIUM_PROVIDER_SMOKE_OK`. It validates connectivity, response extraction, exact sentinel evaluation, usage normalization and cleanup. It does not validate answer quality or performance.

```powershell
python -m examples.provider_smoke_test --provider gemini --model <enabled-model-id> --confirm-live-run
python -m examples.provider_smoke_test --provider openai --model <enabled-model-id> --confirm-live-run
python -m examples.provider_smoke_test --provider anthropic --model <enabled-model-id> --confirm-live-run
```

Run each command only after the corresponding account, billing and provider access are ready. Keys must exist only in the local process environment. Record returned model/version, provider API version, exact/unknown usage, latency, finish reason, timeout and error categories. Never paste keys or raw sensitive responses into a report.

## 5. M5 live benchmark

Start with the smallest approved task/strategy subset. The default 3-task × 4-strategy × 3-attempt cap is 30 adapter requests. The cap counts attempted adapter calls, including requests that fail at the provider boundary; it is not a guaranteed monetary cap.

```powershell
python -m benchmarks.m5.live_runner `
  --confirm-live-run `
  --task-ids math_mul_01,extract_missing_email_01,sort_numbers_01 `
  --strategies direct_single_call,conventional_retry,cranium_rule `
  --max-calls-per-task 2 `
  --max-total-calls 12
```

Review `report.json`, `results.csv`, `trajectories.jsonl`, `outcomes.jsonl`, and any optional `provider_costs.jsonl`. Quality rates use determinate outcomes; infrastructure failures and constraint violations are separate. Review answerability coverage, response hashes, output labels, request counts, token usage, unknown usage and latency before considering PPO.

## 6. M6 cross-provider pilots

After individual provider smoke tests pass, run separate Gemini/OpenAI/Anthropic invocations with the same frozen dataset, task IDs, strategies, budgets, seed and protocol. Use exact, currently enabled model IDs. The M6 runner refuses a cap below its computed worst case and refuses non-empty output directories. Provider-native generation defaults may differ. Model families may not be capability-equivalent.

After at least two compatible reports exist:

```powershell
python -m benchmarks.m6.analyze_runs `
  --reports benchmarks/m6/gemini/<run>/report.json `
            benchmarks/m6/openai/<run>/report.json `
            benchmarks/m6/anthropic/<run>/report.json `
  --output-dir benchmarks/m6/comparisons/first_matched_pilot
```

The analyzer only uses common determinate task outcomes for paired quality deltas and reports exclusions. Comparisons remain descriptive unless sample-size, capability matching and statistical design justify stronger inference.

## 7. M4 live PPO bridge gate

Do not run live PPO training just because the CLI exists. First expand and independently review the task dataset, freeze disjoint training/validation/test task IDs, justify reward profile coefficients and normalization budgets, complete a matched M5 baseline, and confirm outcome/usage records. The current 12-task constructed set is an engineering pilot only. Provider cost scalarization remains blocked pending exact per-episode billing reconciliation. A candidate checkpoint must be compared with rule-based and direct baselines on held-out tasks.

The CLI requires `--confirm-live-run`, `--acknowledge-narrow-task-set`, an explicit reward profile, exact provider/model selection, task IDs and an explicit worst-case request cap. Its default profile is task-only reference scalarization, not a recommended final objective.

## 8. V1 release evidence

Before publication or resume claims, record: exact Git commit, source archive hash, OS/Python/SDK versions, offline test/lint/compile reports, provider smoke reports, benchmark dataset hash, report hashes, model/version identifiers, exclusions, cost source/reconciliation, checkpoint provenance and limitations. Do not claim PPO superiority unless it demonstrates reproducible held-out benefit over a rule-based baseline.
