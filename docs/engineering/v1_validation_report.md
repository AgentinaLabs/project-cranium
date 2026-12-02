# Project Cranium V1 — Offline Validation Report

**Validation date:** 2026-12-02 (rechecked after CI hardening)
**Source:** latest Project Cranium V1 SQuAD 2.0 importer working-copy snapshot
**Environment:** Linux, Python 3.13.5, pytest 9.0.2

This report records offline validation only. It does not claim that provider APIs were reached or that the research hypothesis was validated.

## Results

| Check | Result | Notes |
|---|---|---|
| Full test suite | **230 passed** | Latest complete working-copy snapshot; 0 failures. |
| Statement/line coverage | **82.81%** | 1,865 of 2,137 measured statements/lines covered; CI threshold is 80%. |
| Branch coverage | **69.0%** | 476 of 690 branches covered. |
| Python compilation | Pass | `python -m compileall -q src tests experiments benchmarks` |
| CLI import/help | Pass | M6 cross-provider runner, provider smoke test, dataset builder, live PPO trainer. |
| Dataset CLI warning | Pass | `python -m cranium.dataset --help` runs without the prior `runpy` warning after lazy root exports. |
| Package wheel | Pass | `python -m pip wheel . --no-deps --no-build-isolation` produced `project_cranium-0.1.0-py3-none-any.whl`. |
| GitHub workflow YAML | Pass | Workflow structure parsed. Workflow is now triggered on push, pull request and manual dispatch. |
| Ruff | Not run | Ruff was absent. `pip install ruff` failed because package-index DNS resolution was unavailable. CI runs Ruff after publication. |
| Provider SDK installation | Not performed | `google-genai`, `openai`, and `anthropic` SDKs were absent from this validation runtime. Adapter contract tests use injected fake clients. |
| Live provider requests | Not run | No Gemini, OpenAI or Anthropic generation request was made. |
| Windows regression | Pending | The prior 148/148 user Windows result belongs to the earlier M5 snapshot, not this expanded 200-test build. |

## Failures found and corrected

The first expanded-build test run collected 199 tests and had four failures:

1. `tests/test_dataset.py`: the provider-attempt fixture declared two attempts but only one `CALL_MODEL` decision. The fixture now contains one failed dispatch with no response plus a later successful dispatch. The resulting aggregate token measurement remains unknown as intended.
2. `tests/test_trajectory.py`: one successful `CALL_INITIATED` dispatch was expected to produce two provider attempts. The expectation now correctly records one attempt; the later `ACCEPT_RESPONSE` policy decision is not a provider request.
3. `tests/test_dataset.py`: the output-directory error said “must be an empty directory,” while the assertion expected “must be empty.” The message now uses the direct phrase.
4. `tests/test_m6_cross_provider_runner.py`: the test expected adapter classes, but the runner intentionally exposes lazy zero-argument factories. The test now verifies laziness and factory resolution without constructing SDK clients during registry lookup.

The CLI check also exposed a `runpy` warning because `cranium.__init__` eagerly imported `cranium.dataset`. Dataset helpers are now lazily exposed from the package root, preserving public exports while keeping `python -m cranium.dataset` warning-free.

After these corrections, the full suite passed 200/200.

## Environment-level issue

`python -m pip check` reported an existing shared-environment conflict: `moviepy 2.2.1` requires `pillow<12`, while Pillow 12.3.0 is installed. Pillow is not declared by Project Cranium and this conflict did not affect the 200-test run. It should not be attributed to the project dependency set.

## Remaining validation gates

1. Run the latest 230-test source on Windows 3.12 (the user's target environment) and Ubuntu/Python 3.12 using the updated push/PR or manual workflow.
2. Install and validate each optional provider extra (`gemini`, `openai`, `anthropic`) against the corresponding current SDK contract.
3. Install Ruff and run `python -m ruff check .`.
4. Review line/branch coverage gaps, especially the OpenAI adapter (60%), provider registry (46%), and dataset builder (77%).
5. Run a single Gemini smoke request only after the user confirms usable AI Studio billing and explicitly approves the request. OpenAI/Anthropic require separate credentials and explicit approval.
6. Run the bounded M5 and M6 live experiments only after individual provider smoke tests and protocol review.
7. Do not execute the gated live PPO trainer until training/validation/test splits, reward profile, call caps and independent labels have been reviewed.

## Publication status

The repository's GitHub `main` head was observed at `4df3c122430e14933e762097f4e51efd01672489`. The GitHub repository metadata reports user push permission, but the connected integration rejected feature-branch creation with HTTP 403 `Resource not accessible by integration`. No branch, commit, pull request or push was created. The source changes remain in the local working-copy archive.


## Additional provider-accounting review (2026-12-02)

The Gemini adapter now disables Google SDK automatic continuation and pins `google-genai>=2.34.0,<3.0.0`. This ensures one Cranium `CALL_MODEL` invocation corresponds to one Gemini provider request; incomplete/continuation responses return to the Cranium policy loop for an explicit next decision. The behavior is covered by an adapter contract assertion. This was based on the Google Gen AI Python SDK documentation, which states that automatic continuation otherwise sends follow-up requests and can be disabled in `GenerateContentConfig`.


## Optional-dependency CI matrix update (2026-12-02)

The GitHub Actions workflow now defines seven independent installation/import profiles: core-only (`dev` without runtime extras), Gemini, OpenAI, Anthropic, all providers, RL, and providers plus RL. Each profile uses a fresh Ubuntu/Python 3.12 job and imports only the modules expected from that installation. These checks do not make provider API requests.

Local validation of this workflow change: YAML parsed successfully; the embedded Bash/heredoc passed `bash -n`; the core-only import command passed both in the source environment and under `python -S` (standard library only). The complete 200-test suite, compileall and wheel build were re-run against the same source tree and passed. The provider-specific and RL dependency installations themselves remain pending execution by GitHub Actions; this runtime did not install those optional SDKs during this check.


## M6 exploratory statistical-analysis update (2026-12-02)

The matched cross-provider report analyzer was extended after the initial 200-test validation. It now emits paired win/loss/tie counts, mean task-success differences, two-sided exact McNemar p-values, deterministic task-level percentile-bootstrap 95% intervals (10,000 resamples), and Holm-adjusted p-values across the provider-pair-by-strategy family. Results include a warning when fewer than 30 matched determinate tasks are available and explicit exploratory-only interpretation. The implementation does not remove the need for a sample-size/power rationale, independent task units, model capability matching, and held-out replication.

Latest offline revalidation: **205 tests passed**, **82.81% line coverage** and **69.0% branch coverage**; Python compilation passed; the M6 analyzer CLI help and synthetic matched-report JSON/CSV smoke run passed; wheel build passed. The smoke reports were synthetic fixtures, not outputs from any provider. Ruff was not run, provider SDKs were not installed, Windows validation remains pending, and no live provider calls or live benchmark were made.

## External task-dataset provenance update (2026-12-02)

M5, M6 and M4 live runners now accept `--task-file` rather than being tied to the built-in `live_tasks.json`. A task dataset must declare a versioned `dataset_id`, description, answer contract and labeling metadata; the JSON Schema is `benchmarks/m5/task_dataset.schema.json`. Task IDs must be unique and task labels must obey the answer/abstain contract. CLI benchmark reports contain the exact source-byte SHA-256, dataset ID and filename. M4 training metadata additionally records the total dataset size and selected training task IDs. The answerability evaluator version is now recorded independently from the task dataset version. Programmatic task lists without an explicit source dataset use a separate `cranium-programmatic-task-set-v1` identity to avoid falsely claiming provenance from the built-in dataset.

Validation for this phase:

- `python -m pytest -q --cov=cranium --cov-branch --cov-report=term --cov-fail-under=80`: **210 passed**, 82.81% line coverage, 69.0% branch coverage.
- `python -m compileall -q src tests experiments benchmarks`: passed.
- CLI help/import checks for M5 live benchmark, M6 cross-provider runner, M4 live PPO trainer and M6 report analyzer: passed.
- `benchmarks/m5/live_tasks.json` validated against the new JSON Schema: passed.
- `pyproject.toml` TOML parse: passed.
- Wheel build (`pip wheel . --no-deps --no-build-isolation`): passed.
- Ruff: not run; executable unavailable.
- Windows validation, GitHub Actions execution, SDK installation and live provider tests: pending. No API calls or charges were made.

This phase adds input flexibility and provenance safeguards only. It does not add new benchmark tasks, independently review labels, establish train/validation/test splits, or demonstrate Cranium effectiveness.


## Latest integrated snapshot verification (2026-12-02)

The latest SQuAD 2.0 importer working-copy snapshot was re-run in Linux/Python 3.13.5:

- `python -m pytest -q`: **230 passed**, 0 failed.
- `python -m pytest -q --cov=cranium --cov-branch --cov-report=term --cov-fail-under=80`: **230 passed**, **82.81% line coverage** and **69.0% branch coverage**.
- The coverage threshold of 80% was met.
- Ruff was not run in this runtime.
- Windows validation, GitHub Actions execution, SDK-level provider installation and live-provider requests remain pending.
- The importer was tested against a synthetic SQuAD-shaped fixture. The actual SQuAD 2.0 corpus was not downloaded, converted or evaluated; no corpus examples are included in this working copy.
- No live API requests, live benchmark or real-task PPO training were performed.

This is an offline software-verification result only. It is not evidence that Cranium outperforms direct LLM use or the rule-based baseline.
