# Project Cranium

> **An independent, persistent, adaptive executive-control layer encapsulating Large Language Models.**

Project Cranium is an independent research and engineering project under [Agentina Labs](https://github.com/AgentinaLabs).

Cranium mediates external requests to Large Language Models (LLMs) through controlled calls. Cranium controls the interaction with the LLM through its exposed interface without controlling or assuming access to the LLM's internal neural computations. The underlying LLM is treated strictly as an unmodifiable black box.

---

## 1. Architectural Boundaries

### Cranium CAN:
- Receive and intercept requests intended for an LLM.
- Decide when to invoke the LLM.
- Construct and control model API calls.
- Supply instructions, context, and supported inference parameters.
- Control call permissions, limits, deadlines, and permitted retries.
- Enforce cumulative execution-wide token budgets via reservation and reconciliation.
- Receive and inspect model responses.
- Track cumulative resource usage (tokens, monotonic elapsed time, budgets).
- Evaluate observable responses and outcomes.
- Decide whether to accept a response or make another controlled call.
- Learn and persist its own executive-control policy.

### Cranium CANNOT:
- Modify the underlying LLM's weights.
- Access hidden activations or internal neural computations.
- Control internal attention mechanisms.
- Directly dictate how an LLM processes information internally.
- Assume access to private model reasoning.
- Depend on a particular model provider or model architecture.

---

## 2. Current Architecture (M1–M6 implementation work)

```
External Caller
       │
       ▼ [IncomingRequest (with timeout & token budget)]
┌───────────────────────────────────────────────┐
│ Cranium Gateway (Access mediation & telemetry)│
└──────┬────────────────────────────────────────┘
       │
       ▼ [ObservableState (with monotonic time & token records)]
┌───────────────────────────────────────────────┐
│ Executive Policy Engine (Baseline / PPO prototype)│
└──────┬────────────────────────────────────────┘
       │
       ▼ [ControlDecision]
┌───────────────────────────────────────────────┐
│ Controlled Call Manager                       │
│ - Quotas & model whitelist validation         │
│ - Real-time deadline enforcement              │
│ - Cumulative token reservation & reconciliation│
└──────┬────────────────────────────────────────┘
       │
       ▼ [OutgoingModelRequest]
┌───────────────────────────────────────────────┐
│ Model Adapter Layer (Mock / Gemini / OpenAI / Anthropic)│
└──────┬────────────────────────────────────────┘
       │
       ▼ [ModelResponse (with structured token records)]
┌───────────────────────────────────────────────┐
│ Response Evaluator (Provisional heuristics)   │
└───────────────────────────────────────────────┘
```

---

## 3. Key Milestone 1.6 Engineering Features

### Resource Observability
The observable interaction state (`ObservableState`) tracks:
- `cumulative_token_usage`: Typed `TokenUsageRecord` tracking prompt, completion, and total tokens. Explicitly flags `is_unknown` or `is_estimated` rather than sentinel integer values.
- `elapsed_time_seconds`: Measured using a high-resolution monotonic clock (`time.monotonic()`).
- `remaining_call_budget`: Calls remaining before quota exhaustion.
- `remaining_token_budget`: Tokens remaining under `max_cumulative_tokens`.

### Real-Time Timeout & Cancellation Semantics
- Enforces request-wide and call-specific deadlines.
- If a deadline expires, the manager raises `CallTimeoutError` and records `CALL_TIMED_OUT`.
- **Late Response Isolation**: Abandoned call IDs are recorded. Any late response arriving from a timed-out synchronous thread is discarded and prevented from mutating completed gateway state.
- *(Note: Genuine cancellation of in-flight operations requires provider-native cancellation handles or asynchronous transport; for synchronous adapters, the control layer terminates the caller wait while isolating state).*

### Cumulative Token Budget (Reservation & Reconciliation)
- Before dispatch: Estimates prompt tokens and reserves `estimated_prompt + max_tokens`. If the reservation exceeds remaining budget, the call is rejected with `TokenBudgetExceededError`.
- After dispatch: Reconciles reserved capacity with actual provider-reported tokens.
- Unknown token counts are never treated as zero.

### Atomic Policy Persistence
- `LocalFilePolicyPersistence` writes checkpoints to temporary files before atomic replacement, guaranteeing that serialization errors or crashes do not corrupt existing checkpoints.
- Validates checkpoint structure on load and rejects malformed JSON.

---

## 4. Verification & Testing

Run all unit and integration tests with pytest:
```bash
python -m pytest -v
```

Run code formatting and lint checks with Ruff:
```bash
python -m ruff check .
```

---

## 5. Repository Structure

```
project-cranium/
├── docs/
│   ├── problem_statement.md   # Motivation, hypothesis, and research scope
│   ├── architecture.md        # Detailed component architecture and flow
│   └── design_decisions.md    # Key design choices, trade-offs, and invariants
├── src/
│   └── cranium/
│       ├── __init__.py        # Public package symbols and version
│       ├── api.py             # High-level entry point and helper functions
│       ├── types.py           # Core typed data structures & TokenUsageRecord
│       ├── gateway.py         # Central access gateway and mediation loop
│       ├── observation.py     # StateBuilder & resource observability
│       ├── execution.py       # Controlled call manager, timeouts, token budget
│       ├── evaluation.py      # Replaceable response evaluator interface
│       ├── reward.py          # Independent outcome and reward-vector layer
│       ├── dataset.py         # Trajectory/outcome reward-dataset builder
│       ├── telemetry.py       # Execution trace logger and secret sanitizer
│       ├── trajectory.py      # Structured privacy-conscious episode trajectories
│       ├── adapters/
│       │   ├── __init__.py
│       │   ├── base.py        # ModelAdapter ABC
│       │   ├── mock.py        # Offline MockModelAdapter
│       │   ├── gemini.py      # Optional Gemini Developer API adapter
│       │   ├── openai.py      # Optional OpenAI Responses API adapter
│       │   └── anthropic.py   # Optional Anthropic Messages API adapter
│       └── controller/
│           ├── __init__.py
│           ├── base.py        # PolicyEngine ABC
│           ├── baseline.py    # ProvisionalBaselinePolicy
│           ├── ppo.py         # Optional experimental PPO policy (PyTorch)
│           └── persistence.py # Atomic policy checkpoint persistence
├── tests/
│   ├── test_types.py          # Data structure verification
│   ├── test_telemetry.py      # Trace logging and redaction tests
│   ├── test_adapters.py       # Offline mock adapter tests
│   ├── test_controller.py     # Heuristic policy decision tests
│   ├── test_execution.py      # Call limit, timeout, & token budget tests
│   ├── test_gateway.py        # Gateway order-of-execution tests
│   ├── test_observation.py    # Resource observability & monotonic timing tests
│   ├── test_persistence.py    # Atomic file & in-memory persistence tests
│   ├── test_end_to_end.py     # Full lifecycle & multi-step retry tests
│   └── test_trajectory.py     # Episode trajectory structure, privacy and JSONL storage
├── experiments/               # Experimental scripts and comparison setups
│   └── m4/                     # Synthetic PPO training/evaluation harness
├── benchmarks/                # Benchmark protocols and datasets
├── configs/                   # Configuration presets (e.g., default.json)
├── pyproject.toml             # Project metadata, pytest, and ruff settings
└── README.md
```

## 6. Optional Gemini Provider Integration

The core package remains dependency-free. Install the Gemini extra when you want to
use the Google Gen AI SDK:

```bash
pip install -e ".[gemini]"
```

Set `GEMINI_API_KEY` in the process environment (do not commit it or place it in
source code), then construct the adapter explicitly. Keep the model identifier in
`allowed_models` and the `OutgoingModelRequest` identical:

```python
import os

from cranium import CraniumGateway, IncomingRequest
from cranium.adapters.gemini import GeminiAdapter

model_id = os.environ["CRANIUM_GEMINI_MODEL"]  # Exact model ID enabled for your project.
adapter = GeminiAdapter()  # Reads GEMINI_API_KEY from the environment.
gateway = CraniumGateway(adapter=adapter)
try:
    response = gateway.process(
        IncomingRequest(
            prompt="Explain the purpose of an executive-control layer.",
            allowed_models=[model_id],
            max_permitted_calls=1,
            timeout_seconds=30.0,
        )
    )
    print(response.status, response.output)
finally:
    gateway.shutdown(wait=True)
```

The model name above is an example only. Use a model identifier enabled for your
Google AI project. The adapter uses the stable API version `v1` by default; set
`api_version="v1beta"` only when deliberately using a beta-only model alias.
Provider calls are not executed during the test suite; the adapter is tested using
an SDK-compatible fake client. A live API integration check requires a valid key,
network access and an enabled model.

## 7. Optional PPO Controller Prototype

The initial M4 PPO controller learns among the three existing high-level actions
(`CALL_MODEL`, `ACCEPT_RESPONSE`, `REJECT_REQUEST`). Its call parameters remain fixed.
Install the optional PyTorch dependency with:

```bash
pip install -e ".[rl]"
```

Run the synthetic-only training/evaluation experiment with:

```bash
python -m experiments.m4.train_ppo_mock
```

**Important:** the experiment uses a simulator-only success oracle. Its checkpoint
is not a production policy and must not be presented as validated on real LLM task
quality. The PPO controller is experimental; the deterministic baseline remains the
reference policy until real-task benchmark evidence supports a change. See
`docs/engineering/m4_ppo_controller.md`.

## Reward-Labelled Episode Dataset

Cranium can join persisted privacy-minimized trajectories with independent task-outcome labels and derive a non-scalarized reward vector for each episode. This is an audit/analysis dataset, not an offline PPO replay file. See `docs/engineering/v1_reward_data_pipeline.md` for the schema, label provenance rules, exclusions and CLI.

```powershell
python -m cranium.dataset `
  --trajectories artifacts/trajectories/episodes.jsonl `
  --outcomes artifacts/labels/outcomes.jsonl `
  --provider-costs artifacts/labels/provider_costs.jsonl `
  --output-dir artifacts/datasets/reward-labelled-v1
```

The PPO controller exposes `finish_episode_from_reward_vector(...)` for a reward tied to the current in-memory on-policy rollout. It requires an independent eligible `RewardVector`, explicit experiment weights and the matching request ID. Persisted historical trajectories cannot be replayed as PPO rollouts because behavior log-probabilities, critic values and action masks are not stored.

## Structured Episode Trajectories

Every `GatewayResponse` includes an in-memory `trajectory` with one structured transition per policy step. It records the observation summary, selected action, call execution outcome, response/evaluation summary, resource snapshots, and terminal outcome. It intentionally excludes prompt text, response bodies, evaluator feedback, and arbitrary policy metadata values.

To persist completed episodes as JSON Lines, configure a sink explicitly:

```python
from cranium import CraniumGateway, JsonlTrajectorySink, MockModelAdapter

gateway = CraniumGateway(
    adapter=MockModelAdapter(),
    trajectory_sink=JsonlTrajectorySink("artifacts/trajectories/episodes.jsonl"),
)
try:
    response = gateway.process(request)
    print(response.trajectory.final_status)
    print(response.metadata["trajectory_persisted"])
finally:
    gateway.shutdown(wait=True)
```

The JSONL file is created with owner-only permissions where supported. On Windows, it inherits the parent folder's NTFS ACL; secure that folder separately. Persistence is opt-in; a sink failure is reported in response metadata and does not change the request's model outcome. Request IDs are retained for correlation and must not contain personal data. The built-in sink uses thread and local inter-process locking on Windows/POSIX; distributed hosts or network filesystems should use a centralized queue or database.

## Current Engineering Progress (2026-12-02)

- **M1 + M1.6 — Core gateway and execution controls:** implemented and previously published to GitHub.
- **M2A–M2E — Formal RL research workstream:** intentionally skipped by project direction. Draft notes are retained for traceability and are not approved specifications.
- **M3 — Gemini provider adapter:** optional adapter and offline contract tests are implemented. Model discovery succeeded against the Project Agentina key, but the first generation request returned HTTP 402 because Gemini AI Studio Prepay showed ₹0. A successful generation request remains pending.
- **M4 — PPO controller and reward handoff:** initial discrete-action PPO prototype and synthetic training are implemented. An explicit request-bound `RewardVector` handoff now connects independently assessed outcomes to the currently pending on-policy rollout; no default scalar weights are selected and real-task training remains pending.
- **M5-S — Synthetic benchmarking:** implemented and executed. The four-strategy synthetic comparison and complete results are in `benchmarks/m5/RESULTS.md` and `benchmarks/m5/results/`.
- **M5-L — Live-provider benchmark and episode data:** the four-strategy live Gemini harness and 12-task answerability dataset are implemented. Trajectory schema v2 records provider attempts and request-level budgets; a separate dataset builder joins independent outcome labels and optional versioned provider-cost records into an auditable reward-labelled dataset. No real-provider benchmark has been executed.
- **Trajectory persistence:** JSONL writes are serialized between threads and local processes on Windows/POSIX. Distributed hosts and network filesystems still require a centralized queue or database.
- **M6 — Cross-provider generalization:** OpenAI Responses and Anthropic Messages adapters, provider-specific optional dependencies, and a provider-agnostic matched benchmark runner are implemented. Offline fake-client/contract tests pass; provider SDK-level and live requests remain unverified, and no cross-provider comparison has been performed.
- **M7 — Research analysis and paper preparation:** not started; this depends on reproducible real-provider evidence.

GitHub Actions validation is configured at `.github/workflows/manual-validation.yml`. It runs automatically on pushes to `main` and `cranium/**` branches and on pull requests targeting `main`, with a manual-dispatch option. Its Ubuntu/Windows matrix installs all provider and RL extras, runs the full suite with an 80% coverage gate, compiles source/tests/experiments, runs Ruff, and builds a wheel. The workflow has not yet been triggered on GitHub because the expanded source has not been published.

The verified working copy now includes gateway policy-action validation and structured episode trajectories; see `docs/engineering/gateway_policy_validation.md`, `docs/engineering/trajectory_logging.md`, and `docs/architecture.md`. These are software verification results, not evidence of real LLM quality improvement. See `docs/research/STATUS.md` for the consolidated status, limitations and remaining work.

## M5 Live-Provider Benchmark

The opt-in Gemini benchmark compares direct invocation, conventional feedback retry, Cranium's rule-based controller and the experimental PPO controller. Dataset `cranium-answerability-tasks-v1.1` contains eight answerable exact-key tasks and four intentionally under-specified abstention tasks. The default smoke run selects three tasks (including one abstention case) and requires explicit confirmation plus a caller-supplied maximum request cap (30 calls in the default configuration). No successful live generation request or M5 live benchmark has been completed. A completed live run writes separate privacy-minimized trajectories and independent outcome labels, plus optional versioned estimated-cost records. The exact-answer and abstention evaluator is a narrow constructed-task check, not a broad semantic-quality or open-domain uncertainty-calibration metric. See `docs/engineering/m5_live_provider_benchmark.md` and `docs/engineering/m5_answerability_evaluator_validation.md` before running.



## M6 Cross-Provider Adapters and Benchmarking

The model-adapter layer now includes optional Gemini, OpenAI Responses API, and
Anthropic Messages API implementations. Provider SDKs are imported only when the
selected adapter is constructed; importing the core package does not require all
provider SDKs. Credentials are read from `GEMINI_API_KEY`/`GOOGLE_API_KEY`,
`OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`; do not pass keys as command-line
arguments or commit them to source control.

Install the required provider SDKs and RL dependencies:

```powershell
python -m pip install -e ".[providers,dev,rl]"
```

Run one bounded matched provider experiment (after credentials, account billing,
model access and a PPO checkpoint have been independently verified):

```powershell
$env:OPENAI_API_KEY = "<set securely in your process environment>"
$env:CRANIUM_OPENAI_MODEL = "<enabled model id>"
python -m benchmarks.m6.cross_provider_runner `
  --provider openai `
  --max-total-calls 30 `
  --confirm-live-run
```

For Anthropic, set `ANTHROPIC_API_KEY` and `CRANIUM_ANTHROPIC_MODEL`, then use
`--provider anthropic`. Gemini is also selectable with `--provider gemini` and
its existing environment variable names. The runner defaults to the same three
smoke tasks, four strategy arms, per-task call limits, token reservation, timeout,
and a mandatory total request cap. The output goes under
`benchmarks/m6/<provider>/<timestamp>/` and contains the benchmark report, compact
CSV, privacy-minimized Cranium trajectories, independent task outcomes, and an
optional cost-estimate sidecar when a versioned token-price schedule is supplied.

The Responses API adapter explicitly rejects non-empty stop sequences because
that API contract does not expose the same stop-sequence parameter. Anthropic
supports stop sequences. SDK retries are disabled in both adapters so Cranium
owns attempt accounting; request timeout is passed to the SDK transport. OpenAI
responses are requested with `store=False`. Provider-side timeout errors do not
prove generation cancellation or zero billing.

**Interpretation boundary:** one run per provider is not a cross-provider
superiority result. Repeat the same fixed task set and strategies for each
provider, retain exact model IDs/versions, record any evaluator or protocol
changes, and report confidence intervals and resource use. Different model
families are not perfectly capability-matched. The experimental PPO checkpoint
is synthetic-trained and remains exploratory on real-provider tasks. Simple
input/output token prices are estimates and may not account for cached-token
price tiers; use provider billing records for reconciled cost.
See `docs/engineering/m6_cross_provider_adapters.md` before running.

## Outcome and Reward Accounting (V1 experimental)

Cranium keeps gateway execution status, response-evaluator output, independently
measured task outcome, and RL reward separate. The optional `cranium.reward`
module builds a multi-objective outcome/resource vector; it does not infer task
correctness from the provisional structural evaluator and it does not define
default scalar reward weights. See
`docs/engineering/v1_outcome_reward_design.md` before using it for experiments.

## M4 Live-Task PPO Training Bridge (not yet executed)

An explicitly gated experiment now connects a real gateway episode, the
independent M5 answerability outcome, measured resource metrics, a request-bound
reward vector, and the currently pending in-memory PPO rollout. It requires an
explicit JSON reward profile, a caller-selected provider/model/task set, a
worst-case provider-call cap, `--confirm-live-run`, and
`--acknowledge-narrow-task-set`. Unknown execution errors and configured
constraint violations are excluded from training. Task utility is credited only
when the gateway actually delivers the evaluator-approved output. A candidate
checkpoint is not written unless at least one PPO update occurred.

`configs/reward_profiles/task_only_baseline.json` is a task-utility-only
reference profile, not a tuned reward function. It intentionally assigns no
weight to token, latency, call, or provider cost; provider cost scalarization is
currently blocked pending exact billing reconciliation. Review
`docs/engineering/m4_live_ppo_training.md` and the profile schema before any
explicit live run. Offline tests for the reward handoff and live-training bridge pass;
the live trainer has not been executed against a provider.

## M6 Cross-Provider Matched Analysis

`benchmarks/m6/analyze_runs.py` reads completed provider `report.json` files,
requires identical task-dataset hashes, task sets, strategy sets and core
benchmark budgets, and produces descriptive provider/strategy comparisons plus
task-paired success differences. It does not call providers or claim causal
effects/superiority. Model capability matching and pricing reconciliation remain
responsibilities of the experiment design. See
`docs/engineering/m6_matched_report_analysis.md`. Offline tests for matched report
validation and determinate-only paired analysis pass; no real provider reports
have been collected yet.


## Optional OpenAI and Anthropic Provider Integrations (M6)

Cranium includes optional `OpenAIAdapter` (Responses API) and `AnthropicAdapter` (Messages API) implementations. Install the full provider set with:

```powershell
python -m pip install -e ".[providers,dev,rl]"
```

The OpenAI adapter disables provider retries and sets `store=False`. It rejects non-empty stop sequences because the current Responses API adapter does not map that parameter. The Anthropic adapter uses SDK 2.x and Messages API version `2026-10-21`; this version does not accept `temperature`, `top_p`, or `top_k`, so callers must leave `OutgoingModelRequest.temperature=None`.

M6's provider-agnostic benchmark is:

```powershell
python -m benchmarks.m6.cross_provider_runner --help
```

The runner requires explicit confirmation, a model ID, a locally configured provider key and a caller-specified maximum request cap before any live execution. M6 omits sampling parameters across providers; provider-native defaults may differ. It reuses the M5 task dataset, answerability evaluator, strategies and resource limits. Run reports separately per provider and use `python -m benchmarks.m6.analyze_runs` only after multiple runs have been collected. These are small descriptive engineering pilots, not evidence of general provider superiority.

## Gated Real-Task PPO Training Bridge (M4)

`experiments/m4/train_ppo_live.py` connects a real, independently evaluated gateway episode to the currently open on-policy PPO rollout. It requires an explicit reward profile, task IDs, provider/model selection, request cap, live-run confirmation and acknowledgement of the narrow task set. It refuses provider-cost scalarization until exact per-episode billing reconciliation exists, and it does not replay privacy-minimized historical trajectories as PPO rollouts. See `docs/engineering/m4_live_ppo_training.md` before any execution.

## Single-request provider smoke test (Gemini, OpenAI, Anthropic)

Before a multi-strategy benchmark, a single request can validate provider connectivity and exact response normalization through the Cranium gateway. It makes exactly one provider attempt and accepts only the sentinel response. The command is disabled unless `--confirm-live-run` is supplied. Configure credentials in the local process environment and never pass them on the command line.

```powershell
$env:GEMINI_API_KEY = "<set securely in this process>"
$env:CRANIUM_GEMINI_MODEL = "<enabled model id>"
python -m examples.provider_smoke_test --provider gemini --confirm-live-run
```

For OpenAI and Anthropic, use `OPENAI_API_KEY` / `CRANIUM_OPENAI_MODEL` or `ANTHROPIC_API_KEY` / `CRANIUM_ANTHROPIC_MODEL` and change `--provider`. The smoke test checks a fixed sentinel only; it does not measure task quality, comparative performance, cost or generalization. It does not persist raw responses. See `docs/engineering/provider_smoke_testing.md`.


## Current validation record (2026-12-02)

The expanded working copy passes **200/200 tests** on Linux/Python 3.13.5, with **82.81% line coverage** and **69.0% branch coverage**. The 80% coverage gate, `compileall`, four CLI help/import checks, wheel build, TOML parsing, and workflow structure checks pass. Ruff was not run because it is unavailable and package-index DNS resolution failed. Gemini/OpenAI/Anthropic SDK-level and live-provider validation remain pending; the SDK packages were not installed in the validation runtime. The expanded 200-test build has not yet been run on Windows. See `docs/engineering/v1_validation_report.md`.


### Gemini provider attempt accounting

The Gemini adapter disables SDK automatic continuation. Every Cranium model-call action therefore maps to one Gemini provider request; a continuation response returns to Cranium for an explicit subsequent policy decision. The optional Gemini dependency requires `google-genai>=2.34.0,<3.0.0` for this control.

### External answerability evaluation

M5 includes an offline SQuAD 2.0 importer and SQuAD-style normalized exact-match/token-F1
evaluation. See `benchmarks/m5/datasets/README.md` for acquisition, attribution, and
article-level leakage-safe splitting instructions. The external corpus is not bundled in
this repository; M4/M5/M6 records include its provenance when a converted dataset is used.
