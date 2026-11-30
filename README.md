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

## 2. Milestone 1.6 Architecture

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
│ Executive Policy Engine (Baseline heuristic)  │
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
│ Model Adapter Layer (Provider-agnostic / Mock)│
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
│       ├── telemetry.py       # Execution trace logger and secret sanitizer
│       ├── adapters/
│       │   ├── __init__.py
│       │   ├── base.py        # ModelAdapter ABC
│       │   └── mock.py        # Offline MockModelAdapter
│       └── controller/
│           ├── __init__.py
│           ├── base.py        # PolicyEngine ABC
│           ├── baseline.py    # ProvisionalBaselinePolicy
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
│   └── test_end_to_end.py     # Full lifecycle & multi-step retry tests
├── experiments/               # Experimental scripts and comparison setups
├── benchmarks/                # Benchmark protocols and datasets
├── configs/                   # Configuration presets (e.g., default.json)
├── pyproject.toml             # Project metadata, pytest, and ruff settings
└── README.md
```
