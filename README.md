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
- Control call permissions, limits, and permitted retries.
- Receive and inspect model responses.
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

## 2. Milestone 1 Architecture

```
External Caller
       │
       ▼ [IncomingRequest]
┌───────────────────────────────────────────────┐
│ Cranium Gateway (Access mediation & telemetry)│
└──────┬────────────────────────────────────────┘
       │
       ▼ [ObservableState]
┌───────────────────────────────────────────────┐
│ Executive Policy Engine (Baseline heuristic)  │
└──────┬────────────────────────────────────────┘
       │
       ▼ [ControlDecision]
┌───────────────────────────────────────────────┐
│ Controlled Call Manager (Quotas & validation) │
└──────┬────────────────────────────────────────┘
       │
       ▼ [OutgoingModelRequest]
┌───────────────────────────────────────────────┐
│ Model Adapter Layer (Provider-agnostic / Mock)│
└──────┬────────────────────────────────────────┘
       │
       ▼ [ModelResponse]
┌───────────────────────────────────────────────┐
│ Response Evaluator (Provisional heuristics)   │
└───────────────────────────────────────────────┘
```

---

## 3. Repository Structure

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
│       ├── types.py           # Core typed data structures (frozen dataclasses)
│       ├── gateway.py         # Central access gateway and mediation loop
│       ├── observation.py     # Observable state builder (black-box boundary)
│       ├── execution.py       # Controlled call manager and quota validation
│       ├── evaluation.py      # Replaceable response evaluator interface
│       ├── telemetry.py       # Execution trace logger and secret sanitizer
│       ├── adapters/
│       │   ├── __init__.py
│       │   ├── base.py        # ModelAdapter ABC
│       │   └── mock.py        # Offline MockModelAdapter
│       └── controller/
│           ├── __init__.py
│           ├── base.py        # PolicyEngine ABC
│           ├── baseline.py    # ProvisionalBaselinePolicy (rule-based heuristic)
│           └── persistence.py # Policy parameter & checkpoint persistence
├── tests/
│   ├── test_types.py          # Data structure verification
│   ├── test_telemetry.py      # Trace logging and redaction tests
│   ├── test_adapters.py       # Offline mock adapter tests
│   ├── test_controller.py     # Heuristic policy decision tests
│   ├── test_execution.py      # Call limit & validation tests
│   ├── test_gateway.py        # Gateway order-of-execution tests
│   └── test_end_to_end.py     # Full lifecycle & Milestone 1 criteria tests
├── experiments/               # Experimental scripts and comparison setups
├── benchmarks/                # Benchmark protocols and datasets
├── configs/                   # Configuration presets (e.g., default.json)
├── pyproject.toml             # Project metadata, pytest, and ruff settings
└── README.md
```

---

## 4. Getting Started

### Prerequisites
- Python 3.11 or newer

### Installation
Clone the repository and install dev dependencies:
```bash
git clone https://github.com/AgentinaLabs/project-cranium.git
cd project-cranium
pip install -e ".[dev]"
```

*(Note: The core library has zero external dependencies and runs purely on Python standard library modules).*

### Quickstart Example
```python
from cranium.api import process_prompt

# Send a prompt through Cranium
response = process_prompt("Summarize the executive control hypothesis.")

print(f"Status: {response.status}")
print(f"Output: {response.output}")
print(f"Calls made: {response.calls_made}")
print(f"Recorded trace events: {response.trace.event_types()}")
```

---

## 5. Verification & Testing

Run all unit and integration tests with pytest:
```bash
pytest
```

Run code formatting and lint checks with Ruff:
```bash
python -m ruff check .
```

---

## 6. Milestone 1 Verification Criteria

The automated test suite verifies that:
1. External requests pass strictly through the Cranium gateway.
2. The executive controller is invoked before any model call is dispatched.
3. The underlying model is accessed strictly through the provider-agnostic adapter.
4. Responses return to callers through Cranium.
5. Invalid or unauthorized calls (disallowed models, exceeded quotas) are rejected.
6. Execution traces record all lifecycle events (`REQUEST_RECEIVED`, `POLICY_DECISION`, `CALL_INITIATED`, `RESPONSE_RECEIVED`, `EVALUATION_COMPLETED`, `RESPONSE_RETURNED`) without logging secrets.
7. The prototype executes 100% offline without external API keys or network access.

---

## 7. Next Steps & Research Roadmap

- **Reinforcement Learning Formulation**: Formally define the Markov Decision Process (MDP), observable state vector representation, action space, and reward formulation.
- **Provider Adapters**: Add modular adapters for external providers (e.g., Gemini, OpenAI, Anthropic, local vLLM/Ollama) with credential isolation.
- **Advanced Evaluators**: Develop domain-specific and task-specific response evaluation modules.
