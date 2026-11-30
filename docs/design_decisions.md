# Project Cranium — Design Decisions & Trade-offs

## Milestone 1 Decisions

### 1. Black-Box Boundary Enforcement
- **Decision**: All interfaces explicitly omit any concept of internal model activations, weight gradients, or proprietary hidden states.
- **Rationale**: Cranium is designed to be model-agnostic and provider-neutral. It controls access and interaction dynamics at the API interface boundary, not internal neural compute.

### 2. Provisional Baseline Policy vs. Early RL Formulation
- **Decision**: Milestone 1 implements a deterministic, heuristic-driven `ProvisionalBaselinePolicy` rather than a speculative RL algorithm.
- **Rationale**: The state space, action space, reward formulation, and Markov decision process (MDP) mapping require formal mathematical formulation before code implementation. Implementing an arbitrary RL loop prematurely introduces architectural debt.

### 3. Single-Package Architecture Over Microservices
- **Decision**: All logical components are packaged within a single Python library (`cranium.*`), structured into modular subpackages.
- **Rationale**: Microservices or multi-process infrastructure add deployment overhead and latency without providing architectural value at this stage of research. Interfaces are maintained cleanly so future distributed deployment remains possible if necessary.

### 4. Zero-Dependency Core & Mock Adapter
- **Decision**: The core library relies strictly on Python standard library constructs (dataclasses, typing, abc, time, uuid). Testing and linting tools (`pytest`, `ruff`) are isolated as development dependencies.
- **Rationale**: Eliminates dependency churn, minimizes supply-chain risk, and guarantees offline reproducibility. The mock adapter ensures complete testing without external network requests or API keys.

### 5. Telemetry & Privacy Preservation
- **Decision**: Execution traces mask credential patterns and avoid storing full raw prompts by default (recording lengths, hashes, and execution metadata instead, unless configured for audit mode).
- **Rationale**: Executive control layers must adhere to strict enterprise and research privacy standards, preventing credential leakage in logs or telemetry pipelines.
