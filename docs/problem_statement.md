# Project Cranium — Problem Statement

## 1. Context and Motivation

Modern applications interact with Large Language Models (LLMs) via direct API calls or loosely coordinated agent loops. In these paradigms:
- The external client directly communicates with commercial or self-hosted LLM endpoints.
- Executive control (whether to call the model, what context to supply, how to validate output, when to retry, or when to terminate) is either ad-hoc, hardcoded into client code, or outsourced to opaque agent frameworks.
- There is no persistent, independent executive layer that learns optimal mediation policies over time without modifying model weights.

## 2. The Core Hypothesis

An independent executive-control layer operating outside the model can treat the underlying LLM strictly as an unmodifiable black box. By observing interaction dynamics, context, intermediate outputs, and feedback signals, such an executive layer can sequentially decide:
1. Whether an LLM call is required or permitted.
2. How the call should be parametrized and constrained.
3. Whether to accept, reject, refine, or retry a response.
4. How to optimize this control policy over repeated interactions using reinforcement learning.

## 3. Scope of Milestone 1

The first milestone focuses on establishing the foundational infrastructure and a deterministic controlled-call prototype:
- Implement the logical gateway and access-control perimeter.
- Build observable state construction from request information and external signals without assuming access to LLM internals.
- Establish clean interfaces for policies, execution managers, model adapters, evaluators, and telemetry.
- Provide a provisional baseline policy (rule/heuristic-based) and a mock adapter operating without external network access or credentials.
- Verify end-to-end execution flow, boundary enforcement, and trace logging through automated unit tests.
