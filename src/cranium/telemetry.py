"""Execution trace and telemetry logging for Project Cranium.

Maintains an immutable record of system execution events while ensuring that
confidential credentials, API secrets, and raw conversational prompts are not
leaked or persisted unnecessarily.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

_SECRET_PATTERNS = [
    re.compile(r"(?i)(bearer\s+)[a-zA-Z0-9_\-\.]{10,}"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)['\"]?[a-zA-Z0-9_\-\.]{8,}['\"]?"),
    re.compile(r"(?i)(sk-[a-zA-Z0-9]{20,})"),
    re.compile(r"(?i)(secret\s*[:=]\s*)['\"]?[^'\"]+['\"]?"),
]


def sanitize_value(val: Any) -> Any:
    """Recursively mask secrets and prevent logging raw sensitive data."""
    if isinstance(val, str):
        sanitized = val
        for pattern in _SECRET_PATTERNS:
            sanitized = pattern.sub(r"\1[REDACTED]", sanitized)
        return sanitized
    if isinstance(val, dict):
        return {k: sanitize_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [sanitize_value(item) for item in val]
    return val


def redact_prompt(prompt: str, preserve_full: bool = False) -> dict[str, Any]:
    """Sanitize prompt information to avoid storing full user conversations by default."""
    if preserve_full:
        return {"content": sanitize_value(prompt), "length": len(prompt)}
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
    return {
        "summary": prompt[:32] + "..." if len(prompt) > 32 else prompt,
        "length": len(prompt),
        "sha256_prefix": digest,
    }


class ExecutionEventType(StrEnum):
    """Categorized lifecycle events in Cranium execution traces."""

    REQUEST_RECEIVED = "REQUEST_RECEIVED"
    POLICY_DECISION = "POLICY_DECISION"
    CALL_INITIATED = "CALL_INITIATED"
    RESPONSE_RECEIVED = "RESPONSE_RECEIVED"
    CALL_TIMED_OUT = "CALL_TIMED_OUT"
    EVALUATION_COMPLETED = "EVALUATION_COMPLETED"
    RESPONSE_RETURNED = "RESPONSE_RETURNED"
    CALL_REJECTED = "CALL_REJECTED"


@dataclass(frozen=True)
class ExecutionEvent:
    """An individual discrete event recorded during request lifecycle."""

    event_id: str
    event_type: ExecutionEventType
    timestamp: datetime
    request_id: str
    details: dict[str, Any] = field(default_factory=dict)


class ExecutionTrace:
    """In-memory trace recorder for a single request lifecycle."""

    def __init__(self, request_id: str, preserve_full_prompts: bool = False) -> None:
        self.request_id = request_id
        self.preserve_full_prompts = preserve_full_prompts
        self._events: list[ExecutionEvent] = []

    def record(
        self,
        event_type: ExecutionEventType,
        details: dict[str, Any] | None = None,
    ) -> ExecutionEvent:
        """Record an execution event with sanitization."""
        safe_details = sanitize_value(details or {})
        event = ExecutionEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            timestamp=datetime.now(UTC),
            request_id=self.request_id,
            details=safe_details,
        )
        self._events.append(event)
        return event

    @property
    def events(self) -> list[ExecutionEvent]:
        """Return a copy of recorded events."""
        return list(self._events)

    def event_types(self) -> list[ExecutionEventType]:
        """Return the sequence of recorded event types."""
        return [e.event_type for e in self._events]

    def has_event(self, event_type: ExecutionEventType) -> bool:
        """Check whether a specific event type was recorded."""
        return any(e.event_type == event_type for e in self._events)
