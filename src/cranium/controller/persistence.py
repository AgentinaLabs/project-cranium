"""Policy parameter and version persistence interfaces for Project Cranium.

Maintains policy parameters, checkpoint metadata, and versioning strictly
independent from external callers' conversational history or prompt records.
"""

from __future__ import annotations

import json
import tempfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PolicyCheckpoint:
    """Metadata and parameter storage for an executive policy version."""

    policy_id: str
    version: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    parameters: dict[str, Any] = field(default_factory=dict)
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    training_step: int = 0


class PolicyPersistence(ABC):
    """Abstract persistence interface for policy parameters and checkpoints."""

    @abstractmethod
    def save_checkpoint(self, checkpoint: PolicyCheckpoint) -> None:
        """Persist a policy checkpoint."""
        pass

    @abstractmethod
    def load_checkpoint(self, policy_id: str, version: str) -> PolicyCheckpoint | None:
        """Retrieve a persisted policy checkpoint by id and version."""
        pass


class InMemoryPolicyPersistence(PolicyPersistence):
    """In-memory checkpoint store for testing and prototyping."""

    def __init__(self) -> None:
        self._checkpoints: dict[str, PolicyCheckpoint] = {}

    def save_checkpoint(self, checkpoint: PolicyCheckpoint) -> None:
        key = f"{checkpoint.policy_id}:{checkpoint.version}"
        self._checkpoints[key] = checkpoint

    def load_checkpoint(self, policy_id: str, version: str) -> PolicyCheckpoint | None:
        return self._checkpoints.get(f"{policy_id}:{version}")


class LocalFilePolicyPersistence(PolicyPersistence):
    """File-based policy persistence that isolates policy checkpoints on disk.

    Uses atomic write patterns to ensure failed serializations do not corrupt
    existing on-disk checkpoints.
    """

    def __init__(self, storage_dir: Path | str) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _file_path(self, policy_id: str, version: str) -> Path:
        safe_id = "".join(c for c in policy_id if c.isalnum() or c in ("-", "_"))
        safe_ver = "".join(c for c in version if c.isalnum() or c in (".", "-", "_"))
        return self.storage_dir / f"{safe_id}_{safe_ver}.json"

    def save_checkpoint(self, checkpoint: PolicyCheckpoint) -> None:
        """Atomically persist a policy checkpoint to disk."""
        path = self._file_path(checkpoint.policy_id, checkpoint.version)
        data = asdict(checkpoint)
        data["created_at"] = checkpoint.created_at.isoformat()

        # Write to temporary file in the same directory, then replace atomically
        temp_file = tempfile.NamedTemporaryFile(
            mode="w",
            dir=str(self.storage_dir),
            delete=False,
            encoding="utf-8",
        )
        temp_path = Path(temp_file.name)
        try:
            try:
                json.dump(data, temp_file, indent=2)
                temp_file.flush()
            finally:
                temp_file.close()
            temp_path.replace(path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    def load_checkpoint(self, policy_id: str, version: str) -> PolicyCheckpoint | None:
        """Load and validate a policy checkpoint from disk."""
        path = self._file_path(policy_id, version)
        if not path.exists():
            return None

        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError(f"Corrupt checkpoint structure in '{path}': expected JSON object.")

        if "policy_id" not in data or "version" not in data:
            raise ValueError(
                f"Invalid checkpoint structure in '{path}': missing required identifiers."
            )

        try:
            created_at = datetime.fromisoformat(data["created_at"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid timestamp in checkpoint '{path}': {exc}") from exc

        return PolicyCheckpoint(
            policy_id=data["policy_id"],
            version=data["version"],
            created_at=created_at,
            parameters=data.get("parameters", {}),
            hyperparameters=data.get("hyperparameters", {}),
            training_step=data.get("training_step", 0),
        )
