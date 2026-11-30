"""Tests for policy persistence interfaces and serialization (Milestone 1.6 Task 5)."""

import json
from pathlib import Path

import pytest

from cranium.controller.persistence import (
    InMemoryPolicyPersistence,
    LocalFilePolicyPersistence,
    PolicyCheckpoint,
)


def test_in_memory_persistence_roundtrip():
    store = InMemoryPolicyPersistence()
    cp = PolicyCheckpoint(
        policy_id="test-policy",
        version="1.0.0",
        parameters={"weights": [0.1, 0.2, 0.3], "learning_rate": 0.001},
        hyperparameters={"discount_factor": 0.99},
        training_step=42,
    )
    store.save_checkpoint(cp)
    loaded = store.load_checkpoint("test-policy", "1.0.0")

    assert loaded is not None
    assert loaded.policy_id == cp.policy_id
    assert loaded.version == cp.version
    assert loaded.parameters == cp.parameters
    assert loaded.hyperparameters == cp.hyperparameters
    assert loaded.training_step == 42


def test_in_memory_persistence_missing_file():
    store = InMemoryPolicyPersistence()
    assert store.load_checkpoint("nonexistent", "0.0.1") is None


def test_independent_persistence_instances():
    store1 = InMemoryPolicyPersistence()
    store2 = InMemoryPolicyPersistence()

    cp = PolicyCheckpoint(policy_id="p", version="v1", parameters={"a": 1})
    store1.save_checkpoint(cp)

    assert store1.load_checkpoint("p", "v1") is not None
    assert store2.load_checkpoint("p", "v1") is None


def test_local_file_persistence_roundtrip(tmp_path: Path):
    store = LocalFilePolicyPersistence(storage_dir=tmp_path)
    cp = PolicyCheckpoint(
        policy_id="rl-baseline",
        version="0.2.0",
        parameters={"layers": [64, 64], "activation": "relu"},
        hyperparameters={"gamma": 0.95, "batch_size": 32},
        training_step=100,
    )

    store.save_checkpoint(cp)
    loaded = store.load_checkpoint("rl-baseline", "0.2.0")

    assert loaded is not None
    assert loaded.policy_id == "rl-baseline"
    assert loaded.version == "0.2.0"
    assert loaded.parameters == {"layers": [64, 64], "activation": "relu"}
    assert loaded.hyperparameters == {"gamma": 0.95, "batch_size": 32}
    assert loaded.training_step == 100


def test_local_file_persistence_missing_checkpoint(tmp_path: Path):
    store = LocalFilePolicyPersistence(storage_dir=tmp_path)
    assert store.load_checkpoint("absent-policy", "9.9.9") is None


def test_local_file_persistence_corrupt_json(tmp_path: Path):
    store = LocalFilePolicyPersistence(storage_dir=tmp_path)
    # Write a malformed JSON file
    file_path = store._file_path("corrupt-policy", "1.0.0")
    file_path.write_text("{ this is not valid json : [", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        store.load_checkpoint("corrupt-policy", "1.0.0")


def test_local_file_persistence_invalid_structure(tmp_path: Path):
    store = LocalFilePolicyPersistence(storage_dir=tmp_path)
    # Write valid JSON but missing required fields
    file_path = store._file_path("invalid-policy", "1.0.0")
    file_path.write_text(json.dumps({"some_key": "some_value"}), encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        store.load_checkpoint("invalid-policy", "1.0.0")
    assert "missing required identifiers" in str(exc_info.value)


def test_failed_save_does_not_corrupt_existing_checkpoint(tmp_path: Path):
    store = LocalFilePolicyPersistence(storage_dir=tmp_path)
    original_cp = PolicyCheckpoint(
        policy_id="safe-policy",
        version="1.0.0",
        parameters={"weights": [1, 2, 3]},
        training_step=10,
    )
    store.save_checkpoint(original_cp)

    # Attempt to save a checkpoint with an un-serializable object
    class NonSerializable:
        pass

    corrupt_cp = PolicyCheckpoint(
        policy_id="safe-policy",
        version="1.0.0",
        parameters={"bad_object": NonSerializable()},
        training_step=20,
    )

    with pytest.raises(TypeError):
        store.save_checkpoint(corrupt_cp)

    # Existing file must remain intact and valid
    preserved = store.load_checkpoint("safe-policy", "1.0.0")
    assert preserved is not None
    assert preserved.training_step == 10
    assert preserved.parameters == {"weights": [1, 2, 3]}
