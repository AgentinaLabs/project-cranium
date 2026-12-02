from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.m5.live_runner import load_task_dataset
from benchmarks.m5.split_dataset import (
    create_split_manifest,
    resolve_split,
    validate_split_manifest,
)

ROOT = Path(__file__).parents[1]
DEFAULT_TASK_FILE = ROOT / "benchmarks" / "m5" / "live_tasks.json"


def _write_dataset(path: Path, tasks: list[dict]) -> None:
    payload = {
        "dataset_id": "split-test-v1",
        "description": "Dataset used only for split-tool tests.",
        "answer_contract": "Answer or abstain based on supplied information.",
        "labeling": {
            "expected_outcome": "Fixed before evaluation.",
            "answer_gold": "Exact answer.",
            "abstention_gold": "Abstain.",
            "limitations": "Synthetic unit-test fixture.",
        },
        "tasks": tasks,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _tasks_with_groups() -> list[dict]:
    tasks = []
    for outcome in ("answer", "abstain"):
        for index in range(3):
            task = {
                "task_id": f"{outcome}-{index}",
                "category": f"category-{index}",
                "expected_outcome": outcome,
                "prompt": f"Task {outcome} {index}",
                "gold_answer": "ok" if outcome == "answer" else None,
                "leakage_group": f"group-{outcome}-{index}",
            }
            tasks.append(task)
    return tasks


def _tasks_with_shared_groups() -> list[dict]:
    tasks = []
    for outcome in ("answer", "abstain"):
        for group_index in range(3):
            for variant_index in range(2):
                tasks.append(
                    {
                        "task_id": f"{outcome}-{group_index}-{variant_index}",
                        "category": f"category-{group_index}",
                        "expected_outcome": outcome,
                        "prompt": f"Task {outcome} group {group_index} variant {variant_index}",
                        "gold_answer": "ok" if outcome == "answer" else None,
                        "leakage_group": f"group-{outcome}-{group_index}",
                    }
                )
    return tasks


def _write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_builtin_dataset_gets_deterministic_stratified_disjoint_splits(tmp_path: Path):
    first = create_split_manifest(DEFAULT_TASK_FILE, seed=17)
    second = create_split_manifest(DEFAULT_TASK_FILE, seed=17)

    assert first == second
    all_ids = [
        task_id
        for split in ("train", "validation", "test")
        for task_id in first["splits"][split]["task_ids"]
    ]
    assert len(all_ids) == 12
    assert len(all_ids) == len(set(all_ids))
    assert first["splits"]["train"]["task_count"] == 7
    assert first["splits"]["validation"]["task_count"] == 3
    assert first["splits"]["test"]["task_count"] == 2
    for split in ("train", "validation", "test"):
        assert set(first["splits"][split]["outcome_counts"]) == {"answer", "abstain"}
    assert first["exploratory_only"] is True
    assert first["confirmatory_use_permitted"] is False
    assert first["grouping"] == "task_id"


def test_manifest_resolution_binds_split_to_exact_source_bytes(tmp_path: Path):
    manifest = create_split_manifest(DEFAULT_TASK_FILE, seed=31)
    manifest_path = tmp_path / "split_manifest.json"
    _write_manifest(manifest_path, manifest)
    dataset = load_task_dataset(DEFAULT_TASK_FILE)

    task_ids, provenance = resolve_split(manifest_path, dataset, "train")

    assert task_ids == tuple(manifest["splits"]["train"]["task_ids"])
    assert provenance["manifest_sha256"] == manifest["manifest_sha256"]
    assert provenance["source_dataset_sha256"] == dataset.sha256
    assert provenance["confirmatory_use_permitted"] is False

    changed_source = tmp_path / "changed_tasks.json"
    changed_payload = json.loads(DEFAULT_TASK_FILE.read_text(encoding="utf-8"))
    changed_payload["description"] += " Changed bytes."
    changed_source.write_text(json.dumps(changed_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="source dataset identity"):
        resolve_split(manifest_path, load_task_dataset(changed_source), "train")


def test_manifest_tampering_is_detected(tmp_path: Path):
    manifest = create_split_manifest(DEFAULT_TASK_FILE, seed=5)
    manifest["seed"] = 999
    manifest_path = tmp_path / "tampered.json"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="SHA-256"):
        validate_split_manifest(manifest_path, load_task_dataset(DEFAULT_TASK_FILE))


def test_manifest_rejects_task_overlap_even_when_manifest_hash_is_recomputed(tmp_path: Path):
    manifest = create_split_manifest(DEFAULT_TASK_FILE, seed=8)
    duplicated = manifest["splits"]["train"]["task_ids"][0]
    manifest["splits"]["test"]["task_ids"].append(duplicated)
    manifest["splits"]["test"]["task_count"] += 1
    # Recompute digest to demonstrate the independent semantic integrity check.
    from benchmarks.m5.split_dataset import _manifest_digest

    manifest["manifest_sha256"] = _manifest_digest(manifest)
    manifest_path = tmp_path / "overlap.json"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="overlap"):
        validate_split_manifest(manifest_path, load_task_dataset(DEFAULT_TASK_FILE))


def test_group_aware_splits_keep_related_tasks_together(tmp_path: Path):
    dataset_path = tmp_path / "grouped.json"
    _write_dataset(dataset_path, _tasks_with_groups())
    manifest = create_split_manifest(
        dataset_path,
        seed=9,
        ratios={"train": 1 / 3, "validation": 1 / 3, "test": 1 / 3},
    )
    manifest_path = tmp_path / "grouped_manifest.json"
    _write_manifest(manifest_path, manifest)

    assert manifest["grouping"] == "leakage_group"
    assert not manifest["warnings"]
    dataset = load_task_dataset(dataset_path)
    validate_split_manifest(manifest_path, dataset)
    group_to_split = {}
    task_by_id = {task.task_id: task for task in dataset.tasks}
    for split_name in ("train", "validation", "test"):
        for task_id in manifest["splits"][split_name]["task_ids"]:
            group = task_by_id[task_id].leakage_group
            assert group not in group_to_split or group_to_split[group] == split_name
            group_to_split[group] = split_name


def test_group_aware_split_fails_when_outcome_has_too_few_independent_groups(tmp_path: Path):
    tasks = _tasks_with_groups()
    for task in tasks:
        if task["expected_outcome"] == "abstain":
            task["leakage_group"] = "one-abstention-family"
    dataset_path = tmp_path / "insufficient_groups.json"
    _write_dataset(dataset_path, tasks)

    with pytest.raises(ValueError, match="independent leakage groups"):
        create_split_manifest(dataset_path, seed=9)


def test_group_leakage_is_detected_when_manifest_is_rehashed(tmp_path: Path):
    dataset_path = tmp_path / "grouped.json"
    shared_tasks = _tasks_with_shared_groups()
    _write_dataset(dataset_path, shared_tasks)
    manifest = create_split_manifest(
        dataset_path,
        seed=9,
        ratios={"train": 1 / 3, "validation": 1 / 3, "test": 1 / 3},
    )
    train_ids = manifest["splits"]["train"]["task_ids"]
    test_ids = manifest["splits"]["test"]["task_ids"]
    task_by_id = {task["task_id"]: task for task in shared_tasks}
    group_to_move = task_by_id[train_ids[0]]["leakage_group"]
    group_member = next(
        task_id for task_id in train_ids if task_by_id[task_id]["leakage_group"] == group_to_move
    )
    train_ids.remove(group_member)
    test_ids.append(group_member)
    manifest["splits"]["train"]["task_count"] -= 1
    manifest["splits"]["test"]["task_count"] += 1
    # Restore class/category metadata so validation reaches the group check.
    manifest["splits"]["train"]["outcome_counts"] = {
        "answer": sum(task_by_id[item]["expected_outcome"] == "answer" for item in train_ids),
        "abstain": sum(task_by_id[item]["expected_outcome"] == "abstain" for item in train_ids),
    }
    manifest["splits"]["test"]["outcome_counts"] = {
        "answer": sum(task_by_id[item]["expected_outcome"] == "answer" for item in test_ids),
        "abstain": sum(task_by_id[item]["expected_outcome"] == "abstain" for item in test_ids),
    }
    manifest["splits"]["train"]["category_counts"] = dict(
        sorted(
            __import__("collections")
            .Counter(task_by_id[item]["category"] for item in train_ids)
            .items()
        )
    )
    manifest["splits"]["test"]["category_counts"] = dict(
        sorted(
            __import__("collections")
            .Counter(task_by_id[item]["category"] for item in test_ids)
            .items()
        )
    )
    from benchmarks.m5.split_dataset import _manifest_digest

    manifest["manifest_sha256"] = _manifest_digest(manifest)
    manifest_path = tmp_path / "leaking.json"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="leakage_group"):
        validate_split_manifest(manifest_path, load_task_dataset(dataset_path))
