"""Create and validate reproducible train/validation/test task splits.

The splitter is intentionally conservative. It binds every manifest to the exact
source dataset bytes, keeps optional leakage groups intact, checks outcome coverage,
and marks all generated splits exploratory until labels and task independence have
been independently reviewed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from benchmarks.m5.live_runner import LoadedTaskDataset

SPLIT_NAMES = ("train", "validation", "test")
SPLIT_ALGORITHM_VERSION = "cranium-stratified-split-v2"
DEFAULT_RATIOS = {"train": 0.6, "validation": 0.2, "test": 0.2}


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _manifest_digest(payload: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    return hashlib.sha256(_canonical_json(unsigned)).hexdigest()


def _normalise_ratios(ratios: dict[str, float] | None) -> dict[str, float]:
    values = dict(DEFAULT_RATIOS if ratios is None else ratios)
    if set(values) != set(SPLIT_NAMES):
        raise ValueError(f"Split ratios must define exactly: {', '.join(SPLIT_NAMES)}")
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Split ratio {name!r} must be numeric")
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"Split ratio {name!r} must be finite and positive")
        values[name] = float(value)
    total = sum(values.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Split ratios must sum to 1.0; received {total:.12g}")
    return values


def _allocate_count(total: int, ratios: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation with stable train/validation/test tie-breaking."""
    exact = {name: total * ratios[name] for name in SPLIT_NAMES}
    result = {name: math.floor(exact[name]) for name in SPLIT_NAMES}
    remainder = total - sum(result.values())
    order = sorted(
        SPLIT_NAMES,
        key=lambda name: (-(exact[name] - result[name]), SPLIT_NAMES.index(name)),
    )
    for name in order[:remainder]:
        result[name] += 1
    return result


def _task_level_split(
    tasks: list[dict[str, Any]], ratios: dict[str, float], seed: int
) -> dict[str, list[str]]:
    split_ids = {name: [] for name in SPLIT_NAMES}
    outcomes = sorted({str(task["expected_outcome"]) for task in tasks})
    for outcome in outcomes:
        bucket = sorted(
            (task for task in tasks if task["expected_outcome"] == outcome),
            key=lambda task: (
                hashlib.sha256(
                    f"{SPLIT_ALGORITHM_VERSION}:{seed}:task:{outcome}:{task['task_id']}".encode()
                ).hexdigest(),
                task["task_id"],
            ),
        )
        allocation = _allocate_count(len(bucket), ratios)
        offset = 0
        for split_name in SPLIT_NAMES:
            count = allocation[split_name]
            split_ids[split_name].extend(
                task["task_id"] for task in bucket[offset : offset + count]
            )
            offset += count
    for name in SPLIT_NAMES:
        split_ids[name].sort(
            key=lambda task_id: hashlib.sha256(
                f"{SPLIT_ALGORITHM_VERSION}:{seed}:order:{name}:{task_id}".encode()
            ).hexdigest()
        )
    return split_ids


def _group_level_split(
    tasks: list[dict[str, Any]], ratios: dict[str, float], seed: int
) -> dict[str, list[str]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        group = task.get("leakage_group")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(
                "leakage_group must be a non-empty string on every task when group-aware "
                "splitting is requested"
            )
        groups[group.strip()].append(task)

    outcomes = sorted({str(task["expected_outcome"]) for task in tasks})
    for outcome in outcomes:
        independent_groups = {
            group_name
            for group_name, group_tasks in groups.items()
            if any(task["expected_outcome"] == outcome for task in group_tasks)
        }
        if len(independent_groups) < len(SPLIT_NAMES):
            raise ValueError(
                f"Cannot place outcome {outcome!r} in all three splits without leakage: "
                f"only {len(independent_groups)} independent leakage groups exist"
            )

    target_total = {name: len(tasks) * ratios[name] for name in SPLIT_NAMES}
    outcome_totals = Counter(str(task["expected_outcome"]) for task in tasks)
    target_outcomes = {
        name: {outcome: outcome_totals[outcome] * ratios[name] for outcome in outcomes}
        for name in SPLIT_NAMES
    }
    groups_list = sorted(groups.items())
    best_assignment: dict[str, list[str]] | None = None
    best_score = float("inf")

    # Randomized constrained search avoids the common greedy failure where one
    # class is accidentally concentrated in a single partition. The source file
    # and seed make the chosen assignment reproducible.
    for _attempt in range(4096):
        assigned_groups = {name: [] for name in SPLIT_NAMES}
        totals = Counter()
        counts = {name: Counter() for name in SPLIT_NAMES}
        for group_name, group_tasks in groups_list:
            draw = (
                int.from_bytes(
                    hashlib.sha256(
                        f"{SPLIT_ALGORITHM_VERSION}:{seed}:group:{_attempt}:{group_name}".encode()
                    ).digest()[:8],
                    "big",
                )
                / 2**64
            )
            cumulative = 0.0
            chosen = SPLIT_NAMES[-1]
            for candidate in SPLIT_NAMES:
                cumulative += ratios[candidate]
                if draw < cumulative:
                    chosen = candidate
                    break
            assigned_groups[chosen].extend(task["task_id"] for task in group_tasks)
            totals[chosen] += len(group_tasks)
            counts[chosen].update(Counter(str(task["expected_outcome"]) for task in group_tasks))

        if any(counts[name][outcome] == 0 for name in SPLIT_NAMES for outcome in outcomes):
            continue

        score = 0.0
        for name in SPLIT_NAMES:
            score += ((totals[name] - target_total[name]) / max(target_total[name], 1.0)) ** 2
            for outcome in outcomes:
                target = target_outcomes[name][outcome]
                score += ((counts[name][outcome] - target) / max(target, 1.0)) ** 2
        if score < best_score:
            best_score = score
            best_assignment = assigned_groups
            if math.isclose(score, 0.0, abs_tol=1e-12):
                break

    if best_assignment is None:
        raise ValueError(
            "Group-aware stratification could not find a leakage-free split with every "
            "outcome represented in all three partitions; review leakage_group annotations "
            "or add more independent groups"
        )
    for split_name in SPLIT_NAMES:
        best_assignment[split_name].sort()
    return best_assignment


def create_split_manifest(
    dataset_path: Path,
    *,
    seed: int = 20261202,
    ratios: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Create a split manifest bound to the exact source dataset file."""
    # Lazy import keeps `python -m benchmarks.m5.live_runner` from importing
    # the live runner a second time when it resolves a split during its main().
    from benchmarks.m5.live_runner import load_task_dataset

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Split seed must be an integer")
    dataset = load_task_dataset(dataset_path)
    raw_payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    raw_tasks = raw_payload["tasks"]
    if any("leakage_group" in task for task in raw_tasks) and not all(
        isinstance(task.get("leakage_group"), str) and task["leakage_group"].strip()
        for task in raw_tasks
    ):
        raise ValueError(
            "Either every task must define a non-empty leakage_group or none may define it"
        )

    split_ratios = _normalise_ratios(ratios)
    if any("leakage_group" in task for task in raw_tasks):
        splits = _group_level_split(raw_tasks, split_ratios, seed)
        grouping = "leakage_group"
        warnings: list[str] = []
    else:
        splits = _task_level_split(raw_tasks, split_ratios, seed)
        grouping = "task_id"
        warnings = [
            "Dataset has no leakage_group annotations; only task-ID disjointness is enforced.",
            "Review semantic/template similarity before treating these splits as independent.",
        ]

    all_ids = [task["task_id"] for task in raw_tasks]
    if sorted(item for values in splits.values() for item in values) != sorted(all_ids):
        raise ValueError("Split assignment must include every source task exactly once")
    for outcome in {task.expected_outcome for task in dataset.tasks}:
        for split_name in SPLIT_NAMES:
            assigned = set(splits[split_name])
            count = sum(
                task.task_id in assigned and task.expected_outcome == outcome
                for task in dataset.tasks
            )
            if count == 0:
                raise ValueError(
                    f"Split {split_name!r} contains no {outcome!r} tasks; "
                    "adjust ratios or add tasks"
                )

    task_by_id = {task.task_id: task for task in dataset.tasks}
    split_records: dict[str, dict[str, Any]] = {}
    for split_name in SPLIT_NAMES:
        selected = [task_by_id[task_id] for task_id in splits[split_name]]
        split_records[split_name] = {
            "task_ids": splits[split_name],
            "task_count": len(selected),
            "outcome_counts": dict(
                sorted(Counter(task.expected_outcome for task in selected).items())
            ),
            "category_counts": dict(sorted(Counter(task.category for task in selected).items())),
        }

    manifest: dict[str, Any] = {
        "manifest_version": "cranium-task-split-manifest-v1",
        "split_algorithm": SPLIT_ALGORITHM_VERSION,
        "split_id": f"{dataset.dataset_id}-seed-{seed}",
        "source_dataset": {
            "dataset_id": dataset.dataset_id,
            "file_name": dataset.file_name,
            "sha256": dataset.sha256,
            "task_count": len(dataset.tasks),
        },
        "seed": seed,
        "ratios": split_ratios,
        "grouping": grouping,
        "splits": split_records,
        "exploratory_only": True,
        "confirmatory_use_permitted": False,
        "limitations": [
            "The source dataset is a small constructed answerability pilot, not a broad benchmark.",
            "Split generation does not independently validate task labels or task independence.",
            "Do not use these splits for superiority claims or final held-out research "
            "conclusions.",
        ],
        "warnings": warnings,
    }
    manifest["manifest_sha256"] = _manifest_digest(manifest)
    return manifest


def validate_split_manifest(
    manifest_path: Path,
    dataset: LoadedTaskDataset,
) -> tuple[dict[str, Any], str]:
    """Validate manifest integrity, source identity, task coverage and group isolation."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read split manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Split manifest must be a JSON object")
    supplied_digest = manifest.get("manifest_sha256")
    expected_digest = _manifest_digest(manifest)
    if supplied_digest != expected_digest:
        raise ValueError("Split manifest SHA-256 does not match its contents")
    if manifest.get("manifest_version") != "cranium-task-split-manifest-v1":
        raise ValueError("Unsupported split manifest version")
    if manifest.get("split_algorithm") != SPLIT_ALGORITHM_VERSION:
        raise ValueError("Unsupported split algorithm version")
    if (
        manifest.get("exploratory_only") is not True
        or manifest.get("confirmatory_use_permitted") is not False
    ):
        raise ValueError("This splitter only accepts explicitly exploratory manifests")
    source = manifest.get("source_dataset")
    if not isinstance(source, dict):
        raise ValueError("Split manifest is missing source_dataset identity")
    if source.get("dataset_id") != dataset.dataset_id or source.get("sha256") != dataset.sha256:
        raise ValueError(
            "Split manifest source dataset identity does not match the selected task file"
        )
    if source.get("task_count") != len(dataset.tasks):
        raise ValueError("Split manifest source task_count does not match the selected task file")

    splits = manifest.get("splits")
    if not isinstance(splits, dict) or set(splits) != set(SPLIT_NAMES):
        raise ValueError("Split manifest must define train, validation and test splits")
    all_ids: list[str] = []
    for name in SPLIT_NAMES:
        record = splits[name]
        if not isinstance(record, dict) or not isinstance(record.get("task_ids"), list):
            raise ValueError(f"Split {name!r} must contain a task_ids array")
        ids = record["task_ids"]
        if any(not isinstance(item, str) or not item for item in ids):
            raise ValueError(f"Split {name!r} contains an invalid task ID")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Split {name!r} contains duplicate task IDs")
        all_ids.extend(ids)
        if record.get("task_count") != len(ids):
            raise ValueError(f"Split {name!r} task_count does not match task_ids")
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Task leakage detected: task IDs overlap across splits")
    source_ids = {task.task_id for task in dataset.tasks}
    if set(all_ids) != source_ids:
        raise ValueError("Split manifest task IDs do not exactly cover the source dataset")

    if manifest.get("grouping") == "leakage_group":
        task_by_id = {task.task_id: task for task in dataset.tasks}
        group_to_split: dict[str, str] = {}
        for split_name in SPLIT_NAMES:
            for task_id in splits[split_name]["task_ids"]:
                group = task_by_id[task_id].leakage_group
                if not isinstance(group, str) or not group.strip():
                    raise ValueError(
                        "Group-aware manifest requires leakage_group on every source task"
                    )
                previous_split = group_to_split.setdefault(group, split_name)
                if previous_split != split_name:
                    raise ValueError(
                        f"Task leakage detected: leakage_group {group!r} spans multiple splits"
                    )
    elif manifest.get("grouping") != "task_id":
        raise ValueError("Unsupported split grouping strategy")

    for split_name in SPLIT_NAMES:
        selected_tasks = [
            task for task in dataset.tasks if task.task_id in set(splits[split_name]["task_ids"])
        ]
        expected_outcomes = dict(
            sorted(Counter(task.expected_outcome for task in selected_tasks).items())
        )
        expected_categories = dict(
            sorted(Counter(task.category for task in selected_tasks).items())
        )
        record = splits[split_name]
        if record.get("outcome_counts") != expected_outcomes:
            raise ValueError(f"Split {split_name!r} outcome_counts do not match its task IDs")
        if record.get("category_counts") != expected_categories:
            raise ValueError(f"Split {split_name!r} category_counts do not match its task IDs")
        for outcome in {task.expected_outcome for task in dataset.tasks}:
            if expected_outcomes.get(outcome, 0) == 0:
                raise ValueError(
                    f"Split {split_name!r} lacks the required {outcome!r} outcome class"
                )

    return manifest, str(supplied_digest)


def resolve_split(
    manifest_path: Path,
    dataset: LoadedTaskDataset,
    split_name: str,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    if split_name not in SPLIT_NAMES:
        raise ValueError(f"Split must be one of: {', '.join(SPLIT_NAMES)}")
    manifest, digest = validate_split_manifest(manifest_path, dataset)
    record = manifest["splits"][split_name]
    provenance = {
        "split_id": manifest["split_id"],
        "split_name": split_name,
        "manifest_file_name": manifest_path.name,
        "manifest_sha256": digest,
        "source_dataset_id": dataset.dataset_id,
        "source_dataset_sha256": dataset.sha256,
        "task_ids": list(record["task_ids"]),
        "task_count": record["task_count"],
        "exploratory_only": bool(manifest.get("exploratory_only", True)),
        "confirmatory_use_permitted": bool(manifest.get("confirmatory_use_permitted", False)),
    }
    return tuple(record["task_ids"]), provenance


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error(f"Output directory must be empty: {args.output_dir}")
    ratios = {
        "train": args.train_ratio,
        "validation": args.validation_ratio,
        "test": args.test_ratio,
    }
    try:
        manifest = create_split_manifest(args.task_file, seed=args.seed, ratios=ratios)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(f"Could not create task splits: {type(exc).__name__}: {exc}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for split_name in SPLIT_NAMES:
        task_ids = manifest["splits"][split_name]["task_ids"]
        (args.output_dir / f"{split_name}_task_ids.txt").write_text(
            "\n".join(task_ids) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "manifest_sha256": manifest["manifest_sha256"],
                "dataset_id": manifest["source_dataset"]["dataset_id"],
                "split_counts": {
                    name: manifest["splits"][name]["task_count"] for name in SPLIT_NAMES
                },
                "exploratory_only": manifest["exploratory_only"],
                "confirmatory_use_permitted": manifest["confirmatory_use_permitted"],
                "warnings": manifest["warnings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
