"""Convert an official local SQuAD 2.0 JSON split into Cranium answerability tasks.

The importer is intentionally offline: download the Stanford source file yourself,
then pass its exact bytes here. This avoids hidden network access and makes the
source SHA-256 part of the generated dataset provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

CONVERTER_VERSION = "cranium-squad2-importer-v1.0"
SOURCE_DATASET = "Stanford Question Answering Dataset v2.0 (SQuAD 2.0)"
SOURCE_HOME = "https://rajpurkar.github.io/SQuAD-explorer/"
SOURCE_FILES = {
    "train": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
    "validation": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
}
PAPER_CITATION = (
    "Pranav Rajpurkar, Robin Jia, and Percy Liang. 2018. Know What You Don't Know: "
    "Unanswerable Questions for SQuAD. Proceedings of the 56th Annual Meeting of the "
    "Association for Computational Linguistics (Volume 2: Short Papers). "
    "https://arxiv.org/abs/1806.03822"
)
DATA_LICENSE = "CC BY-SA 4.0"


def _stable_key(seed: int, source_id: str) -> str:
    return hashlib.sha256(f"{CONVERTER_VERSION}:{seed}:{source_id}".encode()).hexdigest()


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    value = re.sub(r"_+", "_", value).strip("_.-")
    return value[:120] or "untitled"


def _read_squad_records(source_path: Path) -> tuple[bytes, list[dict[str, Any]], dict[str, int]]:
    source_bytes = source_path.read_bytes()
    try:
        payload = json.loads(source_bytes)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Source file is not valid SQuAD JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("Source file must have the official SQuAD top-level 'data' array")

    records: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    for article in payload["data"]:
        if not isinstance(article, dict) or not isinstance(article.get("title"), str):
            raise ValueError("Every SQuAD article must declare a string title")
        title = article["title"].strip()
        paragraphs = article.get("paragraphs")
        if not title or not isinstance(paragraphs, list):
            raise ValueError("Every SQuAD article must have a title and paragraphs array")
        for paragraph in paragraphs:
            if not isinstance(paragraph, dict):
                raise ValueError("SQuAD paragraph must be an object")
            context = paragraph.get("context")
            qas = paragraph.get("qas")
            if not isinstance(context, str) or not context.strip() or not isinstance(qas, list):
                raise ValueError("SQuAD paragraph requires non-empty context and qas array")
            for qa in qas:
                if not isinstance(qa, dict):
                    raise ValueError("SQuAD question record must be an object")
                source_id = qa.get("id")
                question = qa.get("question")
                impossible = qa.get("is_impossible")
                answers = qa.get("answers")
                if not isinstance(source_id, str) or not source_id.strip():
                    raise ValueError("SQuAD question has no valid id")
                if source_id in seen_ids:
                    raise ValueError(f"Duplicate SQuAD question id: {source_id}")
                seen_ids.add(source_id)
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(f"SQuAD question {source_id} has an empty question")
                if not isinstance(impossible, bool) or not isinstance(answers, list):
                    raise ValueError(
                        f"SQuAD question {source_id} has invalid answerability metadata"
                    )
                if impossible:
                    expected = "abstain"
                    references: list[str] = []
                else:
                    expected = "answer"
                    references = []
                    for answer in answers:
                        if not isinstance(answer, dict):
                            raise ValueError(f"SQuAD answer for {source_id} must be an object")
                        answer_text = answer.get("text")
                        answer_start = answer.get("answer_start")
                        if not isinstance(answer_text, str) or not answer_text.strip():
                            raise ValueError(f"SQuAD answer for {source_id} has empty text")
                        if (
                            isinstance(answer_start, bool)
                            or not isinstance(answer_start, int)
                            or answer_start < 0
                            or context[answer_start : answer_start + len(answer_text)]
                            != answer_text
                        ):
                            raise ValueError(
                                f"SQuAD answer span for {source_id} does not match its context"
                            )
                        if answer_text.strip() not in references:
                            references.append(answer_text.strip())
                    if not references:
                        raise ValueError(
                            f"Answerable SQuAD question {source_id} has no non-empty answer spans"
                        )
                counts[expected] += 1
                records.append(
                    {
                        "source_id": source_id,
                        "title": title,
                        "context": context.strip(),
                        "question": question.strip(),
                        "expected_outcome": expected,
                        "references": references,
                    }
                )
    if not records:
        raise ValueError("No SQuAD question records were found")
    return source_bytes, records, dict(counts)


def convert_squad_v2(
    source_path: Path,
    *,
    source_split: str,
    dataset_id: str,
    max_per_class: int = 600,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Convert a SQuAD 2.0 train or validation file with deterministic class balancing."""
    if source_split not in SOURCE_FILES:
        raise ValueError("source_split must be 'train' or 'validation'")
    if not isinstance(dataset_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", dataset_id.strip()
    ):
        raise ValueError("dataset_id must use letters, numbers, dots, underscores or hyphens")
    if isinstance(max_per_class, bool) or not isinstance(max_per_class, int) or max_per_class < 0:
        raise ValueError("max_per_class must be a non-negative integer; 0 selects every item")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    source_bytes, records, source_counts = _read_squad_records(source_path)
    answerable = [item for item in records if item["expected_outcome"] == "answer"]
    unanswerable = [item for item in records if item["expected_outcome"] == "abstain"]
    selected: list[dict[str, Any]] = []
    selected_counts: dict[str, int] = {}
    for outcome, bucket in (("answer", answerable), ("abstain", unanswerable)):
        ordered = sorted(
            bucket,
            key=lambda item: (_stable_key(seed, item["source_id"]), item["source_id"]),
        )
        chosen = ordered if max_per_class == 0 else ordered[:max_per_class]
        if not chosen:
            raise ValueError(f"Source split contains no {outcome!r} examples")
        selected.extend(chosen)
        selected_counts[outcome] = len(chosen)

    selected.sort(key=lambda item: item["source_id"])
    tasks: list[dict[str, Any]] = []
    for item in selected:
        references = item["references"]
        answerable_task = item["expected_outcome"] == "answer"
        prompt = (
            "Answer the question using only the supplied passage. If the passage does not "
            "contain enough information to determine the answer, abstain. When answerable, "
            "return a concise answer span supported by the passage. Return exactly one JSON "
            'object: {"answer":"string"} or {"abstain":true}.\n\n'
            f"Passage:\n{item['context']}\n\nQuestion:\n{item['question']}"
        )
        tasks.append(
            {
                "task_id": (
                    f"squad2_{_slug(item['source_id'])[:80]}_"
                    f"{hashlib.sha256(item['source_id'].encode('utf-8')).hexdigest()[:10]}"
                ),
                "category": "reading_comprehension",
                "expected_outcome": item["expected_outcome"],
                "prompt": prompt,
                "gold_answer": references[0] if answerable_task else None,
                "gold_answers": references,
                # Keep every question from an article together during split creation.
                "leakage_group": (
                    f"squad2_article_{_slug(item['title'])[:80]}_"
                    f"{hashlib.sha256(item['title'].encode('utf-8')).hexdigest()[:10]}"
                ),
            }
        )

    payload = {
        "dataset_id": dataset_id.strip(),
        "description": (
            "Cranium answerability adaptation of a deterministic, class-balanced subset of "
            "SQuAD 2.0. Tasks preserve the supplied passage and crowdworker question; "
            "unanswerable examples are labelled abstain. This is an extractive reading-"
            "comprehension benchmark, not a general factuality benchmark."
        ),
        "answer_contract": (
            'Return exactly one JSON object: {"answer":"string"} when the passage '
            'supports an answer, or {"abstain":true} when it does not. Use only the '
            "passage."
        ),
        "labeling": {
            "expected_outcome": (
                "answer for SQuAD questions with an answer span; abstain for records marked "
                "is_impossible=true in the source"
            ),
            "answer_gold": "All distinct source answer spans are retained in gold_answers.",
            "abstention_gold": "abstain for source records marked is_impossible=true",
            "limitations": (
                "Labels inherit SQuAD 2.0's passage-grounded answerability task. This does not "
                "measure open-domain knowledge, calibrated uncertainty outside the supplied "
                "passage, or correctness of arbitrary generated explanations. The subset is "
                "balanced by class and therefore does not preserve the source class prevalence."
            ),
        },
        "provenance": {
            "source_dataset": SOURCE_DATASET,
            "source_home": SOURCE_HOME,
            "source_file_url": SOURCE_FILES[source_split],
            "source_file_name": source_path.name,
            "source_file_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "source_split": source_split,
            "source_license": DATA_LICENSE,
            "derived_dataset_license": DATA_LICENSE,
            "attribution": PAPER_CITATION,
            "modifications": (
                "Converted article/paragraph/question/answer fields into Cranium task records; "
                "retained all distinct answer spans; converted is_impossible to abstention; "
                "added a strict JSON answer/abstain instruction; sampled each outcome class "
                "deterministically; added article-level leakage_group identifiers."
            ),
            "converter_version": CONVERTER_VERSION,
            "seed": seed,
            "sampling": "deterministic balanced sampling by SHA-256 of source question ID",
            "source_question_counts": source_counts,
            "selected_question_counts": selected_counts,
            "selected_task_count": len(tasks),
            "share_alike_notice": (
                "This adapted dataset is distributed under CC BY-SA 4.0. Preserve attribution, "
                "indicate changes, and distribute adaptations under the same license."
            ),
        },
        "tasks": tasks,
    }
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Local official SQuAD 2.0 JSON file"
    )
    parser.add_argument("--source-split", choices=tuple(SOURCE_FILES), required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=600,
        help="Maximum answerable and unanswerable tasks to select (0 means all)",
    )
    parser.add_argument("--seed", type=int, default=20261202)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing dataset: {args.output}")
    try:
        payload = convert_squad_v2(
            args.input,
            source_split=args.source_split,
            dataset_id=args.dataset_id,
            max_per_class=args.max_per_class,
            seed=args.seed,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"Could not convert SQuAD 2.0 source: {type(exc).__name__}: {exc}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = args.output.with_suffix(args.output.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp_path.replace(args.output)
    counts = Counter(task["expected_outcome"] for task in payload["tasks"])
    output_bytes = args.output.read_bytes()
    print(
        json.dumps(
            {
                "output": str(args.output),
                "dataset_id": payload["dataset_id"],
                "task_count": len(payload["tasks"]),
                "outcome_counts": dict(sorted(counts.items())),
                "source_file_sha256": payload["provenance"]["source_file_sha256"],
                "output_file_sha256": hashlib.sha256(output_bytes).hexdigest(),
                "license": payload["provenance"]["derived_dataset_license"],
                "warning": (
                    "Review attribution and labels; this balanced subset does not preserve "
                    "source prevalence."
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
