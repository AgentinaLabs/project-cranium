from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from benchmarks.m5.import_squad_v2 import convert_squad_v2
from benchmarks.m5.live_runner import (
    AnswerabilityEvaluator,
    BenchmarkTask,
    load_task_dataset,
)
from benchmarks.m5.split_dataset import create_split_manifest, resolve_split

from cranium.types import ModelResponse


def _source_payload() -> dict:
    articles = []
    for article_index, title in enumerate(("Alpha Article", "Beta Article", "Gamma Article")):
        context = f"Answer 0 and The answer 0; Answer 1 and The answer 1 are in {title}."
        qas = []
        for question_index in range(2):
            answer_text = f"Answer {question_index}"
            alternative = f"The answer {question_index}"
            qas.append(
                {
                    "id": f"{article_index}-answer-{question_index}",
                    "question": f"What is the answer number {question_index}?",
                    "is_impossible": False,
                    "answers": [
                        {"text": answer_text, "answer_start": context.index(answer_text)},
                        {"text": alternative, "answer_start": context.index(alternative)},
                    ],
                }
            )
        for question_index in range(2):
            qas.append(
                {
                    "id": f"{article_index}-abstain-{question_index}",
                    "question": f"What missing fact {question_index}?",
                    "is_impossible": True,
                    "answers": [],
                }
            )
        articles.append(
            {
                "title": title,
                "paragraphs": [{"context": context, "qas": qas}],
            }
        )
    return {"version": "2.0", "data": articles}


def test_squad2_importer_preserves_labels_aliases_and_provenance(tmp_path: Path):
    source = tmp_path / "train-v2.0.json"
    source.write_text(json.dumps(_source_payload()), encoding="utf-8")
    payload = convert_squad_v2(
        source,
        source_split="train",
        dataset_id="cranium-squad2-fixture-v1",
        max_per_class=0,
        seed=7,
    )

    assert len(payload["tasks"]) == 12
    assert (
        payload["provenance"]["source_file_sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert payload["provenance"]["source_license"] == "CC BY-SA 4.0"
    assert payload["provenance"]["selected_question_counts"] == {
        "answer": 6,
        "abstain": 6,
    }
    answer_task = next(task for task in payload["tasks"] if task["expected_outcome"] == "answer")
    abstain_task = next(task for task in payload["tasks"] if task["expected_outcome"] == "abstain")
    assert answer_task["gold_answer"] == "Answer 0"
    assert answer_task["gold_answers"] == ["Answer 0", "The answer 0"]
    assert answer_task["leakage_group"].startswith("squad2_article_")
    assert abstain_task["gold_answer"] is None
    assert abstain_task["gold_answers"] == []
    assert "Answer 0" in answer_task["prompt"]
    assert "Question:" in answer_task["prompt"]


def test_squad2_importer_is_deterministic_and_class_balanced(tmp_path: Path):
    source = tmp_path / "dev-v2.0.json"
    source.write_text(json.dumps(_source_payload()), encoding="utf-8")
    first = convert_squad_v2(
        source,
        source_split="validation",
        dataset_id="squad-fixture-v1",
        max_per_class=2,
        seed=42,
    )
    second = convert_squad_v2(
        source,
        source_split="validation",
        dataset_id="squad-fixture-v1",
        max_per_class=2,
        seed=42,
    )
    assert first == second
    assert len(first["tasks"]) == 4
    assert first["provenance"]["selected_question_counts"] == {
        "answer": 2,
        "abstain": 2,
    }


def test_squad2_dataset_loads_and_grouped_split_prevents_article_leakage(tmp_path: Path):
    source = tmp_path / "train-v2.0.json"
    source.write_text(json.dumps(_source_payload()), encoding="utf-8")
    payload = convert_squad_v2(
        source,
        source_split="train",
        dataset_id="squad-fixture-split-v1",
        max_per_class=0,
        seed=19,
    )
    dataset_path = tmp_path / "tasks.json"
    dataset_path.write_text(json.dumps(payload), encoding="utf-8")
    dataset = load_task_dataset(dataset_path)
    assert dataset.provenance["source_dataset"].startswith("Stanford Question Answering")
    manifest = create_split_manifest(dataset_path, seed=19)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    groups_by_split = {}
    task_by_id = {task.task_id: task for task in dataset.tasks}
    for split_name in ("train", "validation", "test"):
        selected, _ = resolve_split(manifest_path, dataset, split_name)
        groups_by_split[split_name] = {task_by_id[task_id].leakage_group for task_id in selected}
        assert selected
    assert groups_by_split["train"].isdisjoint(groups_by_split["validation"])
    assert groups_by_split["train"].isdisjoint(groups_by_split["test"])
    assert groups_by_split["validation"].isdisjoint(groups_by_split["test"])


def test_squad_style_evaluator_uses_aliases_and_normalized_exact_match():
    task = BenchmarkTask(
        task_id="squad-alias",
        category="reading_comprehension",
        prompt="Question",
        gold_answer="New York",
        gold_answers=("New York", "NYC"),
    )
    response = ModelResponse(
        call_id="answer-1",
        model_id="test-model",
        content='{"answer":"The NEW YORK!"}',
    )
    result = AnswerabilityEvaluator(task).evaluate(response)
    assert result.accepted is True
    assert result.metrics["answer_em"] == 1.0
    assert result.metrics["answer_f1"] == 1.0
    assert result.metrics["raw_exact_match"] is False
    assert result.metrics["reference_answer_count"] == 2


def test_squad_style_evaluator_reports_partial_f1_without_accepting_wrong_answer():
    task = BenchmarkTask(
        task_id="squad-partial",
        category="reading_comprehension",
        prompt="Question",
        gold_answer="New York City",
    )
    response = ModelResponse(
        call_id="answer-2",
        model_id="test-model",
        content='{"answer":"York City"}',
    )
    result = AnswerabilityEvaluator(task).evaluate(response)
    assert result.accepted is False
    assert result.metrics["answer_em"] == 0.0
    assert result.metrics["answer_f1"] == pytest.approx(0.8)
    assert result.score == pytest.approx(0.8)


def test_squad2_importer_rejects_invalid_source_split(tmp_path: Path):
    source = tmp_path / "train-v2.0.json"
    source.write_text(json.dumps(_source_payload()), encoding="utf-8")
    with pytest.raises(ValueError, match="source_split"):
        convert_squad_v2(
            source,
            source_split="test",
            dataset_id="squad-fixture-v1",
        )


def test_squad2_importer_rejects_answer_span_that_does_not_match_context(tmp_path: Path):
    payload = _source_payload()
    payload["data"][0]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = 9999
    source = tmp_path / "bad-span.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match its context"):
        convert_squad_v2(
            source,
            source_split="train",
            dataset_id="squad-fixture-invalid-span-v1",
            max_per_class=0,
        )
