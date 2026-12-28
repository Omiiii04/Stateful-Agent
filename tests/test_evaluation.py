import json

import pytest

from scripts.evaluate_rag import load_labeled_dataset


def test_labeled_eval_dataset_contains_grounded_and_abstention_cases():
    rows = load_labeled_dataset(__import__("pathlib").Path("data/labeled_eval.jsonl"))
    assert len(rows) >= 8
    assert {row["label"] for row in rows} == {"grounded_answer", "abstain_without_evidence"}


def test_labeled_eval_rejects_duplicate_case_ids(tmp_path):
    path = tmp_path / "cases.jsonl"
    row = {
        "id": "DUP",
        "query": "question",
        "label": "grounded_answer",
        "reference_answer": "answer",
        "reference_contexts": ["context"],
    }
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_labeled_dataset(path)


def test_labeled_eval_requires_reference_context_for_grounded_answer(tmp_path):
    path = tmp_path / "cases.jsonl"
    row = {
        "id": "NOCTX",
        "query": "question",
        "label": "grounded_answer",
        "reference_answer": "answer",
        "reference_contexts": [],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reference contexts"):
        load_labeled_dataset(path)
