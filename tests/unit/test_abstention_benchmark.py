from types import SimpleNamespace

import pytest

from rag_engine.evaluation.benchmark import evaluate_abstention
from rag_engine.schemas.evaluation import EvaluationDataset


def result(chunk_id: str, score: float) -> SimpleNamespace:
    return SimpleNamespace(chunk=SimpleNamespace(chunk_id=chunk_id), score=score)


DATASET = EvaluationDataset.model_validate(
    {
        "name": "test",
        "version": "1",
        "samples": [
            {"query": "q1", "relevance": {"a" * 64: 3, "b" * 64: 1}},
            {"query": "q2", "relevance": {"c" * 64: 2}},
        ],
    }
)

RESULTS = {
    "q1": [result("a" * 64, 5.0), result("b" * 64, -3.0)],
    "q2": [result("c" * 64, -7.0)],
    "off1": [result("x" * 64, -10.0)],
    "off2": [result("y" * 64, -5.0)],
    "off3": [],
}


def search(query: str) -> list[SimpleNamespace]:
    return RESULTS[query]


def test_reports_what_the_cutoff_keeps_and_rejects() -> None:
    report = evaluate_abstention(search, DATASET, ["off1", "off2", "off3"], min_score=-6.0)

    assert report.answerable_with_evidence_rate == 0.5
    assert report.relevant_chunks_kept_rate == pytest.approx(2 / 3)
    assert report.off_topic_rejected_rate == pytest.approx(2 / 3)
    assert report.lowest_relevant_score == -7.0
    assert report.highest_off_topic_score == -5.0


def test_without_a_cutoff_nothing_is_rejected() -> None:
    report = evaluate_abstention(search, DATASET, ["off1", "off2"], min_score=None)

    assert report.relevant_chunks_kept_rate == 1.0
    assert report.off_topic_rejected_rate == 0.0


def test_requires_off_topic_queries() -> None:
    with pytest.raises(ValueError):
        evaluate_abstention(search, DATASET, [], min_score=-6.0)
