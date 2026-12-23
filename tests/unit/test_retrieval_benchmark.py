from types import SimpleNamespace

import pytest

from rag_engine.evaluation.benchmark import (
    evaluate_retrieval_strategies,
    evaluate_retriever,
)
from rag_engine.schemas.evaluation import EvaluationDataset, EvaluationSample

CHUNK_A = "a" * 64
CHUNK_B = "b" * 64
CHUNK_C = "c" * 64
CHUNK_D = "d" * 64


def make_result(chunk_id: str) -> SimpleNamespace:
    """Create a lightweight object with the same shape as a retrieval result."""
    return SimpleNamespace(chunk=SimpleNamespace(chunk_id=chunk_id))


@pytest.fixture
def dataset():
    return EvaluationDataset(
        name="Test retrieval benchmark",
        version="1.0",
        samples=[
            EvaluationSample(
                query="What is RAG?",
                relevance={
                    CHUNK_A: 3,
                    CHUNK_B: 1,
                },
            ),
            EvaluationSample(
                query="What is hybrid retrieval?",
                relevance={CHUNK_C: 2},
            ),
        ],
    )


def test_evaluate_retriever_calculates_aggregated_metrics(dataset):
    retrieval_results = {
        "What is RAG?": [
            make_result(CHUNK_D),
            make_result(CHUNK_A),
            make_result(CHUNK_B),
        ],
        "What is hybrid retrieval?": [make_result(CHUNK_C)],
    }

    def retriever(query: str):
        return retrieval_results[query]

    result = evaluate_retriever(
        retriever=retriever,
        dataset=dataset,
        ks=(1, 2),
    )

    assert result.dataset_name == "Test retrieval benchmark"
    assert result.dataset_version == "1.0"
    assert result.query_count == 2
    assert result.recall_at_k[1] == pytest.approx(0.5)
    assert result.recall_at_k[2] == pytest.approx(0.75)
    assert result.mean_reciprocal_rank == pytest.approx(0.75)
    assert result.ndcg_at_k[1] == pytest.approx(0.5)
    assert 0.0 < result.ndcg_at_k[2] < 1.0


def test_evaluate_retriever_calls_retriever_once_per_sample(dataset):
    calls = []

    def retriever(query: str):
        calls.append(query)
        return [make_result(CHUNK_A)]

    evaluate_retriever(
        retriever=retriever,
        dataset=dataset,
        ks=(1, 3),
    )

    assert calls == [
        "What is RAG?",
        "What is hybrid retrieval?",
    ]


def test_evaluate_retriever_rejects_empty_cutoffs(dataset):
    with pytest.raises(ValueError, match="ks cannot be empty"):
        evaluate_retriever(
            retriever=lambda query: [],
            dataset=dataset,
            ks=(),
        )


def test_evaluate_retriever_rejects_non_positive_cutoffs(dataset):
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_retriever(
            retriever=lambda query: [],
            dataset=dataset,
            ks=(0,),
        )


def test_evaluate_retriever_rejects_duplicate_cutoffs(dataset):
    with pytest.raises(ValueError, match="cannot contain duplicates"):
        evaluate_retriever(
            retriever=lambda query: [],
            dataset=dataset,
            ks=(1, 1),
        )


def test_evaluate_retriever_rejects_duplicate_retrieved_chunks(dataset):
    def retriever(query: str):
        return [
            make_result(CHUNK_A),
            make_result(CHUNK_A),
        ]

    with pytest.raises(ValueError, match="cannot contain duplicates"):
        evaluate_retriever(
            retriever=retriever,
            dataset=dataset,
            ks=(2,),
        )


def test_evaluate_retrieval_strategies_compares_multiple_retrievers(dataset):
    retrievers = {
        "dense": lambda query: [make_result(CHUNK_A)],
        "bm25": lambda query: [make_result(CHUNK_D)],
    }

    results = evaluate_retrieval_strategies(
        retrievers=retrievers,
        dataset=dataset,
        ks=(1, 2),
    )

    assert set(results) == {"dense", "bm25"}
    assert results["dense"].query_count == 2
    assert results["bm25"].query_count == 2
    assert results["dense"].mean_reciprocal_rank == pytest.approx(0.5)
    assert results["bm25"].mean_reciprocal_rank == pytest.approx(0.0)


def test_evaluate_retrieval_strategies_rejects_empty_retrievers(dataset):
    with pytest.raises(ValueError, match="retrievers cannot be empty"):
        evaluate_retrieval_strategies(
            retrievers={},
            dataset=dataset,
        )


def test_evaluate_retrieval_strategies_rejects_empty_names(dataset):
    with pytest.raises(ValueError, match="names cannot be empty"):
        evaluate_retrieval_strategies(
            retrievers={" ": lambda query: []},
            dataset=dataset,
        )
