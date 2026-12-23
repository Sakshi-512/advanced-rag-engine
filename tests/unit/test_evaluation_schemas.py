import pytest
from pydantic import ValidationError

from rag_engine.schemas.evaluation import EvaluationDataset, EvaluationSample

CHUNK_A = "a" * 64
CHUNK_B = "b" * 64


def test_evaluation_sample_accepts_valid_relevance_judgments():
    sample = EvaluationSample(
        query="What is a loan-to-value ratio?",
        relevance={
            CHUNK_A: 3,
            CHUNK_B: 1,
        },
    )

    assert sample.query == "What is a loan-to-value ratio?"
    assert sample.relevance[CHUNK_A] == 3
    assert sample.relevance[CHUNK_B] == 1


def test_evaluation_sample_normalizes_query_whitespace():
    sample = EvaluationSample(
        query="  What is RAG?  ",
        relevance={CHUNK_A: 3},
    )

    assert sample.query == "What is RAG?"


def test_evaluation_sample_rejects_empty_query():
    with pytest.raises(ValidationError):
        EvaluationSample(
            query="   ",
            relevance={CHUNK_A: 3},
        )


def test_evaluation_sample_rejects_empty_relevance():
    with pytest.raises(ValidationError):
        EvaluationSample(
            query="What is RAG?",
            relevance={},
        )


@pytest.mark.parametrize("score", [-1, 4])
def test_evaluation_sample_rejects_out_of_range_relevance(score):
    with pytest.raises(ValidationError):
        EvaluationSample(
            query="What is RAG?",
            relevance={CHUNK_A: score},
        )


def test_evaluation_sample_rejects_invalid_chunk_id():
    with pytest.raises(ValidationError, match="Invalid chunk ID"):
        EvaluationSample(
            query="What is RAG?",
            relevance={"not-a-valid-chunk-id": 3},
        )


def test_evaluation_dataset_accepts_valid_samples():
    sample = EvaluationSample(
        query="What is RAG?",
        relevance={CHUNK_A: 3},
    )

    dataset = EvaluationDataset(
        name="RAG retrieval benchmark",
        version="1.0",
        samples=[sample],
    )

    assert dataset.name == "RAG retrieval benchmark"
    assert dataset.version == "1.0"
    assert len(dataset.samples) == 1


def test_evaluation_dataset_rejects_empty_samples():
    with pytest.raises(ValidationError):
        EvaluationDataset(
            name="RAG retrieval benchmark",
            version="1.0",
            samples=[],
        )


def test_evaluation_dataset_rejects_empty_metadata():
    sample = EvaluationSample(
        query="What is RAG?",
        relevance={CHUNK_A: 3},
    )

    with pytest.raises(ValidationError):
        EvaluationDataset(
            name="   ",
            version="1.0",
            samples=[sample],
        )
