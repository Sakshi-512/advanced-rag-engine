from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

from rag_engine.evaluation.retrieval import (
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.evaluation import EvaluationDataset, RetrievalBenchmarkResult


class RetrievalResult(Protocol):
    """Describe the common structure of retrieval result objects."""

    chunk: Chunk


RetrievalFunction = Callable[[str], Sequence[RetrievalResult]]


def evaluate_retriever(
    retriever: RetrievalFunction,
    dataset: EvaluationDataset,
    ks: Sequence[int] = (5, 10),
) -> RetrievalBenchmarkResult:
    """Evaluate one retrieval function against manually judged relevance labels."""
    if not ks:
        raise ValueError("ks cannot be empty")

    if any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in ks):
        raise ValueError("Every k must be a positive integer")

    if len(ks) != len(set(ks)):
        raise ValueError("ks cannot contain duplicates")

    recall_scores: dict[int, list[float]] = {k: [] for k in ks}
    ndcg_scores: dict[int, list[float]] = {k: [] for k in ks}
    reciprocal_ranks: list[float] = []

    for sample in dataset.samples:
        results = retriever(sample.query)
        retrieved_chunk_ids = [result.chunk.chunk_id for result in results]

        relevant_chunk_ids = {chunk_id for chunk_id, score in sample.relevance.items() if score > 0}

        for k in ks:
            recall_scores[k].append(
                recall_at_k(
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    relevant_chunk_ids=relevant_chunk_ids,
                    k=k,
                )
            )

            ndcg_scores[k].append(
                ndcg_at_k(
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    relevance_scores=sample.relevance,
                    k=k,
                )
            )

        reciprocal_ranks.append(
            reciprocal_rank(
                retrieved_chunk_ids=retrieved_chunk_ids,
                relevant_chunk_ids=relevant_chunk_ids,
            )
        )

    query_count = len(dataset.samples)

    return RetrievalBenchmarkResult(
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        query_count=query_count,
        recall_at_k={k: sum(scores) / query_count for k, scores in recall_scores.items()},
        mean_reciprocal_rank=sum(reciprocal_ranks) / query_count,
        ndcg_at_k={k: sum(scores) / query_count for k, scores in ndcg_scores.items()},
    )


def evaluate_retrieval_strategies(
    retrievers: Mapping[str, RetrievalFunction],
    dataset: EvaluationDataset,
    ks: Sequence[int] = (5, 10),
) -> dict[str, RetrievalBenchmarkResult]:
    """Compare multiple retrieval strategies on the same evaluation dataset."""
    if not retrievers:
        raise ValueError("retrievers cannot be empty")

    if any(not name.strip() for name in retrievers):
        raise ValueError("retriever names cannot be empty")

    return {
        name: evaluate_retriever(
            retriever=retriever,
            dataset=dataset,
            ks=ks,
        )
        for name, retriever in retrievers.items()
    }
