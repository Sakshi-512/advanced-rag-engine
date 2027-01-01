from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

from rag_engine.evaluation.retrieval import (
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.evaluation import (
    AbstentionBenchmarkResult,
    EvaluationDataset,
    RetrievalBenchmarkResult,
)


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


class ScoredResult(RetrievalResult, Protocol):
    """A retrieval result with a relevance score, such as a reranked chunk."""

    score: float


ScoredRetrievalFunction = Callable[[str], Sequence[ScoredResult]]


def evaluate_abstention(
    unfiltered_retriever: ScoredRetrievalFunction,
    dataset: EvaluationDataset,
    off_topic_queries: Sequence[str],
    min_score: float | None,
) -> AbstentionBenchmarkResult:
    """Measure what a minimum relevance score keeps and rejects.

    unfiltered_retriever must return scored results without applying min_score, so the
    margins on both sides of the cutoff can be reported.
    """
    if not off_topic_queries:
        raise ValueError("off_topic_queries cannot be empty")

    def kept(score: float) -> bool:
        return min_score is None or score >= min_score

    answered = 0
    relevant_total = 0
    relevant_kept = 0
    relevant_scores: list[float] = []

    for sample in dataset.samples:
        scores = {
            result.chunk.chunk_id: result.score for result in unfiltered_retriever(sample.query)
        }

        if any(kept(score) for score in scores.values()):
            answered += 1

        for chunk_id, grade in sample.relevance.items():
            if grade <= 0:
                continue

            relevant_total += 1

            # A relevant chunk outside the results was lost before the cutoff applied.
            if chunk_id in scores:
                relevant_scores.append(scores[chunk_id])
                relevant_kept += kept(scores[chunk_id])

    top_off_topic_scores = [
        max((result.score for result in unfiltered_retriever(query)), default=None)
        for query in off_topic_queries
    ]
    rejected = sum(score is None or not kept(score) for score in top_off_topic_scores)
    present = [score for score in top_off_topic_scores if score is not None]

    return AbstentionBenchmarkResult(
        min_score=min_score,
        answerable_query_count=len(dataset.samples),
        answerable_with_evidence_rate=answered / len(dataset.samples),
        relevant_chunks_kept_rate=relevant_kept / relevant_total if relevant_total else 1.0,
        off_topic_query_count=len(off_topic_queries),
        off_topic_rejected_rate=rejected / len(off_topic_queries),
        lowest_relevant_score=min(relevant_scores, default=None),
        highest_off_topic_score=max(present, default=None),
    )
