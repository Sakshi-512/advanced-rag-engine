from collections.abc import Collection, Mapping, Sequence
from math import log2


def _validate_k(k: int) -> None:
    """Ensure the requested ranking cutoff is a positive integer."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")


def _validate_ranking(retrieved_chunk_ids: Sequence[str]) -> None:
    """Ensure a ranking contains no duplicate chunk identifiers."""
    if len(retrieved_chunk_ids) != len(set(retrieved_chunk_ids)):
        raise ValueError("retrieved_chunk_ids cannot contain duplicates")


def recall_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Collection[str],
    k: int,
) -> float:
    """Calculate the fraction of relevant chunks found in the top K results."""
    _validate_k(k)
    _validate_ranking(retrieved_chunk_ids)

    relevant_ids = set(relevant_chunk_ids)

    if not relevant_ids:
        raise ValueError("relevant_chunk_ids cannot be empty")

    retrieved_ids = set(retrieved_chunk_ids[:k])

    return len(retrieved_ids & relevant_ids) / len(relevant_ids)


def reciprocal_rank(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Collection[str],
) -> float:
    """Calculate the reciprocal rank of the first relevant result."""
    _validate_ranking(retrieved_chunk_ids)

    relevant_ids = set(relevant_chunk_ids)

    for rank, chunk_id in enumerate(retrieved_chunk_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    retrieved_rankings: Sequence[Sequence[str]],
    relevant_chunk_ids: Sequence[Collection[str]],
) -> float:
    """Calculate the mean reciprocal rank across multiple queries."""
    if not retrieved_rankings:
        raise ValueError("retrieved_rankings cannot be empty")

    if len(retrieved_rankings) != len(relevant_chunk_ids):
        raise ValueError("Each ranking must have corresponding relevance judgments")

    reciprocal_ranks = [
        reciprocal_rank(ranking, relevant_ids)
        for ranking, relevant_ids in zip(retrieved_rankings, relevant_chunk_ids, strict=True)
    ]

    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevance_scores: Mapping[str, int],
    k: int,
) -> float:
    """Calculate normalized discounted cumulative gain at K."""
    _validate_k(k)
    _validate_ranking(retrieved_chunk_ids)

    if not relevance_scores:
        raise ValueError("relevance_scores cannot be empty")

    if any(
        isinstance(score, bool) or not isinstance(score, int) or score < 0
        for score in relevance_scores.values()
    ):
        raise ValueError("relevance scores must be non-negative integers")

    def calculate_dcg(scores: Sequence[int]) -> float:
        """Calculate discounted cumulative gain."""
        return sum(
            ((2**score - 1) / log2(rank + 1) for rank, score in enumerate(scores, start=1)),
            start=0.0,
        )

    retrieved_scores = [relevance_scores.get(chunk_id, 0) for chunk_id in retrieved_chunk_ids[:k]]

    ideal_scores = sorted(relevance_scores.values(), reverse=True)[:k]

    ideal_dcg = calculate_dcg(ideal_scores)

    if ideal_dcg == 0.0:
        return 0.0

    actual_dcg = calculate_dcg(retrieved_scores)

    return actual_dcg / ideal_dcg
