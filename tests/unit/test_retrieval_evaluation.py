import pytest

from rag_engine.evaluation.retrieval import (
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_returns_fraction_of_relevant_chunks():
    retrieved = ["D", "B", "A", "E"]
    relevant = {"A", "B", "C"}

    result = recall_at_k(retrieved, relevant, k=3)

    assert result == pytest.approx(2 / 3)


def test_recall_at_k_returns_one_when_all_relevant_chunks_are_found():
    retrieved = ["A", "B", "C"]
    relevant = {"A", "B"}

    result = recall_at_k(retrieved, relevant, k=2)

    assert result == 1.0


def test_recall_at_k_returns_zero_when_no_relevant_chunks_are_found():
    retrieved = ["D", "E", "F"]
    relevant = {"A", "B"}

    result = recall_at_k(retrieved, relevant, k=3)

    assert result == 0.0


def test_recall_at_k_rejects_empty_relevance_judgments():
    with pytest.raises(ValueError, match="cannot be empty"):
        recall_at_k(["A", "B"], set(), k=2)


def test_recall_at_k_rejects_non_positive_k():
    with pytest.raises(ValueError, match="positive integer"):
        recall_at_k(["A"], {"A"}, k=0)


def test_recall_at_k_rejects_duplicate_retrieved_ids():
    with pytest.raises(ValueError, match="cannot contain duplicates"):
        recall_at_k(["A", "A"], {"A"}, k=2)


def test_reciprocal_rank_returns_first_relevant_position():
    retrieved = ["D", "B", "A"]
    relevant = {"A", "B"}

    result = reciprocal_rank(retrieved, relevant)

    assert result == 0.5


def test_reciprocal_rank_returns_zero_when_no_relevant_result_exists():
    retrieved = ["D", "E", "F"]
    relevant = {"A", "B"}

    result = reciprocal_rank(retrieved, relevant)

    assert result == 0.0


def test_mean_reciprocal_rank_calculates_average_across_queries():
    rankings = [
        ["A", "B", "C"],
        ["D", "B", "A"],
        ["D", "E", "F"],
    ]

    relevance_judgments = [
        {"A"},
        {"A", "B"},
        {"C"},
    ]

    result = mean_reciprocal_rank(rankings, relevance_judgments)

    expected = (1.0 + 0.5 + 0.0) / 3

    assert result == pytest.approx(expected)


def test_mean_reciprocal_rank_rejects_empty_rankings():
    with pytest.raises(ValueError, match="cannot be empty"):
        mean_reciprocal_rank([], [])


def test_mean_reciprocal_rank_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="corresponding relevance judgments"):
        mean_reciprocal_rank([["A"], ["B"]], [{"A"}])


def test_ndcg_at_k_returns_one_for_ideal_ranking():
    retrieved = ["A", "B", "C"]
    relevance = {"A": 3, "B": 2, "C": 1, "D": 0}

    result = ndcg_at_k(retrieved, relevance, k=3)

    assert result == pytest.approx(1.0)


def test_ndcg_at_k_penalizes_poor_ranking():
    ideal_ranking = ["A", "B", "C"]
    poor_ranking = ["D", "B", "A"]

    relevance = {"A": 3, "B": 2, "C": 1, "D": 0}

    ideal_result = ndcg_at_k(ideal_ranking, relevance, k=3)
    poor_result = ndcg_at_k(poor_ranking, relevance, k=3)

    assert ideal_result == pytest.approx(1.0)
    assert 0.0 < poor_result < ideal_result


def test_ndcg_at_k_returns_zero_when_all_relevance_scores_are_zero():
    retrieved = ["A", "B"]
    relevance = {"A": 0, "B": 0}

    result = ndcg_at_k(retrieved, relevance, k=2)

    assert result == 0.0


def test_ndcg_at_k_rejects_empty_relevance_judgments():
    with pytest.raises(ValueError, match="cannot be empty"):
        ndcg_at_k(["A"], {}, k=1)


def test_ndcg_at_k_rejects_negative_relevance_scores():
    with pytest.raises(ValueError, match="non-negative integers"):
        ndcg_at_k(["A"], {"A": -1}, k=1)


def test_ndcg_at_k_rejects_duplicate_retrieved_ids():
    with pytest.raises(ValueError, match="cannot contain duplicates"):
        ndcg_at_k(["A", "A"], {"A": 3}, k=2)
