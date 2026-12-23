from unittest.mock import MagicMock

import pytest

from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.schemas.retrieval import FusedResult


@pytest.fixture
def dependencies() -> tuple[MagicMock, MagicMock, MagicMock]:
    vector_store = MagicMock()
    bm25_retriever = MagicMock()
    fusion = MagicMock()

    fusion.fuse.return_value = []

    return vector_store, bm25_retriever, fusion


@pytest.fixture
def hybrid_retriever(
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> HybridRetriever:
    vector_store, bm25_retriever, fusion = dependencies

    return HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        fusion=fusion,
    )


def test_calls_both_retrievers(
    hybrid_retriever: HybridRetriever,
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    hybrid_retriever.search("income verification", top_k=5)

    vector_store, bm25_retriever, _ = dependencies

    vector_store.search.assert_called_once_with(
        query="income verification",
        top_k=5,
    )

    bm25_retriever.search.assert_called_once_with(
        query="income verification",
        top_k=5,
    )


def test_passes_results_to_fusion(
    hybrid_retriever: HybridRetriever,
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    hybrid_retriever.search("income verification", top_k=5)

    vector_store, bm25_retriever, fusion = dependencies

    fusion.fuse.assert_called_once_with(
        dense_results=vector_store.search.return_value,
        bm25_results=bm25_retriever.search.return_value,
        top_k=5,
    )


def test_returns_fusion_results(
    hybrid_retriever: HybridRetriever,
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    _, _, fusion = dependencies

    expected_results = [MagicMock(spec=FusedResult)]
    fusion.fuse.return_value = expected_results

    results = hybrid_retriever.search("income verification", top_k=5)

    assert results == expected_results


def test_uses_configured_default_top_k(
    hybrid_retriever: HybridRetriever,
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    hybrid_retriever.search("income verification")

    vector_store, bm25_retriever, fusion = dependencies

    vector_store.search.assert_called_once_with(
        query="income verification",
        top_k=20,
    )

    bm25_retriever.search.assert_called_once_with(
        query="income verification",
        top_k=20,
    )

    fusion.fuse.assert_called_once()
    assert fusion.fuse.call_args.kwargs["top_k"] == 20


@pytest.mark.parametrize("query", ["", " ", "\n", "\t"])
def test_rejects_empty_query(
    hybrid_retriever: HybridRetriever,
    query: str,
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        hybrid_retriever.search(query)

    for dependency in dependencies:
        dependency.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, 101])
def test_rejects_invalid_top_k(
    hybrid_retriever: HybridRetriever,
    top_k: int,
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    with pytest.raises(ValueError, match="top_k must be between"):
        hybrid_retriever.search("income", top_k=top_k)

    for dependency in dependencies:
        dependency.assert_not_called()


def test_handles_empty_retrieval_results(
    hybrid_retriever: HybridRetriever,
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    vector_store, bm25_retriever, fusion = dependencies

    vector_store.search.return_value = []
    bm25_retriever.search.return_value = []
    fusion.fuse.return_value = []

    results = hybrid_retriever.search("income")

    assert results == []
    fusion.fuse.assert_called_once()


def test_refresh_index_rebuilds_bm25_from_vector_store(
    hybrid_retriever: HybridRetriever,
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    vector_store, bm25_retriever, _ = dependencies
    chunks = [MagicMock(), MagicMock()]
    vector_store.get_all_chunks.return_value = chunks

    hybrid_retriever.refresh_index()

    vector_store.get_all_chunks.assert_called_once_with()
    bm25_retriever.build_index.assert_called_once_with(chunks)
    bm25_retriever.clear_index.assert_not_called()


def test_refresh_index_clears_bm25_when_collection_is_empty(
    hybrid_retriever: HybridRetriever,
    dependencies: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    vector_store, bm25_retriever, _ = dependencies
    vector_store.get_all_chunks.return_value = []

    hybrid_retriever.refresh_index()

    vector_store.get_all_chunks.assert_called_once_with()
    bm25_retriever.clear_index.assert_called_once_with()
    bm25_retriever.build_index.assert_not_called()
