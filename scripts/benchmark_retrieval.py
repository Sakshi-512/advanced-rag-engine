import argparse
import json
from pathlib import Path

from rag_engine.core.config import get_settings
from rag_engine.evaluation.benchmark import (
    RetrievalFunction,
    evaluate_abstention,
    evaluate_retrieval_strategies,
)
from rag_engine.reranking.service import RerankingService
from rag_engine.retrieval.bm25 import BM25Retriever
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.pipeline import RetrievalPipeline
from rag_engine.schemas.evaluation import AbstentionDataset, EvaluationDataset
from rag_engine.vectorstore.store import VectorStore


def main() -> None:
    """Run and save a comparison of the four retrieval strategies."""
    parser = argparse.ArgumentParser(
        description="Benchmark dense, BM25, hybrid, and reranked retrieval."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/retrieval_dataset.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/benchmark_results.json"),
    )
    parser.add_argument(
        "--abstention-dataset",
        type=Path,
        default=Path("data/evaluation/abstention_dataset.json"),
        help="Questions the documents cannot answer, used to check the relevance cutoff.",
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[5, 10],
    )
    args = parser.parse_args()

    if not args.dataset.is_file():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {args.dataset}. "
            "Create the manually judged dataset before benchmarking."
        )

    dataset = EvaluationDataset.model_validate_json(args.dataset.read_text(encoding="utf-8"))

    settings = get_settings()
    vector_store = VectorStore()

    if not vector_store.get_all_chunks():
        raise RuntimeError("The ChromaDB collection is empty. Ingest documents first.")

    bm25_retriever = BM25Retriever()

    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
    )
    hybrid_retriever.refresh_index()

    reranking_service = RerankingService()

    # The cutoff is left off here, so the reranker is measured on its own and the
    # abstention check below can report scores on both sides of the cutoff.
    retrieval_pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranking_service=reranking_service,
        min_score=None,
    )

    retrievers: dict[str, RetrievalFunction] = {
        "dense": lambda query: vector_store.search(
            query=query,
            top_k=settings.retrieval_top_k,
        ),
        "bm25": lambda query: bm25_retriever.search(
            query=query,
            top_k=settings.retrieval_top_k,
        ),
        "hybrid": lambda query: hybrid_retriever.search(
            query=query,
            top_k=settings.retrieval_top_k,
        ),
        "reranked": lambda query: retrieval_pipeline.search(
            query=query,
            top_k=max(args.ks),
        ),
    }

    results = evaluate_retrieval_strategies(
        retrievers=retrievers,
        dataset=dataset,
        ks=args.ks,
    )

    report = {name: result.model_dump(mode="json") for name, result in results.items()}

    abstention = None

    if args.abstention_dataset.is_file():
        abstention_dataset = AbstentionDataset.model_validate_json(
            args.abstention_dataset.read_text(encoding="utf-8")
        )
        abstention = evaluate_abstention(
            unfiltered_retriever=lambda query: retrieval_pipeline.search(
                query=query, top_k=settings.rerank_top_k
            ),
            dataset=dataset,
            off_topic_queries=abstention_dataset.off_topic,
            min_score=settings.rerank_min_score,
        )
        report["abstention"] = abstention.model_dump(mode="json")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nDataset: {dataset.name} v{dataset.version}")
    print(f"Queries evaluated: {len(dataset.samples)}")
    print("\nRetrieval benchmark results:")

    for name, result in results.items():
        print(f"\n{name.upper()}")
        print(f"  MRR: {result.mean_reciprocal_rank:.4f}")

        for k in args.ks:
            print(f"  Recall@{k}: {result.recall_at_k[k]:.4f}")
            print(f"  nDCG@{k}:    {result.ndcg_at_k[k]:.4f}")

    if abstention is not None:
        print(f"\nRELEVANCE CUTOFF (RAG_RERANK_MIN_SCORE={abstention.min_score})")
        print(f"  Answerable queries with evidence: {abstention.answerable_with_evidence_rate:.4f}")
        print(f"  Relevant chunks kept:             {abstention.relevant_chunks_kept_rate:.4f}")
        print(f"  Off-topic queries rejected:       {abstention.off_topic_rejected_rate:.4f}")
        print(f"  Lowest relevant chunk score:      {abstention.lowest_relevant_score}")
        print(f"  Highest off-topic score:          {abstention.highest_off_topic_score}")

    print(f"\nFull report saved to: {args.output}")


if __name__ == "__main__":
    main()
