import argparse
import json
from pathlib import Path

from rag_engine.core.config import get_settings
from rag_engine.evaluation.benchmark import evaluate_retrieval_strategies
from rag_engine.reranking.service import RerankingService
from rag_engine.retrieval.bm25 import BM25Retriever
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.pipeline import RetrievalPipeline
from rag_engine.schemas.evaluation import EvaluationDataset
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

    retrieval_pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranking_service=reranking_service,
    )

    retrievers = {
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

    print(f"\nFull report saved to: {args.output}")


if __name__ == "__main__":
    main()
