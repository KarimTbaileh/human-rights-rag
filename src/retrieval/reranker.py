"""Optional cross-encoder reranking (evaluated in Task 1; disabled in the application, rerank=False)."""
from __future__ import annotations

import logging

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from src.retrieval.hybrid_retriever import CustomHybridRetriever, load_hybrid_retriever

logger = logging.getLogger(__name__)


def setup_neural_reranker(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> CrossEncoder:
    """Load a local Cross-Encoder model for neural reranking."""
    logger.info("Loading local Cross-Encoder reranker model: %s", model_name)
    return CrossEncoder(model_name)


class RAGPipelineWithRerank:
    """Combines Hybrid Retrieval with Neural Reranking for high-precision document selection."""

    def __init__(self, hybrid_retriever: CustomHybridRetriever, reranker: CrossEncoder):
        self.retriever = hybrid_retriever
        self.reranker = reranker

    def retrieve_and_rerank(self, query: str, initial_k: int = 15,
                            final_k: int = 3) -> tuple[list[Document], list[tuple[Document, float]]]:
        """Return (top final_k documents, all candidates with scores sorted by descending score)."""
        logger.info("Fetching top %d candidates using Hybrid Retriever...", initial_k)
        candidate_docs = self.retriever.invoke(query, k=initial_k)
        if not candidate_docs:
            return [], []

        logger.info("Reranking candidates using Cross-Encoder...")
        scores = self.reranker.predict([[query, doc.page_content] for doc in candidate_docs])
        scored_docs = sorted(zip(candidate_docs, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [doc for doc, _ in scored_docs[:final_k]], scored_docs


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s")  # third-party loggers stay at WARNING
    logger.setLevel(logging.INFO)
    pipeline = RAGPipelineWithRerank(load_hybrid_retriever(), setup_neural_reranker())

    test_query = "Article 26 right to education and non-discrimination"
    print(f"\n--- Testing Reranked Retrieval for Query: '{test_query}' ---")
    top_docs, all_scored = pipeline.retrieve_and_rerank(test_query, initial_k=10, final_k=3)

    print(f"\nTop {len(top_docs)} Reranked Documents:")
    for i, doc in enumerate(top_docs):
        print(f"\n[Rank {i+1}]")
        print(f"Title: {doc.metadata.get('document_title')}")
        print(f"Chunk ID: {doc.metadata.get('chunk_id')}")
        print(f"Snippet: {doc.page_content[:200]}...")
