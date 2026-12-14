"""Hybrid retrieval: dense (Chroma + MiniLM) and BM25 rankings fused with Reciprocal Rank Fusion.

The other methods (similarity, bm25, mmr, threshold) are kept for the Task 1 experiments.
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.core.rag_config import DEFAULT_SETTINGS, RRF_K, RAGSettings

RETRIEVAL_METHODS = ("hybrid", "similarity", "bm25", "mmr", "threshold")
RETRIEVAL_LABELS = {"hybrid": "Hybrid (BM25 + Dense)", "similarity": "Dense similarity", "bm25": "BM25",
                    "mmr": "Dense MMR", "threshold": "Dense similarity threshold"}


def tokenize(text: str) -> list[str]:
    """BM25 tokenizer: lower-cased runs of word characters."""
    return re.findall(r'\w+', text.lower())


def chunk_key(doc: Document) -> tuple[Hashable, Hashable, str]:
    """Identity of a chunk across retrievers (same URL, chunk ID and text = same passage)."""
    return (doc.metadata.get('source_url', ''), doc.metadata.get('chunk_id', ''), doc.page_content)


def reciprocal_rank_fusion(rankings: Iterable[Sequence[Document]], k: int, rrf_k: int = RRF_K) -> list[Document]:
    """Fuse ranked lists: score(d) = sum over rankings of 1 / (rrf_k + rank). Returns the top k.

    A chunk repeated inside one ranking counts only once (at its best rank). Ties keep the
    order in which chunks were first seen (dense ranking first), because sorted() is stable.
    """
    scores: dict[tuple, float] = defaultdict(float)
    documents: dict[tuple, Document] = {}
    for ranking in rankings:
        seen = set()
        for rank, doc in enumerate(ranking, 1):
            key = chunk_key(doc)
            if key in seen:
                continue
            seen.add(key)
            documents[key] = doc
            scores[key] += 1 / (rrf_k + rank)
    return [documents[key] for key in sorted(scores, key=scores.get, reverse=True)[:k]]


def setup_hybrid_retriever(persist_directory: str = DEFAULT_SETTINGS.persist_directory,
                           embedding_model: str = DEFAULT_SETTINGS.embedding_model,
                           k: int = DEFAULT_SETTINGS.top_k):
    """Open the persisted Chroma index (read-only) and build BM25 over the same chunks.

    Returns (bm25_retriever, vector_retriever), the arguments of CustomHybridRetriever.
    Raises RuntimeError when the index is empty.
    """
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    store = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    data = store.get(include=['documents', 'metadatas'])
    if not data['ids']:
        raise RuntimeError(f'Empty Chroma database at {persist_directory}. Run python vector_store.py first.')
    chunks = [Document(page_content=t, metadata=m or {})
              for t, m in zip(data['documents'], data['metadatas'], strict=True) if t]
    bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
    bm25.k = k
    return bm25, store.as_retriever(search_kwargs={'k': k})


class CustomHybridRetriever:
    """Dispatches a query to one of RETRIEVAL_METHODS over a shared Chroma store and BM25 index."""

    def __init__(self, bm25: BM25Retriever, vector_retriever):
        self.bm25 = bm25
        self.vector = vector_retriever
        self.store = vector_retriever.vectorstore

    def keyword_search(self, query: str, k: int) -> list[Document]:
        # Use the same indexed chunks and tokenization as BM25Retriever.
        return self.bm25.vectorizer.get_top_n(tokenize(query), self.bm25.docs, n=k)

    def invoke(self, query: str, k: int = 3, method: str = 'hybrid', threshold: float = 0.5,
               lambda_mult: float = 0.5, fetch_k: int = 30) -> list[Document]:
        """Return up to k passages. For 'hybrid', each retriever contributes max(k, fetch_k) candidates."""
        if k < 1:
            raise ValueError('k must be positive')
        if method == 'similarity':
            return self.store.similarity_search(query, k=k)
        if method == 'mmr':
            return self.store.max_marginal_relevance_search(
                query, k=k, fetch_k=max(k, fetch_k), lambda_mult=lambda_mult)
        if method == 'threshold':
            return self.store.as_retriever(
                search_type='similarity_score_threshold',
                search_kwargs={'k': k, 'score_threshold': threshold}).invoke(query)
        if method == 'bm25':
            return self.keyword_search(query, k)
        if method != 'hybrid':
            raise ValueError(f'Unknown retrieval method: {method}. Choose from {RETRIEVAL_METHODS}')
        depth = max(k, fetch_k)
        return reciprocal_rank_fusion(
            [self.store.similarity_search(query, k=depth), self.keyword_search(query, depth)], k)


def load_hybrid_retriever(settings: RAGSettings = DEFAULT_SETTINGS) -> CustomHybridRetriever:
    """Build the application's hybrid retriever from settings (loads MiniLM and opens Chroma)."""
    return CustomHybridRetriever(*setup_hybrid_retriever(settings.persist_directory, settings.embedding_model,
                                                         settings.top_k))
