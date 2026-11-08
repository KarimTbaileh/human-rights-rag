import os
from sentence_transformers import CrossEncoder
from hybrid_retriever import setup_hybrid_retriever, CustomHybridRetriever

def setup_neural_reranker(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    """
    Initializes a local Cross-Encoder model for neural reranking.
    """
    print(f"Loading local Cross-Encoder reranker model: {model_name}...")
    reranker_model = CrossEncoder(model_name)
    return reranker_model

class RAGPipelineWithRerank:
    """
    Combines Hybrid Retrieval with Neural Reranking for high-precision document selection.
    """
    def __init__(self, hybrid_retriever, reranker):
        self.retriever = hybrid_retriever
        self.reranker = reranker
        
    def retrieve_and_rerank(self, query: str, initial_k: int = 15, final_k: int = 3):
        print(f"\n[1] Fetching top {initial_k} candidates using Hybrid Retriever...")
        # Get broader candidate pool from hybrid retriever
        candidate_docs = self.retriever.invoke(query, k=initial_k)
        
        if not candidate_docs:
            return []
            
        print(f"[2] Reranking candidates using Cross-Encoder...")
        # Prepare pairs of [query, document_text] for the cross-encoder
        pairs = [[query, doc.page_content] for doc in candidate_docs]
        
        # Predict relevance scores
        scores = self.reranker.predict(pairs)
        
        # Attach scores to documents and sort descending
        scored_docs = list(zip(candidate_docs, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Extract top final_k documents
        top_docs = [doc for doc, score in scored_docs[:final_k]]
        
        return top_docs, scored_docs

if __name__ == "__main__":
    # 1. Setup Hybrid Retriever components
    bm25, vector_retriever = setup_hybrid_retriever()
    hybrid_retriever = CustomHybridRetriever(bm25, vector_retriever)
    
    # 2. Setup Reranker
    reranker = setup_neural_reranker()
    
    # 3. Initialize Pipeline
    pipeline = RAGPipelineWithRerank(hybrid_retriever, reranker)
    
    # 4. Test Query
    test_query = "Article 26 right to education and non-discrimination"
    
    print(f"\n--- Testing Reranked Retrieval for Query: '{test_query}' ---")
    top_docs, all_scored = pipeline.retrieve_and_rerank(test_query, initial_k=10, final_k=3)
    
    print(f"\nTop {len(top_docs)} Reranked Documents:")
    for i, doc in enumerate(top_docs):
        print(f"\n[Rank {i+1}]")
        print(f"Title: {doc.metadata.get('document_title')}")
        print(f"Chunk ID: {doc.metadata.get('chunk_id')}")
        print(f"Snippet: {doc.page_content[:200]}...")