import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

from chunk_documents import chunk_human_rights_documents
from clean_and_enrich import process_cleaning_pipeline

def setup_hybrid_retriever(persist_directory: str = "./chroma_db", csv_file: str = "human_rights_links-2.csv"):
    """
    Sets up individual retrievers for BM25 (keyword-based) and Chroma (semantic-based).
    """
    print("Loading local embeddings and ChromaDB vector store...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    
    # 1. Semantic Retriever
    vector_store_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 10}
    )
    
    print("Preparing documents for BM25 keyword retriever...")
    cleaned_docs = process_cleaning_pipeline(csv_file)
    chunks = chunk_human_rights_documents(cleaned_docs, chunk_size=1000, chunk_overlap=200)
    
    # 2. Keyword Retriever (BM25)
    print("Initializing BM25Retriever...")
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 10
    
    return bm25_retriever, vector_store_retriever

class CustomHybridRetriever:
    """
    Custom Hybrid Retriever combining BM25 and Vector Search seamlessly without version conflicts.
    """
    def __init__(self, bm25, vector_retriever):
        self.bm25 = bm25
        self.vector = vector_retriever
        
    def invoke(self, query: str, k: int = 3):
        # Get results from both retrievers
        bm25_results = self.bm25.invoke(query)
        vector_results = self.vector.invoke(query)
        
        # Merge results uniquely based on chunk_id to avoid duplicates
        seen = set()
        combined = []
        
        # Interleave or prioritize semantic then keyword
        for doc in vector_results + bm25_results:
            cid = doc.metadata.get("chunk_id", doc.page_content[:50])
            if cid not in seen:
                seen.add(cid)
                combined.append(doc)
                
        return combined[:k]

if __name__ == "__main__":
    # 1. Initialize retrievers
    bm25, vector_retriever = setup_hybrid_retriever()
    hybrid_retriever = CustomHybridRetriever(bm25, vector_retriever)
    
    # 2. Test query with specific legal keywords and concepts
    test_query = "Article 26 right to education and non-discrimination"
    
    print(f"\n--- Testing Custom Hybrid Retrieval for Query: '{test_query}' ---")
    retrieved_docs = hybrid_retriever.invoke(test_query, k=3)
    
    print(f"Retrieved {len(retrieved_docs)} hybrid-ranked documents/chunks:")
    for i, doc in enumerate(retrieved_docs):
        print(f"\n[Result {i+1}]")
        print(f"Title: {doc.metadata.get('document_title')}")
        print(f"Chunk ID: {doc.metadata.get('chunk_id')}")
        print(f"Snippet: {doc.page_content[:200]}...")