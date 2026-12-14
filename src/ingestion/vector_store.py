"""Stage 4 of the index build: embed the chunks and persist them in ChromaDB.

WARNING: running this module (re)builds ./chroma_db, the index the evaluated results depend on.
Back up the existing index first and do not append a new chunk configuration to an old index.
"""
from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.core.rag_config import DEFAULT_SETTINGS
from src.ingestion.chunk_documents import chunk_human_rights_documents
from src.ingestion.clean_and_enrich import process_cleaning_pipeline


def build_free_chroma_vector_store(chunks: list[Document],
                                   persist_directory: str = DEFAULT_SETTINGS.persist_directory,
                                   embedding_model: str = DEFAULT_SETTINGS.embedding_model) -> Chroma:
    """
    Initializes a 100% free, local HuggingFace embedding model and stores document chunks in ChromaDB.
    """
    print(f"Initializing Free Local HuggingFace Embeddings ({embedding_model})...")
    # This runs entirely on your local machine for free, no API key needed!
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    print(f"Initializing ChromaDB vector store at directory: {persist_directory}...")

    # Create and persist vector store from documents
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )

    print(f"Successfully stored {len(chunks)} chunks into ChromaDB locally and for free!")
    return vector_store


if __name__ == "__main__":
    csv_file = "human_rights_links-2.csv"

    # 1. Run upstream pipelines to get the final chunks
    print("Running upstream pipelines to prepare chunks...")
    cleaned_docs = process_cleaning_pipeline(csv_file)
    chunks = chunk_human_rights_documents(cleaned_docs, chunk_size=DEFAULT_SETTINGS.chunk_size,
                                          chunk_overlap=DEFAULT_SETTINGS.chunk_overlap)

    # 2. Build and persist ChromaDB using the free local model
    print("\nBuilding ChromaDB Vector Store with Free Embeddings...")
    vector_store = build_free_chroma_vector_store(chunks)

    # 3. Quick test search to verify the vector store is working
    print("\n--- Testing Vector Store Search ---")
    query = "right to education and equality"
    results = vector_store.similarity_search(query, k=2)

    print(f"Query: '{query}'")
    print(f"Found {len(results)} relevant chunks:")
    for i, res in enumerate(results):
        print(f"\n[Result {i+1}]")
        print(f"Title: {res.metadata.get('document_title')}")
        print(f"Chunk ID: {res.metadata.get('chunk_id')}")
        print(f"Snippet: {res.page_content[:200]}...")
