import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def initialize_rag_system(persist_directory: str = "./chroma_db"):
    """
    Initializes the local ChromaDB vector store and embedding model for retrieval.
    """
    print("Loading local HuggingFace Embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print(f"Loading ChromaDB from directory: {persist_directory}...")
    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    
    return vector_store

def query_human_rights_rag(vector_store, user_query: str, k: int = 3):
    """
    Performs similarity search (Retrieval) and constructs structured context 
    for grounded, zero-hallucination legal answers.
    """
    print(f"\nSearching for relevant legal provisions regarding: '{user_query}'...")
    relevant_chunks = vector_store.similarity_search(user_query, k=k)
    
    print(f"Retrieved {len(relevant_chunks)} relevant legal chunks.")
    
    # Construct context from retrieved chunks
    context_blocks = []
    sources = set()
    
    for i, chunk in enumerate(relevant_chunks):
        title = chunk.metadata.get("document_title", "Unknown Document")
        doc_type = chunk.metadata.get("document_type", "Document")
        chunk_id = chunk.metadata.get("chunk_id", "N/A")
        
        sources.add(f"- {title} ({doc_type}) [ID: {chunk_id}]")
        
        context_blocks.append(f"--- Source [{i+1}]: {title} ---\n{chunk.page_content}\n")
    
    full_context = "\n".join(context_blocks)
    
    return full_context, list(sources)

if __name__ == "__main__":
    # 1. Initialize the RAG retrieval engine
    vector_store = initialize_rag_system(persist_directory="./chroma_db")
    
    # 2. Test user query
    test_query = "What are the core protections regarding the right to education?"
    
    context, sources = query_human_rights_rag(vector_store, test_query, k=3)
    
    # 3. Print retrieved context and citations (Grounding simulation)
    print("\n" + "="*50)
    print("--- RETRIEVED CONTEXT FOR GENERATION ---")
    print("="*50)
    print(context[:1000] + "\n... [Truncated for preview] ...")
    
    print("\n" + "="*50)
    print("--- VERIFIED SOURCES & CITATIONS ---")
    print("="*50)
    for src in sources:
        print(src)