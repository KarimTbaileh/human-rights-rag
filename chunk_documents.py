import os
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from clean_and_enrich import process_cleaning_pipeline

def chunk_human_rights_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Splits cleaned legal documents into manageable chunks using RecursiveCharacterTextSplitter 
    while preserving enriched metadata and generating unique chunk IDs.
    """
    print("Initializing RecursiveCharacterTextSplitter...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunked_documents = []
    
    for doc in documents:
        # Split text into smaller chunks
        raw_splits = text_splitter.split_text(doc.page_content)
        
        # Create structured Document objects for each chunk
        for index, text_chunk in enumerate(raw_splits):
            # Copy original metadata and extend it with chunk-specific info
            chunk_metadata = doc.metadata.copy()
            doc_id = chunk_metadata.get("doc_id", "doc_unknown")
            
            chunk_metadata["chunk_id"] = f"{doc_id}_ch_{index}"
            chunk_metadata["chunk_index"] = index
            
            chunk_doc = Document(
                page_content=text_chunk,
                metadata=chunk_metadata
            )
            chunked_documents.append(chunk_doc)
            
    print(f"Chunking complete! Total original documents: {len(documents)}")
    print(f"Total generated text chunks: {len(chunked_documents)}")
    return chunked_documents

if __name__ == "__main__":
    csv_file = "human_rights_links-2.csv"
    
    # 1. Run the cleaning pipeline from Phase 3 to get clean documents
    print("Running Phase 3 pipeline to get clean documents for chunking...")
    cleaned_docs = process_cleaning_pipeline(csv_file)
    
    # 2. Run the chunking pipeline
    print("\nStarting document chunking process...")
    chunks = chunk_human_rights_documents(cleaned_docs, chunk_size=1000, chunk_overlap=200)
    
    # 3. Quick verification of the first chunk
    if chunks:
        print("\n--- Sample Chunk Metadata ---")
        print(chunks[0].metadata)
        print("\n--- Sample Chunk Content (First 300 chars) ---")
        print(chunks[0].page_content[:300])