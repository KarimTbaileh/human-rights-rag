import os
import pandas as pd
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_community.document_loaders import AsyncHtmlLoader

def load_human_rights_documents(csv_path: str):
    """
    Asynchronously ingests human rights legal documents from URLs listed in a CSV file 
    using LangChain's AsyncHtmlLoader and cleans HTML content using BeautifulSoup.
    """
    # 1. Load the CSV file containing URLs and Titles
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"The file {csv_path} was not found. Please place it in the project root.")
    
    df = pd.read_csv(csv_path)
    
    # Extract the list of URLs from the DataFrame
    urls = df['URL'].tolist()
    print(f"Total URLs loaded from CSV: {len(urls)}")

    # 2. Initialize the AsyncHtmlLoader with target URLs
    print("Initializing AsyncHtmlLoader...")
    loader = AsyncHtmlLoader(urls)
    
    # Fetch raw HTML documents asynchronously
    print("Fetching raw HTML content from UMN Human Rights Library (this may take a moment)...")
    raw_documents = loader.load()
    print(f"Successfully fetched {len(raw_documents)} raw HTML documents.")

    # 3. Clean HTML and convert into structured LangChain Documents
    print("Cleaning HTML content and extracting clean text...")
    processed_documents = []
    
    for raw_doc in raw_documents:
        html_content = raw_doc.page_content
        source_url = raw_doc.metadata.get("source", "")
        
        # Parse HTML with BeautifulSoup
        soup = BeautifulSoup(html_content, "html.parser")
        
        # Remove unwanted boilerplate tags
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()
            
        # Extract clean text
        clean_text = soup.get_text(separator="\n", strip=True)
        
        # Find corresponding title from dataframe
        matching_row = df[df['URL'] == source_url]
        doc_title = matching_row['Title'].values[0] if not matching_row.empty else "Unknown Title"
        
        # Create a standardized LangChain Document with enriched metadata
        structured_doc = Document(
            page_content=clean_text,
            metadata={
                "source_url": source_url,
                "document_title": doc_title,
                "jurisdiction": "International",
                "document_type": "Human Rights Treaty/Instrument"
            }
        )
        processed_documents.append(structured_doc)
    
    print(f"Ingestion and transformation complete. Total processed documents: {len(processed_documents)}")
    return processed_documents

if __name__ == "__main__":
    # Path to the CSV dataset
    csv_file = "human_rights_links-2.csv"
    
    # Run the ingestion pipeline
    processed_docs = load_human_rights_documents(csv_file)
    
    # Quick verification of the first processed document
    if processed_docs:
        print("\n--- Sample Processed Document Metadata ---")
        print(processed_docs[0].metadata)
        print("\n--- Sample Content Snippet (First 300 chars) ---")
        print(processed_docs[0].page_content[:300])