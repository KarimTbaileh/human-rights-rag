import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from reranker import setup_neural_reranker, RAGPipelineWithRerank
from hybrid_retriever import setup_hybrid_retriever, CustomHybridRetriever

def format_docs(docs):
    """Formats retrieved and reranked documents into a single context string."""
    return "\n\n".join([f"--- Document: {doc.metadata.get('document_title')} (Chunk: {doc.metadata.get('chunk_id')}) ---\n{doc.page_content}" for doc in docs])

def setup_rag_chain(model_name: str = "qwen2.5-coder:7b"):
    """
    Sets up the complete RAG Chain combining Hybrid Retrieval, Neural Reranking, and Ollama LLM.
    """
    print(f"Initializing local Ollama LLM with model: {model_name}...")
    llm = ChatOllama(model=model_name, temperature=0.0)  # Temperature 0 for zero-hallucination & strict adherence to context
    
    # Define professional legal prompt ensuring strict adherence to sources
    prompt_template = """
You are an expert human rights legal assistant. Answer the user's question accurately using ONLY the provided context below. 
If the answer cannot be found in the context, state clearly that the provided documents do not contain the answer. 

Guidelines for response:
- Provide a concise, well-structured legal summary.
- Do NOT repeat the same point or sentence multiple times.
- Use bullet points only for distinct and unique legal provisions.

Context:
{context}

Question: {question}

Answer:
"""
    prompt = ChatPromptTemplate.from_template(prompt_template)
    
    return llm, prompt

if __name__ == "__main__":
    # 1. Setup Retrievers and Reranker
    bm25, vector_retriever = setup_hybrid_retriever()
    hybrid_retriever = CustomHybridRetriever(bm25, vector_retriever)
    reranker = setup_neural_reranker()
    pipeline = RAGPipelineWithRerank(hybrid_retriever, reranker)
    
    # 2. Setup Ollama LLM & Prompt
    llm, prompt = setup_rag_chain(model_name="qwen2.5-coder:7b")  # Verify model exists in Ollama
    
    # 3. Test Legal Query
    test_query = "What does Article 26 state regarding the right to education and non-discrimination?"
    
    print(f"\n--- Running Full RAG Pipeline for Query: '{test_query}' ---")
    
    # Get top reranked docs
    top_docs, _ = pipeline.retrieve_and_rerank(test_query, initial_k=10, final_k=3)
    
    print("\n[3] Generating Legal Response using Ollama LLM...")
    context_text = format_docs(top_docs)
    
    # Format prompt and invoke LLM
    formatted_prompt = prompt.format(context=context_text, question=test_query)
    response = llm.invoke(formatted_prompt)
    
    print("\n=================== FINAL LEGAL RAG RESPONSE ===================")
    print(response.content)
    print("================================================================")