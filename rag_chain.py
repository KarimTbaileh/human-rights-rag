
from langchain_ollama import ChatOllama

from hybrid_retriever import (
    setup_hybrid_retriever,
    CustomHybridRetriever
)

from prompt_strategies import (
    build_prompt,
    format_docs
)


def setup_rag_chain(model_name: str = "qwen2.5-coder:7b"):
    """
    Sets up the optimized RAG Chain using Hybrid Retrieval,
    Strict JSON Prompting, and Ollama LLM.
    """

    print(f"Initializing local Ollama LLM with model: {model_name}...")

    llm = ChatOllama(
        model=model_name,
        temperature=0.0,
        seed=42,
        num_ctx=8192,
        num_predict=512
    )

    # Best prompting strategy based on evaluation
    prompt = build_prompt("strict_json")

    return llm, prompt


if __name__ == "__main__":

    # 1. Setup Hybrid Retriever
    bm25, vector_retriever = setup_hybrid_retriever()

    hybrid_retriever = CustomHybridRetriever(
        bm25,
        vector_retriever
    )

    # 2. Setup Ollama LLM and optimized prompt
    llm, prompt = setup_rag_chain(
        model_name="qwen2.5-coder:7b"
    )

    # 3. Test Legal Query
    test_query = (
        "According to UDHR Article 26, "
        "what education must be free?"
    )

    print(f"\n--- Running RAG Pipeline for Query: '{test_query}' ---")

    # 4. Retrieve Top 10 Chunks using Hybrid Search
    top_docs = hybrid_retriever.invoke(
        test_query,
        k=10,
        method="hybrid"
    )

    print(f"\nRetrieved {len(top_docs)} chunks.")

    # Display retrieved sources
    for i, doc in enumerate(top_docs, start=1):
        print(
            f"[S{i}] "
            f"{doc.metadata.get('document_title', 'Unknown Document')} "
            f"| Chunk: {doc.metadata.get('chunk_id', 'Unknown')}"
        )

    # 5. Generate Legal Response
    print("\nGenerating Legal Response using Ollama LLM...")

    if not top_docs:
        answer = (
            "The provided documents do not contain enough "
            "information to answer this question."
        )

    else:
        # Convert retrieved documents to structured JSON
        context_text = format_docs(
            top_docs,
            strategy="strict_json"
        )

        # Preserve System and Human message roles
        messages = prompt.format_messages(
            context=context_text,
            question=test_query
        )

        response = llm.invoke(messages)
        answer = response.content

    print("\n================ FINAL LEGAL RAG RESPONSE ================")
    print(answer)
    print("==========================================================")
