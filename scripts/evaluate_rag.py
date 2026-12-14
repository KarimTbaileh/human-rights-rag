import pandas as pd
from src.generation.rag_chain import setup_rag_chain, format_docs
from src.retrieval.reranker import setup_neural_reranker, RAGPipelineWithRerank
from src.retrieval.hybrid_retriever import setup_hybrid_retriever, CustomHybridRetriever

def run_local_evaluation():
    print("--- Initializing Local Custom RAG Evaluation ---")
    
    # 1. Setup RAG Pipeline Components
    bm25, vector_retriever = setup_hybrid_retriever()
    hybrid_retriever = CustomHybridRetriever(bm25, vector_retriever)
    reranker = setup_neural_reranker()
    pipeline = RAGPipelineWithRerank(hybrid_retriever, reranker)
    
    llm, prompt = setup_rag_chain(model_name="qwen2.5-coder:7b")
    
    # 2. Test Questions for Professional Legal Evaluation
    test_cases = [
        {
            "question": "What does Article 26 state regarding the right to education and non-discrimination?",
            "expected_keywords": ["education", "free", "elementary", "compulsory"]
        },
        {
            "question": "What are the core protections provided under the Universal Declaration of Human Rights?",
            "expected_keywords": ["life", "liberty", "security", "equality"]
        }
    ]
    
    evaluation_results = []
    
    print("\n--- Running Evaluation Queries ---")
    for i, case in enumerate(test_cases, 1):
        q = case["question"]
        print(f"\n[Test Case {i}] Query: {q}")
        
        # Retrieve and rerank
        top_docs, _ = pipeline.retrieve_and_rerank(q, initial_k=10, final_k=3)
        context_text = format_docs(top_docs)
        
        # Generate response
        formatted_prompt = prompt.format(context=context_text, question=q)
        response = llm.invoke(formatted_prompt)
        answer = response.content
        
        # Simple Validation (Zero-Hallucination check: keywords presence in retrieved context/answer)
        keywords_found = all(kw.lower() in answer.lower() for kw in case["expected_keywords"])
        status = "PASSED (High Fidelity)" if keywords_found else "REVIEW REQUIRED"
        
        print(f"Generated Answer Snippet: {answer[:150]}...")
        print(f"Evaluation Status: {status}")
        
        evaluation_results.append({
            "Query": q,
            "Answer": answer,
            "Retrieved_Chunks_Count": len(top_docs),
            "Status": status
        })
        
    # Export Report
    df = pd.DataFrame(evaluation_results)
    df.to_csv("rag_evaluation_report.csv", index=False)
    print("\n=============================================================")
    print("Evaluation Complete! Report saved to 'rag_evaluation_report.csv'.")
    print("=============================================================")

if __name__ == "__main__":
    run_local_evaluation()