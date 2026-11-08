import streamlit as st
from rag_chain import setup_rag_chain, format_docs
from reranker import setup_neural_reranker, RAGPipelineWithRerank
from hybrid_retriever import setup_hybrid_retriever, CustomHybridRetriever

# Page Configuration
st.set_page_config(
    page_title="Human Rights Legal RAG Chatbot",
    page_icon="⚖️",
    layout="wide"
)

# Initialize RAG Pipeline (Cached so it loads only once)
@st.cache_resource
def init_rag_system():
    bm25, vector_retriever = setup_hybrid_retriever()
    hybrid_retriever = CustomHybridRetriever(bm25, vector_retriever)
    reranker = setup_neural_reranker()
    pipeline = RAGPipelineWithRerank(hybrid_retriever, reranker)
    llm, prompt = setup_rag_chain(model_name="qwen2.5-coder:7b")
    return pipeline, llm, prompt

with st.spinner("Initializing Local RAG Pipeline & Loading Models... Please wait."):
    pipeline, llm, prompt = init_rag_system()

# Sidebar Information
with st.sidebar:
    st.image("https://img.icons8.com/color/96/law.png", width=80)
    st.title("Legal AI Assistant")
    st.markdown("---")
    st.markdown("### 🛠️ System Architecture")
    st.info(
        "**Backend:** 100% Local & Offline\n\n"
        "• **Vector Store:** ChromaDB (4,781 Chunks)\n"
        "• **Retrieval:** Hybrid (BM25 + Dense)\n"
        "• **Reranker:** Cross-Encoder\n"
        "• **LLM:** Ollama (qwen2.5-coder:7b)"
    )
    st.markdown("---")
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Main Chat Interface
st.title("⚖️ Human Rights Legal RAG Chatbot")
st.markdown("Ask any legal question based on international human rights documents. Powered by zero-hallucination local AI.")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Retrieved Legal Sources"):
                for src in message["sources"]:
                    st.markdown(f"- **{src}**")

# User Input
if query := st.chat_input("Type your legal question here..."):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Searching legal documents and generating response..."):
            # 1. Retrieve and Rerank
            top_docs, _ = pipeline.retrieve_and_rerank(query, initial_k=10, final_k=3)
            context_text = format_docs(top_docs)
            
            # 2. Invoke LLM
            formatted_prompt = prompt.format(context=context_text, question=query)
            response = llm.invoke(formatted_prompt)
            answer = response.content
            
            # Extract source titles
            sources = list(set([doc.metadata.get('document_title', 'Unknown Document') for doc in top_docs]))
            
            # Display answer
            st.markdown(answer)
            if sources:
                with st.expander("📚 View Retrieved Legal Sources"):
                    for src in sources:
                        st.markdown(f"- **{src}**")
            
            # Save to session history
            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer,
                "sources": sources
            })