
import streamlit as st

from rag_chain import setup_rag_chain, format_docs

from hybrid_retriever import (
    setup_hybrid_retriever,
    CustomHybridRetriever
)


# Page Configuration
st.set_page_config(
    page_title="Human Rights Legal RAG Chatbot",
    page_icon="⚖️",
    layout="wide"
)


# Initialize RAG Pipeline
@st.cache_resource
def init_rag_system():

    bm25, vector_retriever = setup_hybrid_retriever()

    hybrid_retriever = CustomHybridRetriever(
        bm25,
        vector_retriever
    )

    llm, prompt = setup_rag_chain(
        model_name="qwen2.5-coder:7b"
    )

    return hybrid_retriever, llm, prompt


with st.spinner("Initializing Local RAG Pipeline & Loading Models..."):
    pipeline, llm, prompt = init_rag_system()


# Display retrieved legal sources
def display_sources(sources):

    if not sources:
        return

    with st.expander("📚 View Retrieved Legal Sources"):

        for source in sources:

            st.markdown(
                f"**[{source['id']}] {source['title']}**"
            )

            st.caption(
                f"Chunk ID: {source['chunk_id']}"
            )

            if source["url"]:
                st.markdown(
                    f"[Open Original Document]({source['url']})"
                )

            st.text(source["text"])

            st.divider()


# Sidebar Information
with st.sidebar:

    st.title("⚖️ Legal AI Assistant")

    st.markdown("---")
    st.markdown("### 🛠️ System Architecture")

    st.info(
        "**Backend:** Local RAG Pipeline\n\n"
        "• **Vector Store:** ChromaDB\n\n"
        "• **Retrieval:** Hybrid (BM25 + Dense)\n\n"
        "• **Fusion Algorithm:** RRF\n\n"
        "• **Top-K:** 10\n\n"
        "• **Reranking:** Disabled\n\n"
        "• **Prompt Strategy:** Strict JSON\n\n"
        "• **Source Citations:** Enabled\n\n"
        "• **LLM:** Ollama (qwen2.5-coder:7b)"
    )

    st.markdown("---")
    st.markdown("### 📄 Document Configuration")

    st.info(
        "• **Chunk Size:** 1500 characters\n\n"
        "• **Chunk Overlap:** 300 characters\n\n"
        "• **Context Format:** Structured JSON"
    )

    st.markdown("---")

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()


# Main Chat Interface
st.title("⚖️ Human Rights Legal RAG Chatbot")

st.markdown(
    "Ask questions based on international human rights documents. "
    "The system uses evidence-grounded prompting and source citations "
    "to reduce unsupported answers."
)

st.caption(
    "AI-generated responses may contain errors. "
    "Always verify important legal information using the original sources."
)


# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display Chat History
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            display_sources(message["sources"])


# User Input
if query := st.chat_input("Type your legal question here..."):

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    # Generate Assistant Response
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching legal documents and generating response..."
        ):

            try:

                # 1. Retrieve Top 10 Chunks using Hybrid Search
                top_docs = pipeline.invoke(
                    query,
                    k=10,
                    method="hybrid"
                )

                # 2. Prepare source information
                sources = [
                    {
                        "id": f"S{i}",
                        "title": doc.metadata.get(
                            "document_title",
                            "Unknown Document"
                        ),
                        "chunk_id": doc.metadata.get(
                            "chunk_id",
                            "Unknown"
                        ),
                        "url": doc.metadata.get(
                            "source_url",
                            ""
                        ),
                        "text": doc.page_content
                    }

                    for i, doc in enumerate(
                        top_docs,
                        start=1
                    )
                ]

                # 3. Handle empty retrieval
                if not top_docs:

                    answer = (
                        "The provided documents do not contain enough "
                        "information to answer this question."
                    )

                else:

                    # 4. Convert documents to structured JSON
                    context_text = format_docs(
                        top_docs,
                        strategy="strict_json"
                    )

                    # 5. Build System and Human messages
                    messages = prompt.format_messages(
                        context=context_text,
                        question=query
                    )

                    # 6. Invoke Ollama LLM
                    response = llm.invoke(messages)

                    answer = response.content

                # 7. Display answer
                st.markdown(answer)

                # 8. Display retrieved legal sources
                display_sources(sources)

                # 9. Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(
                    f"An error occurred while processing your question: {e}"
                )
