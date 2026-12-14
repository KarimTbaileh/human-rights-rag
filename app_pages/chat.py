"""Chat page: the Human Rights Legal RAG chatbot (moved unchanged from app.py in Task 3,
now using the shared run_rag_query() pipeline, rag_config settings and local monitoring)."""
import streamlit as st

from src.core.monitoring import record_request, store_text
from src.core.rag_config import DEFAULT_SETTINGS as SETTINGS
from src.generation.rag_chain import build_pipeline, describe_settings, run_rag_query


# Initialize RAG Pipeline once per server process (embeddings, Chroma, BM25, Ollama client)
@st.cache_resource
def init_rag_system():
    return build_pipeline(SETTINGS)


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


# Sidebar Information (values come from rag_config.py)
with st.sidebar:

    st.title("⚖️ Legal AI Assistant")

    st.markdown("---")
    st.markdown("### 🛠️ System Architecture")

    labels = describe_settings(SETTINGS)
    st.info(
        "**Backend:** Local RAG Pipeline\n\n"
        "• **Vector Store:** ChromaDB\n\n"
        f"• **Retrieval:** {labels['retrieval']}\n\n"
        f"• **Fusion Algorithm:** {labels['fusion']}\n\n"
        f"• **Top-K:** {labels['top_k']}\n\n"
        f"• **Reranking:** {labels['reranking']}\n\n"
        f"• **Prompt Strategy:** {labels['prompt_strategy']}\n\n"
        f"• **Source Citations:** {labels['citations']}\n\n"
        f"• **LLM:** {labels['llm']}"
    )

    st.markdown("---")
    st.markdown("### 📄 Document Configuration")

    st.info(
        f"• **Chunk Size:** {SETTINGS.chunk_size} characters\n\n"
        f"• **Chunk Overlap:** {SETTINGS.chunk_overlap} characters\n\n"
        f"• **Context Format:** {labels['context_format']}"
    )

    st.caption(
        "Local monitoring logs latency and citation statistics"
        + (" including question text." if store_text() else " without storing question or answer text.")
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

                # 1-6. Hybrid retrieval -> strict JSON prompt -> Ollama answer
                #      (empty retrieval returns the abstention message)
                result = run_rag_query(query, pipeline, llm, prompt, SETTINGS)
                answer = result["answer"]

                # Prepare source information for display
                sources = [
                    {
                        "id": s["id"],
                        "title": s["title"],
                        "chunk_id": s["chunk_id"] or "Unknown",
                        "url": s["source"],
                        "text": s["text"]
                    }
                    for s in result["sources"]
                ]

                # 7. Local monitoring (never raises)
                record_request(query, SETTINGS, result=result)

                # 8. Display answer and retrieved legal sources
                st.markdown(answer)
                display_sources(sources)

                # 9. Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                record_request(query, SETTINGS, error=e)

                st.error(
                    f"An error occurred while processing your question: {e}"
                )
