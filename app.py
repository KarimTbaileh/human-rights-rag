
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Human Rights Legal RAG Chatbot",
    page_icon="⚖️",
    layout="wide"
)

# Two pages: the chatbot (unchanged behaviour) and a lightweight local
# monitoring page added in Task 3. Run with: streamlit run app.py
page = st.navigation([
    st.Page(
        "app_pages/chat.py",
        title="Chat",
        icon=":material/chat:",
        default=True,
        help="Ask questions about international human rights documents and inspect the cited sources.",
    ),
    st.Page(
        "app_pages/monitoring.py",
        title="Monitoring",
        icon=":material/monitoring:",
        help="Request count, error rate and latency from the local log, plus the latest offline evaluation results.",
    ),
])

page.run()
