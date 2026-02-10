"""
Streamlit app for chatbot interface
"""
import streamlit as st
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.chatbot.bot import ChatBot
from src.utils.config import load_config

# Page config
st.set_page_config(
    page_title="Japanese Study RAG Bot",
    page_icon="🤖",
    layout="wide"
)

# Title
st.title("🤖 Japanese Study RAG Bot")
st.markdown("Ask questions about your Japanese study materials!")

# Load config and initialize bot
@st.cache_resource
def load_bot():
    """Load chatbot (cached)"""
    config_path = project_root / "configs" / "data.yaml"
    config = load_config(config_path)
    return ChatBot(config)

bot = load_bot()

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("質問を入力してください (Enter your question)"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get bot response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = bot.query(
                question=prompt,
                session_id="streamlit_session"
            )
            response = result["answer"]
            st.markdown(response)
            
            # Show sources if available
            if result.get("sources"):
                with st.expander("📚 Sources"):
                    for i, source in enumerate(result["sources"], 1):
                        st.markdown(f"**{i}.** {source}")
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar
with st.sidebar:
    st.header("Settings")
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        bot.clear_history("streamlit_session")
        st.rerun()
    
    st.divider()
    
    st.markdown("""
    ### About
    This chatbot uses RAG (Retrieval-Augmented Generation) to answer questions 
    about Japanese study materials.
    
    ### How to use
    1. Type your question in Japanese or English
    2. Press Enter or click Send
    3. View the answer and sources
    """)