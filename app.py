import streamlit as st
from chatbot_engine import PythonQABot, KNOWLEDGE_BASE

# Page config
st.set_page_config(page_title="Python Q&A Chatbot", layout="centered")
st.title("Personal Python Q&A Chatbot")
st.caption("Ask any question about Python fundamentals, data structures, or syntax.")

WELCOME_MESSAGE = "Hi! Ask me anything about Python programming."

# Cache the bot model so it doesn't re-vectorize on every message
@st.cache_resource
def load_bot():
    return PythonQABot()

bot = load_bot()

# Sidebar: Show available topics & clear chat button
with st.sidebar:
    st.header("Knowledge Base Topics")
    for item in KNOWLEDGE_BASE:
        st.markdown(f"- {item['q']}")
    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = [
            {"role": "assistant", "content": WELCOME_MESSAGE}
        ]
        st.rerun()

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]

# Render existing chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle new user input
if prompt := st.chat_input("Ask a Python question (e.g., What is a decorator?)"):
    # 1. Display and save user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate, display, and save bot response
    response = bot.get_response(prompt)
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)