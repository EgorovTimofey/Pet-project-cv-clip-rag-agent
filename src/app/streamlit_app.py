"""
Minimal Streamlit UI for the fashion search agent.
Run: streamlit run src/app/streamlit_app.py
"""

import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.agents.agent import build_agent, ask

st.set_page_config(page_title="Fashion Visual Search Agent", page_icon="👕")
st.title("Fashion visual search agent")
st.caption("CV classifier + CLIP embeddings + SQLite + LangChain agent + local LLM")

if "agent" not in st.session_state:
    with st.spinner("Starting agent..."):
        st.session_state.agent = build_agent()

if "history" not in st.session_state:
    st.session_state.history = []

for role, message in st.session_state.history:
    with st.chat_message(role):
        st.markdown(message)

user_input = st.chat_input("Describe what you're looking for, e.g. 'black jackets for men'")

if user_input:
    st.session_state.history.append(("user", user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = ask(st.session_state.agent, user_input)
        st.markdown(reply)

    st.session_state.history.append(("assistant", reply))
