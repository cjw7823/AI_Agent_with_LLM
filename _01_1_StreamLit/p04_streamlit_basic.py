from openai import OpenAI
from dotenv import load_dotenv
import os
import streamlit as st

load_dotenv()

client = OpenAI(
    api_key = os.getenv("GEMINI_API_KEY"),
    base_url = os.getenv("GEMINI_API_BASE_URL")
)

with  st.sidebar:
    openai_api_key = os.getenv("GEMINI_API_KEY")
    #openai_api_key = st.text_input("OpenAI API Key", key = "chatbot_api_key", type="password", placeholder="Paste your OpenAI API key here")
    "[Get an API Key](https://developers.generativeai.google/)"
    "[![Open in Gitgub Codespaces](https://github.com/codespaces/badge.svg)]" \
    "(https://docs.streamlit.io/develop/tutorials/chat-and-llm-apps/build-conversational-apps)"

st.title("💬Jarvis2")

if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "system", "content": "무엇을 도와드릴까요?"}]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input():
    if not openai_api_key:
        st.info("Please add your OpenAI API key to continue.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        temperature=0.9,
        messages=st.session_state.messages
    )
    msg = response.choices[0].message.content
    st.session_state.messages.append({"role": "assistant", "content": msg})
    st.chat_message("assistant").write(msg)