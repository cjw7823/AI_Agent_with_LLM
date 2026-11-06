import p12_functions
from openai import OpenAI
from dotenv import load_dotenv
import os
import json
import streamlit as st

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
base_url = os.getenv("GEMINI_API_BASE_URL")
client = OpenAI(api_key=api_key, base_url=base_url)

def get_ai_response(messages, tools=None, stream=False):
    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        stream=stream,
        messages=messages,
        tools=tools,
    )

    if stream:
        for chunk in response:
            yield chunk
    else :
        return response

with  st.sidebar:
    if st.sidebar.button("대화 초기화"):
        st.session_state.messages = [
            {"role": "system", "content": "당신은 AI 비서입니다."},
            {"role": "assistant", "content": "무엇을 도와드릴까요?"},
        ]
        st.rerun()

    openai_api_key = os.getenv("GEMINI_API_KEY")
    #openai_api_key = st.text_input("OpenAI API Key", key = "chatbot_api_key", type="password", placeholder="Paste your OpenAI API key here")
    "[Get an API Key](https://developers.generativeai.google/)"
    "[![Open in Gitgub Codespaces](https://github.com/codespaces/badge.svg)]" \
    "(https://docs.streamlit.io/develop/tutorials/chat-and-llm-apps/build-conversational-apps)"

    st.toggle(
        "Stream Mode",
        value=True,
        key="stream_mode")

st.title("💬Jarvis")

if "messages" not in st.session_state:
    st.session_state.messages = [
                {"role": "system", "content": "당신은 AI 비서입니다."},
                {"role": "assistant", "content": "무엇을 도와드릴까요?"},
            ]

for msg in st.session_state.messages:
    # 일반 사용자 및 AI 메시지
    if msg["role"] in ("assistant", "user"):
        if msg.get("content"):
            st.chat_message(msg["role"]).write(msg["content"])

        # AI가 요청한 함수 호출 내역
        if msg.get("tool_calls"):
            with st.chat_message("assistant", avatar="🔧"):
                for call in msg["tool_calls"]:
                    function = call["function"]

                    with st.expander(f"함수 호출: {function['name']}"):
                        st.json(json.loads(function["arguments"]))

    # 함수 실행 결과
    elif msg["role"] == "tool":
        with st.chat_message("assistant", avatar="🔧"):
            with st.expander(f"실행 결과: {msg.get('name', 'Unknown')}"):
                st.text(msg["content"][:2000])
 
if prompt := st.chat_input():
    if not openai_api_key:
        st.info("Please add your OpenAI API key to continue.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    ai_response = get_ai_response(st.session_state.messages, tools=p12_functions.tools, stream=st.session_state.stream_mode)
    content = ''
    with st.chat_message("assistant").empty():
        for chunk in ai_response:
            content_chunk = chunk.choices[0].delta.content
            if content_chunk:
                print(content_chunk, end='', flush=True)
                content += content_chunk
                st.markdown(content, unsafe_allow_html=True)
    
    st.session_state.messages.append({
                "role" : "assistant",
                "content" : content
            })
    
    print("\n")
    print("User\t: " + prompt)
    print("AI\t: " + content)

    st.rerun()