from p12_functions import get_current_time, tools, get_yf_stock_info
from openai import OpenAI
from dotenv import load_dotenv
import os
import json
import streamlit as st

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
base_url = os.getenv("GEMINI_API_BASE_URL")
client = OpenAI(api_key=api_key, base_url=base_url)

def get_ai_response(messages, tools=None):
    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=messages,
        tools=tools,
    )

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

st.title("💬Jarvis")

if "messages" not in st.session_state:
    st.session_state.messages = [
                {"role": "system", "content": "당신은 AI 비서입니다."},
                {"role": "assistant", "content": "무엇을 도와드릴까요?"},
            ]

for msg in st.session_state.messages:
    if msg["role"] in ("assistant", "user") and msg.get("content"):
        st.chat_message(msg["role"]).write(msg["content"])
 
if prompt := st.chat_input():
    if not openai_api_key:
        st.info("Please add your OpenAI API key to continue.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    ai_response = get_ai_response(st.session_state.messages, tools=tools)
    print("\n")
    print("User\t: " + prompt)
    print(ai_response)
    ai_message = ai_response.choices[0].message
    tool_calls = ai_message.tool_calls
    if tool_calls:
        # 1. Assistant의 함수 호출 기록 저장
        assistant_msg = {
            "role": "assistant",
            "tool_calls": [
                call.model_dump(exclude_none=True)
                for call in tool_calls
            ]
        }
        if ai_message.content is not None:
            assistant_msg["content"] = ai_message.content
        st.session_state.messages.append(assistant_msg)

        # 2. 함수 실행
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            tool_call_id = tool_call.id
            arguments = json.loads(tool_call.function.arguments)

            if tool_name == "get_current_time":
                result = get_current_time(
                    timezone=arguments["timezone"]
                )

            elif tool_name == "get_yf_stock_info":
                result = get_yf_stock_info(
                    ticker=arguments["ticker"]
                )

            else:
                result = f"Unknown function: {tool_name}"

            # 3. 함수 결과 전달
            st.session_state.messages.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": str(result)
            })

        # 4. Gemini 재호출
        #st.session_state.messages.append({"role":"system", "content": "이제 주어진 결과를 바탕으로 답변할 차례다."})
        ai_response = get_ai_response(st.session_state.messages)
        ai_message = ai_response.choices[0].message


    if ai_message.content is not None:
        st.session_state.messages.append({
            "role" : "assistant",
            "content" : ai_message.content
        })
        st.chat_message("assistant").write(ai_message.content)
        print("AI\t: " + ai_message.content)
    else:
        st.warning("모델이 텍스트 응답을 반환하지 않았습니다.")