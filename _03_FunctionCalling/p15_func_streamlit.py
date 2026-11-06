import p12_functions
from openai import OpenAI
from dotenv import load_dotenv
import os
import json
import streamlit as st
from collections import defaultdict

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
base_url = os.getenv("GEMINI_API_BASE_URL")
client = OpenAI(api_key=api_key, base_url=base_url)

def tool_list_to_tool_obj(tools):
    tool_calls_dict = defaultdict(lambda: {
        "id": None,
        "function": {"arguments": "", "name": None},
        "type": None
        })

    for tool_call in tools:
        index = tool_call.index
        target = tool_calls_dict[index]

        if tool_call.id is not None:
            target["id"] = tool_call.id
        if tool_call.type is not None:
            target["type"] = tool_call.type
        if tool_call.function.name is not None:
            target["function"]["name"] = tool_call.function.name
        if tool_call.function.arguments is not None:
            target["function"]["arguments"] += tool_call.function.arguments

        # Gemini thought_signature 보존
        if tool_call.extra_content is not None:
            target.setdefault("extra_content", {}).update(tool_call.extra_content)

    tool_calls_list = list(tool_calls_dict.values())
    return {"tool_calls": tool_calls_list}

def get_ai_response(messages, tools=None, stream=False):
    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        stream=stream,
        messages=messages,
        tools=tools,
    )
    
    return response

def make_assistant_message(response):
    content = ''
    tool_calls = None
    tool_calls_chunk = []

    with st.chat_message("assistant"):
        content_area = st.empty()
        if(st.session_state.stream_mode):
            for chunk in response:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content += delta.content
                    content_area.markdown(content)
                if delta.tool_calls:
                    tool_calls_chunk += delta.tool_calls
            tool_obj = tool_list_to_tool_obj(tool_calls_chunk)
            tool_calls =  tool_obj["tool_calls"]

        else:#None Stream Mode
            ai_message = response.choices[0].message
            content = ai_message.content or ''
            content_area.markdown(content)

            # Pydantic -> dict
            tool_calls = [
                call.model_dump(exclude_none=True)
                for call in (ai_message.tool_calls or [])
            ]

        if tool_calls and len(tool_calls) > 0:
            print(tool_calls)
            tool_call_msg = [tool_call["function"] for tool_call in tool_calls]
            content_area.write(tool_call_msg)
        
    return content, tool_calls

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

    st.toggle("Stream Mode", value=True, key="stream_mode")

st.title("💬Jarvis")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "당신은 AI 비서입니다."},
        {"role": "assistant", "content": "무엇을 도와드릴까요?"},
    ]

for msg in st.session_state.messages:
    if msg["role"] in ("assistant", "user"):
        if msg.get("content"):
            st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input():
    if not openai_api_key:
        st.info("Please add your OpenAI API key to continue.")
        st.stop()

    print("\nUser\t: " + prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    ai_response = get_ai_response(st.session_state.messages, tools=p12_functions.tools, stream=st.session_state.stream_mode)
    
    content, tool_calls = make_assistant_message(ai_response)
    
    if tool_calls:
        # 1. Assistant의 함수 호출 기록 저장
        assistant_msg = {
            "role": "assistant",
            "tool_calls": tool_calls
        }
        if content is not None:
            assistant_msg["content"] = content
        st.session_state.messages.append(assistant_msg)

        # 2. 함수 실행
        for tool_call in tool_calls:
            #딕셔너리 형태에서 받기
            tool_name = tool_call["function"]["name"]
            tool_call_id = tool_call["id"]
            arguments = json.loads(tool_call["function"]["arguments"])

            if tool_name == "get_current_time":
                result = p12_functions.get_current_time(
                    timezone=arguments["timezone"]
                )

            elif tool_name == "get_yf_stock_info":
                result = p12_functions.get_yf_stock_info(
                    ticker=arguments["ticker"]
                )

            elif tool_name == "get_yf_stock_history":
                result = p12_functions.get_yf_stock_history(
                    ticker=arguments['ticker'],
                    period=arguments['period']
                )

            elif tool_name == 'get_yf_stock_recommendations':
                result = p12_functions.get_yf_stock_recommendations(
                    ticker=arguments['ticker']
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
        ai_response = get_ai_response(st.session_state.messages, stream=st.session_state.stream_mode)
        content, tool_calls = make_assistant_message(ai_response)
        
    if content:
        st.session_state.messages.append({
            "role" : "assistant",
            "content" : content
        })
        print("AI\t: " + content)
    else:
        print("AI\t: 모델이 텍스트 응답을 반환하지 않았습니다.")
        st.warning("모델이 텍스트 응답을 반환하지 않았습니다.")