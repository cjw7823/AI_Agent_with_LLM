import streamlit as st

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage

from langchain_core.tools import tool
from datetime import datetime
import pytz

from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

@tool
def get_current_time(timezone: str, location: str)->str:
    """현재 시각을 반환하는 함수."""
    try:
        tz=pytz.timezone(timezone)
        now=datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        result = f'{timezone} ({location}) 현재 시각 {now}'
        print(result)
        return result
    except pytz.UnknownTimeZoneError:
        return f"알 수 없는 타임존 : {timezone}"

tools = [get_current_time]
tool_dict = {"get_current_time" : get_current_time}

llm_with_tools = llm.bind_tools(tools)

def get_ai_response(messages):
    response = llm_with_tools.stream(messages)

    gathered = None
    for chunk in response:
        yield chunk

        if gathered is None:
            gathered = chunk
        else :
            gathered += chunk

    if gathered.tool_calls:
        st.session_state.messages.append(gathered)

        for tool_call in gathered.tool_calls:
            selected_tool = tool_dict[tool_call['name']]
            tool_msg = selected_tool.invoke(tool_call)
            print(tool_msg, type(tool_msg))
            st.session_state.messages.append(tool_msg)

        for chunk in get_ai_response(st.session_state.messages):
            yield chunk


st.title("💬Jarvis")

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        SystemMessage("너는 사용자의 질문에 정확하고 간결하게 대답하는 전문가이다."),
        AIMessage("무엇을 도와드릴까요?")
    ]

for msg in st.session_state.messages:
    if msg.content:
        if isinstance(msg, HumanMessage):
            st.chat_message("user").write(msg.text)
        elif isinstance(msg, AIMessage):
            st.chat_message("assistant").write(msg.text)
        # elif isinstance(msg, SystemMessage):
        #     st.chat_message("system").write(msg.text)
        elif isinstance(msg, ToolMessage):
            st.chat_message("tool").write(msg.content)

if prompt:=st.chat_input():
    st.chat_message("user").write(prompt)
    st.session_state.messages.append(HumanMessage(prompt))

    response = get_ai_response(st.session_state["messages"])

    # result = st.chat_message("assistant").write_stream(response)
    # st.session_state.messages.append(AIMessage(result))

    ai_message = None
    with st.chat_message("assistant"):
        placeholder = st.empty()
        for chunk in response:
            if ai_message is None:
                ai_message = chunk
            else:
                ai_message += chunk
            placeholder.markdown(ai_message.text)

    if ai_message is not None:
        st.session_state.messages.append(ai_message)