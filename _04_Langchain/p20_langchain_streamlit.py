import streamlit as st

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from dotenv import load_dotenv
load_dotenv()

st.title("💬Jarvis")

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        SystemMessage("너는 사용자의 질문에 정확하고 간결하게 대답하는 전문가이다."),
        AIMessage("무엇을 도와드릴까요?")
    ]

if "store" not in st.session_state:
    st.session_state["store"] = {}

def get_session_history(session_id: str) -> RunnableWithMessageHistory:
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = InMemoryChatMessageHistory()
        st.session_state.store[session_id].add_messages(
            st.session_state.messages
        )
    return st.session_state.store[session_id]

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
with_message_history = RunnableWithMessageHistory(llm, get_session_history)

config = {"configurable": {"session_id" : "user1"}}

for msg in st.session_state.messages:
    if msg:
        if isinstance(msg, HumanMessage):
            st.chat_message("user").write(msg.text)
        elif isinstance(msg, AIMessage):
            st.chat_message("assistant").write(msg.text)
        # elif isinstance(msg, SystemMessage):
        #     st.chat_message("system").write(msg.text)

if prompt:=st.chat_input():
    print('\nuser:', prompt)
    st.chat_message("user").write(prompt)

    response = with_message_history.stream([HumanMessage(prompt)], config=config)

    ai_response_bucket = None
    with st.chat_message("assistant").empty():
        for r in response:
            if ai_response_bucket is None:
                ai_response_bucket = r
            else:
                ai_response_bucket += r
            print(r.content, end="", flush=True)
            st.markdown(ai_response_bucket.text)

    st.session_state.messages.append(HumanMessage(prompt))
    st.session_state.messages.append(ai_response_bucket)
    print("assistant:", ai_response_bucket)