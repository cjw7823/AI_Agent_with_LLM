import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from dotenv import load_dotenv
load_dotenv()

import retriever

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

def get_ai_response(messages, docs):
    response = retriever.document_chain.stream({
        "messages": messages,
        "context": docs
    })
    for chunk in response:
        yield chunk

col1, col2 = st.columns([5, 1])
with col1:
    st.title("💬Jarvis")
with col2:
    if st.button("초기화", icon=":material/refresh:"):
        st.session_state.messages = [
            SystemMessage("너는 문서에 기반해 답변하는 도시 정책 전문가야.")
        ]
        st.rerun()

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        SystemMessage("너는 문서에 기반해 답변하는 도시 정책 전문가야."),
    ]

for msg in st.session_state.messages:
    if msg.content:
        if isinstance(msg, HumanMessage):
            st.chat_message("user").write(msg.text)
        elif isinstance(msg, AIMessage):
            st.chat_message("assistant").write(msg.text)
        elif isinstance(msg, SystemMessage):
            st.chat_message("system").write(msg.text)

if prompt:=st.chat_input():
    st.chat_message("user").write(prompt)
    st.session_state.messages.append(HumanMessage(prompt))
    print("\nuser\t:", prompt)

    augmented_query = retriever.query_augmentation_chain.invoke({
        "messages": st.session_state["messages"],
        "query" : prompt,
    })
    print("augmented_query\t", augmented_query)

    print("관련 문서 검색")
    docs = retriever.retriever.invoke(f"{prompt}\n{augmented_query}")
    for doc in docs:
        print("------------")
        print(doc)

        with st.expander(f"**문서:** {doc.metadata.get('source','알 수 없음')}"):
            st.write(f"**page:**{doc.metadata.get('page', '')}")
            st.write(doc.page_content)

    print("===============")

    with st.spinner(f"AI가 답변을 준비 중입니다... '{augmented_query}'"):
        response = get_ai_response(st.session_state.messages, docs)
        result = st.chat_message("assistant").write_stream(response)
    st.session_state.messages.append(AIMessage(result))