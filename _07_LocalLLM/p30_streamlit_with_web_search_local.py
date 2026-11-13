import streamlit as st
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from datetime import datetime
import pytz
from dotenv import load_dotenv
load_dotenv()

from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

from youtube_search import YoutubeSearch
from langchain_community.document_loaders import YoutubeLoader
from typing import List
from youtube_transcript_api import RequestBlocked, NoTranscriptFound, TranscriptsDisabled

#llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm = ChatOllama(model='deepseek-r1:8b')

@tool
def get_youtube_search(query: str)->List:
    """
    유튜브 검색을 한 뒤, 영상들의 내용을 반환하는 함수.

    Args:
        query (str):검색어

    Returns:
        List: 검색 결과
    """
    print('---------YOUTUBE SEARCH----------')
    print(query)
    videos = YoutubeSearch(query, max_results=5).to_dict()

    def duration_seconds(duration):
        parts = list(map(int, duration.split(":")))
        return sum(v * 60**i for i, v in enumerate(reversed(parts)))

    videos = [
        v for v in videos
        if v.get("duration") and
        v["duration"].replace(":", "").isdigit() and
        duration_seconds(v["duration"]) <= 300
    ]

    results = []

    for video in videos:
        url = "https://youtube.com" + video["url_suffix"]
        item = {
            "title": video["title"],
            "url": url,
            "duration": video["duration"]
        }

        try:
            loader = YoutubeLoader.from_youtube_url(
                url, language=["ko", "en"]
            )
            docs = loader.load()
            item["content"] = "\n".join(doc.page_content for doc in docs)

        except RequestBlocked:
            item["content"] = "YouTube IP 차단으로 자막 수집 실패"
            results.append(item)
            break  # 추가 자막 요청 중단

        except (NoTranscriptFound, TranscriptsDisabled):
            item["content"] = "사용 가능한 자막 없음"

        results.append(item)

    return results

@tool
def get_web_search(query:str, search_period:str)->str:
    """
    웹 검색을 수행하는 함수
    
    Args:
        query (str): 검색어
        search_period (str): 검색 기간 (e.g., "w" for past week, 'm' for past month, 'y' for past year)

    Return:
        str: 검색 결과
    """
    wrapper = DuckDuckGoSearchAPIWrapper(region="kr-kr", time= search_period)

    print('-------- WEB SEARCH --------')
    print(query)
    print(search_period)

    search = DuckDuckGoSearchResults(
        api_wrapper=wrapper,
        results_separator=';\n'
    )

    docs = search.invoke(query)
    return docs

@tool#ToolMessage를 반환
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

tools = [get_current_time, get_web_search, get_youtube_search]
tool_dict = {
    "get_current_time" : get_current_time,
    "get_web_search" : get_web_search,
    "get_youtube_search" : get_youtube_search,
}

llm_with_tools = llm.bind_tools(tools)

from langchain_core.messages import message_chunk_to_message

def get_ai_response(messages):
    yield ("start", None)

    gathered = None
    for chunk in llm_with_tools.stream(messages):
        gathered = chunk if gathered is None else gathered + chunk
        if chunk.text:
            yield ("text", chunk.text)

    if gathered is None:
        return

    # 이번 LLM 호출의 AIMessage를 독립적으로 저장
    st.session_state.messages.append(message_chunk_to_message(gathered))

    if gathered.tool_calls:
        for tool_call in gathered.tool_calls:
            selected_tool = tool_dict[tool_call["name"]]
            tool_msg = selected_tool.invoke(tool_call)
            st.session_state.messages.append(tool_msg)

            # Tool 결과를 Streamlit 출력부에 전달
            yield ("tool", tool_msg)

        # Tool 실행 결과를 포함해 LLM 재호출
        yield from get_ai_response(st.session_state.messages)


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

from _05_RAG import retriever as r
if prompt:=st.chat_input():
    st.chat_message("user").write(prompt)
    st.session_state.messages.append(HumanMessage(prompt))
    print("\nuser\t:", prompt)

    augmented_query = r.query_augmentation_chain.invoke({
        "messages": st.session_state["messages"],
        "query" : prompt,
    })
    print("augmented_query\t", augmented_query)

    with st.spinner(f"AI가 답변을 준비 중입니다... '{augmented_query}'"):
        response = get_ai_response(st.session_state.messages)
        placeholder = None
        answer_text = ""
        for event, data in response:
            if event == "start":
                placeholder = None
                answer_text = ""

            elif event == "text":
                if placeholder is None:
                    placeholder = st.chat_message("assistant").empty()
                answer_text += data
                placeholder.markdown(answer_text)

            elif event == "tool":
                st.chat_message("tool").write(data.content)