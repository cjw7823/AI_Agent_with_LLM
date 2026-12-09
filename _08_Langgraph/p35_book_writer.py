from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers.string import StrOutputParser
from typing_extensions import TypedDict
from typing import List

from utils import save_state, get_outline, save_outline
from models import Task
from tools import retrieve, web_search, add_web_pages_json_to_chroma
from datetime import datetime
from itertools import zip_longest
import os

filename = os.path.basename(__file__)#현재 파일명
absolute_path = os.path.abspath(__file__)
current_path = os.path.dirname(absolute_path)

#llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")
from langchain_ollama import ChatOllama
#llm = ChatOllama(model='deepseek-r1:8b')
#llm = ChatOllama(model="phi4-mini:latest", temperature=0)
llm = ChatOllama(model="qwen3:4b-instruct")
MINIMUM_VECTOR_SIMILARITY = 0.50

class State(TypedDict):
    messages: List[AnyMessage | str]
    task_history: List[Task]
    references: dict
    user_request: str
    ai_recommendation: str
    web_search_attempted: bool
    supervisor_call_count: int

def user_dialogue(messages):
    """최근 사용자 발언과 그 직전 문답만 발언 순서대로 전달한다."""
    dialogue = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            role = "사용자"
        elif getattr(message, "name", None) == "communicator":
            role = "팀"
        else:
            continue
        content = message.content if not dialogue else message.content[-400:]
        dialogue.append(f"{role}: {content}")
        if len(dialogue) == 3:
            break
    return "\n".join(reversed(dialogue))


def turn_progress(messages):
    """이번 요청에서 완료한 목차 작성과 최근 벡터·웹 검색 결과를 전달한다."""
    progress = {}
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        for tag in ("[Content Strategist]", "[VECTOR SEARCH AGENT]", "[WEB SEARCH AGENT]"):
            if tag not in progress and isinstance(message, AIMessage) and message.content.startswith(tag):
                progress[tag] = message.content[:400]
    return "\n".join(reversed(progress.values())) or "아직 수행한 작업 없음"


def outline_headings():
    outline = get_outline(current_path)
    headings = [line for line in outline.splitlines() if line.lstrip().startswith("#")]
    return ("\n".join(headings) or outline)[:600]


def reference_excerpts(references):
    docs = references.get("docs", [])
    if not docs:
        return "확보한 자료 없음"
    excerpts = []
    for doc in docs[:4]:
        source = doc.metadata.get("source", "")
        excerpts.append(f"{doc.page_content[:350]}\n출처: {source}")
    return f"전체 {len(docs)}개 중 {len(excerpts)}개 발췌\n" + "\n\n".join(excerpts)


def business_analyst(state: State):
    print("\n\n================== BUSINESS ANALYST ==================")

    business_analyst_system_prompt = PromptTemplate.from_template(
        """
        사용자와 팀의 대화에서 최신 요청과 유지해야 할 조건을 파악하라.
        진행 상황과 피드백을 보고 목표와 다음 작업을 사용자 언어로 한 문장씩 작성하라.
        목차가 완성되면 결과를 보고한다. 본문 집필 요청은 커뮤니케이터에게 전달한다.
        사용자와 팀의 대화: {dialogue}
        이전 요구사항: {previous_user_request}
        현재 목차 제목들: {outline}
        이번 요청 진행 상황: {progress}
        최근 작업 피드백: {ai_recommendation}
        참고자료 발췌: {references}
        """
    )

    # 분석 결과는 다음 노드들의 입력에 들어가는 짧은 작업 지시다.
    analyst_llm = llm.model_copy(update={"num_predict": 256})
    ba_chain = business_analyst_system_prompt | analyst_llm | StrOutputParser()

    messages = state["messages"]
    inputs = {
        "ai_recommendation": state.get("ai_recommendation") or "없음",
        "previous_user_request": state.get("user_request") or "없음",
        "references": reference_excerpts(state.get("references", {})),
        "outline": outline_headings(),
        "progress": turn_progress(messages),
        "dialogue": user_dialogue(messages),
    }
    user_request = ba_chain.invoke(inputs)

    business_analyst_message = f"[Business Analyst] {user_request}"
    print(business_analyst_message)
    messages.append(AIMessage(business_analyst_message))

    save_state(current_path, state)

    return {"messages" : messages, "user_request": user_request, "ai_recommendation": ""}


def supervisor(state: State):
    print("\n\n================== SUPERVISOR ==================")

    supervisor_system_prompt = PromptTemplate.from_template(
        """
        너는 책 집필 팀의 supervisor다. 가장 최근 사용자 요청을 기준으로 다음에 실행할 에이전트 하나를 고른다.
        이전 대화와 목차는 요청의 맥락을 파악하는 데 사용한다. 기존 목차는 사용자의 요청에 따라 수정할 수 있는 초안이다.

        supervisor가 활용할 수 있는 agent는 다음과 같다.
        - content_strategist: 작성 또는 수정 요청이 명확하고 필요한 정보가 확보됐을 때 목차를 작성한다.
        - communicator: 인사나 일반 질문에 답하고, 목차 작성 결과를 보고하거나 불명확한 요구사항을 확인한다.
        - vector_search_agent: 현재 요청에 자료 조사가 필요할 때 벡터 DB를 검색한다. 검색 결과가 부족하면 그래프가 웹 검색으로 이어진다.
        
        Task 하나를 반환한다. agent에는 선택한 에이전트 이름을 적고, description에는 이번에 할 일을 한 문장으로 적는다.
        done은 false, done_at은 빈 문자열로 반환한다.
        -----------------------------
        사용자와 팀의 대화: {dialogue}
        분석가가 정리한 요청과 다음 작업: {user_request}
        이번 요청 진행 상황: {progress}
        현재 목차 제목들: {outline}
        목차 리뷰 후 필요한 보완이 없으면 communicator로 보고한다. 기존 목차 조회도 communicator가 답한다.
        본문 집필 요청도 communicator로 보내 현재 지원하는 작업 범위를 안내한다.
        """
    )

    messages = state.get("messages", [])
    supervisor_call_count = state.get("supervisor_call_count", 0)
    if supervisor_call_count>2:
        print("Supervisor 호출 횟수 초과: Communicator 호출")
        task = Task(
            agent="communicator",
            done=False,
            description="현재까지의 진행 상황을 사용자에게 보고한다.",
            done_at="",
        )
    else:
        inputs = {
            "dialogue": user_dialogue(messages),
            "user_request": state.get("user_request", ""),
            "progress": turn_progress(messages),
            "outline": outline_headings(),
        }
        supervisor_llm = llm.model_copy(update={"num_predict": 256})
        supervisor_chain = supervisor_system_prompt | supervisor_llm.with_structured_output(Task)
        task = supervisor_chain.invoke(inputs)
        if task.agent == "web_search_agent":
            task = task.model_copy(update={"agent": "vector_search_agent"})
    
    task_history = state.get("task_history", [])
    task_history.append(task)

    supervisor_message = AIMessage(f"[Supervisor] {task}")
    messages.append(supervisor_message)
    print(supervisor_message.content)

    return { "messages" : messages, "task_history" : task_history, "supervisor_call_count" : supervisor_call_count + 1}

def supervisor_router(state: State):
    task = state["task_history"][-1]
    return task.agent

def vector_search_agent(state: State):
    print("\n\n================= VECTOR SEARCH AGENT =================")

    tasks = state.get("task_history", [])
    task = tasks[-1]
    if task.agent != "vector_search_agent":
        raise ValueError(f"Vector Search Agent가 아닌 agent가 Vector Search Agent를 시도하고 있습니다.\n {task}")

    vector_search_system_prompt = PromptTemplate.from_template(
        """
        검색 목적에 맞는 검색어로 retrieve를 호출하라.
        검색 목적: {mission}
        최근 검색어: {queries}
        목차 제목들: {outline}
        """
    )

    mission = task.description
    references = state.get("references", {"queries":[],"docs":[]})
    messages = state["messages"]
    inputs = {
        "mission": mission,
        "queries": references["queries"][-5:],
        "outline": outline_headings(),
    }

    llm_with_retriever = llm.bind_tools([retrieve])
    vector_search_chain = vector_search_system_prompt | llm_with_retriever

    search_plans = vector_search_chain.invoke(inputs)
    search_arguments = [call["args"] for call in search_plans.tool_calls] or [{"query": mission}]
    queries = []
    missing_queries = []
    results_by_query = []
    for args in search_arguments:
        query = args["query"]
        documents = retrieve.invoke({**args, "minimum_similarity": MINIMUM_VECTOR_SIMILARITY})

        queries.append(query)
        results_by_query.append(documents)
        if not documents:
            missing_queries.append(query)

    unique_docs = []
    unique_page_contents = set()

    # 각 검색어의 1순위 결과를 먼저 모아 한 검색어가 발췌를 독점하지 않게 한다.
    matched_docs = [doc for rank in zip_longest(*results_by_query) for doc in rank if doc is not None]
    for doc in matched_docs + references["docs"]:
        if doc.page_content not in unique_page_contents:
            unique_docs.append(doc)
            unique_page_contents.add(doc.page_content)
    references = {"queries": references["queries"] + queries, "docs": unique_docs}

    print("Queries:--------------------------")
    for query in queries:
        print(query)

    print("References:-----------------------")
    for doc in references["docs"]:
        print(doc.page_content[:100])
        print("------------------------")

    tasks[-1].done = True
    tasks[-1].done_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    matched_count = len({doc.page_content for doc in matched_docs})
    msg_str = f"[VECTOR SEARCH AGENT] 기준을 통과한 문서 조각: {matched_count}건. 이번 검색어: {queries}."
    if missing_queries:
        msg_str += f" 관련 자료를 찾지 못한 검색어: {missing_queries}."
    print(msg_str)
    messages.append(AIMessage(msg_str))

    ai_recommendation = ""
    if missing_queries and not state.get("web_search_attempted", False):
        tasks.append(Task(
            agent="web_search_agent",
            done=False,
            description=f"{mission}\n벡터 DB에서 관련 자료를 찾지 못한 다음 검색어를 웹에서 찾아 보강한다: {missing_queries}",
            done_at="",
        ))
    elif not matched_docs:
        tasks.append(Task(
            agent="communicator",
            done=False,
            description="웹 검색 후 벡터 DB를 다시 검색했지만 이번 요청에 관련된 문서를 확보하지 못했음을 보고한다.",
            done_at="",
        ))
    else:
        ai_recommendation = "이번 검색 결과가 사용자 요구사항을 충족하는지 확인하고, 자료가 충분하면 목차를 작성한다."

    return {"messages":messages, "task_history":tasks, "references": references, "ai_recommendation":ai_recommendation}

def vector_search_router(state: State):
    next_task = state["task_history"][-1]
    if next_task.agent in ("web_search_agent", "communicator") and not next_task.done:
        return next_task.agent
    return "business_analyst"

def content_strategist(state: State):
    print("\n\n================= CONTENT STRATEGIST =================")
    task_history = state.get("task_history", [])
    if task_history == []:
        raise IndexError(f"Communicator 의 Task가 잘못 구성되었습니다. \n {state}")

    task = task_history[-1]
    if task.agent != "content_strategist":
        raise ValueError(f"Content Strategist가 아닌 agent가 목차 작성을 시도하고 있습니다. \n {task}")

    content_strategist_system_prompt = PromptTemplate.from_template(
        """
        너는 책의 목차를 작성하는 콘텐츠 전략가다. 사용자 요구사항과 이번 작업에 맞는 Markdown 목차 하나를 작성한다.
        기존 목차에서 일부만 바꾸라는 요청은 해당 항목만 교체하고, 나머지 줄은 원문 그대로 옮긴다.

        - 새 목차를 쓸 때는 사용자 분량 요청과 템플릿의 DONE 구분자 앞 형식을 따른다. 분량 지정이 없으면 본문을 3~6장, 장마다 2~3절로 구성한다.
        - 새로 쓴 절은 제목으로 정리하고, 설명이 필요하면 핵심을 한 줄로 덧붙인다.
        - 참고문헌이 필요하면 제공된 참고 자료에서 관련 있는 URL만 사용한다. 사용할 출처가 없으면 참고문헌을 생략한다.
        - 출력에는 완성된 목차와 필요한 참고문헌만 포함한다. 템플릿의 HTML 주석과 작성 안내는 생략한다. 후기와 평가는 목차 리뷰어가 담당한다.

        사용자 요구사항: {user_request}
        이번 작업: {task}
        기존 목차: {outline}
        사용자와 팀의 대화: {dialogue}
        참고 자료: {references}
        목차 템플릿: {outline_template}

        책 제목부터 시작하여 각 항목을 한 번씩 작성한다.
        마지막 줄에 ----------: DONE :----------을 단독으로 한 번 쓰고 그 줄에서 응답을 끝낸다.
        """
    )
    content_strategist_chain = content_strategist_system_prompt | llm | StrOutputParser()

    user_request = state.get("user_request", "")
    messages = state["messages"]
    outline = get_outline(current_path)
    with open(f"{current_path}/data/outline_template.md",'r',encoding="utf-8") as f:
        outline_template = f.read()

    inputs = {
        "user_request" : user_request,
        "task" : task.description,
        "dialogue": user_dialogue(messages),
        "outline" : outline,
        "references": reference_excerpts(state.get("references", {})),
        "outline_template" : outline_template,
    }

    gathered = ''
    for chunk in content_strategist_chain.stream(inputs):
        gathered+=chunk
        print(chunk, end='')

    print()

    if gathered is None:
        raise RuntimeError("Communicator가 응답을 생성하지 못했습니다.")

    save_outline(current_path, gathered)

    if "----------: DONE :----------" in gathered:
        review = gathered.split("----------: DONE :----------")[1]
    else:
        review = gathered[-200:]

    content_strategist_message = f"[Content Strategist] 목차 작성 완료: outline 작성 완료\n {review}"
    #print(content_strategist_message)
    messages.append(AIMessage(content_strategist_message))

    task_history[-1].done = True
    task_history[-1].done_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # new_task = Task(
    #     agent = "communicator",
    #     done=False,
    #     description="AI 팀의 진행 상황을 사용자에게 보고하고, 사용자의 의견을 파악하기 위해 대화를 나눈다.",
    #     done_at=""
    # )
    # task_history.append(new_task)
    # print(new_task)

    return {"messages": messages, "task_history" : task_history}

def outline_reviewer(state: State):
    print("\n\n============ OUTLINE REVIEWER ============")

    outline_reviewer_system_prompt = PromptTemplate.from_template(
        """
        너는 AI팀의 목차 리뷰어로서, AI팀이 작성한 목차(outline)를 검토하고 문제점을 지적한다.
        
        -outline이 사용자의 요구사항으르 충족시키는지 여부
        -outline의 논리적인 흐름이 적절한지 여부
        -근거에 기반하지 않은 내용이 있는지 여부
        -주어진 참고자료(references)를 충분히 활용했는지 여부
        -참고자료가 충분한지, 혹은 잘못된 참고자료가 있는지 여부
        -example.com 같은 더미 URL이 있는지 여부
        -실제 페이지 URL이 아닌 대표 URL로 되어있는 경우 삭제 해야 함. : 어떤 URL이 삭제되어야 하는지 명시.
        -기타 리뷰 사항

        결론과 다음 작업을 먼저 쓰고, 수정할 부분이나 부족한 근거만 세 문장 이내로 적어라.
        추가 조사가 필요하면 vector_search_agent, 보고할 준비가 됐으면 communicator를 제안하라.

        ----------------------------
        user_request:{user_request}
        ----------------------------
        references:{references}
        ----------------------------
        outline:{outline}
        ----------------------------
        사용자와 팀의 대화: {dialogue}
        """
    )

    user_request = state.get("user_request", None)
    outline = get_outline(current_path)
    references = state.get("references", {"queries": [], "docs":[]})
    messages = state.get("messages", [])

    inputs = {
        "user_request":user_request,
        "references": reference_excerpts(references),
        "outline":outline,
        "dialogue": user_dialogue(messages),
    }

    outline_reviewer_chain = outline_reviewer_system_prompt | llm
    review = outline_reviewer_chain.stream(inputs)

    gathered = None
    for chunk in review:
        print(chunk.text, end='')
        if gathered is None:
            gathered = chunk
        else:
            gathered += chunk

    if '[OUTLINE REVIEW AGENT]' not in gathered.content:
        gathered.content = f"[OUTLINE REVIEW AGENT] {gathered.content}"

    print(gathered.content)
    messages.append(gathered)

    ai_recommendation = gathered.content

    return {"messages" : messages, "ai_recommendation": ai_recommendation }

def communicator(state: State):
    print("\n\n============ COMMUNICATOR ============")

    task_history = state.get("task_history", [])
    if task_history == []:
        raise IndexError(f"Communicator 의 Task가 잘못 구성되었습니다. \n {state}")
    task = task_history[-1]
    if task.agent != "communicator":
        raise ValueError(f"Communicator가 아닌 agent가 대화를 시도하고 있습니다. \n {task}")
    
    communicator_system_prompt = PromptTemplate.from_template(
        """
        너는 책을 쓰는 AI 팀의 커뮤니케이터로서,
        AI 팀의 진행 상황을 사용자에게 보고하고, 사용자의 의견을 파악하기 위해 대화를 나눈다.

        사용자도 outline(목차)을 이미 보고 있으므로, 다시 출력할 필요는 없다.
        작업 지시와 기록된 검색 결과를 근거로 답한다. 관련 자료가 0건이면 자료를 확보하지 못했다고 알린다.
        
        작업 지시: {task_description}
        outline: {outline}
        --------------------------------
        사용자와 팀의 대화: {dialogue}
        사용자 요구사항과 분석가의 판단: {user_request}
        이번 요청 진행 상황: {progress}
        사용자가 지정한 언어와 분량에 맞춰 최신 질문에 답한다.
        제목만 묻는 경우 현재 목차의 책 제목 한 줄만 반환한다.
        """
    )

    system_chain = communicator_system_prompt | llm

    messages = state["messages"]
    inputs = {
        "dialogue": user_dialogue(messages),
        "user_request": state.get("user_request", ""),
        "progress": turn_progress(messages),
        "outline": get_outline(current_path),
        "task_description": task.description,
    }

    gathered = None

    print("\nAI\t: ", end='')
    for chunk in system_chain.stream(inputs):
        print(chunk.text, end='')

        if gathered is None:
            gathered = chunk
        else:
            gathered += chunk

    if gathered is None:
        raise RuntimeError("Communicator가 응답을 생성하지 못했습니다.")

    gathered.name = "communicator"
    messages.append(gathered)

    task_history[-1].done = True
    task_history[-1].done_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return {"messages" : messages, "task_history":task_history, "supervisor_call_count" : 0}

def web_search_agent(state: State):
    print("\n\n=================== WEB SEARCH AGENT ===================")

    tasks = state.get("task_history", [])
    task = tasks[-1]

    if task.agent != "web_search_agent":
        raise ValueError(f"Web Search Agent가 아닌 agent가 Web Search Agent를 시도하고 있습니다.\n {task}")

    web_search_system_prompt = PromptTemplate.from_template(
        """
        너는 다른 AI Agent 들이 수행한 작업을 바탕으로,
        목차(outline) 작성에 필요한 정보를 웹 검색을 통해 찾아내는 Web Search Agent이다.

        현재 부족한 정보를 검색하고, 복합적인 질문은 나눠서 검색하라.

        - 검색 목적: {mission}
        ----------------------------
        - 최근 검색어: {queries}
        - 목차 제목들: {outline}
        ----------------------------
        - 현재 시각: {current_time}
        ----------------------------

        반드시 web_search함수를 호출한다.
        """
    )

    messages = state.get("messages", [])

    inputs = {
        "mission": task.description,
        "queries": state.get("references", {}).get("queries", [])[-5:],
        "outline": outline_headings(),
        "current_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    llm_with_web_search = llm.bind_tools([web_search])
    web_search_chain = web_search_system_prompt | llm_with_web_search
    search_plans = web_search_chain.invoke(inputs)

    queries = list(dict.fromkeys(call["args"]["query"] for call in search_plans.tool_calls)) or [task.description]
    result_count = 0
    for query in queries:
        print("--------------- web search ---------------", query)
        results, json_path = web_search.invoke({"query": query})
        print('json_path:', json_path)
        add_web_pages_json_to_chroma(json_path)
        result_count += len(results)

    tasks[-1].done = True
    tasks[-1].done_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    new_task = Task(
        agent="vector_search_agent",
        done=False,
        description=f"웹에서 보강을 시도한 다음 검색어로 벡터 DB를 다시 검색한다: {queries}",
        done_at=""
    )
    tasks.append(new_task)

    msg_str = f"[WEB SEARCH AGENT] 검색어: {queries}, 웹 결과: {result_count}건."
    messages.append(AIMessage(msg_str))

    return {"messages": messages, "task_history": tasks, "web_search_attempted": True}
    
graph_builder = StateGraph(State)
graph_builder.add_node("business_analyst", business_analyst)
graph_builder.add_node("supervisor", supervisor)
graph_builder.add_node("communicator", communicator)
graph_builder.add_node("content_strategist", content_strategist)
graph_builder.add_node("outline_reviewer", outline_reviewer)
graph_builder.add_node("vector_search_agent", vector_search_agent)
graph_builder.add_node("web_search_agent", web_search_agent)

graph_builder.add_edge(START, "business_analyst")
graph_builder.add_edge("business_analyst", "supervisor")
graph_builder.add_conditional_edges(
    "supervisor",
    supervisor_router,
    {
        "content_strategist": "content_strategist",
        "communicator" : "communicator",
        "vector_search_agent" : "vector_search_agent",
    }
)
graph_builder.add_edge("content_strategist", "outline_reviewer")
graph_builder.add_edge("outline_reviewer", "business_analyst")
graph_builder.add_edge("web_search_agent", "vector_search_agent")
graph_builder.add_conditional_edges(
    "vector_search_agent",
    vector_search_router,
    {
        "web_search_agent": "web_search_agent",
        "business_analyst": "business_analyst",
        "communicator": "communicator",
    },
)
graph_builder.add_edge("communicator", END)

graph = graph_builder.compile()

graph.get_graph().draw_mermaid_png(output_file_path=absolute_path.replace('.py','.png'))

state = State(
    messages= [
        SystemMessage(
            f"""
            너희 AI들은 사용자의 요구에 맞는 책을 쓰는 작가 팀이다.
            사용자가 사용하는 언어로 대화하라.

            현재 시각은 {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}이다.
            """
        )
    ],
    task_history=[],
    references={"queries": [], "docs": []},
    user_request="",
    web_search_attempted=False,
)

while True:
    user_input = input("\nUser\t: ").strip()

    if user_input.lower() in ['exit', 'q','quit']:
        print("종료")
        break

    state["messages"].append(HumanMessage(user_input))
    state["web_search_attempted"] = False
    state = graph.invoke(state)

    print("\n------------------------------------ MESSAGE COUNT\t", len(state["messages"]))
    save_state(current_path, state)
