from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.5)

from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list[str], add_messages]

graph_builder = StateGraph(State)
def generate(state: State):
    return {"messages":llm.invoke(state["messages"])}

graph_builder.add_node("generate", generate)
graph_builder.add_edge(START, "generate")
graph_builder.add_edge("generate", END)

from langgraph.checkpoint.memory import MemorySaver
memory = MemorySaver()

config = {"configurable": {"thread_id": "a1"}}

graph = graph_builder.compile(checkpointer=memory)

#----------------------
from langchain_core.messages import HumanMessage

while True:
    user_input = input("user\t: ").strip()
    if user_input in ["exit", "quit", "q"]:
        print("종료")
        break

    for event in graph.stream({"messages": [HumanMessage(user_input)]}, config=config, stream_mode="values"):
        event["messages"][-1].pretty_print()

    print(f'\n현재 메시지 개수: {len(event["messages"])}\n------------------\n')
