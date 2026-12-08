"""기존 Chroma RAG를 사용하는 콘솔용 대화 래퍼."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

load_dotenv()

# Whisper/Unity 등과 GPU를 공유할 수 있도록 임베딩은 CPU 사용을 기본값으로 둔다.
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi4-mini")
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(Path(__file__).resolve().parent / "../chroma_store")))

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": EMBEDDING_DEVICE},
)

llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)

if not CHROMA_DIR.is_dir():
    raise FileNotFoundError(
        f"Chroma DB 경로가 없습니다: {CHROMA_DIR}\n"
        "retriever.py 옆에 chroma_store 폴더를 두거나 CHROMA_DIR 환경변수를 설정하세요."
    )

vectorstore = Chroma(
    persist_directory=str(CHROMA_DIR),
    embedding_function=embedding,
)

doc_count = vectorstore._collection.count()  # 기존 retriever.py와 동일한 카운트 확인
print(f"Chroma: {CHROMA_DIR} ({doc_count} documents)")
if doc_count == 0:
    raise RuntimeError("Chroma DB가 비어 있습니다. 기존 chroma_store 경로를 확인하세요.")

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

question_answering_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        너는 ChromaDB 기반 RAG 시스템의 답변 생성 모델이다.

        외부 검색 시스템이 검색한 문서가 아래 Context에 제공된다.
        너는 Context를 직접 검색하는 것이 아니라 전달받아 사용한다.

        규칙:
        1. 질문에 답할 때 제공된 Context를 우선 사용한다.
        2. Context에 근거가 없다면 정보가 부족하다고 답한다.
        3. Context에 없는 사실이나 수치를 만들어내지 않는다.
        4. 한국어로 답변한다.
        5. 검색 기능이 없다는 일반적인 설명으로 답변을 회피하지 않는다.
        실제 문서 검색 여부는 애플리케이션이 판단한다.

        Context:
        {context}
        """
    ),
    MessagesPlaceholder(variable_name="messages"),
])

document_chain = (
    create_stuff_documents_chain(llm, question_answering_prompt)
    | StrOutputParser()
)

query_augmentation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "대화를 참고하여 마지막 사용자 질문을 문서 검색에 적합한 독립적인 한국어 질문 "
        "한 문장으로 바꿔라. 검색 질문만 출력하라.",
    ),
    MessagesPlaceholder(variable_name="messages"),
])
query_augmentation_chain = query_augmentation_prompt | llm | StrOutputParser()


class RagChat:
    """실행 중 대화 이력을 유지하면서 문서 검색과 답변 생성을 수행한다."""

    def __init__(self):
        self.history = [
            SystemMessage(content="너는 참고 문서에 근거해 한국어로 답하는 AI 도우미다.")
        ]

    def ask(self, question: str) -> str:
        user_message = HumanMessage(content=question)
        messages = [*self.history, user_message]

        search_query = query_augmentation_chain.invoke({"messages": messages}).strip()
        docs = retriever.invoke(search_query or question)

        # RAG 검색 결과 확인
        print(f"\n[RAG] 검색 질문: {search_query}")
        print(f"[RAG] 검색 문서 수: {len(docs)}")

        for i, doc in enumerate(docs, 1):
            print(f"\n--- 문서 {i} ---")
            print("출처:", doc.metadata.get("source", "알 수 없음"))
            #print("내용:", doc.page_content[:500])

        if docs:
            answer = document_chain.invoke({
                "messages": messages,
                "context": docs,
            }).strip()
        else:
            answer = "관련 문서를 찾지 못해 답할 수 없습니다."

        self.history.extend([user_message, AIMessage(content=answer)])
        return answer
