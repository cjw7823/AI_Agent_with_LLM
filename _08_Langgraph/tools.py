from tavily import TavilyClient
from langchain_core.tools import tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

from datetime import datetime
import json, os
absolute_path = os.path.abspath(__file__)
current_path = os.path.dirname(absolute_path)

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# embedding = GoogleGenerativeAIEmbeddings(
#     model="models/gemini-embedding-001",
#     google_api_key=os.getenv("GEMINI_API_KEY")
# )

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
)

persist_directory = f"{current_path}/data/chroma_store"

vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embedding)

@tool
def web_search(query: str):
    """
    주어진 query에 대해 웹 검색을 하고 결과를 반환한다.

    Args:
        query(str): 검색어

    Returns:
        dict: 검색 결과
    """
    client = TavilyClient()

    content = client.search(
        query,
        search_depth="advanced",
        include_raw_content=True,
    )

    results = content["results"]

    for result in results:
        if result["raw_content"] is None:
            try:
                result["raw_content"] = load_web_page(result["url"])
            except Exception as e:
                print(f"Error loading page : {result["url"]}")
                print(e)
                result["raw_content"] = result["content"]

    resources_json_path = f'{current_path}/data/resources_{datetime.now().strftime("%Y_%m%d_%H%M%S")}.json'
    with open(resources_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    return results, resources_json_path

def load_web_page(url:str):
    loader = WebBaseLoader(url, verify_ssl=False)
    content = loader.load()

    raw_content = content[0].page_content.strip()
    while '\n\n\n' in raw_content or '\t\t\t' in raw_content:
        raw_content = raw_content.replace('\n\n\n', '\n\n')
        raw_content = raw_content.replace('\t\t\t', '\t\t')

    return raw_content

def web_page_to_document(web_page):
    if len(web_page['raw_content']) > len(web_page['content']):
        page_content = web_page["raw_content"]
    else:
        page_content = web_page['content']

    document = Document(
        page_content=page_content,
        metadata = {
            'title' : web_page['title'],
            'source' : web_page['url'],
        }
    )
    return document

def web_page_json_to_documents(json_file):
    with open(json_file, 'r', encoding='utf-8') as f:
        resources = json.load(f)

    documents = []
    for web_page in resources:
        document = web_page_to_document(web_page)
        documents.append(document)

    return documents

def split_documents(documents, chunk_size= 1000, chunk_overlap = 100):
    print('Splitting documents...')
    print(f"{len(documents)}개의 문서를 {chunk_size}자 크기로 중첩 {chunk_overlap}자로 분할합니다.\n")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size, chunk_overlap=chunk_overlap)
    splits = text_splitter.split_documents(documents)

    print(f"총 {len(splits)}개의 문서로 분할되었습니다.")
    return splits

def documents_to_chroma(documents, chunk_size= 1000, chunk_overlap = 100):
    print("Documents를 Chroma DB에 저장합니다.")

    urls = [document.metadata['source'] for document in documents]

    stored_metadatas = vectorstore._collection.get()['metadatas']
    stored_web_urls = [metadata['source'] for metadata in stored_metadatas]
    new_urls = set(urls) - set(stored_web_urls)
    new_documents = []

    for document in documents:
        if document.metadata["source"] in new_urls:
            new_documents.append(document)
            print(document.metadata)

    splits = split_documents(new_documents, chunk_overlap=chunk_overlap, chunk_size=chunk_size)

    if splits:
        vectorstore.add_documents(splits)
    else:
        print("No new urls to process")

def add_web_pages_json_to_chroma(json_file, chunk_size= 1000, chunk_overlap = 100):
    documents = web_page_json_to_documents(json_file)
    documents_to_chroma(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

@tool
def retrieve(query: str, top_k: int = 5, minimum_similarity: float | None = None):
    """
    벡터 DB에서 관련 문서를 찾고, 기준값이 주어지면 코사인 유사도가 그 이상인 문서만 반환한다.
    """
    if minimum_similarity is None:
        retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
        return retriever.invoke(query)

    query_embedding = embedding.embed_query(query)
    results = vectorstore._collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "embeddings"],
    )
    ids = results["ids"][0]
    if not ids:
        return []

    similarities = cosine_similarity([query_embedding], results["embeddings"][0])[0]
    documents = []
    for content, metadata, doc_id, similarity in zip(
        results["documents"][0],
        results["metadatas"][0],
        ids,
        similarities,
        strict=True,
    ):
        if content and content.strip() and similarity >= minimum_similarity:
            documents.append(Document(page_content=content, metadata=metadata or {}, id=doc_id))
    return documents

if __name__ =="__main__":
    # results, resources_json_path = web_search.invoke("2026년 한국 영화 시장 전망")
    # print(results)
    # documents = web_page_json_to_documents(f'{current_path}/data/resources_2026_1208_170303.json')
    # splits = split_documents(documents)
    # print(splits)
    # add_web_pages_json_to_chroma(f"{current_path}/data/resources_2026_1208_170303.json")
    retrieved_docs = retrieve.invoke({"query" : "한국 경제 위험 요소"})
    print(retrieved_docs)
