import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
base_url = os.getenv("GEMINI_API_BASE_URL")

model = ChatGoogleGenerativeAI(
    model_name="gemini-3.5-flash-lite",
    temperature=0.7,
)

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
model.invoke([HumanMessage(content="안녕? 난 20살이야.")])
