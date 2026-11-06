from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

messages = [
    SystemMessage("너는 사용자를 도와주는 상담사야.")
]

while True:
    user_input = input("사용자: ")
    if user_input == "exit":
        break

    messages.append(HumanMessage(user_input))
    ai_response = model.invoke(messages)#반환값이 AIMessage
    messages.append(ai_response)

    print(f"AI: {ai_response.content}")