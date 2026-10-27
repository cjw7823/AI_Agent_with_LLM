from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_API_BASE_URL")
)

def get_ai_response(user_input):
    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        temperature=0.9,
        messages=user_input
    )
    return response.choices[0].message.content

messages = [ {"role": "system", "content": "너는 사용자를 도와주는 전문가야. 사용자의 질문에 정확하게 답변해줘."} ]

while True:
    user_input = input("사용자: ")

    if user_input == "exit":
        break

    messages.append({"role": "user", "content": user_input})
    ai_response = get_ai_response(messages)
    messages.append({"role": "assistant", "content": ai_response})
    print("AI: " + ai_response) 