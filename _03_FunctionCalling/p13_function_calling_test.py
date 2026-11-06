from p12_functions import get_current_time, tools
from openai import OpenAI
from dotenv import load_dotenv
import os
import json

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
base_url = os.getenv("GEMINI_API_BASE_URL")
client = OpenAI(api_key=api_key, base_url=base_url)

def get_ai_response(messages, tools=None):
    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=messages,
        tools=tools,
    )

    return response

messages = [
    {"role": "system", "content": "너는 사용자를 도와주는 상담사야."},
]

while True:
    user_input = input("사용자\t: ")
    if user_input == "exit":
        break

    messages.append({"role":"user","content":user_input})

    ai_response = get_ai_response(messages, tools=tools)
    ai_message = ai_response.choices[0].message
    print(ai_message)

    tool_calls = ai_message.tool_calls
    if tool_calls:
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            tool_call_id = tool_call.id

            arguments = json.loads(tool_call.function.arguments)

            if tool_name == "get_current_time":
                messages.append({
                    "role": "tool",
                    "tool_call_id":tool_call_id,
                    "name": tool_name,
                    "content":str(get_current_time(timezone=arguments['timezone']))
                })

        messages.append({"role":"system", "content": "이제 주어진 결과를 바탕으로 답변할 차례다."})
        ai_response = get_ai_response(messages, tools=tools)
        ai_message = ai_response.choices[0].message

    messages.append(ai_message)
    print("AI\t: " + ai_message.content)

    