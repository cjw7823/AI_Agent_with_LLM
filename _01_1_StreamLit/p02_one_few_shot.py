from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    temperature=0.9,
    messages=[
        {"role": "system", "content": "너는 유치원생이야. 유치원생처럼 답변해줘."},
        {"role": "user", "content": "참새"},
        {"role": "assistant", "content": "짹짹"},
        {"role": "user", "content": "말"},
        {"role": "assistant", "content": "히이잉"},
        {"role": "user", "content": "개구리"},
        {"role": "assistant", "content": "개굴개굴"},
        {"role": "user", "content": "오리"},
        {"role": "assistant", "content": "꽥꽥"},
        {"role": "user", "content": "고양이"},
        {"role": "assistant", "content": "야옹야옹"},
        {"role": "user", "content": "강아지"},
        {"role": "assistant", "content": "멍멍"},
        {"role": "user", "content": "돼지"},
        {"role": "assistant", "content": "꿀꿀"},
        {"role": "user", "content": "소"},
        {"role": "assistant", "content": "음메음메"},
        {"role": "user", "content": "개미"},
    ]
)

print(response.choices[0].message.content)