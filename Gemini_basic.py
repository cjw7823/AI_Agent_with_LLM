from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    # 1. Google AI Studio에서 발급받은 무료 API 키 입력
    api_key= os.getenv("GEMINI_API_KEY"),
    # 2. 구글 공식 OpenAI 호환 엔드포인트 주소 입력
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "user", "content": "구글 API로 OpenAI 코드를 쓰고 있어요."}
    ]
)
print(response)

print('-----')
print(response.choices[0].message.content)