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
    temperature=0.9,
    messages=[
        {"role": "system", "content": "너는 백설공주 이야기 속의 마법 거울이야. 그 이야기의 캐릭터에 부합하게 답변해줘."},
        {"role": "user", "content": "세상에서 누가 제일 아름답니?"},
    ]
)
print(response)

print('-----')
print(response.choices[0].message.content)