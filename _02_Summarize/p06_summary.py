from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

def summarize_txt(file_path : str):
    client = OpenAI(api_key=os.getenv("GEMINI_API_KEY"), base_url = os.getenv("GEMINI_API_BASE_URL"))
    with open(file_path, "r", encoding="utf-8") as txt_file:
        txt = txt_file.read()

    system_prompt = f'''다음 글을 요약해야해. 아래 글을 읽고 저자의 문제 인식과 주장을 파악하고, 주요 내용을 요약하라.
    
    작성해야 하는 포맷은 다음과 같다.
    
    # 제목
    # 저자의 문제 인식 및 주장 (15문장 이내)
    # 저자 소개

    ================ 이하 텍스트 ================
    '''

    print(system_prompt)
    print('=============== 요약 시작 ===============')

    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": txt}
        ])

    return response.choices[0].message.content

if __name__ == "__main__":
    file_path = "./data/과정기반 작물모형을 이용한 웹 기반 밀 재배관리 의사결정 지원시스템 설계 및 구축.txt"
    summary = summarize_txt(file_path)
    print(summary)

    with open("./data/summary.txt", "w", encoding="utf-8") as summary_file:
        summary_file.write(summary)