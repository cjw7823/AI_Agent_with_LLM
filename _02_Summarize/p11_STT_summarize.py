import pandas as pd

meeting_note_csv_path = "./data/guitar_final.csv"
df_rttm = pd.read_csv(meeting_note_csv_path, sep="|")

name_dict = {
    "SPEAKER_00": "AI",
    "SPEAKER_01": "이성용",
}

df_rttm["name"] = df_rttm["speaker_id"].apply(lambda x: name_dict[x])

meeting_note_txt = df_rttm[['start', 'end', 'name', 'text']].to_json(orient='records',force_ascii=False)

system_prompt = f'''
너는 회의 내용을 요약하는 봇이다. 아래 회의록을 읽고 주요 내용을 요약해라.
결과는 마크다운 형식으로 작성한다.

아래 형식에 맞춰 작성.

# 회의 제목

## 주요 내용

## 참석자별 입장

## 결정 사항

================이하 회의록================
'''

from openai import OpenAI
from dotenv import load_dotenv
import os
import time

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
base_url = os.getenv("GEMINI_API_BASE_URL")

client = OpenAI(api_key=api_key, base_url=base_url)

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    temperature=0.1,
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": meeting_note_txt},
    ]
)

summary = response.choices[0].message.content
summary = summary.strip()

# with open('./data/guitar_summary.md', 'w', encoding='utf-8') as f:
#     f.write(summary)


#STT를 AI로 교정하기
df_meeting_note = df_rttm[['start', 'end', 'name', 'text']].copy()
df_meeting_note.dropna(inplace=True)

meeting_note_dict = df_meeting_note.to_dict(orient='records')
#print(meeting_note_dict)

for row in meeting_note_dict:
    if not isinstance(row['text'], str):
        continue

    correction_system_prompt = f'''
        너는 주어진 회의 녹취록을 수정 및 보완한다.
        주어진 회의 녹취록은 STT로 작성된 결과이므로 이 중 오류가 있는 부분을 찾아내야 한다. 그 후 수정하라.
        표현, 말투는 최대한 원본과 일치하도록 유지하되, 잘못 받아적은 내용을 수정하라.
        원본의 내용을 최대한 살리되, 잘못된 내용만 수정하라.
        어떤 경우에는 A라는 사람이 말한 내용을 B가 말한 것으로 잘못 기록된 경우도 있을 수 있다. 이런 경우에는 문맥을 고려하여 수정하라.

        원본 내용 중 빠지거나, 추가되거나, 잘못 기록된 부분을 찾아내어 수정하라. 수정된 메시지 이외에는 아무것도 작성하지 마라.
        -------------------------
        회의 요약문 : {summary}
        -------------------------
        회의 녹취록 전문 : {df_meeting_note.to_json(orient='records', force_ascii=False)}
        -------------------------
        확인할 메시지 원본 : {row['text']}
    '''

    time.sleep(5)

    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        temperature=0.1,
        messages=[
            {"role": "system", "content": correction_system_prompt},
            {"role": "user", "content": ""},
            ]
    )

    correction = response.choices[0].message.content
    if ':' in correction:
        correction = correction.split(':')[-1]
        correction = correction.strip()

    print(row['name'])
    print(row['text'])
    print(correction)
    print('------------')

    row['corrected_text'] = correction

import json

with open('./data/guitar_meeting_note_corrected.json', 'w', encoding='utf-8') as f:
    json.dump(meeting_note_dict, f, ensure_ascii=False, indent=4)

md_template = ""

for row in meeting_note_dict:
    md_template += f"- **{row['name']}** : {row['corrected_text']}\n"

with open('./data/guitar_meeting_note_corrected.md', 'w', encoding='utf-8') as f:
    f.write(md_template)