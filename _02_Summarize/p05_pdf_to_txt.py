import pymupdf
import os

def pdf_to_text(pdf_file_path:str):
    doc = pymupdf.open(pdf_file_path)

    header_height = 80
    footer_height = 80

    full_text = ""

    for page in doc:
        rect  = page.rect
        header = page.get_text(clip=(0,0,rect.width,header_height))
        footer = page.get_text(clip=(0, rect.height-footer_height, rect.width, rect.height))
        text = page.get_text(clip=(0, header_height, rect.width, rect.height-footer_height))

        full_text+=text + '\n-----------------------------------------------\n'

    pdf_file_name = os.path.basename(pdf_file_path)
    pdf_file_name = os.path.splitext(pdf_file_name)[0]

    txt_file_path = f"./data/{pdf_file_name}.txt"

    with open(txt_file_path, "w", encoding="utf-8") as txt_file:
        txt_file.write(full_text)
    
    return txt_file_path


if __name__ == "__main__":
    pdf_file_path = "./data/과정기반 작물모형을 이용한 웹 기반 밀 재배관리 의사결정 지원시스템 설계 및 구축.pdf"
    txt_file_path = pdf_to_text(pdf_file_path)
    print(f"Text extracted and saved to: {txt_file_path}")
    