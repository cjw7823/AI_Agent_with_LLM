from p05_pdf_to_txt import pdf_to_text
from p06_summary import summarize_txt

def summarize_pdf(pdf_file_path : str, output_file_path : str) -> str:
    txt_file_path = pdf_to_text(pdf_file_path)
    summary = summarize_txt(txt_file_path)
    print(summary)

    with open(output_file_path, "w", encoding="utf-8") as output_file:
        output_file.write(summary)

if __name__ == "__main__":
    pdf_file_path = "./data/과정기반 작물모형을 이용한 웹 기반 밀 재배관리 의사결정 지원시스템 설계 및 구축.pdf"
    summarize_pdf(pdf_file_path, "./data/summary.txt")