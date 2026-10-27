import pandas as pd
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from pyannote.audio import Pipeline
from dotenv import load_dotenv
import os

def whisper_stt(audio_file_path: str, output_file_path: str="./output.csv"):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model_id = "openai/whisper-large-v3-turbo"

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
        return_timestamps=True,
        chunk_length_s=10,
        stride_length_s=2,
    )

    result = pipe(audio_file_path)
    df = whisper_to_dataframe(result, output_file_path)

    return result, df

def whisper_to_dataframe(result, output_file_path: str="./output.csv"):
    start_end_text = []

    for chunk in result["chunks"]:
        start_time = chunk["timestamp"][0]
        end_time = chunk["timestamp"][1]
        text = chunk["text"].strip()
        start_end_text.append((start_time, end_time, text))
        df = pd.DataFrame(start_end_text, columns=["start_time", "end_time", "text"])
        df.to_csv(output_file_path, index=False, sep="|", encoding="utf-8")
        
    return df

def speaker_diarization(
        audio_file_path:str,
        output_rttm_file_path:str,
        output_csv_file_path:str):
    
    load_dotenv()

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1", 
        token = os.getenv("HUGGINGFACE_ACCESS_TOKEN")
        )
    
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))

    diarization = pipeline(audio_file_path)

    with open(output_rttm_file_path, "w", encoding="utf-8") as rttm:
        diarization.speaker_diarization.write_rttm(rttm)

    df_rttm = pd.read_csv(
        output_rttm_file_path,
        sep=" ",
        header=None,
        names = ['type', 'file_id', 'channel_id', 'start_time', 'duration', 'C1', 'C2', 'speaker_id', 'C3', 'C4']
        )
    df_rttm["end"] = df_rttm["start_time"] + df_rttm["duration"]
    df_rttm["number"] = None
    df_rttm.at[0, "number"] = 0

    #화자 변경 시 경계 생성
    for i in range(1, len(df_rttm)):
        if df_rttm.at[i, "speaker_id"] != df_rttm.at[i-1, "speaker_id"]:
            df_rttm.at[i, "number"] = df_rttm.at[i-1, "number"] + 1
        else:
            df_rttm.at[i, "number"] = df_rttm.at[i-1, "number"]

    #화자 구분
    df_rttm_grouped = df_rttm.groupby("number").agg(
        start=pd.NamedAgg(column="start_time", aggfunc="min"),
        end=pd.NamedAgg(column="end", aggfunc="max"),
        speaker_id=pd.NamedAgg(column="speaker_id", aggfunc="first")
    )

    df_rttm_grouped["duration"] = df_rttm_grouped["end"] - df_rttm_grouped["start"]
    df_rttm_grouped.to_csv(output_csv_file_path, index=False, sep=",", encoding="utf-8")

    return df_rttm_grouped

def stt_to_rttm(
        audio_file_path: str,
        stt_output_file_path: str,
        output_rttm_file_path: str,
        output_csv_file_path: str,
        final_output_csv_file_path: str):

    result, df_stt = whisper_stt(audio_file_path, stt_output_file_path)
    df_rttm = speaker_diarization(audio_file_path, output_rttm_file_path, output_csv_file_path)

    df_rttm["text"] = ""

    for i_stt, row_stt in df_stt.iterrows():
        overlap_dict = {}
        for i_rttm, row_rttm in df_rttm.iterrows():
            overlap = max(0, min(row_stt["end_time"], row_rttm["end"]) - max(row_stt["start_time"], row_rttm["start"]))
            overlap_dict[i_rttm] = overlap

        max_overlap = max(overlap_dict.values())
        max_overlap_idx = max(overlap_dict, key = overlap_dict.get)

        if max_overlap > 0:
            df_rttm.at[max_overlap_idx, "text"] += row_stt["text"] + '\n'

    df_rttm.to_csv(
        final_output_csv_file_path,
        index=False,
        sep='|',
        encoding = 'utf-8'
    )

    return df_rttm


if __name__ == "__main__":

    audio_file_path = "./data/guitar.wav"
    stt_output_file_path = "./data/guitar_output.csv"
    output_rttm_file_path = "./data/guitar.rttm"
    output_csv_file_path = "./data/guitar_rttm.csv"
    final_csv_file_path = "./data/guitar_final.csv"

    #result, df = whisper_stt(audio_file_path, stt_output_file_path)

    #df = speaker_diarization(audio_file_path, output_rttm_file_path, output_csv_file_path)

    df_rttm = stt_to_rttm(
        audio_file_path,
        stt_output_file_path,
        output_rttm_file_path,
        output_csv_file_path,
        final_csv_file_path
    )

    print(pd.DataFrame(df_rttm))