"""Space PTT -> faster-whisper STT -> 로컬 Transformers RAG -> 콘솔 출력."""

import os
import sysconfig
from pathlib import Path
from queue import Queue
from threading import Lock

import numpy as np
import sounddevice as sd
from pynput import keyboard

SAMPLE_RATE = 16_000
MIN_RECORD_SECONDS = 0.3
MAX_RECORD_SECONDS = 10
MAX_SAMPLES = SAMPLE_RATE * MAX_RECORD_SECONDS
STT_MODEL = "large-v3-turbo"


def configure_cuda_paths():
    """CTranslate2가 Windows CUDA DLL을 찾도록 경로 설정. 핸들은 종료까지 보유."""
    root = Path(sysconfig.get_paths()["purelib"])
    handles = []
    for package in ("cublas", "cuda_runtime", "cudnn"):
        folder = root / "nvidia" / package / "bin"
        if folder.is_dir():
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"
            if hasattr(os, "add_dll_directory"):
                handles.append(os.add_dll_directory(str(folder)))
    return handles


class PTTRecorder:
    def __init__(self):
        self.lock = Lock()
        self.queue = Queue()
        self.recording = False
        self.space_held = False
        self.chunks = []
        self.sample_count = 0

    def _finish(self):
        """self.lock을 잡은 상태에서 호출해야 한다."""
        self.recording = False
        completed, self.chunks = self.chunks, []
        self.sample_count = 0
        return completed

    def audio_callback(self, indata, frame_count, time_info, status):
        completed = None
        with self.lock:
            if not self.recording:
                return
            count = min(frame_count, MAX_SAMPLES - self.sample_count)
            if count > 0:
                self.chunks.append(indata[:count, 0].copy())
                self.sample_count += count
            if self.sample_count >= MAX_SAMPLES:
                completed = self._finish()
        if completed:
            self.queue.put((completed, True))

    def on_press(self, key):
        if key != keyboard.Key.space:
            return
        with self.lock:
            if self.space_held:
                return
            self.space_held = True
            self.recording = True
            self.chunks = []
            self.sample_count = 0
        print("녹음 시작")

    def on_release(self, key):
        if key == keyboard.Key.esc:
            self.queue.put(None)
            return False
        if key != keyboard.Key.space:
            return
        with self.lock:
            self.space_held = False
            if not self.recording:
                return
            captured = self._finish()
        if captured:
            self.queue.put((captured, False))
            print("녹음 완료")


def main():
    dll_handles = configure_cuda_paths()
    import torch
    from faster_whisper import WhisperModel
    #from p016_retriever_hf_local import RagChat
    from p017_retriever_hf import RagChat

    if not torch.cuda.is_available():
        print("경고: CUDA를 사용할 수 없습니다. STT/LLM이 CPU에서 느리게 실행됩니다.")
    stt_device = "cuda" if torch.cuda.is_available() else "cpu"
    stt_compute_type = "int8_float16" if stt_device == "cuda" else "int8"

    # STT와 LLM은 모두 한 번 로드하고 이후 녹음마다 재사용한다.
    stt = WhisperModel(STT_MODEL, device=stt_device, compute_type=stt_compute_type)
    print(f"STT: {STT_MODEL}, {stt_device}, {stt_compute_type}")
    rag = RagChat()

    recorder = PTTRecorder()
    print("Space: 녹음 / Esc: 종료")
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=recorder.audio_callback,
    ):
        with keyboard.Listener(on_press=recorder.on_press, on_release=recorder.on_release):
            while True:
                item = recorder.queue.get()
                if item is None:
                    break

                chunks, timed_out = item
                if timed_out:
                    print(f"최대 녹음 시간 {MAX_RECORD_SECONDS}초에 도달했습니다.")
                audio = np.concatenate(chunks)
                if audio.size < SAMPLE_RATE * MIN_RECORD_SECONDS:
                    print("녹음 시간이 너무 짧습니다.")
                    continue

                try:
                    segments, _ = stt.transcribe(
                        audio,
                        language="ko",
                        beam_size=5,
                        condition_on_previous_text=False,
                    )
                    question = "".join(segment.text for segment in segments).strip()
                except Exception as exc:
                    print(f"STT 처리 실패: {exc}")
                    continue
                if not question:
                    print("인식된 음성이 없습니다.")
                    continue

                print(f"질문: {question}")
                try:
                    print(f"\nAI: {rag.ask(question)}\n")
                except Exception as exc:
                    print(f"RAG/LLM 처리 실패: {exc}")


if __name__ == "__main__":
    main()
