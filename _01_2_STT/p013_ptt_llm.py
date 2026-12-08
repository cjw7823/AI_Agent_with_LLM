"""Space를 누르는 동안 녹음하고 Whisper STT -> Chroma RAG -> LLM을 실행한다."""

import os
import sysconfig
from pathlib import Path
from queue import Queue
from threading import Lock
import shutil
import subprocess
import time
from urllib.request import urlopen

import numpy as np
import sounddevice as sd
from pynput import keyboard

USE_GPU = True
MODEL_NAME = "large-v3-turbo"
SAMPLE_RATE = 16_000
MAX_RECORD_SECONDS = 10
MIN_RECORD_SECONDS = 0.3
MAX_SAMPLES = SAMPLE_RATE * MAX_RECORD_SECONDS


def configure_cuda_paths():
    """Windows에서 CUDA DLL 검색 경로를 추가한다. 핸들은 종료까지 유지해야 한다."""
    site_packages = Path(sysconfig.get_paths()["purelib"])
    paths = [
        site_packages / "nvidia" / name / "bin"
        for name in ("cublas", "cuda_runtime", "cudnn")
    ]
    handles = []
    for path in paths:
        if not path.is_dir():
            continue
        os.environ["PATH"] = f"{path}{os.pathsep}{os.environ['PATH']}"
        if hasattr(os, "add_dll_directory"):
            handles.append(os.add_dll_directory(str(path)))
    return handles


def ensure_ollama():
    """기존 Ollama 서버가 없으면 실행한다. Ollama 설치는 필요하다."""
    endpoint = "http://127.0.0.1:11434/api/version"

    def healthy():
        try:
            with urlopen(endpoint, timeout=1) as response:
                return response.status == 200
        except OSError:
            return False

    if healthy():
        print("Ollama 서버 연결됨")
        return

    executable = shutil.which("ollama")
    if executable is None and os.name == "nt":
        candidate = Path.home() / "AppData/Local/Programs/Ollama/ollama.exe"
        if candidate.is_file():
            executable = str(candidate)

    if executable is None:
        raise RuntimeError("Ollama 실행 파일을 찾을 수 없습니다. Ollama를 먼저 설치하세요.")

    print("Ollama 서버 자동 실행 중...")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(
        [executable, "serve"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )

    for _ in range(30):
        if healthy():
            print("Ollama 서버 준비 완료")
            return
        if process.poll() is not None:
            raise RuntimeError(
                "Ollama 서버가 종료되었습니다. 터미널에서 'ollama serve'를 직접 실행해 오류를 확인하세요."
            )
        time.sleep(0.5)

    raise RuntimeError("Ollama 서버 시작 시간 초과: 'ollama serve'를 직접 실행해 확인하세요.")


class PTTRecorder:
    def __init__(self):
        self.lock = Lock()
        self.queue = Queue()
        self.recording = False
        self.space_held = False
        self.chunks = []
        self.sample_count = 0

    def _finish_recording(self):
        """self.lock 내부에서 호출한다."""
        self.recording = False
        completed = self.chunks
        self.chunks = []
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
                completed = self._finish_recording()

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
            completed = self._finish_recording()

        if completed:
            self.queue.put((completed, False))
            print("녹음 완료")


def main():
    dll_handles = configure_cuda_paths()

    import torch
    from faster_whisper import WhisperModel
    ensure_ollama()
    from p014_retriever import RagChat, OLLAMA_MODEL

    device = "cuda" if USE_GPU and torch.cuda.is_available() else "cpu"
    compute_type = "int8_float16" if device == "cuda" else "int8"
    stt = WhisperModel(MODEL_NAME, device=device, compute_type=compute_type)
    rag = RagChat()

    print(f"STT: {MODEL_NAME}, {device}, {compute_type}")
    print(f"LLM: {OLLAMA_MODEL}")
    print("Space: 녹음 / Esc: 종료")

    recorder = PTTRecorder()
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=recorder.audio_callback,
    ):
        with keyboard.Listener(
            on_press=recorder.on_press,
            on_release=recorder.on_release,
        ):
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
                    answer = rag.ask(question)
                    print(f"\nAI: {answer}\n")
                except Exception as exc:
                    print(f"RAG/LLM 처리 실패: {exc}")


if __name__ == "__main__":
    main()
