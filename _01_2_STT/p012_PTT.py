
import os
import sysconfig
from pathlib import Path
from queue import Queue
from threading import Lock

import numpy as np
import sounddevice as sd
from pynput import keyboard


USE_GPU = True
MODEL_NAME = "large-v3-turbo"
SAMPLE_RATE = 16_000
MAX_RECORD_SECONDS = 10
MIN_RECORD_SECONDS = 0.3


def configure_cuda_paths():
    """Windows에서 CUDA DLL 검색 경로 설정."""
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


class PTTRecorder:
    def __init__(self):
        self.lock = Lock()
        self.queue = Queue()

        self.recording = False
        self.space_held = False
        self.chunks = []
        self.sample_count = 0

    def audio_callback(self, indata, frames, time_info, status):
        completed = None

        with self.lock:
            if not self.recording:
                return

            count = min(
                frames,
                SAMPLE_RATE * MAX_RECORD_SECONDS - self.sample_count
            )

            if count > 0:
                self.chunks.append(indata[:count, 0].copy())
                self.sample_count += count

            if self.sample_count >= SAMPLE_RATE * MAX_RECORD_SECONDS:
                completed = self._finish_recording()

        if completed is not None:
            self.queue.put((completed, True))

    def _finish_recording(self):
        """Lock을 획득한 상태에서 호출."""
        self.recording = False

        captured = self.chunks
        self.chunks = []
        self.sample_count = 0

        return captured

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

            captured = self._finish_recording()

        if captured:
            self.queue.put((captured, False))
            print("녹음 완료")


def main():
    dll_handles = configure_cuda_paths()

    import torch
    from faster_whisper import WhisperModel

    device = "cuda" if USE_GPU and torch.cuda.is_available() else "cpu"
    compute_type = "int8_float16" if device == "cuda" else "int8"

    model = WhisperModel(
        MODEL_NAME,
        device=device,
        compute_type=compute_type
    )

    print(f"STT 모델 준비: {device}, {compute_type}")

    recorder = PTTRecorder()
    print("Space: 녹음 / Esc: 종료")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=recorder.audio_callback
    ):
        with keyboard.Listener(
            on_press=recorder.on_press,
            on_release=recorder.on_release
        ):
            while True:
                item = recorder.queue.get()

                if item is None:
                    break

                chunks, timed_out = item

                if timed_out:
                    print("최대 녹음 시간 10초에 도달했습니다.")

                audio = np.concatenate(chunks)

                if len(audio) < SAMPLE_RATE * MIN_RECORD_SECONDS:
                    print("녹음 시간이 너무 짧습니다.")
                    continue

                try:
                    segments, _ = model.transcribe(
                        audio,
                        language="ko",
                        beam_size=5,
                        condition_on_previous_text=False
                    )

                    text = "".join(
                        segment.text for segment in segments
                    ).strip()

                    print("인식 결과:", text or "(인식된 음성 없음)")

                except Exception as exc:
                    print(f"STT 처리 실패: {exc}")


if __name__ == "__main__":
    main()
