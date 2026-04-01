from __future__ import annotations

import io
import queue
import threading
import wave
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from openai import OpenAI

from .config import Settings


@dataclass(slots=True)
class TranscriptEvent:
    text: str
    energy: float


class OpenAITranscriber:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def transcribe_pcm16(self, samples: np.ndarray) -> str:
        client = OpenAI(
            api_key=self._settings.audio_api_key,
            base_url=self._settings.audio_api_base,
            timeout=self._settings.request_timeout_seconds,
        )
        audio = samples.astype(np.int16, copy=False)
        wav_bytes = self._encode_wav(audio)
        file_obj = io.BytesIO(wav_bytes)
        file_obj.name = "audience.wav"

        kwargs: dict[str, object] = {
            "model": self._settings.stt_model,
            "file": file_obj,
        }
        if self._settings.stt_language:
            kwargs["language"] = self._settings.stt_language

        result = client.audio.transcriptions.create(**kwargs)
        text = getattr(result, "text", "")
        return str(text).strip()

    def _encode_wav(self, samples: np.ndarray) -> bytes:
        with io.BytesIO() as buffer:
            with wave.open(buffer, "wb") as wav_file:
                wav_file.setnchannels(self._settings.stt_channels)
                wav_file.setsampwidth(2)
                wav_file.setframerate(self._settings.stt_sample_rate)
                wav_file.writeframes(samples.tobytes())
            return buffer.getvalue()


class MicrophoneListener:
    def __init__(self, settings: Settings, error_callback=None) -> None:
        self._settings = settings
        self._error_callback = error_callback
        self._audio_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._transcript_queue: queue.Queue[TranscriptEvent] = queue.Queue()
        self._stop_event = threading.Event()
        self._stream: sd.InputStream | None = None
        self._worker: threading.Thread | None = None
        if settings.stt_backend != "openai":
            raise RuntimeError(f"Unsupported STT backend: {settings.stt_backend}")
        self._transcriber = OpenAITranscriber(settings)

    def start(self) -> None:
        blocksize = int(
            self._settings.stt_sample_rate * self._settings.stt_block_duration_ms / 1000
        )
        device = self._settings.microphone_input_device or None
        self._stream = sd.InputStream(
            samplerate=self._settings.stt_sample_rate,
            channels=self._settings.stt_channels,
            dtype="float32",
            blocksize=blocksize,
            device=device,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _audio_callback(self, indata, frames, time, status) -> None:  # pragma: no cover - callback
        if status:
            print(f"[stt] microphone status: {status}")
        self._audio_queue.put(indata.copy())

    def _worker_loop(self) -> None:
        speech_frames: list[np.ndarray] = []
        in_speech = False
        silence_blocks = 0
        block_seconds = self._settings.stt_block_duration_ms / 1000.0
        min_blocks = max(1, int(self._settings.stt_min_speech_seconds / block_seconds))
        max_silence_blocks = max(1, int(self._settings.stt_silence_seconds / block_seconds))

        while not self._stop_event.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if chunk is None:
                break

            mono = chunk.reshape(-1)
            energy = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
            voiced = energy >= self._settings.stt_energy_threshold

            if voiced:
                if not in_speech:
                    in_speech = True
                    speech_frames = []
                speech_frames.append(mono.copy())
                silence_blocks = 0
                continue

            if in_speech:
                speech_frames.append(mono.copy())
                silence_blocks += 1
                if silence_blocks >= max_silence_blocks:
                    if len(speech_frames) >= min_blocks:
                        self._finalize_segment(speech_frames)
                    in_speech = False
                    speech_frames = []
                    silence_blocks = 0

    def _finalize_segment(self, speech_frames: list[np.ndarray]) -> None:
        try:
            audio = np.concatenate(speech_frames, axis=0)
            clipped = np.clip(audio, -1.0, 1.0)
            pcm16 = (clipped * 32767.0).astype(np.int16)
            transcript = self._transcriber.transcribe_pcm16(pcm16)
            if transcript:
                energy = float(np.sqrt(np.mean(np.square(clipped)))) if clipped.size else 0.0
                self._transcript_queue.put(TranscriptEvent(text=transcript, energy=energy))
        except Exception as exc:
            print(f"[stt] transcription error: {exc}")
            if self._error_callback is not None:
                self._error_callback("stt", str(exc))

    def poll_transcripts(self) -> list[TranscriptEvent]:
        events: list[TranscriptEvent] = []
        while True:
            try:
                events.append(self._transcript_queue.get_nowait())
            except queue.Empty:
                return events

    def close(self) -> None:
        self._stop_event.set()
        self._audio_queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout=2)
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
