from __future__ import annotations

import asyncio
import json
import queue
import threading
from typing import Callable, Protocol
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
import sounddevice as sd
import websockets

from .config import Settings

try:
    from kokoro import KPipeline
except ImportError:  # pragma: no cover - optional runtime dependency
    KPipeline = None


_FINISH = object()


class SpeakerSession(Protocol):
    def submit_text(self, text: str) -> None: ...

    def finish(self) -> None: ...


class Speaker(Protocol):
    def start_session(self) -> SpeakerSession: ...

    def close(self) -> None: ...

    def list_voices(self) -> list[str]: ...


class VibeVoiceSession:
    def __init__(self, input_queue: "queue.Queue[str | object]") -> None:
        self._input_queue = input_queue

    def submit_text(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self._input_queue.put(cleaned)

    def finish(self) -> None:
        self._input_queue.put(_FINISH)


class VibeVoiceSpeaker:
    def __init__(
        self,
        settings: Settings,
        voice_resolver: Callable[[], str],
        error_callback: Callable[[str, str], None] | None = None,
    ) -> None:
        self._settings = settings
        self._voice_resolver = voice_resolver
        self._error_callback = error_callback
        self._audio_queue: queue.Queue[bytes | None] = queue.Queue()
        self._playback_thread = threading.Thread(target=self._playback_worker, daemon=True)
        self._playback_thread.start()

    def _playback_worker(self) -> None:
        output_device = self._settings.audio_output_device or None
        try:
            with sd.RawOutputStream(
                samplerate=self._settings.vibevoice_sample_rate,
                channels=1,
                dtype="int16",
                device=output_device,
            ) as stream:
                while True:
                    item = self._audio_queue.get()
                    if item is None:
                        break
                    stream.write(item)
        except Exception as exc:
            print(f"[tts] playback error: {exc}")
            if self._error_callback is not None:
                self._error_callback("tts", str(exc))

    def start_session(self) -> VibeVoiceSession:
        session_queue: "queue.Queue[str | object]" = queue.Queue()
        thread = threading.Thread(
            target=self._session_worker,
            args=(session_queue, self._voice_resolver()),
            daemon=True,
        )
        thread.start()
        return VibeVoiceSession(session_queue)

    def _session_worker(self, input_queue: "queue.Queue[str | object]", voice_key: str) -> None:
        asyncio.run(self._session_loop(input_queue, voice_key))

    async def _session_loop(self, input_queue: "queue.Queue[str | object]", voice_key: str) -> None:
        url = f"{self._settings.vibevoice_ws_base}/session"
        try:
            async with websockets.connect(url, max_size=None, open_timeout=30) as websocket:
                await websocket.send(
                    json.dumps(
                        {
                            "type": "start",
                            "cfg_scale": self._settings.vibevoice_cfg,
                            "inference_steps": self._settings.vibevoice_steps,
                            "voice_key": voice_key or None,
                        }
                    )
                )

                async def sender() -> None:
                    while True:
                        item = await asyncio.to_thread(input_queue.get)
                        if item is _FINISH:
                            await websocket.send(json.dumps({"type": "finish"}))
                            break
                        await websocket.send(json.dumps({"type": "append_text", "text": item}))

                async def receiver() -> None:
                    while True:
                        message = await websocket.recv()
                        if isinstance(message, bytes):
                            await asyncio.to_thread(self._audio_queue.put, message)
                            continue

                        payload = json.loads(message)
                        msg_type = payload.get("type")
                        if msg_type == "error":
                            print(f"[tts] service error: {payload.get('message')}")
                        elif msg_type == "log":
                            print(f"[tts] {payload.get('event')}: {payload.get('text', '')}".strip())
                        elif msg_type == "complete":
                            break

                await asyncio.gather(sender(), receiver())
        except Exception as exc:
            print(f"[tts] synthesis error: {exc}")
            if self._error_callback is not None:
                self._error_callback("tts", str(exc))

    def list_voices(self) -> list[str]:
        try:
            response = httpx.get(self._voice_list_url(), timeout=5.0)
            response.raise_for_status()
            payload = response.json()
            voices = payload.get("voices", [])
            return [str(voice).strip() for voice in voices if str(voice).strip()]
        except Exception as exc:
            print(f"[tts] unable to fetch VibeVoice voices: {exc}")
            fallback = self._settings.vibevoice_voice.strip()
            return [fallback] if fallback else []

    def _voice_list_url(self) -> str:
        parts = urlsplit(self._settings.vibevoice_ws_base)
        scheme = "https" if parts.scheme == "wss" else "http"
        return urlunsplit((scheme, parts.netloc, "/voices", "", ""))

    def close(self) -> None:
        self._audio_queue.put(None)
        self._playback_thread.join(timeout=2)


class KokoroSession:
    def __init__(self, speaker: "KokoroSpeaker", voice_resolver: Callable[[], str]) -> None:
        self._speaker = speaker
        self._voice_resolver = voice_resolver
        self._parts: list[str] = []

    def submit_text(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self._parts.append(cleaned)

    def finish(self) -> None:
        text = " ".join(self._parts).strip()
        if text:
            self._speaker.enqueue(text, self._voice_resolver())


class KokoroSpeaker:
    def __init__(
        self,
        settings: Settings,
        voice_resolver: Callable[[], str],
        error_callback: Callable[[str, str], None] | None = None,
    ) -> None:
        if KPipeline is None:
            raise RuntimeError(
                "Kokoro is not installed. Install the `kokoro` package before using TTS_BACKEND=kokoro."
            )

        self._settings = settings
        self._voice_resolver = voice_resolver
        self._error_callback = error_callback
        self._jobs: "queue.Queue[tuple[str, str] | None]" = queue.Queue()
        self._pipeline = KPipeline(lang_code=settings.kokoro_lang_code)
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def start_session(self) -> KokoroSession:
        return KokoroSession(self, self._voice_resolver)

    def enqueue(self, text: str, voice: str) -> None:
        self._jobs.put((text, voice))

    def _worker_loop(self) -> None:
        output_device = self._settings.audio_output_device or None
        try:
            with sd.OutputStream(
                samplerate=self._settings.vibevoice_sample_rate,
                channels=1,
                dtype="float32",
                device=output_device,
            ) as stream:
                while True:
                    job = self._jobs.get()
                    if job is None:
                        break
                    text, voice = job
                    generator = self._pipeline(
                        text,
                        voice=voice or self._settings.kokoro_voice,
                        speed=self._settings.kokoro_speed,
                        split_pattern=r"\n+",
                    )
                    for _, _, audio in generator:
                        chunk = np.asarray(audio, dtype=np.float32).reshape(-1, 1)
                        stream.write(chunk)
        except Exception as exc:
            print(f"[tts] Kokoro playback error: {exc}")
            if self._error_callback is not None:
                self._error_callback("tts", str(exc))

    def list_voices(self) -> list[str]:
        return [
            voice.strip()
            for voice in self._settings.kokoro_voice_options.split(",")
            if voice.strip()
        ]

    def close(self) -> None:
        self._jobs.put(None)
        self._worker.join(timeout=2)


class OpenAISpeechSession:
    def __init__(self, speaker: "OpenAISpeaker", voice_resolver: Callable[[], str]) -> None:
        self._speaker = speaker
        self._voice_resolver = voice_resolver
        self._parts: list[str] = []

    def submit_text(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self._parts.append(cleaned)

    def finish(self) -> None:
        text = " ".join(self._parts).strip()
        if text:
            self._speaker.enqueue(text, self._voice_resolver())


class OpenAISpeaker:
    def __init__(
        self,
        settings: Settings,
        voice_resolver: Callable[[], str],
        error_callback: Callable[[str, str], None] | None = None,
    ) -> None:
        self._settings = settings
        self._voice_resolver = voice_resolver
        self._error_callback = error_callback
        self._jobs: "queue.Queue[tuple[str, str] | None]" = queue.Queue()
        self._audio_queue: queue.Queue[bytes | None] = queue.Queue()
        self._playback_thread = threading.Thread(target=self._playback_worker, daemon=True)
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._playback_thread.start()
        self._worker_thread.start()

    def start_session(self) -> OpenAISpeechSession:
        return OpenAISpeechSession(self, self._voice_resolver)

    def enqueue(self, text: str, voice: str) -> None:
        self._jobs.put((text, voice))

    def _playback_worker(self) -> None:
        output_device = self._settings.audio_output_device or None
        try:
            with sd.RawOutputStream(
                samplerate=self._settings.vibevoice_sample_rate,
                channels=1,
                dtype="int16",
                device=output_device,
            ) as stream:
                while True:
                    item = self._audio_queue.get()
                    if item is None:
                        break
                    stream.write(item)
        except Exception as exc:
            print(f"[tts] playback error: {exc}")

    def _worker_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                break
            text, voice = job
            try:
                self._synthesize(text, voice)
            except Exception as exc:
                print(f"[tts] OpenAI synthesis error: {exc}")
                if self._error_callback is not None:
                    self._error_callback("tts", str(exc))

    def _synthesize(self, text: str, voice: str) -> None:
        headers = {
            "Authorization": f"Bearer {self._settings.audio_api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self._settings.openai_tts_model,
            "voice": voice or self._settings.openai_tts_voice,
            "input": text,
            "response_format": "pcm",
            "speed": self._settings.openai_tts_speed,
        }
        if self._settings.openai_tts_instructions:
            payload["instructions"] = self._settings.openai_tts_instructions

        with httpx.stream(
            "POST",
            f"{self._settings.audio_api_base}/audio/speech",
            headers=headers,
            json=payload,
            timeout=self._settings.request_timeout_seconds,
        ) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                if chunk:
                    self._audio_queue.put(chunk)

    def list_voices(self) -> list[str]:
        return [
            voice.strip()
            for voice in self._settings.openai_tts_voice_options.split(",")
            if voice.strip()
        ]

    def close(self) -> None:
        self._jobs.put(None)
        self._worker_thread.join(timeout=2)
        self._audio_queue.put(None)
        self._playback_thread.join(timeout=2)


def create_speaker(
    settings: Settings,
    voice_resolver: Callable[[], str],
    error_callback: Callable[[str, str], None] | None = None,
) -> Speaker:
    backend = settings.tts_backend.strip().lower()
    if backend == "kokoro":
        return KokoroSpeaker(settings, voice_resolver, error_callback)
    if backend == "openai":
        return OpenAISpeaker(settings, voice_resolver, error_callback)
    return VibeVoiceSpeaker(settings, voice_resolver, error_callback)
