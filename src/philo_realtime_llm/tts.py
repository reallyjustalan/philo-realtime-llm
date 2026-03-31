from __future__ import annotations

import asyncio
import json
import queue
import threading

import sounddevice as sd
import websockets

from .config import Settings


_FINISH = object()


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
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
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

    def start_session(self) -> VibeVoiceSession:
        session_queue: "queue.Queue[str | object]" = queue.Queue()
        thread = threading.Thread(
            target=self._session_worker,
            args=(session_queue,),
            daemon=True,
        )
        thread.start()
        return VibeVoiceSession(session_queue)

    def _session_worker(self, input_queue: "queue.Queue[str | object]") -> None:
        asyncio.run(self._session_loop(input_queue))

    async def _session_loop(self, input_queue: "queue.Queue[str | object]") -> None:
        url = f"{self._settings.vibevoice_ws_base}/session"
        try:
            async with websockets.connect(url, max_size=None, open_timeout=30) as websocket:
                await websocket.send(
                    json.dumps(
                        {
                            "type": "start",
                            "cfg_scale": self._settings.vibevoice_cfg,
                            "inference_steps": self._settings.vibevoice_steps,
                            "voice_key": self._settings.vibevoice_voice or None,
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

    def close(self) -> None:
        self._audio_queue.put(None)
        self._playback_thread.join(timeout=2)
