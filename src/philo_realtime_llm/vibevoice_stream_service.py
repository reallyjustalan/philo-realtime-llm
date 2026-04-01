from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from typing import Any, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket
from starlette.websockets import WebSocketDisconnect, WebSocketState

try:
    import torch
    from vibevoice.modular.modeling_vibevoice_streaming_inference import (
        VibeVoiceStreamingForConditionalGenerationInference,
    )
    from vibevoice.modular.streamer import AudioStreamer
    from vibevoice.processor.vibevoice_streaming_processor import (
        VibeVoiceStreamingProcessor,
    )
except ImportError:  # pragma: no cover - runtime dependency path
    torch = None
    AudioStreamer = None
    VibeVoiceStreamingForConditionalGenerationInference = None
    VibeVoiceStreamingProcessor = None


SAMPLE_RATE = 24_000
PHRASE_SOFT_LIMIT = 100
FINISH_SENTINEL = object()


def _normalize_text(text: str) -> str:
    return " ".join(text.replace("’", "'").split())


class PhraseAccumulator:
    def __init__(self, soft_limit: int = PHRASE_SOFT_LIMIT) -> None:
        self._buffer = ""
        self._soft_limit = soft_limit

    def append(self, text: str) -> list[str]:
        self._buffer = f"{self._buffer}{text}"
        self._buffer = _normalize_text(self._buffer)
        phrases: list[str] = []

        while True:
            cut = self._find_cut(self._buffer)
            if cut is None:
                break
            phrase = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:].strip()
            if phrase:
                phrases.append(phrase)

        return phrases

    def flush(self) -> list[str]:
        remainder = _normalize_text(self._buffer).strip()
        self._buffer = ""
        return [remainder] if remainder else []

    def _find_cut(self, text: str) -> int | None:
        if not text:
            return None

        for mark in [". ", "! ", "? ", "\n"]:
            idx = text.find(mark)
            if idx != -1:
                return idx + 1

        if len(text) >= self._soft_limit:
            for mark in ["; ", ", ", ": "]:
                idx = text.rfind(mark, 0, self._soft_limit)
                if idx != -1:
                    return idx + 1
            return self._soft_limit

        return None


class DirectVibeVoiceService:
    def __init__(
        self,
        model_path: str,
        voices_dir: str | None = None,
        device: str = "cuda",
        inference_steps: int = 5,
    ) -> None:
        if torch is None:
            raise RuntimeError(
                "Missing VibeVoice runtime dependencies. Install the Microsoft VibeVoice package "
                "and run this service inside that environment."
            )

        self.model_path = model_path
        self.inference_steps = inference_steps
        self.sample_rate = SAMPLE_RATE
        self.voices_dir = Path(voices_dir) if voices_dir else None
        self.processor: Optional[VibeVoiceStreamingProcessor] = None
        self.model: Optional[VibeVoiceStreamingForConditionalGenerationInference] = None
        self.voice_presets: dict[str, Path] = {}
        self.default_voice_key: Optional[str] = None
        self._voice_cache: dict[str, object] = {}

        if device == "mpx":
            device = "mps"
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self.device = device
        self._torch_device = torch.device(device)

    def load(self) -> None:
        self.processor = VibeVoiceStreamingProcessor.from_pretrained(self.model_path)

        if self.device == "mps":
            load_dtype = torch.float32
            device_map = None
            attn_impl = "sdpa"
        elif self.device == "cuda":
            load_dtype = torch.bfloat16
            device_map = "cuda"
            attn_impl = "flash_attention_2"
        else:
            load_dtype = torch.float32
            device_map = "cpu"
            attn_impl = "sdpa"

        self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            self.model_path,
            torch_dtype=load_dtype,
            device_map=device_map,
            attn_implementation=attn_impl,
        )
        if self.device == "mps":
            self.model.to("mps")

        self.model.eval()
        self.model.model.noise_scheduler = self.model.model.noise_scheduler.from_config(
            self.model.model.noise_scheduler.config,
            algorithm_type="sde-dpmsolver++",
            beta_schedule="squaredcos_cap_v2",
        )
        self.model.set_ddpm_inference_steps(num_steps=self.inference_steps)

        self.voice_presets = self._load_voice_presets()
        self.default_voice_key = self._determine_voice_key(None)
        self._ensure_voice_cached(self.default_voice_key)

    def _load_voice_presets(self) -> dict[str, Path]:
        if self.voices_dir:
            base = self.voices_dir
        else:
            guessed = Path(__file__).resolve().parents[3] / "VibeVoice" / "demo" / "voices" / "streaming_model"
            base = guessed
        if not base.exists():
            raise RuntimeError(f"Voices directory not found: {base}")

        presets = {path.stem: path for path in base.rglob("*.pt")}
        if not presets:
            raise RuntimeError(f"No voice preset files found in {base}")
        return dict(sorted(presets.items()))

    def _determine_voice_key(self, requested: str | None) -> str:
        if requested and requested in self.voice_presets:
            return requested
        if "en-Carter_man" in self.voice_presets:
            return "en-Carter_man"
        return next(iter(self.voice_presets))

    def _ensure_voice_cached(self, key: str) -> object:
        if key not in self._voice_cache:
            self._voice_cache[key] = torch.load(
                self.voice_presets[key],
                map_location=self._torch_device,
                weights_only=False,
            )
        return self._voice_cache[key]

    def _prepare_inputs(self, text: str, prefilled_outputs: object) -> dict[str, Any]:
        if not self.processor or not self.model:
            raise RuntimeError("Service not loaded")

        processed = self.processor.process_input_with_cached_prompt(
            text=text.strip(),
            cached_prompt=prefilled_outputs,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        return {
            key: value.to(self._torch_device) if hasattr(value, "to") else value
            for key, value in processed.items()
        }

    def _run_generation(
        self,
        phrase: str,
        audio_streamer: AudioStreamer,
        errors: list[Exception],
        cfg_scale: float,
        inference_steps: int | None,
        voice_key: str | None,
        stop_event: threading.Event,
    ) -> None:
        try:
            key = self._determine_voice_key(voice_key)
            prefilled = self._ensure_voice_cached(key)
            if inference_steps and self.model:
                self.model.set_ddpm_inference_steps(num_steps=inference_steps)
            inputs = self._prepare_inputs(phrase, prefilled)
            self.model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=cfg_scale,
                tokenizer=self.processor.tokenizer,
                generation_config={"do_sample": False},
                audio_streamer=audio_streamer,
                stop_check_fn=stop_event.is_set,
                verbose=False,
                all_prefilled_outputs=copy.deepcopy(prefilled),
            )
        except Exception as exc:  # pragma: no cover - runtime path
            errors.append(exc)
            audio_streamer.end()

    def iter_phrase_audio(
        self,
        phrase: str,
        *,
        cfg_scale: float,
        inference_steps: int | None,
        voice_key: str | None,
        stop_event: threading.Event,
    ):
        audio_streamer = AudioStreamer(batch_size=1, stop_signal=None, timeout=None)
        errors: list[Exception] = []
        thread = threading.Thread(
            target=self._run_generation,
            kwargs={
                "phrase": phrase,
                "audio_streamer": audio_streamer,
                "errors": errors,
                "cfg_scale": cfg_scale,
                "inference_steps": inference_steps,
                "voice_key": voice_key,
                "stop_event": stop_event,
            },
            daemon=True,
        )
        thread.start()

        try:
            for chunk in audio_streamer.get_stream(0):
                if torch.is_tensor(chunk):
                    chunk = chunk.detach().cpu().to(torch.float32).numpy()
                else:
                    chunk = np.asarray(chunk, dtype=np.float32)
                if chunk.ndim > 1:
                    chunk = chunk.reshape(-1)
                yield self.chunk_to_pcm16(chunk)
        finally:
            stop_event.set()
            audio_streamer.end()
            thread.join()
            if errors:
                raise errors[0]

    @staticmethod
    def chunk_to_pcm16(chunk: np.ndarray) -> bytes:
        chunk = np.clip(chunk, -1.0, 1.0)
        return (chunk * 32767.0).astype(np.int16).tobytes()


@dataclass(slots=True)
class SessionConfig:
    cfg_scale: float
    inference_steps: int | None
    voice_key: str | None


class SessionWorker:
    def __init__(self, service: DirectVibeVoiceService, loop: asyncio.AbstractEventLoop, config: SessionConfig) -> None:
        self._service = service
        self._loop = loop
        self._config = config
        self._accumulator = PhraseAccumulator()
        self._phrase_queue: Queue[str | object] = Queue()
        self.output_queue: asyncio.Queue[bytes | str | None] = asyncio.Queue()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def append_text(self, text: str) -> None:
        for phrase in self._accumulator.append(text):
            self._phrase_queue.put(phrase)

    def finish(self) -> None:
        for phrase in self._accumulator.flush():
            self._phrase_queue.put(phrase)
        self._phrase_queue.put(FINISH_SENTINEL)

    def cancel(self) -> None:
        self._stop_event.set()
        self._phrase_queue.put(FINISH_SENTINEL)

    def _emit(self, payload: bytes | str | None) -> None:
        self._loop.call_soon_threadsafe(self.output_queue.put_nowait, payload)

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                item = self._phrase_queue.get()
                if item is FINISH_SENTINEL:
                    break
                phrase = str(item).strip()
                if not phrase:
                    continue
                self._emit(json.dumps({"type": "log", "event": "phrase_start", "text": phrase}))
                for pcm_chunk in self._service.iter_phrase_audio(
                    phrase,
                    cfg_scale=self._config.cfg_scale,
                    inference_steps=self._config.inference_steps,
                    voice_key=self._config.voice_key,
                    stop_event=self._stop_event,
                ):
                    self._emit(pcm_chunk)
            self._emit(json.dumps({"type": "complete"}))
        except Exception as exc:  # pragma: no cover - runtime path
            self._emit(json.dumps({"type": "error", "message": str(exc)}))
        finally:
            self._emit(None)


app = FastAPI()


@app.on_event("startup")
async def _startup() -> None:
    model_path = os.environ.get("VIBEVOICE_MODEL_PATH", "microsoft/VibeVoice-Realtime-0.5B")
    device = os.environ.get("VIBEVOICE_DEVICE", "cuda")
    voices_dir = os.environ.get("VIBEVOICE_VOICES_DIR")
    inference_steps = int(os.environ.get("VIBEVOICE_STEPS", "5"))
    service = DirectVibeVoiceService(
        model_path=model_path,
        voices_dir=voices_dir,
        device=device,
        inference_steps=inference_steps,
    )
    service.load()
    app.state.service = service
    print("[startup] Direct VibeVoice service ready.")


@app.get("/voices")
async def list_voices() -> dict[str, object]:
    service: DirectVibeVoiceService = app.state.service
    return {
        "voices": list(service.voice_presets.keys()),
        "default_voice": service.default_voice_key,
    }


@app.websocket("/session")
async def session_stream(ws: WebSocket) -> None:
    await ws.accept()
    service: DirectVibeVoiceService = app.state.service
    loop = asyncio.get_running_loop()
    worker: SessionWorker | None = None

    async def sender() -> None:
        assert worker is not None
        while True:
            item = await worker.output_queue.get()
            if item is None:
                break
            if isinstance(item, bytes):
                await ws.send_bytes(item)
            else:
                await ws.send_text(item)

    sender_task: asyncio.Task[None] | None = None
    try:
        while True:
            raw = await ws.receive_text()
            message = json.loads(raw)
            msg_type = message.get("type")

            if msg_type == "start":
                if worker is not None:
                    continue
                cfg = float(message.get("cfg_scale", 1.5))
                steps = message.get("inference_steps")
                steps = int(steps) if steps is not None else None
                voice_key = message.get("voice_key")
                worker = SessionWorker(
                    service=service,
                    loop=loop,
                    config=SessionConfig(cfg_scale=cfg, inference_steps=steps, voice_key=voice_key),
                )
                sender_task = asyncio.create_task(sender())
                await ws.send_text(json.dumps({"type": "started", "sample_rate": service.sample_rate}))
            elif msg_type == "append_text" and worker is not None:
                worker.append_text(str(message.get("text", "")))
            elif msg_type == "finish" and worker is not None:
                worker.finish()
                break
            elif msg_type == "cancel" and worker is not None:
                worker.cancel()
                break
    except WebSocketDisconnect:
        if worker is not None:
            worker.cancel()
    finally:
        if worker is not None and sender_task is not None:
            await sender_task
        if ws.client_state == WebSocketState.CONNECTED:
            await ws.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Custom phrase-streaming VibeVoice websocket service")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--model-path", default="microsoft/VibeVoice-Realtime-0.5B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--voices-dir", default="")
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()

    os.environ["VIBEVOICE_MODEL_PATH"] = args.model_path
    os.environ["VIBEVOICE_DEVICE"] = args.device
    os.environ["VIBEVOICE_STEPS"] = str(args.steps)
    if args.voices_dir:
        os.environ["VIBEVOICE_VOICES_DIR"] = args.voices_dir

    uvicorn.run("philo_realtime_llm.vibevoice_stream_service:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
