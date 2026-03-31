from __future__ import annotations

import asyncio
import time

import cv2

from .camera import Camera
from .config import Settings, load_settings
from .memory import RollingMemory
from .tts import VibeVoiceSpeaker
from .vision_llm import VisionLLMClient


def _draw_overlay(frame, line: str, mode: str) -> None:
    cv2.rectangle(frame, (16, 16), (frame.shape[1] - 16, 120), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"Mode: {mode}",
        (28, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        line[:100],
        (28, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 220, 255),
        2,
        cv2.LINE_AA,
    )


async def _run_loop(settings: Settings) -> None:
    if not settings.vision_api_key:
        raise RuntimeError("VISION_API_KEY is missing. Copy .env.example to .env and add your key.")

    memory = RollingMemory()
    camera = Camera(settings)
    speaker = VibeVoiceSpeaker(settings)
    vision = VisionLLMClient(settings)
    last_tick = 0.0
    latest_line = ""
    latest_mode = "idle"

    try:
        while True:
            captured = camera.read()
            now = time.monotonic()

            if now - last_tick >= settings.frame_interval_seconds:
                voice_session = speaker.start_session()

                def on_line_delta(delta: str) -> None:
                    voice_session.submit_text(delta)

                result = await asyncio.to_thread(
                    vision.stream_describe_and_script,
                    captured.jpeg_b64,
                    memory,
                    on_line_delta,
                )
                voice_session.finish()

                latest_line = result.line
                latest_mode = result.mode
                memory.add(result.scene_summary, result.mode, result.line)
                last_tick = now

                if settings.enable_scene_log:
                    print(f"[{result.mode}] {result.scene_summary} -> {result.line}")

            if settings.show_preview:
                preview = captured.preview
                if latest_line:
                    _draw_overlay(preview, latest_line, latest_mode)
                keep_going = camera.show(preview)
                if not keep_going:
                    break
            else:
                await asyncio.sleep(0.03)
    finally:
        vision.close()
        speaker.close()
        camera.close()


def run() -> None:
    settings = load_settings()
    asyncio.run(_run_loop(settings))
