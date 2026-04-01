from __future__ import annotations

import asyncio
import time
from collections import deque

import cv2

from .camera import Camera
from .config import Settings, load_settings
from .dashboard import DashboardServer, RuntimeDashboard
from .memory import RollingMemory
from .stt import MicrophoneListener
from .tts import create_speaker
from .vision_llm import VisionLLMClient


def _draw_overlay(frame, line: str, mode: str) -> None:
    cv2.rectangle(frame, (16, 16), (frame.shape[1] - 16, 150), (0, 0, 0), -1)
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
    dashboard = RuntimeDashboard(settings)
    dashboard.attach_memory(memory)
    dashboard_server: DashboardServer | None = None
    if settings.dashboard_enabled:
        dashboard_server = DashboardServer(settings, dashboard)
        dashboard_server.start()
        print(f"[dashboard] http://{settings.dashboard_host}:{settings.dashboard_port}")

    try:
        speaker = create_speaker(settings, dashboard.get_selected_voice, dashboard.record_error)
    except Exception as exc:
        dashboard.record_error("tts", str(exc))
        raise
    dashboard.set_tts_backend(settings.tts_backend)
    voices = speaker.list_voices()
    dashboard.update_available_voices(voices, dashboard.get_selected_voice())
    vision = VisionLLMClient(settings)
    microphone: MicrophoneListener | None = None
    settings_version = dashboard.settings_version()
    last_tick = 0.0
    latest_line = ""
    latest_mode = "idle"
    latest_audience_line = ""
    frame_buffer: deque[str] = deque(maxlen=settings.vision_frame_buffer_size)
    latest_jpeg_b64 = ""

    def test_tts() -> str:
        session = speaker.start_session()
        session.submit_text("Little witness systems check. If you hear me, the voice path is alive.")
        session.finish()
        return f"TTS test sent through {settings.tts_backend}."

    def test_stt() -> str:
        if not settings.stt_enabled:
            return "STT is currently disabled."
        if microphone is None:
            raise RuntimeError("Microphone listener is not active. Check recent errors.")
        return f"STT listener is active with backend={settings.stt_backend} model={settings.stt_model}."

    def test_vision() -> str:
        if not latest_jpeg_b64:
            raise RuntimeError("No recent camera frame is available yet.")
        result = vision.stream_describe_and_script([latest_jpeg_b64], memory, lambda _delta: None)
        return f"Vision OK: {result.mode} | {result.scene_summary} | {result.line}"

    dashboard.register_test_callback("tts", test_tts)
    dashboard.register_test_callback("stt", test_stt)
    dashboard.register_test_callback("vision", test_vision)

    if settings.stt_enabled:
        try:
            microphone = MicrophoneListener(settings, dashboard.record_error)
            microphone.start()
            print("[stt] microphone listener started")
        except Exception as exc:
            microphone = None
            print(f"[stt] microphone unavailable: {exc}")
            dashboard.record_error("stt", str(exc))

    try:
        while True:
            if dashboard.settings_version() != settings_version:
                next_version = dashboard.settings_version()
                try:
                    next_speaker = create_speaker(settings, dashboard.get_selected_voice, dashboard.record_error)
                    dashboard.set_tts_backend(settings.tts_backend)
                    dashboard.update_available_voices(next_speaker.list_voices(), dashboard.get_selected_voice())
                    speaker.close()
                    speaker = next_speaker
                    settings_version = next_version
                except Exception as exc:
                    dashboard.record_error("tts", f"Unable to apply updated TTS settings: {exc}")

            if microphone is not None:
                for transcript in microphone.poll_transcripts():
                    memory.add_audience_utterance(transcript.text)
                    latest_audience_line = transcript.text
                    dashboard.record_audience(transcript.text)
                    if settings.enable_scene_log:
                        print(f"[audience] {transcript.text}")

            captured = camera.read()
            latest_jpeg_b64 = captured.jpeg_b64
            now = time.monotonic()

            if now - last_tick >= settings.frame_interval_seconds:
                frame_buffer.append(captured.jpeg_b64)
                last_tick = now
                if len(frame_buffer) >= settings.vision_frame_buffer_size:
                    voice_session = speaker.start_session()

                    def on_line_delta(delta: str) -> None:
                        voice_session.submit_text(delta)

                    try:
                        result = await asyncio.to_thread(
                            vision.stream_describe_and_script,
                            list(frame_buffer),
                            memory,
                            on_line_delta,
                        )
                    except Exception as exc:
                        dashboard.record_error("vision", str(exc))
                        if settings.enable_scene_log:
                            print(f"[vision] error: {exc}")
                        voice_session.finish()
                        continue
                    voice_session.finish()

                    latest_line = result.line
                    latest_mode = result.mode
                    memory.add(result.scene_summary, result.mode, result.line)
                    dashboard.record_response(
                        mode=result.mode,
                        line=result.line,
                        scene=result.scene_summary,
                        buffered_frames=len(frame_buffer),
                    )

                    if settings.enable_scene_log:
                        print(
                            f"[{result.mode}] buffered {len(frame_buffer)} frames | "
                            f"{result.scene_summary} -> {result.line}"
                        )

            if settings.show_preview:
                preview = captured.preview
                if latest_line:
                    _draw_overlay(preview, latest_line, latest_mode)
                if latest_audience_line:
                    cv2.putText(
                        preview,
                        f"Heard: {latest_audience_line[:90]}",
                        (28, 126),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (180, 255, 180),
                        2,
                        cv2.LINE_AA,
                    )
                keep_going = camera.show(preview)
                if not keep_going:
                    break
            else:
                await asyncio.sleep(0.03)
    finally:
        vision.close()
        speaker.close()
        if dashboard_server is not None:
            dashboard_server.stop()
        if microphone is not None:
            microphone.close()
        camera.close()


def run() -> None:
    settings = load_settings()
    asyncio.run(_run_loop(settings))
