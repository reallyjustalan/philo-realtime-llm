from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


def _as_bool(value: str, default: bool) -> bool:
    if not value:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    vision_api_key: str
    vision_model: str
    vision_api_base: str
    vision_reasoning_effort: str
    audio_api_key: str
    audio_api_base: str
    stt_enabled: bool
    stt_backend: str
    stt_model: str
    stt_language: str
    stt_sample_rate: int
    stt_channels: int
    stt_block_duration_ms: int
    stt_min_speech_seconds: float
    stt_silence_seconds: float
    stt_energy_threshold: float
    microphone_input_device: str
    camera_index: int
    frame_width: int
    frame_jpeg_quality: int
    frame_interval_seconds: float
    vision_frame_buffer_size: int
    request_timeout_seconds: float
    max_script_chars: int
    stream_min_chars: int
    stream_chunk_soft_limit: int
    tts_backend: str
    openai_tts_model: str
    openai_tts_voice: str
    openai_tts_instructions: str
    openai_tts_speed: float
    openai_tts_voice_options: str
    system_prompt_suffix: str
    user_prompt_suffix: str
    operator_memory_note: str
    show_preview: bool
    window_name: str
    persona_name: str
    persona_style: str
    enable_scene_log: bool
    dashboard_enabled: bool
    dashboard_host: str
    dashboard_port: int
    dashboard_log_path: str
    vibevoice_ws_base: str
    vibevoice_voice: str
    vibevoice_cfg: float
    vibevoice_steps: int
    vibevoice_sample_rate: int
    kokoro_voice: str
    kokoro_lang_code: str
    kokoro_speed: float
    kokoro_voice_options: str
    audio_output_device: str


def load_settings() -> Settings:
    load_dotenv()
    vision_frame_buffer_size = max(1, int(os.getenv("VISION_FRAME_BUFFER_SIZE", "3")))
    return Settings(
        vision_api_key=os.getenv("VISION_API_KEY", "").strip(),
        vision_model=os.getenv("VISION_MODEL", "gpt-5-mini").strip(),
        vision_api_base=os.getenv("VISION_API_BASE", "https://api.openai.com/v1").rstrip("/"),
        vision_reasoning_effort=os.getenv("VISION_REASONING_EFFORT", "minimal").strip(),
        audio_api_key=os.getenv("AUDIO_API_KEY", os.getenv("VISION_API_KEY", "")).strip(),
        audio_api_base=os.getenv("AUDIO_API_BASE", os.getenv("VISION_API_BASE", "https://api.openai.com/v1")).rstrip(
            "/"
        ),
        stt_enabled=_as_bool(os.getenv("STT_ENABLED", "true"), True),
        stt_backend=os.getenv("STT_BACKEND", "openai").strip().lower(),
        stt_model=os.getenv("STT_MODEL", "gpt-4o-mini-transcribe").strip(),
        stt_language=os.getenv("STT_LANGUAGE", "").strip(),
        stt_sample_rate=int(os.getenv("STT_SAMPLE_RATE", "16000")),
        stt_channels=int(os.getenv("STT_CHANNELS", "1")),
        stt_block_duration_ms=int(os.getenv("STT_BLOCK_DURATION_MS", "100")),
        stt_min_speech_seconds=float(os.getenv("STT_MIN_SPEECH_SECONDS", "0.7")),
        stt_silence_seconds=float(os.getenv("STT_SILENCE_SECONDS", "0.9")),
        stt_energy_threshold=float(os.getenv("STT_ENERGY_THRESHOLD", "0.015")),
        microphone_input_device=os.getenv("MICROPHONE_INPUT_DEVICE", "").strip(),
        camera_index=int(os.getenv("CAMERA_INDEX", "0")),
        frame_width=int(os.getenv("FRAME_WIDTH", "960")),
        frame_jpeg_quality=int(os.getenv("FRAME_JPEG_QUALITY", "80")),
        frame_interval_seconds=float(os.getenv("FRAME_INTERVAL_SECONDS", "2.0")),
        vision_frame_buffer_size=vision_frame_buffer_size,
        request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "25.0")),
        max_script_chars=int(os.getenv("MAX_SCRIPT_CHARS", "140")),
        stream_min_chars=int(os.getenv("STREAM_MIN_CHARS", "24")),
        stream_chunk_soft_limit=int(os.getenv("STREAM_CHUNK_SOFT_LIMIT", "90")),
        tts_backend=os.getenv("TTS_BACKEND", "vibevoice").strip().lower(),
        openai_tts_model=os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip(),
        openai_tts_voice=os.getenv("OPENAI_TTS_VOICE", "marin").strip(),
        openai_tts_instructions=os.getenv("OPENAI_TTS_INSTRUCTIONS", "").strip(),
        openai_tts_speed=float(os.getenv("OPENAI_TTS_SPEED", "1.0")),
        openai_tts_voice_options=os.getenv(
            "OPENAI_TTS_VOICE_OPTIONS",
            "alloy,ash,ballad,coral,echo,fable,nova,onyx,sage,shimmer,verse,marin,cedar",
        ).strip(),
        system_prompt_suffix=os.getenv("SYSTEM_PROMPT_SUFFIX", "").strip(),
        user_prompt_suffix=os.getenv("USER_PROMPT_SUFFIX", "").strip(),
        operator_memory_note=os.getenv("OPERATOR_MEMORY_NOTE", "").strip(),
        show_preview=_as_bool(os.getenv("SHOW_PREVIEW", "true"), True),
        window_name=os.getenv("WINDOW_NAME", "Philo Real-Time LLM").strip(),
        persona_name=os.getenv("PERSONA_NAME", "Little Witness").strip(),
        persona_style=os.getenv("PERSONA_STYLE", "tragic-theatrical").strip(),
        enable_scene_log=_as_bool(os.getenv("ENABLE_SCENE_LOG", "true"), True),
        dashboard_enabled=_as_bool(os.getenv("DASHBOARD_ENABLED", "true"), True),
        dashboard_host=os.getenv("DASHBOARD_HOST", "127.0.0.1").strip(),
        dashboard_port=int(os.getenv("DASHBOARD_PORT", "8765")),
        dashboard_log_path=os.getenv("DASHBOARD_LOG_PATH", "logs/philo_events.jsonl").strip(),
        vibevoice_ws_base=os.getenv("VIBEVOICE_WS_BASE", "ws://127.0.0.1:3000").rstrip("/"),
        vibevoice_voice=os.getenv("VIBEVOICE_VOICE", "").strip(),
        vibevoice_cfg=float(os.getenv("VIBEVOICE_CFG", "1.5")),
        vibevoice_steps=int(os.getenv("VIBEVOICE_STEPS", "5")),
        vibevoice_sample_rate=int(os.getenv("VIBEVOICE_SAMPLE_RATE", "24000")),
        kokoro_voice=os.getenv("KOKORO_VOICE", "af_heart").strip(),
        kokoro_lang_code=os.getenv("KOKORO_LANG_CODE", "a").strip(),
        kokoro_speed=float(os.getenv("KOKORO_SPEED", "1.0")),
        kokoro_voice_options=os.getenv(
            "KOKORO_VOICE_OPTIONS",
            "af_heart,af_bella,af_nicole,af_sarah,am_adam,am_michael,bf_emma,bm_george",
        ).strip(),
        audio_output_device=os.getenv("AUDIO_OUTPUT_DEVICE", "").strip(),
    )
