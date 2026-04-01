from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .config import Settings
from .memory import RollingMemory


EDITABLE_FIELDS = {
    "vision_api_key": "VISION_API_KEY",
    "vision_api_base": "VISION_API_BASE",
    "vision_model": "VISION_MODEL",
    "vision_reasoning_effort": "VISION_REASONING_EFFORT",
    "audio_api_key": "AUDIO_API_KEY",
    "audio_api_base": "AUDIO_API_BASE",
    "stt_backend": "STT_BACKEND",
    "stt_model": "STT_MODEL",
    "stt_language": "STT_LANGUAGE",
    "tts_backend": "TTS_BACKEND",
    "openai_tts_model": "OPENAI_TTS_MODEL",
    "openai_tts_voice": "OPENAI_TTS_VOICE",
    "openai_tts_instructions": "OPENAI_TTS_INSTRUCTIONS",
    "openai_tts_speed": "OPENAI_TTS_SPEED",
    "vibevoice_ws_base": "VIBEVOICE_WS_BASE",
    "vibevoice_voice": "VIBEVOICE_VOICE",
    "vibevoice_cfg": "VIBEVOICE_CFG",
    "vibevoice_steps": "VIBEVOICE_STEPS",
    "kokoro_voice": "KOKORO_VOICE",
    "kokoro_lang_code": "KOKORO_LANG_CODE",
    "kokoro_speed": "KOKORO_SPEED",
    "frame_interval_seconds": "FRAME_INTERVAL_SECONDS",
    "vision_frame_buffer_size": "VISION_FRAME_BUFFER_SIZE",
    "persona_name": "PERSONA_NAME",
    "persona_style": "PERSONA_STYLE",
    "system_prompt_suffix": "SYSTEM_PROMPT_SUFFIX",
    "user_prompt_suffix": "USER_PROMPT_SUFFIX",
    "operator_memory_note": "OPERATOR_MEMORY_NOTE",
}

RESTART_REQUIRED_FIELDS = {
    "stt_backend",
}


class VoiceUpdateRequest(BaseModel):
    voice: str


class SettingsUpdateRequest(BaseModel):
    values: dict[str, Any]


class MemoryActionRequest(BaseModel):
    action: str
    note: str | None = None


class TestActionRequest(BaseModel):
    action: str


class RuntimeDashboard:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=200)
        self._errors: deque[dict[str, Any]] = deque(maxlen=100)
        self._active_voice = settings.vibevoice_voice or settings.openai_tts_voice or settings.kokoro_voice
        self._available_voices: list[str] = []
        self._tts_backend = settings.tts_backend
        self._latest: dict[str, Any] = {
            "mode": "idle",
            "line": "",
            "scene": "",
            "audience": "",
            "buffered_frames": 0,
            "timestamp": None,
        }
        self._memory: RollingMemory | None = None
        self._log_path = Path(settings.dashboard_log_path).expanduser() if settings.dashboard_log_path else None
        self._env_path = Path(".env")
        self._settings_version = 0
        self._restart_required_fields: set[str] = set()
        self._test_callbacks: dict[str, Any] = {}
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def attach_memory(self, memory: RollingMemory) -> None:
        self._memory = memory
        memory.set_operator_note(self._settings.operator_memory_note)

    def settings_version(self) -> int:
        with self._lock:
            return self._settings_version

    def register_test_callback(self, action: str, callback) -> None:
        self._test_callbacks[action] = callback

    def set_tts_backend(self, backend: str) -> None:
        with self._lock:
            self._tts_backend = backend

    def update_available_voices(self, voices: list[str], default_voice: str | None = None) -> None:
        cleaned = [voice.strip() for voice in voices if voice and voice.strip()]
        with self._lock:
            self._available_voices = cleaned
            if default_voice and default_voice in cleaned and not self._active_voice:
                self._active_voice = default_voice
            elif cleaned and self._active_voice not in cleaned:
                self._active_voice = default_voice if default_voice in cleaned else cleaned[0]

    def get_selected_voice(self) -> str:
        with self._lock:
            return self._active_voice

    def set_selected_voice(self, voice: str) -> str:
        cleaned = voice.strip()
        if not cleaned:
            raise ValueError("Voice cannot be empty.")
        with self._lock:
            self._active_voice = cleaned
            if self._settings.tts_backend == "openai":
                self._settings.openai_tts_voice = cleaned
            elif self._settings.tts_backend == "kokoro":
                self._settings.kokoro_voice = cleaned
            else:
                self._settings.vibevoice_voice = cleaned
            self._settings_version += 1
        self._persist_settings()
        return self._active_voice

    def record_audience(self, text: str) -> None:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return
        timestamp = self._now()
        with self._lock:
            self._latest["audience"] = cleaned
            self._latest["timestamp"] = timestamp
            event = {
                "type": "audience",
                "timestamp": timestamp,
                "text": cleaned,
                "tts_backend": self._tts_backend,
                "voice": self._active_voice,
            }
            self._events.appendleft(event)
        self._append_log(event)

    def record_response(self, *, mode: str, line: str, scene: str, buffered_frames: int) -> None:
        timestamp = self._now()
        with self._lock:
            event = {
                "type": "response",
                "timestamp": timestamp,
                "mode": mode,
                "line": line,
                "scene": scene,
                "buffered_frames": buffered_frames,
                "tts_backend": self._tts_backend,
                "voice": self._active_voice,
            }
            self._latest.update(
                {
                    "mode": mode,
                    "line": line,
                    "scene": scene,
                    "buffered_frames": buffered_frames,
                    "timestamp": timestamp,
                }
            )
            self._events.appendleft(event)
        self._append_log(event)

    def record_error(self, source: str, message: str) -> None:
        entry = {"source": source, "message": message, "timestamp": self._now()}
        with self._lock:
            self._errors.appendleft(entry)
        self._append_log({"type": "error", **entry})

    def update_settings(self, values: dict[str, Any]) -> None:
        with self._lock:
            for key, raw in values.items():
                if key not in EDITABLE_FIELDS:
                    continue
                value = self._coerce_value(key, raw)
                setattr(self._settings, key, value)
                if key == "operator_memory_note" and self._memory is not None:
                    self._memory.set_operator_note(str(value))
                if key in RESTART_REQUIRED_FIELDS:
                    self._restart_required_fields.add(key)
            self._tts_backend = self._settings.tts_backend
            self._settings_version += 1
        self._persist_settings()

    def apply_memory_action(self, action: str, note: str | None = None) -> None:
        if self._memory is None:
            return
        if action == "clear":
            self._memory.clear()
        elif action == "clear_audience":
            self._memory.clear_audience()
        elif action == "set_note":
            self._memory.set_operator_note(note or "")
            with self._lock:
                self._settings.operator_memory_note = self._memory.operator_note()
                self._settings_version += 1
            self._persist_settings()
        else:
            raise ValueError(f"Unknown memory action: {action}")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latest = dict(self._latest)
            tts_backend = self._tts_backend
            active_voice = self._active_voice
            available_voices = list(self._available_voices)
            events = list(self._events)
            errors = list(self._errors)
            settings_snapshot = self._settings_snapshot()
            restart_required_fields = sorted(self._restart_required_fields)
        memory_snapshot = self._memory_snapshot()
        return {
            "tts_backend": tts_backend,
            "active_voice": active_voice,
            "available_voices": available_voices,
            "latest": latest,
            "events": events,
            "errors": errors,
            "settings": settings_snapshot,
            "memory": memory_snapshot,
            "restart_required_fields": restart_required_fields,
        }

    def run_test(self, action: str) -> str:
        callback = self._test_callbacks.get(action)
        if callback is None:
            raise ValueError(f"Unknown test action: {action}")
        result = callback()
        return str(result)

    def _settings_snapshot(self) -> dict[str, Any]:
        return {
            "vision_api_key": self._mask_secret(self._settings.vision_api_key),
            "vision_api_base": self._settings.vision_api_base,
            "vision_model": self._settings.vision_model,
            "vision_reasoning_effort": self._settings.vision_reasoning_effort,
            "audio_api_key": self._mask_secret(self._settings.audio_api_key),
            "audio_api_base": self._settings.audio_api_base,
            "stt_backend": self._settings.stt_backend,
            "stt_model": self._settings.stt_model,
            "stt_language": self._settings.stt_language,
            "tts_backend": self._settings.tts_backend,
            "openai_tts_model": self._settings.openai_tts_model,
            "openai_tts_voice": self._settings.openai_tts_voice,
            "openai_tts_instructions": self._settings.openai_tts_instructions,
            "openai_tts_speed": self._settings.openai_tts_speed,
            "vibevoice_ws_base": self._settings.vibevoice_ws_base,
            "vibevoice_voice": self._settings.vibevoice_voice,
            "vibevoice_cfg": self._settings.vibevoice_cfg,
            "vibevoice_steps": self._settings.vibevoice_steps,
            "kokoro_voice": self._settings.kokoro_voice,
            "kokoro_lang_code": self._settings.kokoro_lang_code,
            "kokoro_speed": self._settings.kokoro_speed,
            "frame_interval_seconds": self._settings.frame_interval_seconds,
            "vision_frame_buffer_size": self._settings.vision_frame_buffer_size,
            "persona_name": self._settings.persona_name,
            "persona_style": self._settings.persona_style,
            "system_prompt_suffix": self._settings.system_prompt_suffix,
            "user_prompt_suffix": self._settings.user_prompt_suffix,
            "operator_memory_note": self._settings.operator_memory_note,
        }

    def _memory_snapshot(self) -> dict[str, Any]:
        if self._memory is None:
            return {"rendered": "", "audience": "", "operator_note": ""}
        return {
            "rendered": self._memory.render(),
            "audience": self._memory.render_audience(),
            "operator_note": self._memory.operator_note(),
        }

    def _persist_settings(self) -> None:
        existing = {}
        ordered_keys: list[str] = []
        if self._env_path.exists():
            for line in self._env_path.read_text(encoding="utf-8").splitlines():
                if "=" not in line or line.lstrip().startswith("#"):
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                existing[key] = value
                ordered_keys.append(key)

        for attr, env_key in EDITABLE_FIELDS.items():
            value = getattr(self._settings, attr)
            existing[env_key] = self._stringify(value)
            if env_key not in ordered_keys:
                ordered_keys.append(env_key)

        lines = [f"{key}={existing[key]}" for key in ordered_keys]
        self._env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _append_log(self, event: dict[str, Any]) -> None:
        if not self._log_path:
            return
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=True))
            handle.write("\n")

    @staticmethod
    def _coerce_value(key: str, value: Any) -> Any:
        if key in {"frame_interval_seconds", "openai_tts_speed", "vibevoice_cfg", "kokoro_speed"}:
            return float(value)
        if key in {"vision_frame_buffer_size", "vibevoice_steps"}:
            return int(value)
        return "" if value is None else str(value).strip()

    @staticmethod
    def _stringify(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    @staticmethod
    def _mask_secret(secret: str) -> str:
        if not secret:
            return ""
        if len(secret) <= 8:
            return "*" * len(secret)
        return f"{secret[:4]}...{secret[-4:]}"

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()


def create_dashboard_app(controller: RuntimeDashboard) -> FastAPI:
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _render_dashboard_html()

    @app.get("/api/state")
    async def state() -> dict[str, Any]:
        return controller.snapshot()

    @app.post("/api/voice")
    async def set_voice(payload: VoiceUpdateRequest) -> dict[str, str]:
        try:
            voice = controller.set_selected_voice(payload.voice)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"voice": voice}

    @app.post("/api/settings")
    async def set_settings(payload: SettingsUpdateRequest) -> dict[str, str]:
        controller.update_settings(payload.values)
        return {"status": "ok"}

    @app.post("/api/memory")
    async def memory_action(payload: MemoryActionRequest) -> dict[str, str]:
        try:
            controller.apply_memory_action(payload.action, payload.note)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok"}

    @app.post("/api/test")
    async def run_test(payload: TestActionRequest) -> dict[str, str]:
        try:
            message = controller.run_test(payload.action)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            controller.record_error(payload.action, str(exc))
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"status": "ok", "message": message}

    return app


class DashboardServer:
    def __init__(self, settings: Settings, controller: RuntimeDashboard) -> None:
        self._config = uvicorn.Config(
            create_dashboard_app(controller),
            host=settings.dashboard_host,
            port=settings.dashboard_port,
            log_level="warning",
        )
        self._server = uvicorn.Server(self._config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=2)


def _render_dashboard_html() -> str:
    return """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Philo Control Panel</title>
    <style>
      :root {
        --bg: #f3efe6;
        --panel: rgba(255, 250, 242, 0.94);
        --ink: #201915;
        --accent: #8b3a2d;
        --muted: #6d6157;
        --line: #d8c9b7;
        --danger: #ab3a2d;
      }
      * { box-sizing: border-box; }
      body {
        margin: 0;
        font-family: Georgia, "Times New Roman", serif;
        background: linear-gradient(135deg, #efe4d4, #f8f4ec 55%, #e6ddd0);
        color: var(--ink);
      }
      main {
        max-width: 1240px;
        margin: 0 auto;
        padding: 20px;
      }
      h1, h2, h3 { margin: 0 0 12px; }
      .layout {
        display: grid;
        gap: 16px;
        grid-template-columns: 1.2fr 1fr;
      }
      .stack {
        display: grid;
        gap: 16px;
      }
      .panel {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 16px;
        box-shadow: 0 10px 30px rgba(73, 48, 28, 0.08);
      }
      .hero-line {
        font-size: 26px;
        line-height: 1.35;
        min-height: 4.5rem;
      }
      .meta {
        color: var(--muted);
        font-size: 14px;
      }
      .two-col {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
      }
      .three-col {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
      }
      label {
        display: block;
        font-size: 14px;
        margin-bottom: 4px;
        color: var(--muted);
      }
      input, textarea, select, button {
        font: inherit;
      }
      input, textarea, select {
        width: 100%;
        padding: 10px 12px;
        border: 1px solid var(--line);
        border-radius: 12px;
        background: #fffefb;
      }
      textarea {
        min-height: 88px;
        resize: vertical;
      }
      button {
        border: none;
        border-radius: 999px;
        padding: 10px 14px;
        background: var(--accent);
        color: #fff8f3;
        cursor: pointer;
      }
      .secondary {
        background: #dfd2c1;
        color: #2e251e;
      }
      .danger {
        background: var(--danger);
      }
      .button-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 12px;
      }
      ul {
        list-style: none;
        margin: 0;
        padding: 0;
        display: grid;
        gap: 10px;
        max-height: 300px;
        overflow: auto;
      }
      li {
        padding: 12px;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.72);
        border: 1px solid rgba(139, 58, 45, 0.12);
      }
      pre {
        white-space: pre-wrap;
        word-break: break-word;
        background: rgba(255,255,255,0.7);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 12px;
        margin: 0;
        max-height: 240px;
        overflow: auto;
      }
      .status {
        font-size: 13px;
        color: var(--muted);
        margin-top: 8px;
      }
      @media (max-width: 980px) {
        .layout, .two-col, .three-col { grid-template-columns: 1fr; }
      }
    </style>
  </head>
  <body>
    <main>
      <h1>Philo Control Panel</h1>
      <div class="layout">
        <div class="stack">
          <section class="panel">
            <div class="meta" id="backend"></div>
            <p class="hero-line" id="latest-line">Waiting for the next line.</p>
            <p class="meta" id="latest-scene"></p>
            <p class="meta" id="latest-extra"></p>
          </section>

          <section class="panel">
            <h2>Runtime Errors</h2>
            <p class="meta" id="restart-banner"></p>
            <ul id="errors"></ul>
          </section>

          <section class="panel">
            <h2>Recent Events</h2>
            <ul id="events"></ul>
          </section>
        </div>

        <div class="stack">
          <section class="panel">
            <h2>Voice Control</h2>
            <label for="voice-select">Active Voice</label>
            <select id="voice-select"></select>
            <div class="button-row">
              <button id="voice-save" type="button">Apply Voice</button>
            </div>
          </section>

          <section class="panel">
            <h2>Quick Tests</h2>
            <div class="button-row">
              <button id="test-vision" type="button">Test Vision</button>
              <button id="test-tts" type="button">Test TTS</button>
              <button id="test-stt" type="button">Test STT</button>
            </div>
            <div class="status" id="test-status"></div>
          </section>

          <section class="panel">
            <h2>Core Settings</h2>
            <div class="three-col">
              <div>
                <label for="tts_backend">TTS Backend</label>
                <select id="tts_backend">
                  <option value="vibevoice">vibevoice</option>
                  <option value="openai">openai</option>
                  <option value="kokoro">kokoro</option>
                </select>
              </div>
              <div>
                <label for="stt_backend">STT Backend</label>
                <select id="stt_backend">
                  <option value="openai">openai</option>
                </select>
              </div>
              <div>
                <label for="vision_model">Vision Model</label>
                <input id="vision_model">
              </div>
            </div>
            <div class="two-col">
              <div>
                <label for="vision_api_base">Vision API Base</label>
                <input id="vision_api_base">
              </div>
              <div>
                <label for="audio_api_base">Audio API Base</label>
                <input id="audio_api_base">
              </div>
            </div>
            <div class="two-col">
              <div>
                <label for="vision_api_key">Vision API Key</label>
                <input id="vision_api_key" placeholder="Leave blank to keep current key">
              </div>
              <div>
                <label for="audio_api_key">Audio API Key</label>
                <input id="audio_api_key" placeholder="Leave blank to keep current key">
              </div>
            </div>
            <div class="three-col">
              <div>
                <label for="frame_interval_seconds">Frame Interval</label>
                <input id="frame_interval_seconds" type="number" step="0.1">
              </div>
              <div>
                <label for="vision_frame_buffer_size">Frame Buffer</label>
                <input id="vision_frame_buffer_size" type="number" step="1">
              </div>
              <div>
                <label for="vision_reasoning_effort">Reasoning Effort</label>
                <input id="vision_reasoning_effort">
              </div>
            </div>
            <div class="button-row">
              <button id="save-core" type="button">Save Core Settings</button>
            </div>
            <div class="status" id="core-status"></div>
          </section>

          <section class="panel">
            <h2>Prompt Controls</h2>
            <div class="two-col">
              <div>
                <label for="persona_name">Persona Name</label>
                <input id="persona_name">
              </div>
              <div>
                <label for="persona_style">Persona Style</label>
                <input id="persona_style">
              </div>
            </div>
            <label for="system_prompt_suffix">System Prompt Suffix</label>
            <textarea id="system_prompt_suffix"></textarea>
            <label for="user_prompt_suffix">User Prompt Suffix</label>
            <textarea id="user_prompt_suffix"></textarea>
            <label for="operator_memory_note">Operator Memory Note</label>
            <textarea id="operator_memory_note"></textarea>
            <div class="button-row">
              <button id="save-prompts" type="button">Save Prompt Controls</button>
            </div>
            <div class="status" id="prompt-status"></div>
          </section>

          <section class="panel">
            <h2>Backend Details</h2>
            <div class="two-col">
              <div>
                <label for="openai_tts_model">OpenAI TTS Model</label>
                <input id="openai_tts_model">
              </div>
              <div>
                <label for="openai_tts_voice">OpenAI TTS Voice</label>
                <input id="openai_tts_voice">
              </div>
            </div>
            <div class="two-col">
              <div>
                <label for="vibevoice_ws_base">VibeVoice WS Base</label>
                <input id="vibevoice_ws_base">
              </div>
              <div>
                <label for="kokoro_voice">Kokoro Voice</label>
                <input id="kokoro_voice">
              </div>
            </div>
            <div class="three-col">
              <div>
                <label for="openai_tts_speed">OpenAI TTS Speed</label>
                <input id="openai_tts_speed" type="number" step="0.1">
              </div>
              <div>
                <label for="vibevoice_cfg">VibeVoice CFG</label>
                <input id="vibevoice_cfg" type="number" step="0.1">
              </div>
              <div>
                <label for="vibevoice_steps">VibeVoice Steps</label>
                <input id="vibevoice_steps" type="number" step="1">
              </div>
            </div>
            <div class="two-col">
              <div>
                <label for="kokoro_lang_code">Kokoro Lang</label>
                <input id="kokoro_lang_code">
              </div>
              <div>
                <label for="kokoro_speed">Kokoro Speed</label>
                <input id="kokoro_speed" type="number" step="0.1">
              </div>
            </div>
            <label for="openai_tts_instructions">OpenAI TTS Instructions</label>
            <textarea id="openai_tts_instructions"></textarea>
            <div class="button-row">
              <button id="save-backends" type="button">Save Backend Settings</button>
            </div>
            <div class="status" id="backend-status"></div>
          </section>

          <section class="panel">
            <h2>Memory</h2>
            <h3>Operator Note</h3>
            <pre id="memory-note"></pre>
            <h3>Scene Memory</h3>
            <pre id="memory-rendered"></pre>
            <h3>Audience Memory</h3>
            <pre id="memory-audience"></pre>
            <div class="button-row">
              <button class="secondary" id="clear-audience" type="button">Clear Audience</button>
              <button class="danger" id="clear-memory" type="button">Clear All Memory</button>
            </div>
            <div class="status" id="memory-status"></div>
          </section>
        </div>
      </div>
    </main>
    <script>
      const stateCache = { settings: null };

      async function postJson(url, body) {
        const response = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        if (!response.ok) {
          const payload = await response.json().catch(() => ({}));
          throw new Error(payload.detail || `Request failed: ${response.status}`);
        }
        return response.json();
      }

      function setStatus(id, text) {
        document.getElementById(id).textContent = text;
      }

      function renderList(id, items, render) {
        const el = document.getElementById(id);
        el.innerHTML = '';
        items.forEach((item) => {
          const li = document.createElement('li');
          li.innerHTML = render(item);
          el.appendChild(li);
        });
        if (!items.length) {
          const li = document.createElement('li');
          li.innerHTML = '<div class="meta">Nothing here yet.</div>';
          el.appendChild(li);
        }
      }

      function populateSettings(settings) {
        stateCache.settings = settings;
        const ids = [
          'vision_api_base', 'audio_api_base', 'vision_model', 'vision_reasoning_effort',
          'stt_backend', 'stt_model', 'stt_language', 'tts_backend', 'openai_tts_model',
          'openai_tts_voice', 'openai_tts_instructions', 'openai_tts_speed',
          'vibevoice_ws_base', 'vibevoice_voice', 'vibevoice_cfg', 'vibevoice_steps',
          'kokoro_voice', 'kokoro_lang_code', 'kokoro_speed', 'frame_interval_seconds',
          'vision_frame_buffer_size', 'persona_name', 'persona_style',
          'system_prompt_suffix', 'user_prompt_suffix', 'operator_memory_note'
        ];
        ids.forEach((id) => {
          const node = document.getElementById(id);
          if (node && document.activeElement !== node) node.value = settings[id] ?? '';
        });
        const visionKey = document.getElementById('vision_api_key');
        const audioKey = document.getElementById('audio_api_key');
        if (document.activeElement !== visionKey) {
          visionKey.placeholder = settings.vision_api_key ? `Current: ${settings.vision_api_key}` : 'No key saved';
        }
        if (document.activeElement !== audioKey) {
          audioKey.placeholder = settings.audio_api_key ? `Current: ${settings.audio_api_key}` : 'No key saved';
        }
      }

      async function refresh() {
        const response = await fetch('/api/state');
        const state = await response.json();

        document.getElementById('backend').textContent =
          `Backend: ${state.tts_backend} | Active voice: ${state.active_voice || 'default'}`;
        document.getElementById('latest-line').textContent = state.latest.line || 'Waiting for the next line.';
        document.getElementById('latest-scene').textContent = state.latest.scene ? `Scene: ${state.latest.scene}` : '';
        document.getElementById('latest-extra').textContent =
          `Mode: ${state.latest.mode || 'idle'} | Buffered frames: ${state.latest.buffered_frames || 0} | Audience: ${state.latest.audience || 'none'}`;
        document.getElementById('restart-banner').textContent =
          state.restart_required_fields && state.restart_required_fields.length
            ? `Restart recommended for: ${state.restart_required_fields.join(', ')}`
            : 'No restart currently recommended.';

        const voiceSelect = document.getElementById('voice-select');
        const currentOptions = new Set(Array.from(voiceSelect.options).map((option) => option.value));
        const incoming = state.available_voices || [];
        if (incoming.length && (incoming.length !== currentOptions.size || incoming.some((voice) => !currentOptions.has(voice)))) {
          voiceSelect.innerHTML = '';
          incoming.forEach((voice) => {
            const option = document.createElement('option');
            option.value = voice;
            option.textContent = voice;
            voiceSelect.appendChild(option);
          });
        }
        if (state.active_voice) voiceSelect.value = state.active_voice;

        populateSettings(state.settings);
        document.getElementById('memory-note').textContent = state.memory.operator_note || 'No operator note.';
        document.getElementById('memory-rendered').textContent = state.memory.rendered || 'No prior moments yet.';
        document.getElementById('memory-audience').textContent = state.memory.audience || 'No audience speech remembered yet.';

        renderList('events', state.events || [], (event) => {
          if (event.type === 'response') {
            return `<div><strong>${event.line}</strong></div><div class="meta">${event.mode} | ${event.scene} | voice=${event.voice}</div>`;
          }
          return `<div><strong>${event.text}</strong></div><div class="meta">${event.type} | voice=${event.voice}</div>`;
        });

        renderList('errors', state.errors || [], (error) =>
          `<div><strong>${error.source}</strong></div><div>${error.message}</div><div class="meta">${error.timestamp}</div>`
        );
      }

      document.getElementById('voice-save').addEventListener('click', async () => {
        try {
          await postJson('/api/voice', { voice: document.getElementById('voice-select').value });
          setStatus('backend-status', 'Voice updated.');
          await refresh();
        } catch (error) {
          setStatus('backend-status', error.message);
        }
      });

      async function saveSettings(ids, statusId) {
        const values = {};
        ids.forEach((id) => {
          const value = document.getElementById(id).value;
          if (id.endsWith('_api_key') && value === '') return;
          values[id] = value;
        });
        try {
          await postJson('/api/settings', { values });
          document.getElementById('vision_api_key').value = '';
          document.getElementById('audio_api_key').value = '';
          setStatus(statusId, 'Saved to runtime and .env.');
          await refresh();
        } catch (error) {
          setStatus(statusId, error.message);
        }
      }

      document.getElementById('save-core').addEventListener('click', () => saveSettings([
        'tts_backend', 'stt_backend', 'vision_model', 'vision_api_base', 'audio_api_base',
        'vision_api_key', 'audio_api_key', 'frame_interval_seconds',
        'vision_frame_buffer_size', 'vision_reasoning_effort', 'stt_model', 'stt_language'
      ], 'core-status'));

      document.getElementById('save-prompts').addEventListener('click', () => saveSettings([
        'persona_name', 'persona_style', 'system_prompt_suffix', 'user_prompt_suffix', 'operator_memory_note'
      ], 'prompt-status'));

      document.getElementById('save-backends').addEventListener('click', () => saveSettings([
        'openai_tts_model', 'openai_tts_voice', 'openai_tts_instructions', 'openai_tts_speed',
        'vibevoice_ws_base', 'vibevoice_voice', 'vibevoice_cfg', 'vibevoice_steps',
        'kokoro_voice', 'kokoro_lang_code', 'kokoro_speed'
      ], 'backend-status'));

      document.getElementById('clear-memory').addEventListener('click', async () => {
        try {
          await postJson('/api/memory', { action: 'clear' });
          setStatus('memory-status', 'Memory cleared.');
          await refresh();
        } catch (error) {
          setStatus('memory-status', error.message);
        }
      });

      document.getElementById('clear-audience').addEventListener('click', async () => {
        try {
          await postJson('/api/memory', { action: 'clear_audience' });
          setStatus('memory-status', 'Audience memory cleared.');
          await refresh();
        } catch (error) {
          setStatus('memory-status', error.message);
        }
      });

      async function runTest(action) {
        try {
          const result = await postJson('/api/test', { action });
          setStatus('test-status', result.message);
          await refresh();
        } catch (error) {
          setStatus('test-status', error.message);
        }
      }

      document.getElementById('test-vision').addEventListener('click', () => runTest('vision'));
      document.getElementById('test-tts').addEventListener('click', () => runTest('tts'));
      document.getElementById('test-stt').addEventListener('click', () => runTest('stt'));

      refresh();
      setInterval(refresh, 1200);
    </script>
  </body>
</html>
"""
