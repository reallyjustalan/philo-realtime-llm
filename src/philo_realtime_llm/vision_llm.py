from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from openai import OpenAI

from .config import Settings
from .memory import RollingMemory
from .persona import build_system_prompt, build_user_prompt


@dataclass(slots=True)
class VisionResponse:
    scene_summary: str
    mode: str
    line: str


class _StreamingEnvelopeParser:
    def __init__(self, max_line_chars: int) -> None:
        self._buffer = ""
        self._line_started = False
        self._line_done = False
        self._spoken_index = 0
        self._max_line_chars = max_line_chars

    def push(self, delta: str) -> str:
        self._buffer += delta
        if not self._line_started:
            line_tag = "LINE:"
            start = self._buffer.find(line_tag)
            if start == -1:
                return ""
            self._line_started = True
            self._spoken_index = start + len(line_tag)

        if self._line_done:
            return ""

        mode_tag = "\nMODE:"
        end = self._buffer.find(mode_tag, self._spoken_index)
        if end != -1:
            self._line_done = True
            chunk = self._buffer[self._spoken_index:end]
            self._spoken_index = end
            return chunk.strip()[: self._max_line_chars]

        chunk = self._buffer[self._spoken_index :]
        self._spoken_index = len(self._buffer)
        return chunk

    def finalize(self) -> VisionResponse:
        lines = [line.strip() for line in self._buffer.splitlines() if line.strip()]
        parsed: dict[str, str] = {}
        for line in lines:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            parsed[key.strip().upper()] = value.strip()

        line = parsed.get("LINE", "")[: self._max_line_chars].strip()
        if not line:
            raise RuntimeError(f"Vision model returned no LINE field. Raw output: {self._buffer}")

        return VisionResponse(
            scene_summary=parsed.get("SCENE", "No scene summary"),
            mode=parsed.get("MODE", "meta"),
            line=line,
        )


class VisionLLMClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def stream_describe_and_script(
        self,
        jpeg_b64_frames: list[str],
        memory: RollingMemory,
        on_line_delta: Callable[[str], None],
    ) -> VisionResponse:
        parser = _StreamingEnvelopeParser(self._settings.max_script_chars)
        client = OpenAI(
            api_key=self._settings.vision_api_key,
            base_url=self._settings.vision_api_base,
            timeout=self._settings.request_timeout_seconds,
        )
        user_content = [{"type": "input_text", "text": build_user_prompt(self._settings, memory, len(jpeg_b64_frames))}]
        for jpeg_b64 in jpeg_b64_frames:
            user_content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{jpeg_b64}",
                }
            )

        with client.responses.stream(
            model=self._settings.vision_model,
            reasoning={"effort": self._settings.vision_reasoning_effort},
            input=[
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": build_system_prompt(self._settings)}],
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
        ) as stream:
            for event in stream:
                if getattr(event, "type", "") != "response.output_text.delta":
                    continue
                delta = getattr(event, "delta", "")
                if not delta:
                    continue
                line_delta = parser.push(delta)
                if line_delta:
                    on_line_delta(line_delta)

            stream.until_done()

        return parser.finalize()

    def close(self) -> None:
        return None
