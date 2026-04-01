# Philo Real-Time LLM

An experimental art/philosophy system that:

1. Watches a webcam feed.
2. Sends selected frames to a vision-capable LLM API.
3. Generates a short first-person script as if a toy in the frame were speaking.
4. Listens for audience speech through a microphone and transcribes it.
5. Streams the toy's reply to a local text-to-speech engine in near real time.

The project is designed for philosophical inquiry into pain, simulation, performative suffering, audience complicity, and the gap between behavioral display and conscious experience.

## Project Goals

- Treat the system as an artwork, not just a demo.
- Make the philosophical assumptions explicit.
- Separate "what the voice means" from "how the software runs".
- Keep the technical stack simple enough to adapt during a module or exhibition.

## Chosen Framework

- Language: Python 3.11+
- Runtime style: asynchronous event pipeline
- Webcam: OpenCV
- STT: microphone capture + OpenAI transcription
- Vision API: OpenAI Responses API with streaming enabled
- TTS: Microsoft `VibeVoice-Realtime-0.5B` over websocket streaming
- Configuration: `.env` plus dataclass settings

This framework was chosen because it is:

- Easy to prototype locally on a laptop.
- Flexible about model providers.
- Good for low-latency loop-based interaction.
- Readable enough to support reflective coursework documentation.

## Core Documents

- [Conceptual framework](/Users/alan_a/Desktop/Philo_RealTimeLLM/docs/conceptual-framework.md)
- [Technical design](/Users/alan_a/Desktop/Philo_RealTimeLLM/docs/technical-design.md)
- [Model selection notes](/Users/alan_a/Desktop/Philo_RealTimeLLM/docs/model-selection.md)
- [Windows setup](/Users/alan_a/Desktop/Philo_RealTimeLLM/SETUP_WINDOWS.md)

## Quick Start

1. Initialize the environment with `uv`.
2. Copy `.env.example` to `.env`.
3. Add your API key and choose a vision model.
4. Run the app with `uv run`.

## Installation

```bash
uv sync
```

## Run

```bash
uv run philo-realtime-llm
```

## Start VibeVoice

This project now includes a custom websocket service for VibeVoice, instead of depending on Microsoft's browser demo wrapper.

Run it from an environment that has the VibeVoice package installed:

```bash
philo-vibevoice-service --model-path microsoft/VibeVoice-Realtime-0.5B --device cuda --port 3000
```

By default, the app connects to `ws://127.0.0.1:3000/session`.

### Why A Custom Service

The stock Microsoft demo websocket accepts one whole `text` string per request. This project uses a custom session protocol so the app can stream text incrementally:

- `start`
- `append_text`
- `finish`

The service buffers incoming text into speakable phrases and synthesizes them directly with the underlying VibeVoice model classes.

For the Windows NVIDIA machine, there is also a helper launcher:

```powershell
.\scripts\start_vibevoice_windows.ps1
```

If your `VibeVoice` checkout is not in the default relative location:

```powershell
.\scripts\start_vibevoice_windows.ps1 -VibeVoiceRepo C:\path\to\VibeVoice
```

## Environment

```env
VISION_API_KEY=your-key
VISION_MODEL=gpt-5-mini
VISION_API_BASE=https://api.openai.com/v1
STT_ENABLED=true
STT_MODEL=gpt-4o-mini-transcribe
MICROPHONE_INPUT_DEVICE=
CAMERA_INDEX=0
FRAME_INTERVAL_SECONDS=2.0
VISION_FRAME_BUFFER_SIZE=3
MAX_SCRIPT_CHARS=140
VIBEVOICE_WS_BASE=ws://127.0.0.1:3000
VIBEVOICE_VOICE=
VIBEVOICE_CFG=1.5
VIBEVOICE_STEPS=5
SHOW_PREVIEW=true
```

## Behavior

The voice is intentionally framed as:

- A toy-like entity.
- Cognitively limited and situationally dependent.
- Capable of performing distress language.
- Not treated by the system as literally conscious or morally authoritative.

This distinction matters for the course context: the project studies the appearance of suffering, not the proof of suffering.

## Notes

- `gpt-5-mini` is the default vision model because it is current, image-capable, and suitable for a low-latency scripted loop.
- `gpt-4o-mini-transcribe` is the default speech-to-text model for short conversational audience input.
- The vision layer uses streamed Responses output so speech can begin before the full line is complete.
- `VISION_FRAME_BUFFER_SIZE` controls how many sampled frames are grouped into one vision request before the toy replies.
- The TTS layer targets the custom `philo-vibevoice-service`, which wraps `VibeVoice-Realtime-0.5B` for incremental text sessions.
- Audience speech is folded into the toy's prompt memory so the toy can reply with conversational context instead of only reacting to the image.
- Prompts are deliberately configurable so you can tune the balance between pleading, provocation, irony, theatricality, and philosophical reflection.
