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
AUDIO_API_KEY=your-key
AUDIO_API_BASE=https://api.openai.com/v1
STT_ENABLED=true
STT_BACKEND=openai
STT_MODEL=gpt-4o-mini-transcribe
MICROPHONE_INPUT_DEVICE=
CAMERA_INDEX=0
FRAME_INTERVAL_SECONDS=2.0
VISION_FRAME_BUFFER_SIZE=3
MAX_SCRIPT_CHARS=140
DASHBOARD_ENABLED=true
DASHBOARD_HOST=127.0.0.1
DASHBOARD_PORT=8765
DASHBOARD_LOG_PATH=logs/philo_events.jsonl
TTS_BACKEND=vibevoice
OPENAI_TTS_MODEL=gpt-4o-mini-tts
OPENAI_TTS_VOICE=marin
OPENAI_TTS_INSTRUCTIONS=
OPENAI_TTS_SPEED=1.0
OPENAI_TTS_VOICE_OPTIONS=alloy,ash,ballad,coral,echo,fable,nova,onyx,sage,shimmer,verse,marin,cedar
VIBEVOICE_WS_BASE=ws://127.0.0.1:3000
VIBEVOICE_VOICE=
VIBEVOICE_CFG=1.5
VIBEVOICE_STEPS=5
KOKORO_VOICE=af_heart
KOKORO_LANG_CODE=a
KOKORO_SPEED=1.0
KOKORO_VOICE_OPTIONS=af_heart,af_bella,af_nicole,af_sarah,am_adam,am_michael,bf_emma,bm_george
SHOW_PREVIEW=true
```

## Dashboard

When `DASHBOARD_ENABLED=true`, the app starts a small local dashboard at `http://127.0.0.1:8765` by default.

It shows:

- the latest spoken line and scene
- the recent audience and model event log
- the active TTS backend
- runtime errors
- quick test buttons for vision, TTS, and STT
- prompt controls
- memory state and memory clear controls
- API and backend settings, including voice selection
- a restart recommendation banner for settings that do not fully hot-apply

Each audience utterance and model response is also appended to `DASHBOARD_LOG_PATH` as JSONL.

Settings saved through the dashboard are written back into `.env`.

## TTS Backends

`TTS_BACKEND=vibevoice` keeps the current websocket streaming path.

`TTS_BACKEND=openai` sends TTS requests to the Audio API and plays back streamed PCM locally.

`TTS_BACKEND=kokoro` switches to a local Kokoro backend. This backend currently buffers one line per utterance and then speaks it, instead of streaming phrase-by-phrase like VibeVoice.

For Kokoro you will also need the Python package and its system requirements, especially `espeak-ng`. The repo now exposes this as an optional dependency via `uv sync --extra kokoro`.

## STT Backends

`STT_BACKEND=openai` captures audio from your Mac microphone with `sounddevice`, segments speech locally, and sends those segments to the Audio API transcription endpoint.

That means the microphone still lives on your laptop, but the transcription itself is API-based.

## OpenRouter

If you want to prefer OpenRouter for the vision/chat side, point:

- `VISION_API_BASE=https://openrouter.ai/api/v1`
- `VISION_MODEL=<an OpenRouter vision-capable model id>`

This repo's vision path is closest to OpenRouter's OpenAI-compatible Responses support. Audio speech/transcription support is not currently wired through OpenRouter in this project, so the audio controls are still intended for OpenAI-compatible audio endpoints or the local VibeVoice/Kokoro paths.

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
- The dashboard can log audience and response events and lets you switch the active voice while the app is running.
- `TTS_BACKEND` can be set to `vibevoice`, `openai`, or `kokoro`.
- `STT_BACKEND=openai` uses the mic on the local machine but sends captured speech segments to the transcription API.
- The TTS layer targets the custom `philo-vibevoice-service`, which wraps `VibeVoice-Realtime-0.5B` for incremental text sessions.
- Audience speech is folded into the toy's prompt memory so the toy can reply with conversational context instead of only reacting to the image.
- Prompts are deliberately configurable so you can tune the balance between pleading, provocation, irony, theatricality, and philosophical reflection.
