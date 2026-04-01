# Technical Design

## System Overview

The installation is built as a small asynchronous pipeline:

1. Capture a webcam frame.
2. Downscale and JPEG-encode it.
3. Send the frame and scene context to a vision-capable LLM.
4. Stream back a short utterance from the toy's perspective.
5. Chunk the spoken text as it arrives.
6. Send each chunk to a custom VibeVoice websocket session service.
7. Play returned PCM audio chunks immediately.
7. Repeat at a fixed interval.

## Why This Architecture

- It keeps latency manageable.
- It supports interchangeable model providers.
- It makes the "persona" logic independent from the camera and TTS layers.
- It is easy to reason about during a philosophy presentation.

## Main Components

### `config.py`

Loads environment settings such as model choice, frame cadence, streaming thresholds, and VibeVoice websocket settings.

### `camera.py`

Reads frames from the webcam and returns:

- the full frame,
- a preview-ready version,
- and a base64-encoded JPEG payload for the API.

### `persona.py`

Builds the system prompt and user payload. This module contains the installation's rhetorical framework: toy identity, distress style, limits on length, and philosophical mode.

### `memory.py`

Stores a tiny rolling history of recent toy utterances and scene summaries so the voice feels temporally continuous.

### `vision_llm.py`

Calls the OpenAI Responses API with streaming enabled and parses a line-first text envelope.

### `tts.py`

Streams text chunks to a custom websocket session service that wraps Microsoft's `VibeVoice-Realtime-0.5B` model and plays PCM16 audio as chunks arrive.

### `orchestrator.py`

Coordinates the entire loop and handles timing, logging, and graceful shutdown.

## Framework Choice

The chosen framework is a **Python async service**, not a web app. Reasons:

- Webcam capture and speech output are device-centric.
- A CLI loop is simpler than a browser-based stack for local exhibition use.
- The code remains modular enough to add a front-end later if needed.

## Realtime Strategy

The system does not stream every video frame to the model. Instead it:

- samples every `FRAME_INTERVAL_SECONDS`,
- keeps a rolling buffer of the most recent `VISION_FRAME_BUFFER_SIZE` sampled frames,
- sends that short sequence of compressed frames together,
- requests one short utterance,
- streams the utterance back token-by-token,
- and starts speaking before the full line has completed.

This is more stable and much cheaper than true continuous multimodal streaming.

## Prompting Strategy

The prompt should contain:

- current scene instruction,
- recent memory,
- role constraints,
- tone controls,
- and a short-output rule.

The model is instructed to return a strict three-line envelope in this order:

- `LINE: ...`
- `MODE: ...`
- `SCENE: ...`

This ordering allows the software to begin speaking as soon as `LINE:` starts streaming, while still retaining metadata for memory and overlays once the response completes.

## Why A Line-First Envelope

Pure JSON is clean for parsing, but it delays speech because the application usually has to wait for a syntactically complete object. A line-first envelope is less elegant but better for live performance because:

- the speech line arrives first,
- the mode and scene metadata can arrive afterward,
- and the parser can still recover structured state at the end.

## TTS Choice

The default backend is Microsoft's `VibeVoice-Realtime-0.5B`, but accessed through a custom session service rather than the stock demo route. This matters because the stock demo websocket accepts a complete text string per request, while this project needs incrementally appended text during a live LLM response.

The system therefore separates:

- streamed language generation from OpenAI,
- phrase buffering inside the custom VibeVoice session service,
- and streamed speech playback from VibeVoice.

The app now also supports `openai` and `kokoro` backends behind the same speaker interface. In the current implementation:

- `vibevoice` remains the low-latency streaming option,
- `openai` sends text to the Audio API and streams back PCM for local playback,
- `kokoro` buffers the utterance and synthesizes it locally on `finish`,
- and the dashboard can change the active voice for subsequent turns.

For STT, the microphone remains local, but the default `openai` transcription backend sends finalized mic segments to the Audio API.

## Safety Boundaries In Code

The persona is constrained to:

- speak only as the toy,
- focus on the staged object interaction,
- avoid directing harm toward people or animals,
- and remain within a performance-art frame.

## Extension Ideas

- Add impact detection from motion spikes or audio peaks.
- Add subtitles in a small projection window.
- Add emotional state transitions based on repeated audience behavior.
- Add logging for later analysis of how often the toy pleads versus taunts.
