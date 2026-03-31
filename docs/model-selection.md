# Model Selection Notes

## Vision Model

This project defaults to `gpt-5-mini`.

Reasoning:

- OpenAI's current models page lists the GPT-5 family as the active frontier/default family rather than GPT-4.1.
- The `gpt-5-mini` model page explicitly lists:
  - image input support,
  - Responses API support,
  - and streaming support.
- For this installation, latency and cost matter more than maximum reasoning depth, so `gpt-5-mini` is a better default than a larger flagship variant.

Practical implication:

- `gpt-5-mini` is used for webcam frame understanding plus short scripted first-person output.
- If you want a heavier model later, swap `VISION_MODEL` in `.env`.

## TTS Model

This project targets Microsoft's small realtime TTS model:

- `microsoft/VibeVoice-Realtime-0.5B`

Reasoning:

- It is the small deployment-friendly member of the VibeVoice family.
- Microsoft's documentation describes it as a realtime TTS model with streaming text input and roughly 200 ms first audible latency.
- The official demo exposes a websocket endpoint that returns PCM audio chunks, which fits this installation well.

## Wiring Choice

The system wires the two model layers together like this:

1. OpenAI Responses API streams the toy's line as text.
2. The app splits the line into speakable chunks.
3. Each chunk is sent to the VibeVoice websocket demo.
4. Returned PCM16 audio bytes are played immediately.

This is not a single vendor stack; it is a mixed pipeline optimized for a staged art setup.
