# Windows Setup

This is the recommended deployment target for the installation.

## Why Windows

- NVIDIA CUDA is the preferred runtime for `VibeVoice-Realtime-0.5B`.
- It is more likely to produce stable realtime speech than the current macOS `mps` path.
- It is the best machine for the actual demo day.

## Install Requirements

1. Install Git.
2. Install Python 3.11.
3. Install `uv`.
4. Install the latest NVIDIA driver.
5. Make sure Tailscale is installed if you want cross-device access.

## Clone Repos

```powershell
git clone git@github.com:reallyjustalan/philo-realtime-llm.git
git clone https://github.com/microsoft/VibeVoice.git
```

## App Setup

```powershell
cd philo-realtime-llm
uv sync
copy .env.example .env
```

Edit `.env` and set:

```env
VISION_API_KEY=your-key
VISION_MODEL=gpt-5-mini
VIBEVOICE_WS_BASE=ws://127.0.0.1:3000
AUDIO_OUTPUT_DEVICE=
```

## VibeVoice Setup

```powershell
cd ..\VibeVoice
uv venv --python 3.11 .venv
uv pip install -e ".[streamingtts]"
```

## Start The Custom VibeVoice Service

From the `philo-realtime-llm` repo, but using the VibeVoice environment:

```powershell
..\VibeVoice\.venv\Scripts\python.exe -m philo_realtime_llm.vibevoice_stream_service --model-path microsoft/VibeVoice-Realtime-0.5B --device cuda --port 3000 --voices-dir ..\VibeVoice\demo\voices\streaming_model
```

Or use the helper launcher:

```powershell
.\scripts\start_vibevoice_windows.ps1
```

If your `VibeVoice` repo lives elsewhere:

```powershell
.\scripts\start_vibevoice_windows.ps1 -VibeVoiceRepo C:\path\to\VibeVoice
```

## Start The App

```powershell
uv run philo-realtime-llm
```

## Tailscale Layout

If you want to run the voice service on Windows and the camera app on another machine:

1. Start the custom VibeVoice service on Windows.
2. Find the Windows Tailscale IP:

```powershell
tailscale ip -4
```

3. On the other device, set:

```env
VIBEVOICE_WS_BASE=ws://<WINDOWS_TAILSCALE_IP>:3000
```

In that mode:

- the camera/OpenAI app runs on one machine,
- the custom VibeVoice service runs on Windows,
- and the audio comes out of the Windows machine.

## Demo Day Recommendation

Best option:

- run both the app and the custom VibeVoice service on the Windows machine.

Fallback option:

- run the app elsewhere,
- run the voice service on Windows,
- connect them through Tailscale.
