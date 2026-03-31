$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$vibeVoiceRepo = Join-Path (Split-Path -Parent $repoRoot) "VibeVoice"
$vibeVoicePython = Join-Path $vibeVoiceRepo ".venv\Scripts\python.exe"
$voicesDir = Join-Path $vibeVoiceRepo "demo\voices\streaming_model"

if (!(Test-Path $vibeVoicePython)) {
    Write-Error "Could not find VibeVoice Python environment at $vibeVoicePython"
}

$env:PYTHONPATH = Join-Path $repoRoot "src"

& $vibeVoicePython -m philo_realtime_llm.vibevoice_stream_service `
  --model-path microsoft/VibeVoice-Realtime-0.5B `
  --device cuda `
  --port 3000 `
  --voices-dir $voicesDir
