param(
    [string]$VibeVoiceRepo = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$candidateRepos = @()

if ($VibeVoiceRepo) {
    $candidateRepos += $VibeVoiceRepo
}

$candidateRepos += @(
    (Join-Path (Split-Path -Parent $repoRoot) "VibeVoice"),
    (Join-Path $repoRoot "VibeVoice")
)

$resolvedRepo = $null
foreach ($candidate in $candidateRepos) {
    if (!$candidate) { continue }
    $pythonPath = Join-Path $candidate ".venv\Scripts\python.exe"
    $voicesPath = Join-Path $candidate "demo\voices\streaming_model"
    if ((Test-Path $pythonPath) -and (Test-Path $voicesPath)) {
        $resolvedRepo = $candidate
        break
    }
}

if (!$resolvedRepo) {
    Write-Error @"
Could not find a usable VibeVoice repo.

Tried:
$(($candidateRepos | Where-Object { $_ }) -join "`n")

Expected:
- .venv\Scripts\python.exe
- demo\voices\streaming_model

Usage:
.\scripts\start_vibevoice_windows.ps1 -VibeVoiceRepo C:\path\to\VibeVoice
"@
}

$vibeVoicePython = Join-Path $resolvedRepo ".venv\Scripts\python.exe"
$voicesDir = Join-Path $resolvedRepo "demo\voices\streaming_model"

$env:PYTHONPATH = Join-Path $repoRoot "src"

& $vibeVoicePython -m philo_realtime_llm.vibevoice_stream_service `
  --model-path microsoft/VibeVoice-Realtime-0.5B `
  --device cuda `
  --port 3000 `
  --voices-dir $voicesDir
