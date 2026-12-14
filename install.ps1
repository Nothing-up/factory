# Nothing Up Factory installer for Windows (PowerShell).
# Installs `nothingup` (engine CLI, used by the Desktop .exe/.msi app) and
# `nothingup-tui` (Terminal UI) via `uv tool` — no git clone or Python setup required.
#
# Usage:
#   irm https://nothingup.org/install.ps1 | iex
#
# Optional environment variables:
#   $env:NOTHINGUP_CPU = "1"         # Skip PyTorch/CUDA accelerator extras
#   $env:NOTHINGUP_ENGINE_ONLY = "1" # Install only the `nothingup` engine CLI
#   $env:NOTHINGUP_REF = "v0.4.0"    # Pin a specific git tag or branch (default: main)

$ErrorActionPreference = "Stop"

$InstallEngine = $true
$InstallTui = ($env:NOTHINGUP_ENGINE_ONLY -ne "1")
$CpuOnly = ($env:NOTHINGUP_CPU -eq "1")
$GitRef = if ($env:NOTHINGUP_REF) { $env:NOTHINGUP_REF } else { "main" }

function Write-Info($msg) {
  Write-Host "[nothingup] $msg" -ForegroundColor Yellow
}

# Ensure ~/.local/bin is on PATH for this session
$LocalBin = Join-Path $HOME ".local\bin"
if ($env:PATH -notlike "*$LocalBin*") {
  $env:PATH = "$LocalBin;$env:PATH"
}

# 1. Ensure `uv` is installed (uv auto-manages Python 3.12)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Info "Installing uv (Python tool & runtime manager)..."
  Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
  $env:PATH = "$LocalBin;$HOME\.cargo\bin;$env:PATH"
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  throw "uv was installed but not found on PATH. Restart PowerShell and re-run."
}

# 2. Detect NVIDIA GPU for PyTorch / PEFT extras
$ExtraArgs = @()
$AccelLabel = "CPU / remote"
if (-not $CpuOnly -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
  $AccelLabel = "NVIDIA CUDA (PyTorch + PEFT)"
  $ExtraArgs = @("--with", "torch", "--with", "peft", "--with", "transformers")
}

Write-Info "Platform: Windows $env:PROCESSOR_ARCHITECTURE · Accelerator: $AccelLabel"

$EngineSpec = "nothingup @ git+https://github.com/Nothing-up/engine.git@$GitRef"
$TuiSpec = "nothingup-tui @ git+https://github.com/Nothing-up/factory.git@$GitRef#subdirectory=apps/tui"

if ($InstallEngine) {
  Write-Info "Installing nothingup engine ($GitRef)..."
  & uv tool install --upgrade --python 3.12 @ExtraArgs $EngineSpec
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($InstallTui) {
  Write-Info "Installing nothingup-tui ($GitRef)..."
  & uv tool install --upgrade --python 3.12 @ExtraArgs $TuiSpec
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host ""
Write-Info "Done! Nothing Up Factory is ready."
if ($InstallTui) {
  Write-Host "  Launch Terminal UI:     nothingup-tui"
  Write-Host "  Quick hardware check:   nothingup-tui --snapshot"
  Write-Host "  Connect to remote GPU:  nothingup-tui --remote http://<host>:8787"
}
if ($InstallEngine) {
  Write-Host "  Engine CLI:             nothingup hardware"
  Write-Host "  Desktop app (.exe):     https://github.com/Nothing-up/factory/releases/latest"
}
Write-Host ""
Write-Host "If 'nothingup-tui' is not recognised yet, open a new PowerShell window."
