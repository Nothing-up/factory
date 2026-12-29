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
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$InstallEngine = $true
$InstallTui = ($env:NOTHINGUP_ENGINE_ONLY -ne "1")
$CpuOnly = ($env:NOTHINGUP_CPU -eq "1")
$GitRef = if ($env:NOTHINGUP_REF) { $env:NOTHINGUP_REF } else { "main" }

if ($GitRef -notmatch '^[A-Za-z0-9._/-]+$' -or $GitRef.StartsWith('-') -or $GitRef.Contains('..')) {
  throw "Invalid NOTHINGUP_REF value '$GitRef'. Allowed characters: A-Za-z0-9._/-"
}

function Write-Info($msg) {
  Write-Host "[nothingup] $msg" -ForegroundColor Yellow
}

# Append ~/.local/bin and ~/.cargo/bin AFTER system PATH to avoid shadowing system binaries.
$LocalBin = Join-Path $HOME ".local\bin"
$CargoBin = Join-Path $HOME ".cargo\bin"
if ($env:PATH -notlike "*$LocalBin*") {
  $env:PATH = "$env:PATH;$LocalBin"
}
if ($env:PATH -notlike "*$CargoBin*") {
  $env:PATH = "$env:PATH;$CargoBin"
}

# 1. Ensure `uv` is installed (uv auto-manages Python 3.12)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Info "Installing uv (Python tool & runtime manager)..."
  $UvInstaller = Join-Path ([IO.Path]::GetTempPath()) ("uv-install-" + [guid]::NewGuid().ToString() + ".ps1")
  try {
    Invoke-WebRequest -UseBasicParsing -Uri "https://astral.sh/uv/install.ps1" -OutFile $UvInstaller
    & $UvInstaller
  } finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $UvInstaller
  }
  if ($env:PATH -notlike "*$LocalBin*") { $env:PATH = "$env:PATH;$LocalBin" }
  if ($env:PATH -notlike "*$CargoBin*") { $env:PATH = "$env:PATH;$CargoBin" }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  throw "uv was installed but not found on PATH. Restart PowerShell and re-run."
}

# 2. Detect NVIDIA GPU for CUDA-enabled PyTorch / PEFT extras (--torch-backend=auto avoids CPU-only PyPI wheels)
$ExtraArgs = @()
$AccelLabel = "CPU / remote"
if (-not $CpuOnly -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
  $AccelLabel = "NVIDIA CUDA (PyTorch + PEFT)"
  $ExtraArgs = @("--torch-backend=auto", "--with", "torch", "--with", "peft", "--with", "transformers")
}

Write-Info "Platform: Windows $env:PROCESSOR_ARCHITECTURE · Accelerator: $AccelLabel"

$EngineSpec = "nothingup @ git+https://github.com/Nothing-up/engine.git@$GitRef"
$TuiSpec = "nothingup-tui @ git+https://github.com/Nothing-up/factory.git@$GitRef#subdirectory=apps/tui"

# 3. Install into a single uv tool environment so PyTorch/CUDA (3-4 GB) is never duplicated.
if ($InstallEngine -and $InstallTui) {
  Write-Info "Installing nothingup-tui + nothingup engine ($GitRef) in a shared environment..."
  & uv tool install --upgrade --python 3.12 @ExtraArgs --with $EngineSpec --with-executables-from nothingup $TuiSpec
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} elseif ($InstallEngine) {
  Write-Info "Installing nothingup engine ($GitRef)..."
  & uv tool install --upgrade --python 3.12 @ExtraArgs $EngineSpec
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} elseif ($InstallTui) {
  Write-Info "Installing nothingup-tui ($GitRef)..."
  & uv tool install --upgrade --python 3.12 @ExtraArgs $TuiSpec
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host ""
Write-Info "Done! Nothing Up Factory is ready."
if ($InstallTui) {
  Write-Host "  Launch Terminal UI:      nothingup-tui"
  Write-Host "  Quick hardware check:    nothingup-tui --snapshot"
  Write-Host "  Remote GPU (HTTPS):      nothingup-tui --remote https://<host>"
  Write-Host "  Remote GPU (SSH tunnel): ssh -L 8787:127.0.0.1:8787 <user>@<host>  then  nothingup-tui --remote http://127.0.0.1:8787"
}
if ($InstallEngine) {
  Write-Host "  Engine CLI:              nothingup hardware"
  Write-Host "  Desktop app (.exe):      https://github.com/Nothing-up/factory/releases/latest"
}
Write-Host ""
Write-Host "If 'nothingup-tui' is not recognised yet, open a new PowerShell window."
