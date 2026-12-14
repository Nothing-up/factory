#!/bin/sh
# Nothing Up Factory installer for macOS, Linux, and headless SSH GPU boxes.
# Installs `nothingup` (engine CLI, used by the Desktop app & local runs) and
# `nothingup-tui` (Terminal UI) via `uv tool` — no git clone or Python setup required.
#
# Usage:
#   curl -fsSL https://nothingup.org/install.sh | sh
#   wget -qO- https://nothingup.org/install.sh | sh
#
# Optional flags (pass via `sh -s -- <flags>`):
#   --engine-only     Install only the `nothingup` engine CLI (for the Desktop app)
#   --tui-only        Install only `nothingup-tui`
#   --cpu             Skip MLX / PyTorch GPU accelerator extras
#   --ref <git-ref>   Install a specific git tag or branch (default: main)

set -eu

INSTALL_ENGINE=1
INSTALL_TUI=1
CPU_ONLY="${NOTHINGUP_CPU:-0}"
GIT_REF="${NOTHINGUP_REF:-main}"

while [ $# -gt 0 ]; do
  case "$1" in
    --engine-only) INSTALL_TUI=0 ;;
    --tui-only) INSTALL_ENGINE=0 ;;
    --cpu) CPU_ONLY=1 ;;
    --ref)
      shift
      [ $# -gt 0 ] || { echo "error: --ref requires a value" >&2; exit 1; }
      GIT_REF="$1"
      ;;
    -h|--help)
      sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      exit 1
      ;;
  esac
  shift
done

info() { printf '\033[1;33m[nothingup]\033[0m %s\n' "$*"; }
err()  { printf '\033[1;31m[nothingup]\033[0m %s\n' "$*" >&2; }

# Ensure common user tool paths are on PATH for this session
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

# 1. Ensure `uv` is available (uv also auto-downloads Python 3.12 if missing)
if ! command -v uv >/dev/null 2>&1; then
  info "Installing uv (Python tool & runtime manager)..."
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    err "Neither curl nor wget is available. Install uv from https://docs.astral.sh/uv/ and re-run."
    exit 1
  fi
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if ! command -v uv >/dev/null 2>&1; then
  err "uv was installed but not found on PATH. Add \$HOME/.local/bin to your PATH and re-run."
  exit 1
fi

# 2. Detect platform & accelerator extras
OS="$(uname -s)"
ARCH="$(uname -m)"
ACCEL_LABEL="CPU / remote"
EXTRA_ARGS=""

if [ "$CPU_ONLY" != "1" ]; then
  if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
    ACCEL_LABEL="Apple Silicon MLX (Metal GPU)"
    EXTRA_ARGS="--with mlx --with mlx-lm"
  elif [ "$OS" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
    ACCEL_LABEL="NVIDIA CUDA (PyTorch + PEFT)"
    EXTRA_ARGS="--with torch --with peft --with transformers"
  fi
fi

info "Platform: $OS $ARCH · Accelerator: $ACCEL_LABEL"

ENGINE_SPEC="nothingup @ git+https://github.com/Nothing-up/engine.git@${GIT_REF}"
TUI_SPEC="nothingup-tui @ git+https://github.com/Nothing-up/factory.git@${GIT_REF}#subdirectory=apps/tui"

# 3. Install Nothing Up Engine CLI (`nothingup`, `nup`)
if [ "$INSTALL_ENGINE" = "1" ]; then
  info "Installing nothingup engine (${GIT_REF})..."
  # shellcheck disable=SC2086
  uv tool install --upgrade --python 3.12 $EXTRA_ARGS "$ENGINE_SPEC"
fi

# 4. Install Nothing Up Terminal UI (`nothingup-tui`, `nup-tui`)
if [ "$INSTALL_TUI" = "1" ]; then
  info "Installing nothingup-tui (${GIT_REF})..."
  # shellcheck disable=SC2086
  uv tool install --upgrade --python 3.12 $EXTRA_ARGS "$TUI_SPEC"
fi

echo ""
info "Done! Nothing Up Factory is ready."
if [ "$INSTALL_TUI" = "1" ]; then
  echo "  Launch Terminal UI:     nothingup-tui"
  echo "  Quick hardware check:   nothingup-tui --snapshot"
  echo "  Connect to remote GPU:  nothingup-tui --remote http://<host>:8787"
fi
if [ "$INSTALL_ENGINE" = "1" ]; then
  echo "  Engine CLI:             nothingup hardware"
  echo "  Desktop app (.dmg/App): https://github.com/Nothing-up/factory/releases/latest"
fi
echo ""
echo "If 'nothingup-tui' is not found, open a new terminal or run:"
echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
