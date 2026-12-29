#!/bin/sh
# Nothing Up Factory installer for macOS, Linux, and headless SSH GPU boxes.
# Installs `nothingup` (engine CLI, used by the Desktop app & local runs) and
# `nothingup-tui` (Terminal UI) via `uv tool` — no git clone or Python setup required.

set -eu

usage() {
  cat <<'EOF'
Nothing Up Factory installer for macOS, Linux, and headless SSH GPU boxes.
Installs `nothingup` (engine CLI) and `nothingup-tui` (Terminal UI) via `uv tool`.

Usage:
  curl --proto '=https' --tlsv1.2 -fsSL https://nothingup.org/install.sh | sh
  wget --https-only --secure-protocol=TLSv1_2 -qO- https://nothingup.org/install.sh | sh

Optional flags (pass via `sh -s -- <flags>`):
  --engine-only     Install only the `nothingup` engine CLI (for the Desktop app)
  --tui-only        Install only `nothingup-tui`
  --cpu             Skip MLX / PyTorch GPU accelerator extras
  --ref <git-ref>   Install a specific git tag or branch (default: main)
  -h, --help        Show this help message
EOF
}

validate_git_ref() {
  case "$1" in
    ''|-*|*..*|*[!A-Za-z0-9._/-]*)
      return 1
      ;;
    *)
      return 0
      ;;
  esac
}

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
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      exit 1
      ;;
  esac
  shift
done

if ! validate_git_ref "$GIT_REF"; then
  echo "error: invalid --ref / NOTHINGUP_REF value: $GIT_REF (allowed: [A-Za-z0-9._/-]+)" >&2
  exit 1
fi

info() { printf '\033[1;33m[nothingup]\033[0m %s\n' "$*"; }
err()  { printf '\033[1;31m[nothingup]\033[0m %s\n' "$*" >&2; }

# Append common user tool paths AFTER system PATH to avoid shadowing system binaries.
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin"

# 1. Ensure `uv` is available (uv also auto-downloads Python 3.12 if missing)
if ! command -v uv >/dev/null 2>&1; then
  info "Installing uv (Python tool & runtime manager)..."
  UV_TMP="$(mktemp)"
  trap 'rm -f "$UV_TMP"' EXIT INT TERM
  if command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -fsSL https://astral.sh/uv/install.sh -o "$UV_TMP"
  elif command -v wget >/dev/null 2>&1; then
    wget --https-only --secure-protocol=TLSv1_2 -qO "$UV_TMP" https://astral.sh/uv/install.sh
  else
    err "Neither curl nor wget is available. Install uv from https://docs.astral.sh/uv/ and re-run."
    exit 1
  fi
  sh "$UV_TMP"
  rm -f "$UV_TMP"
  trap - EXIT INT TERM
  export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin"
fi

if ! command -v uv >/dev/null 2>&1; then
  err "uv was installed but not found on PATH. Add \$HOME/.local/bin to your PATH and re-run."
  exit 1
fi

# 2. Detect platform & accelerator extras using positional parameters (no unquoted splitting)
OS="$(uname -s)"
ARCH="$(uname -m)"
ACCEL_LABEL="CPU / remote"
set --

if [ "$CPU_ONLY" != "1" ]; then
  if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
    ACCEL_LABEL="Apple Silicon MLX (Metal GPU)"
    set -- --with mlx --with mlx-lm
  elif [ "$OS" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
    ACCEL_LABEL="NVIDIA CUDA (PyTorch + PEFT)"
    set -- --torch-backend=auto --with torch --with peft --with transformers
  fi
fi

info "Platform: $OS $ARCH · Accelerator: $ACCEL_LABEL"

ENGINE_SPEC="nothingup @ git+https://github.com/Nothing-up/engine.git@${GIT_REF}"
TUI_SPEC="nothingup-tui @ git+https://github.com/Nothing-up/factory.git@${GIT_REF}#subdirectory=apps/tui"

# 3. Install into a single uv tool environment so PyTorch/CUDA (3-4 GB) is never duplicated.
if [ "$INSTALL_ENGINE" = "1" ] && [ "$INSTALL_TUI" = "1" ]; then
  info "Installing nothingup-tui + nothingup engine (${GIT_REF}) in a shared environment..."
  uv tool install --upgrade --python 3.12 "$@" --with "$ENGINE_SPEC" --with-executables-from nothingup "$TUI_SPEC"
elif [ "$INSTALL_ENGINE" = "1" ]; then
  info "Installing nothingup engine (${GIT_REF})..."
  uv tool install --upgrade --python 3.12 "$@" "$ENGINE_SPEC"
elif [ "$INSTALL_TUI" = "1" ]; then
  info "Installing nothingup-tui (${GIT_REF})..."
  uv tool install --upgrade --python 3.12 "$@" "$TUI_SPEC"
fi

echo ""
info "Done! Nothing Up Factory is ready."
if [ "$INSTALL_TUI" = "1" ]; then
  echo "  Launch Terminal UI:     nothingup-tui"
  echo "  Quick hardware check:   nothingup-tui --snapshot"
  echo "  Remote GPU (HTTPS):     nothingup-tui --remote https://<host>"
  echo "  Remote GPU (SSH tunnel): ssh -L 8787:127.0.0.1:8787 <user>@<host>  then  nothingup-tui --remote http://127.0.0.1:8787"
fi
if [ "$INSTALL_ENGINE" = "1" ]; then
  echo "  Engine CLI:             nothingup hardware"
  echo "  Desktop app (.dmg/App): https://github.com/Nothing-up/factory/releases/latest"
fi
echo ""
echo "If 'nothingup-tui' is not found, open a new terminal or run:"
echo "  export PATH=\"\$PATH:\$HOME/.local/bin\""
