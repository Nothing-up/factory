# Nothing Up Factory TUI (`nothingup-tui`)

Zero-browser, SSH-ready Textual & Rich Terminal UI over the unified Nothing Up Factory API (`/api/factory/*`).

```bash
# One-line install (macOS / Linux / SSH — auto-detects Apple Silicon MLX or NVIDIA CUDA)
curl -fsSL https://nothingup.org/install.sh | sh
# or: wget -qO- https://nothingup.org/install.sh | sh

# Windows (PowerShell)
# irm https://nothingup.org/install.ps1 | iex

# Run
nothingup-tui
nothingup-tui --remote http://gpu-box:8787
nothingup-tui --snapshot
```
