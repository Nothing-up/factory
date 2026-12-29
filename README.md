# Nothing Up Factory

The unified client suite for [Nothing Up](https://nothingup.org) — **one shared Factory UI + one Engine contract across Web, macOS, Windows, Linux, and Terminal**.

## How Web, Mac, PC, and TUI stay consistent

```text
             ┌──────────────────────────────────────┐
             │      Nothing-up/engine (Python)      │
             │  /api/factory/* (SQLite or Postgres) │
             │  MLX (Mac) · PyTorch/CUDA (PC/Cloud) │
             └──────────────────┬───────────────────┘
                                │ Single HTTP/OpenAPI Contract
            ┌───────────────────┼───────────────────┐
            ▼                   ▼                   ▼
   packages/factory-ui    apps/desktop          apps/tui
   @nothingup/factory-ui  Tauri v2 (Mac/PC)     Textual / Rich TUI
   (Web + Desktop UI)     (bundles factory-ui)  (CI parity-checked)
```

- **`packages/factory-ui` (`@nothingup/factory-ui`)**: The single React/TypeScript implementation of all 5 Factory surfaces (*Try before you buy*, *Experiments*, *Train from scratch*, *Fine-tune*, *Pipelines*) plus local Hardware & Runs views. Imported directly by `nothingup.org` **and** bundled directly inside the Tauri Desktop app.
- **`apps/desktop` (`@nothingup/factory-desktop`)**: Cross-platform Tauri v2 shell for macOS (Apple Silicon MLX), Windows (CUDA/PyTorch), and Linux. Spawns the local `nothingup serve --local` engine on an ephemeral loopback port with a per-session bearer token and renders `@nothingup/factory-ui`.
- **`apps/tui` (`nothingup-tui`)**: Zero-browser, SSH-ready Textual/Rich terminal UI talking to the exact same `FactoryClient` (`/api/factory/*`) — in-process locally or over HTTP (`--remote`). Enforced by a CI parity gate against `/api/factory/capabilities`.

## Quickstart

### Desktop (macOS, Windows, Linux)

```bash
# 1. Install the engine once (Apple Silicon Mac: --group mac; PC/Linux CUDA: --group cuda --group hf)
uv tool install "nothingup @ git+https://github.com/Nothing-up/engine.git"

# 2. Run the Desktop app in dev mode
pnpm install
pnpm dev:desktop

# Or build a standalone .dmg / .msi / .AppImage
pnpm build:desktop
```

### Terminal UI (TUI) & Engine One-Line Install

No git clone or manual Python setup required (`install.sh` / `install.ps1` auto-install `uv`, Python 3.12, and MLX/CUDA extras):

```bash
# macOS / Linux / SSH (curl or wget)
curl -fsSL https://nothingup.org/install.sh | sh
# or: wget -qO- https://nothingup.org/install.sh | sh

# Windows (PowerShell)
# irm https://nothingup.org/install.ps1 | iex

nothingup-tui                                # local standalone SQLite mode
nothingup-tui --remote http://gpu-box:8787   # connect to a remote GPU box
nothingup-tui --snapshot                     # single non-interactive hardware & store frame
```

Or install directly with `uv tool`:

```bash
uv tool install --python 3.12 --with mlx --with mlx-lm \
  "nothingup-tui @ git+https://github.com/Nothing-up/factory.git#subdirectory=apps/tui"
```

### Consuming `@nothingup/factory-ui` from the website

```tsx
import {
  LocalFactory,
  InferenceStudio,
  TrainFromScratch,
  ExperimentsStudio,
  FineTuneStudio,
  PipelinesStudio,
} from '@nothingup/factory-ui';
```

## Licence

Apache-2.0 — see [LICENSE](LICENSE).
