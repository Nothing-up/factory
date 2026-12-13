// Local Factory (/factory — default Factory landing surface):
// Run the Factory locally for $0 on Apple Silicon (MLX), Windows PC (CUDA), or any Linux/GPU box over SSH
// (`nothingup tui`), or jump directly into Cloud GPU Experiments, Train From Scratch, Fine-Tune, or Pipelines.

import { useEffect, useState } from 'react';
import '../../styles/bench.css';

const RELEASES_BASE = 'https://github.com/Nothing-up/factory/releases/latest';
const DESKTOP_SOURCE_URL = 'https://github.com/Nothing-up/factory/tree/main/apps/desktop';
const TUI_SOURCE_URL = 'https://github.com/Nothing-up/factory/tree/main/apps/tui';

export default function LocalFactory() {
  const [detectedOs, setDetectedOs] = useState<'mac' | 'win' | 'other'>('mac');
  const [copiedCmd, setCopiedCmd] = useState<'mac' | 'win' | 'tui' | null>(null);

  useEffect(() => {
    if (typeof navigator !== 'undefined') {
      const ua = navigator.userAgent.toLowerCase();
      if (ua.includes('win')) setDetectedOs('win');
      else if (ua.includes('mac')) setDetectedOs('mac');
      else setDetectedOs('other');
    }
  }, []);

  const copyCommand = (kind: 'mac' | 'win' | 'tui', cmd: string) => {
    void navigator.clipboard?.writeText(cmd);
    setCopiedCmd(kind);
    window.setTimeout(() => setCopiedCmd((prev) => (prev === kind ? null : prev)), 2500);
  };

  return (
    <div className="bench try-shell">
      <header className="bench-head try-head">
        <div className="try-head-top">
          <div className="bench-kicker">The Factory · Local &amp; Cloud Model Training</div>
          <div className="try-hw-pill">
            <span className="try-hw-dot">●</span>
            <span>Mac MLX · Windows CUDA · Linux SSH TUI</span>
          </div>
        </div>
        <h1>Train on your own hardware, or launch on sovereign GPUs</h1>
        <p>
          Run the full Factory locally for <b>$0</b> on Apple Silicon, an NVIDIA PC, or any headless GPU box via{' '}
          <code>nothingup tui</code>—or configure a cloud GPU experiment, sovereign pretrain, or LoRA fine-tune with a
          signed Model Passport.
        </p>
      </header>

      {/* Native Desktop App & Terminal UI Download (macOS, Windows PC & SSH TUI) */}
      <section id="desktop-download" className="bench-step" style={{ marginTop: 8 }}>
        <div className="bench-kicker" style={{ marginBottom: 6 }}>
          Local Factory · Tauri v2 Desktop (~10 MB) &amp; Terminal UI (nothingup tui) · $0 Local Compute
        </div>
        <h2>Run Nothing Up Factory locally on Mac, PC, or Terminal (TUI)</h2>
        <p className="said">
          Train <b>Ned Kelly (7M)</b>, fine-tune <b>Edith (70M)</b>, or adapt open Hugging Face models (0.5B–7B)
          directly on your own silicon—with the same schema validation, audited Library manifests, and signed Model
          Passports as the cloud fleet.
        </p>

        <div className="bench-classes try-download-grid">
          {/* macOS Card */}
          <div
            className="bench-class"
            aria-pressed={detectedOs === 'mac'}
            style={{ cursor: 'default', display: 'flex', flexDirection: 'column', gap: 10 }}
          >
            <div className="bench-class-top">
              <strong>macOS · Apple Silicon (M1 / M2 / M3 / M4)</strong>
              <b className="bench-badge" style={{ color: '#8fb573', borderColor: 'rgba(143,181,115,0.45)' }}>
                {detectedOs === 'mac' ? 'Detected · MLX' : 'MLX · Metal GPU'}
              </b>
            </div>
            <span>v0.2 Standalone Offline · Tauri v2 · Apple MLX (<code>mlx_lm.lora</code> + <code>thorp</code>)</span>
            <em>
              Native desktop shell (~40 MB RAM) so maximum unified memory stays free for Ned Kelly 7M pretrains and
              local LoRA fine-tuning.
            </em>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 4 }}>
              <a
                href={RELEASES_BASE}
                target="_blank"
                rel="noreferrer"
                className="bench-sail"
                style={{ textDecoration: 'none', padding: '9px 16px', fontSize: 11.5 }}
              >
                Download for macOS (.dmg) ↗
              </a>
              <button
                type="button"
                className="bench-tool"
                onClick={() => copyCommand('mac', './apps/factory-desktop/launch-mac.sh')}
              >
                {copiedCmd === 'mac' ? 'Copied CLI Launcher ✓' : 'Copy Dev Launcher'}
              </button>
              <a
                href={DESKTOP_SOURCE_URL}
                target="_blank"
                rel="noreferrer"
                className="bench-tool"
                style={{ textDecoration: 'none' }}
              >
                Source ↗
              </a>
            </div>
          </div>

          {/* Windows PC Card */}
          <div
            className="bench-class"
            aria-pressed={detectedOs === 'win'}
            style={{ cursor: 'default', display: 'flex', flexDirection: 'column', gap: 10 }}
          >
            <div className="bench-class-top">
              <strong>Windows PC · NVIDIA CUDA / Vulkan</strong>
              <b className="bench-badge">
                {detectedOs === 'win' ? 'Detected · PC' : 'CUDA · WebView2'}
              </b>
            </div>
            <span>v0.2 Standalone Offline · Tauri v2 · PyTorch / PEFT Local Runner</span>
            <em>
              Train Ned Kelly 7M or LoRA fine-tune open Hugging Face models (Qwen, SmolLM2, Mistral) directly on your
              local RTX GPU with zero cloud spend.
            </em>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 4 }}>
              <a
                href={RELEASES_BASE}
                target="_blank"
                rel="noreferrer"
                className="bench-sail"
                style={{ textDecoration: 'none', padding: '9px 16px', fontSize: 11.5 }}
              >
                Download for Windows (.exe) ↗
              </a>
              <button
                type="button"
                className="bench-tool"
                onClick={() => copyCommand('win', 'cargo run --manifest-path apps/factory-desktop/src-tauri/Cargo.toml')}
              >
                {copiedCmd === 'win' ? 'Copied Build Command ✓' : 'Copy Build Command'}
              </button>
              <a
                href={DESKTOP_SOURCE_URL}
                target="_blank"
                rel="noreferrer"
                className="bench-tool"
                style={{ textDecoration: 'none' }}
              >
                Source ↗
              </a>
            </div>
          </div>

          {/* Terminal UI (TUI) Card */}
          <div
            className="bench-class"
            style={{ cursor: 'default', display: 'flex', flexDirection: 'column', gap: 10 }}
          >
            <div className="bench-class-top">
              <strong>Terminal UI · <code>nothingup tui</code></strong>
              <b className="bench-badge" style={{ color: '#c9a24a', borderColor: 'rgba(201,162,74,0.45)' }}>
                macOS · Linux · SSH
              </b>
            </div>
            <span>Standalone · Zero Browser · Rich Terminal UI + Local SQLite Store</span>
            <em>
              Run the full Factory directly in your terminal or over SSH on a headless GPU box—hardware probe, local
              LoRA runs, pipelines, and Passports.
            </em>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 4 }}>
              <button
                type="button"
                className="bench-sail"
                style={{ padding: '9px 16px', fontSize: 11.5 }}
                onClick={() => copyCommand('tui', 'cd backend && uv sync --group tui && uv run nothingup tui')}
              >
                {copiedCmd === 'tui' ? 'Copied TUI Command ✓' : 'Copy nothingup tui Install'}
              </button>
              <a
                href={RELEASES_BASE}
                target="_blank"
                rel="noreferrer"
                className="bench-tool"
                style={{ textDecoration: 'none' }}
              >
                Download Release ↗
              </a>
              <a
                href={TUI_SOURCE_URL}
                target="_blank"
                rel="noreferrer"
                className="bench-tool"
                style={{ textDecoration: 'none' }}
              >
                Source ↗
              </a>
            </div>
          </div>
        </div>
      </section>

      {/* Cloud GPU Factory Surfaces */}
      <section className="try-scale-bridge">
        <div>
          <strong style={{ color: '#fff8ec', fontSize: 16, display: 'block', marginBottom: 4 }}>
            Need sovereign cloud GPUs?
          </strong>
          <span style={{ color: '#a8977a', fontSize: 13 }}>
            Run hard-capped experiments, train a 70M–3B model from scratch on audited Library wings, fine-tune an open
            base, or compose shard pipelines.
          </span>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <a href="/factory/experiments" className="bench-sail" style={{ textDecoration: 'none' }}>
            Experiments ($4–$25) →
          </a>
          <a href="/factory/scratch" className="bench-tool" style={{ textDecoration: 'none' }}>
            Train From Scratch →
          </a>
          <a href="/factory/finetune" className="bench-tool" style={{ textDecoration: 'none' }}>
            Fine-Tune →
          </a>
          <a href="/factory/inference" className="bench-tool" style={{ textDecoration: 'none' }}>
            Inference (OpenShell) →
          </a>
          <a href="/factory/pipelines" className="bench-tool" style={{ textDecoration: 'none' }}>
            Pipelines →
          </a>
        </div>
      </section>
    </div>
  );
}
