// Local Factory (/factory — default Factory landing surface):
// Focused platform switcher for running the Factory locally ($0) on macOS (MLX),
// Windows (CUDA), or Terminal / SSH (`nothingup-tui`), plus quick links to Cloud GPUs.

import { useEffect, useState, type KeyboardEvent } from 'react';
import '../../styles/bench.css';

const RELEASE_VERSION = 'v0.4.0';
const RELEASES_BASE = 'https://github.com/Nothing-up/factory/releases/latest';
const RELEASE_DL = `https://github.com/Nothing-up/factory/releases/download/${RELEASE_VERSION}`;
const MAC_DMG_URL = `${RELEASE_DL}/Nothing.Up.Factory_0.4.0_aarch64.dmg`;
const WIN_EXE_URL = `${RELEASE_DL}/Nothing.Up.Factory_0.4.0_x64-setup.exe`;
const DESKTOP_SOURCE_URL = 'https://github.com/Nothing-up/factory/tree/main/apps/desktop';
const TUI_SOURCE_URL = 'https://github.com/Nothing-up/factory/tree/main/apps/tui';

const INSTALL_SH_URL = 'https://nothingup.org/install.sh';
const INSTALL_PS1_URL = 'https://nothingup.org/install.ps1';

type PlatformId = 'mac' | 'win' | 'tui';
type TuiMethod = 'curl' | 'wget' | 'ps' | 'uv';

const PLATFORMS: { id: PlatformId; label: string; badge: string }[] = [
  { id: 'mac', label: 'macOS', badge: 'MLX' },
  { id: 'win', label: 'Windows', badge: 'CUDA' },
  { id: 'tui', label: 'Terminal / SSH', badge: 'CLI' },
];

const TUI_COMMANDS: Record<TuiMethod, { label: string; cmd: string }> = {
  curl: {
    label: 'curl',
    cmd: `curl -fsSL ${INSTALL_SH_URL} | sh && nothingup-tui`,
  },
  wget: {
    label: 'wget',
    cmd: `wget -qO- ${INSTALL_SH_URL} | sh && nothingup-tui`,
  },
  ps: {
    label: 'PowerShell',
    cmd: `irm ${INSTALL_PS1_URL} | iex; nothingup-tui`,
  },
  uv: {
    label: 'uv',
    cmd: 'uv tool install --python 3.12 --torch-backend=auto "nothingup-tui @ git+https://github.com/Nothing-up/factory.git#subdirectory=apps/tui" && nothingup-tui',
  },
};

export default function LocalFactory() {
  const [detectedPlatform, setDetectedPlatform] = useState<PlatformId | null>(null);
  const [platform, setPlatform] = useState<PlatformId>('mac');
  const [tuiMethod, setTuiMethod] = useState<TuiMethod>('curl');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  useEffect(() => {
    if (typeof navigator === 'undefined') return;
    const ua = navigator.userAgent.toLowerCase();
    if (ua.includes('win')) {
      setDetectedPlatform('win');
      setPlatform('win');
      setTuiMethod('ps');
    } else if (ua.includes('mac')) {
      setDetectedPlatform('mac');
      setPlatform('mac');
      setTuiMethod('curl');
    } else {
      setDetectedPlatform('tui');
      setPlatform('tui');
      setTuiMethod('curl');
    }
  }, []);

  const copyCommand = (key: string, cmd: string) => {
    void navigator.clipboard?.writeText(cmd);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 2500);
  };

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    const nextIndex = (index + (e.key === 'ArrowRight' ? 1 : PLATFORMS.length - 1)) % PLATFORMS.length;
    setPlatform(PLATFORMS[nextIndex].id);
  };

  const activeTuiCmd = TUI_COMMANDS[tuiMethod].cmd;
  const activeSourceUrl = platform === 'tui' ? TUI_SOURCE_URL : DESKTOP_SOURCE_URL;

  return (
    <div className="bench lf-shell">
      <header className="bench-head lf-head">
        <div className="lf-head-top">
          <div className="bench-kicker">The Factory · Run Locally</div>
          <span className="lf-cost-pill">$0 local compute · {RELEASE_VERSION}</span>
        </div>
        <h1>Run the Factory locally</h1>
        <p>
          The exact Apache-2.0 workshop that built <b>Ned Kelly</b> — free for anyone to run on your own machine for{' '}
          <b>$0</b>. No cloud bill, no black box, and it runs offline once set up.
        </p>
      </header>

      <section id="desktop-download" className="lf-installer" aria-label="Install local Factory">
        <div className="lf-tabs" role="tablist" aria-label="Choose platform">
          {PLATFORMS.map((item, idx) => {
            const isSelected = platform === item.id;
            const isDetected = detectedPlatform === item.id;
            return (
              <button
                key={item.id}
                id={`lf-tab-${item.id}`}
                type="button"
                role="tab"
                aria-selected={isSelected}
                aria-controls={`lf-panel-${item.id}`}
                tabIndex={isSelected ? 0 : -1}
                className="lf-tab"
                onClick={() => setPlatform(item.id)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
              >
                <span className="lf-tab-name">{item.label}</span>
                {isDetected ? (
                  <span className="lf-tab-tag detected">Detected</span>
                ) : (
                  <span className="lf-tab-tag">{item.badge}</span>
                )}
              </button>
            );
          })}
        </div>

        <div
          id={`lf-panel-${platform}`}
          role="tabpanel"
          aria-labelledby={`lf-tab-${platform}`}
          className="lf-panel"
        >
          {platform === 'mac' && (
            <>
              <div className="lf-panel-head">
                <div>
                  <h2>macOS · Apple Silicon</h2>
                  <p className="lf-panel-desc">
                    Native desktop app for M1–M4 Macs. Sets up the local MLX engine automatically on first launch.
                  </p>
                </div>
                <span className="bench-badge lf-badge-ok">MLX · Metal</span>
              </div>

              <div className="lf-action-row">
                <a
                  href={MAC_DMG_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="bench-sail lf-primary-cta"
                >
                  Download macOS (.dmg) ↗
                </a>
                <span className="lf-action-hint">~3 MB installer · {RELEASE_VERSION} · runs offline after setup</span>
              </div>
            </>
          )}

          {platform === 'win' && (
            <>
              <div className="lf-panel-head">
                <div>
                  <h2>Windows · NVIDIA GPU</h2>
                  <p className="lf-panel-desc">
                    Native desktop app for Windows PCs. Sets up the local PyTorch / CUDA engine automatically on first
                    launch.
                  </p>
                </div>
                <span className="bench-badge">CUDA · NVIDIA</span>
              </div>

              <div className="lf-action-row">
                <a
                  href={WIN_EXE_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="bench-sail lf-primary-cta"
                >
                  Download Windows (.exe) ↗
                </a>
                <span className="lf-action-hint">PC installer · {RELEASE_VERSION} · runs offline after setup</span>
              </div>
            </>
          )}

          {platform === 'tui' && (
            <>
              <div className="lf-panel-head">
                <div>
                  <h2>
                    Terminal UI · <code>nothingup-tui</code>
                  </h2>
                  <p className="lf-panel-desc">
                    Zero-browser terminal app for local machines or headless GPU servers over SSH (
                    <code>--remote</code>).
                  </p>
                </div>
                <span className="bench-badge lf-badge-brass">macOS · Linux · Windows</span>
              </div>

              <div className="lf-steps">
                <div className="lf-step">
                  <div className="try-cmd-head">
                    <span className="try-cmd-label">Install &amp; run</span>
                    <div className="try-cmd-tabs" role="group" aria-label="TUI install method">
                      {(Object.keys(TUI_COMMANDS) as TuiMethod[]).map((method) => (
                        <button
                          key={method}
                          type="button"
                          className="try-cmd-tab"
                          aria-pressed={tuiMethod === method}
                          onClick={() => setTuiMethod(method)}
                        >
                          {TUI_COMMANDS[method].label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="try-cmd-box lf-cmd-box">
                    <code className="try-cmd-code lf-cmd-code">{activeTuiCmd}</code>
                    <button
                      type="button"
                      className="bench-sail lf-cmd-copy-primary"
                      onClick={() => copyCommand(`tui-${tuiMethod}`, activeTuiCmd)}
                    >
                      {copiedKey === `tui-${tuiMethod}` ? 'Copied ✓' : 'Copy'}
                    </button>
                  </div>
                </div>
              </div>
            </>
          )}

          <div className="lf-meta-row">
            <span>{RELEASE_VERSION} · Apache-2.0</span>
            <div className="lf-meta-links">
              <a href={RELEASES_BASE} target="_blank" rel="noopener noreferrer">
                All Releases ↗
              </a>
              <a href={activeSourceUrl} target="_blank" rel="noopener noreferrer">
                Source ↗
              </a>
            </div>
          </div>
        </div>

        <section className="lf-details" aria-label="What is included">
          <div style={{ fontWeight: 600, fontSize: 13.5, marginBottom: 12 }}>
            What&apos;s included — models, validation &amp; runtimes
          </div>
          <dl className="lf-details-grid">
            <div>
              <dt>Supported models</dt>
              <dd>
                Pretrain small models from scratch, fine-tune <b>Ned Kelly</b> or <b>Hargrave</b>, or adapt open Hugging
                Face models (0.5B–7B: Qwen, SmolLM2, Mistral).
              </dd>
            </div>
            <div>
              <dt>Same guarantees as cloud</dt>
              <dd>
                Full JSON schema validation, licence-checked Library manifests, and signed Model Passports stored
                locally.
              </dd>
            </div>
            <div>
              <dt>Zero-config runtimes</dt>
              <dd>
                Desktop app installs Python 3.12 and MLX (Mac) or CUDA/PyTorch (PC) automatically on first launch — then
                runs offline. Headless servers can use <code>nothingup-tui</code>.
              </dd>
            </div>
          </dl>
        </section>
      </section>

      <section className="lf-cloud">
        <div className="lf-cloud-copy">
          <strong>Need sovereign cloud GPUs?</strong>
          <span>Hard-capped pilot trials, full training runs, or sandboxed OpenShell deployment.</span>
        </div>
        <div className="lf-cloud-actions">
          <a href="/factory/scratch#screen" className="bench-sail lf-cloud-primary">
            Pilot trial ($4–$25) →
          </a>
          <a href="/factory/scratch" className="bench-tool lf-cloud-link">
            Train from scratch →
          </a>
          <a href="/factory/finetune" className="bench-tool lf-cloud-link">
            Fine-tune →
          </a>
          <a href="/factory/inference" className="bench-tool lf-cloud-link">
            Deploy in OpenShell →
          </a>
        </div>
      </section>
    </div>
  );
}
