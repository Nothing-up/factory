// Unified multi-surface Factory shell shared by Mac/PC Tauri Desktop and standalone hosts.
// Mounts the exact same React islands used on nothingup.org (InferenceStudio, ExperimentsStudio,
// TrainFromScratch, FineTuneStudio, PipelinesStudio, LocalFactory) plus a live local Hardware & Runs view
// backed by the unified `/api/factory/*` engine contract.

import { lazy, Suspense, useCallback, useEffect, useMemo, useState, type MouseEvent } from 'react';
import { IslandErrorBoundary } from '@nothingup/web-core/components/IslandErrorBoundary';
import brandMarkUrl from '../assets/brand-mark.png?url';
import { api } from '../lib/api';
import { factoryModes, type FactoryMode } from '../lib/factoryModes';
import { FactoryNavigationContext, type FactoryNavigation } from '../lib/navigation';
import type { JsonSchema } from '../lib/runSchema';
import type { HintKind } from '../lib/specYaml';
import { Select } from './ui/select';

const InferenceStudio = lazy(() => import('./islands/InferenceStudio'));
const TrainFromScratch = lazy(() => import('./islands/TrainFromScratch'));
const FineTuneStudio = lazy(() => import('./islands/FineTuneStudio'));
const PipelinesStudio = lazy(() => import('./islands/PipelinesStudio'));

export type ShellTab = FactoryMode | 'hardware' | 'runs';

const MAX_READY_RETRIES = 30;

interface HardwareFit {
  id: string;
  label: string;
  params: string;
  scratch_gb: number;
  scratch_eta: string;
  lora_gb: number;
  lora_eta: string;
  scratch_status: string;
  lora_status: string;
}

interface HardwareReport {
  os: string;
  os_version: string;
  arch: string;
  chip: string;
  cpus: number;
  memory_gb: number;
  accelerator_budget_gb: number;
  backend: string;
  accelerator: string;
  db_path: string;
  recommended_max_class: string;
  class_fits: HardwareFit[];
}

interface LocalRun {
  job_id: string;
  run_name: string;
  kind: string;
  status: string;
  updated_at: string;
  passport?: Record<string, unknown> | null;
}

interface SmokeResult {
  ok: boolean;
  backend?: string;
  device?: string;
  ms_per_step?: number;
  tokens_per_sec?: number;
  initial_loss?: number;
  final_loss?: number;
  peak_memory_mb?: number;
  job_id?: string;
  log?: string;
  error?: string;
}

interface EngineConnectionState {
  api_base: string;
  token: string;
  platform: string;
  arch: string;
  status: 'starting' | 'installing' | 'ready' | 'error' | string;
  stage: string;
  progress: number;
  logs: string[];
  engine_spawned: boolean;
  engine_command: string;
  engine_error?: string | null;
}

async function tauriInvoke<T>(cmd: string): Promise<T | null> {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    __TAURI__?: { core?: { invoke?: <R>(c: string) => Promise<R> } };
  };
  const inv = w.__TAURI__?.core?.invoke;
  if (!inv) return null;
  try {
    return await inv<T>(cmd);
  } catch {
    return null;
  }
}

function syncDesktopBridge(st: EngineConnectionState): void {
  if (typeof window === 'undefined' || !st.api_base) return;
  const w = window as unknown as {
    __NOTHINGUP_DESKTOP__?: { apiBase?: string; token?: string; platform?: string };
  };
  w.__NOTHINGUP_DESKTOP__ = {
    ...(w.__NOTHINGUP_DESKTOP__ ?? {}),
    apiBase: st.api_base,
    token: st.token,
    platform: st.platform,
  };
}

export interface FactoryShellProps {
  initialTab?: ShellTab;
  title?: string;
  schema?: JsonSchema;
  schemaVersion?: number;
}

const EMPTY_HINTS: { specs: number; values: Record<string, string[]>; kinds: Record<string, HintKind> } = {
  specs: 0,
  values: {},
  kinds: {},
};

const EMPTY_SCHEMA: JsonSchema = { type: 'object', properties: {} };

export default function FactoryShell({
  initialTab = 'local',
  title = 'Nothing Up · Factory',
  schema,
  schemaVersion = 1,
}: FactoryShellProps) {
  const [tab, setTab] = useState<ShellTab>(initialTab === 'hardware' ? 'local' : initialTab);
  const [engineState, setEngineState] = useState<EngineConnectionState | null>(null);
  const [setupAttempt, setSetupAttempt] = useState<number>(0);
  const [hw, setHw] = useState<HardwareReport | null>(null);
  const [hwError, setHwError] = useState<string | null>(null);
  const [runs, setRuns] = useState<LocalRun[]>([]);
  const [liveSchema, setLiveSchema] = useState<JsonSchema>(schema ?? EMPTY_SCHEMA);
  const [schemaLoaded, setSchemaLoaded] = useState<boolean>(Boolean(schema));
  const [liveSchemaVersion, setLiveSchemaVersion] = useState<number>(schemaVersion);
  const [smokeSteps, setSmokeSteps] = useState<number>(20);
  const [smokeRunning, setSmokeRunning] = useState<boolean>(false);
  const [smokeResult, setSmokeResult] = useState<SmokeResult | null>(null);
  const [navNotice, setNavNotice] = useState<string | null>(null);

  const modes = factoryModes();

  const handleNavigate = useCallback((href: string) => {
    const trimmed = href.trim();
    if (!trimmed) return;
    if (/^https?:\/\//i.test(trimmed)) {
      window.open(trimmed, '_blank', 'noopener,noreferrer');
      return;
    }

    const [pathOnly, queryAndHash = ''] = trimmed.split(/(?=[?#])/);
    const path = pathOnly.replace(/\/+$/, '') || '/';

    if (path === '/factory' || path === '/factory/local') {
      setTab('local');
      setNavNotice(null);
      return;
    }
    if (path === '/factory/scratch') {
      setTab('scratch');
      const modeMatch = /[?&]mode=(simple|advanced)/.exec(queryAndHash);
      if (modeMatch) {
        try {
          const url = new URL(window.location.href);
          url.searchParams.set('mode', modeMatch[1]);
          window.history.replaceState({}, '', url.toString());
        } catch {
          /* ignore */
        }
      }
      setNavNotice(null);
      return;
    }
    if (path === '/factory/finetune') {
      setTab('finetune');
      setNavNotice(null);
      return;
    }
    if (path === '/factory/pipelines') {
      setTab('pipelines');
      setNavNotice(null);
      return;
    }
    if (path === '/factory/inference') {
      setTab('inference');
      setNavNotice(null);
      return;
    }
    if (path === '/login') {
      setNavNotice('Cloud sign-in is only needed for hosted GPU runs. Local Desktop runs operate offline without an account.');
      return;
    }
    if (path.startsWith('/settings')) {
      setNavNotice('Account & billing settings live on nothingup.org in your browser (local Desktop runs cost $0).');
      return;
    }
    if (path.startsWith('/library') || path.startsWith('/voyage') || path.startsWith('/universities') || path.startsWith('/partners')) {
      setNavNotice(`"${path}" is a web view available on nothingup.org.`);
      return;
    }
    setNavNotice(`"${path}" is not available inside the standalone Desktop app.`);
  }, []);

  const navigationValue = useMemo<FactoryNavigation>(
    () => ({ isStandalone: true, navigate: handleNavigate }),
    [handleNavigate],
  );

  const onMainClickCapture = useCallback(
    (e: MouseEvent<HTMLElement>) => {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) {
        return;
      }
      const target = e.target as HTMLElement | null;
      const anchor = target?.closest?.('a[href]') as HTMLAnchorElement | null;
      if (!anchor) return;
      const href = anchor.getAttribute('href') ?? '';
      if (href.startsWith('/') && !href.startsWith('//')) {
        e.preventDefault();
        handleNavigate(href);
      }
    },
    [handleNavigate],
  );

  const refreshHardware = async () => {
    try {
      const report = await api.get<HardwareReport>('/api/factory/hardware');
      setHw(report);
      setHwError(null);
      return true;
    } catch (e) {
      setHwError(e instanceof Error ? e.message : String(e));
      return false;
    }
  };

  const refreshRuns = async () => {
    try {
      const res = await api.get<{ ok: boolean; runs?: LocalRun[] }>('/api/factory/local/runs');
      setRuns(res.runs ?? []);
    } catch {
      /* engine may still be booting */
    }
  };

  const ensureSchemaLoaded = useCallback(() => {
    if (schemaLoaded) return;
    setSchemaLoaded(true);
    api
      .get<{ ok?: boolean; schema?: JsonSchema; schema_version?: number }>('/api/factory/schema')
      .then((res) => {
        if (res.schema) {
          setLiveSchema(res.schema);
          if (typeof res.schema_version === 'number') setLiveSchemaVersion(res.schema_version);
          return null;
        }
        return import('../data/run.schema.json');
      })
      .then((mod) => {
        if (mod?.default) setLiveSchema(mod.default as unknown as JsonSchema);
      })
      .catch(() => {
        void import('../data/run.schema.json')
          .then((mod) => {
            if (mod?.default) setLiveSchema(mod.default as unknown as JsonSchema);
          })
          .catch(() => {
            /* keep empty schema */
          });
      });
  }, [schemaLoaded]);

  useEffect(() => {
    if (tab === 'scratch') ensureSchemaLoaded();
  }, [tab, ensureSchemaLoaded]);

  const retrySetup = async () => {
    const next = await tauriInvoke<EngineConnectionState>('retry_engine_bootstrap');
    if (next) {
      syncDesktopBridge(next);
      setEngineState(next);
    }
    setSetupAttempt((n) => n + 1);
  };

  useEffect(() => {
    let cancelled = false;
    let pollTimer: number | undefined;
    let readyRetries = 0;

    const syncDesktopStatus = async () => {
      const st = await tauriInvoke<EngineConnectionState>('engine_connection');
      if (cancelled) return;
      if (st) {
        syncDesktopBridge(st);
        setEngineState(st);
        if (st.status === 'installing' || st.status === 'starting') {
          if (st.engine_spawned && st.api_base) {
            const ok = await refreshHardware();
            if (cancelled) return;
            if (ok) {
              void refreshRuns();
              return;
            }
          }
          const delay = Math.min(4000, 800 + readyRetries * 250);
          readyRetries += 1;
          pollTimer = window.setTimeout(() => void syncDesktopStatus(), delay);
          return;
        }
        if (st.status === 'error') {
          return;
        }
      }

      const ok = await refreshHardware();
      if (cancelled) return;
      if (ok) {
        void refreshRuns();
      } else if (st && st.status === 'ready' && readyRetries < MAX_READY_RETRIES) {
        // Exponential backoff capped at 5s while MLX/PyTorch warms up, stopping after MAX_READY_RETRIES.
        const delay = Math.min(5000, Math.round(1200 * 1.25 ** readyRetries));
        readyRetries += 1;
        pollTimer = window.setTimeout(() => void syncDesktopStatus(), delay);
      }
    };

    void syncDesktopStatus();
    return () => {
      cancelled = true;
      if (pollTimer !== undefined) window.clearTimeout(pollTimer);
    };
  }, [setupAttempt]);

  const runSmoke = async () => {
    setSmokeRunning(true);
    setSmokeResult(null);
    try {
      const res = await api.post<SmokeResult>('/api/factory/smoke', { steps: smokeSteps });
      setSmokeResult(res);
      await refreshRuns();
    } catch (e) {
      setSmokeResult({ ok: false, error: e instanceof Error ? e.message : String(e) });
    } finally {
      setSmokeRunning(false);
    }
  };

  return (
    <FactoryNavigationContext.Provider value={navigationValue}>
      <div className="nu-shell">
        <header className="nu-shell-topbar">
          <div className="nu-shell-brand-group">
            <img
              className="nu-shell-logo"
              src={brandMarkUrl}
              alt="Nothing Up"
              width={22}
              height={22}
              decoding="async"
            />
            <span className="nu-shell-brand">{title}</span>
            <span className="nu-shell-badge">Shared Engine · Local &amp; Cloud</span>
          </div>

          <nav className="nu-shell-tabs" aria-label="Factory surfaces">
            {modes.map((m) => {
              const active = tab === m.id || (m.id === 'local' && tab === 'hardware');
              return (
                <button
                  key={m.id}
                  type="button"
                  aria-current={active ? 'page' : undefined}
                  className={`nu-shell-tab${active ? ' active' : ''}`}
                  onClick={() => {
                    setTab(m.id);
                    setNavNotice(null);
                    if (m.id === 'local') void refreshHardware();
                  }}
                  title={m.summary}
                >
                  {m.label}
                </button>
              );
            })}
            <button
              type="button"
              aria-current={tab === 'runs' ? 'page' : undefined}
              className={`nu-shell-tab${tab === 'runs' ? ' active' : ''}`}
              onClick={() => {
                setTab('runs');
                setNavNotice(null);
                void refreshRuns();
              }}
            >
              Runs &amp; Passports ({runs.length})
            </button>
          </nav>

          <div className="nu-shell-hw-pill" title={hw?.recommended_max_class ?? engineState?.stage ?? ''}>
            <span
              className={`nu-shell-dot ${
                hw
                  ? hw.backend === 'cpu'
                    ? 'warn'
                    : 'ok'
                  : engineState?.status === 'error'
                    ? 'err'
                    : engineState?.status === 'installing' || engineState?.status === 'starting'
                      ? 'warn'
                      : ''
              }`}
            />
            <span>
              {hw
                ? `${hw.chip} · ${hw.memory_gb} GB · ${hw.backend.toUpperCase()}`
                : engineState?.status === 'installing'
                  ? `${engineState.stage} (${engineState.progress}%)`
                  : engineState?.status === 'starting'
                    ? 'Starting local engine…'
                    : engineState?.status === 'error'
                      ? 'Engine setup paused'
                      : hwError
                        ? 'Engine offline'
                        : 'Connecting to local engine…'}
            </span>
          </div>
        </header>

        <main className="nu-shell-main" onClickCapture={onMainClickCapture}>
          {navNotice && (
            <div className="nu-shell-notice" role="status">
              <span>{navNotice}</span>
              <button
                type="button"
                className="nu-shell-notice-close"
                aria-label="Dismiss notice"
                onClick={() => setNavNotice(null)}
              >
                ×
              </button>
            </div>
          )}

          {!hw && engineState && (engineState.status === 'installing' || engineState.status === 'starting' || engineState.status === 'error') && (
            <section className="nu-shell-panel nu-shell-setup-wrap">
              <div className="nu-shell-card">
                <div className="nu-shell-kicker">
                  {engineState.status === 'error'
                    ? 'Local Engine Setup Paused'
                    : 'First-Launch Setup · Automatic Local Engine'}
                </div>
                <h2>{engineState.stage}</h2>
                {engineState.status !== 'error' ? (
                  <>
                    <p className="nu-shell-muted">
                      Nothing Up Factory is configuring your local Python 3.12 runtime and hardware accelerator
                      automatically—no terminal commands required. Subsequent launches start immediately offline.
                    </p>
                    <div className="nu-shell-progress" role="progressbar" aria-valuenow={engineState.progress} aria-valuemin={0} aria-valuemax={100}>
                      <div className="nu-shell-progress-fill" style={{ width: `${Math.max(6, engineState.progress)}%` }} />
                    </div>
                  </>
                ) : (
                  <>
                    <p className="nu-shell-err">
                      {engineState.engine_error ?? 'Could not complete automatic local engine setup.'}
                    </p>
                    <div className="nu-shell-row">
                      <button type="button" className="nu-shell-btn primary" onClick={() => void retrySetup()}>
                        Retry Setup
                      </button>
                    </div>
                  </>
                )}
                {engineState.logs.length > 0 && (
                  <pre className="nu-shell-console">{engineState.logs.join('\n')}</pre>
                )}
              </div>
            </section>
          )}

          <IslandErrorBoundary key={tab} name={`Factory · ${tab}`}>
            <Suspense fallback={<div className="nu-shell-panel"><div className="nu-shell-card"><p className="nu-shell-muted">Loading studio…</p></div></div>}>
              {tab === 'scratch' && (
                <TrainFromScratch
                  schema={liveSchema}
                  schemaVersion={liveSchemaVersion}
                  hints={EMPTY_HINTS}
                  examples={[]}
                />
              )}
              {tab === 'finetune' && <FineTuneStudio />}
              {tab === 'inference' && <InferenceStudio />}
              {tab === 'pipelines' && <PipelinesStudio />}
            </Suspense>
          </IslandErrorBoundary>

          {(tab === 'local' || tab === 'hardware') && (
            <section className="nu-shell-panel">
              <div className="nu-shell-card">
                <div className="nu-shell-kicker">Cross-Platform Local Runtime · Mac MLX &amp; PC CUDA/PyTorch</div>
                <h2>Local Hardware &amp; Honest Fleet Ceiling</h2>
                {hwError && (!engineState || engineState.status === 'ready') && (
                  <p className="nu-shell-err">Engine error: {hwError}</p>
                )}
                {hw === null && !hwError && !engineState && (
                  <div className="lull" role="status" aria-live="polite">
                    <i className="rose" aria-hidden="true" />
                    <b>Detecting local hardware</b>
                    <span className="seam" aria-hidden="true" />
                    <span>Checking CPU, RAM, and MLX/CUDA accelerators…</span>
                  </div>
                )}
                {hw && (
                  <>
                    <div className="nu-shell-stats">
                      <div><b>{hw.chip}</b><span>Processor</span></div>
                      <div><b>{hw.os} {hw.os_version} ({hw.arch})</b><span>Platform</span></div>
                      <div><b>{hw.memory_gb} GB</b><span>System RAM</span></div>
                      <div><b>{hw.accelerator_budget_gb} GB</b><span>Accelerator Budget</span></div>
                      <div><b>{hw.accelerator}</b><span>Backend</span></div>
                    </div>
                    <table className="nu-shell-table">
                      <thead>
                        <tr>
                          <th>Ship Class</th>
                          <th>Params</th>
                          <th>From Scratch</th>
                          <th>LoRA Fine-Tune</th>
                        </tr>
                      </thead>
                      <tbody>
                        {hw.class_fits.map((f) => (
                          <tr key={f.id}>
                            <td><strong>{f.label}</strong></td>
                            <td>{f.params}</td>
                            <td className={`nu-fit-${f.scratch_status}`}>
                              {f.scratch_status.toUpperCase()} ({f.scratch_gb} GB · {f.scratch_eta})
                            </td>
                            <td className={`nu-fit-${f.lora_status}`}>
                              {f.lora_status.toUpperCase()} ({f.lora_gb} GB · {f.lora_eta})
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p className="nu-shell-muted">{hw.recommended_max_class}</p>
                    <p className="nu-shell-muted">Local SQLite store: <code>{hw.db_path}</code></p>
                  </>
                )}
              </div>

              <div className="nu-shell-card">
                <div className="nu-shell-kicker">100% Offline Verification · Ned Kelly 7M</div>
                <h2>Local Accelerator Smoke Train</h2>
                <p className="nu-shell-muted">
                  Runs a real 6-layer × 320d Ned Kelly 7M AdamW training pass on your Apple Silicon Metal GPU (MLX)
                  or PC CUDA/CPU (PyTorch) and records a signed local Passport in SQLite.
                </p>
                <div className="nu-shell-row">
                  <Select
                    value={smokeSteps}
                    onChange={(e) => setSmokeSteps(Number(e.target.value))}
                    aria-label="Smoke test steps"
                  >
                    <option value={10}>10 steps (quick)</option>
                    <option value={20}>20 steps (default)</option>
                    <option value={50}>50 steps (extended)</option>
                  </Select>
                  <button
                    type="button"
                    className="nu-shell-btn primary"
                    disabled={smokeRunning}
                    onClick={() => void runSmoke()}
                  >
                    {smokeRunning ? 'Training Ned Kelly 7M…' : 'Run Local 7M Smoke Test'}
                  </button>
                </div>
                {smokeResult && (
                  smokeResult.ok ? (
                    <pre className="nu-shell-console">
                      {smokeResult.log}
                      {'\n\n'}
                      Backend: {smokeResult.backend} · {smokeResult.ms_per_step} ms/step ·{' '}
                      {smokeResult.tokens_per_sec} tok/s · Loss {smokeResult.initial_loss} → {smokeResult.final_loss} ·{' '}
                      Job {smokeResult.job_id}
                    </pre>
                  ) : (
                    <p className="nu-shell-err">{smokeResult.error}</p>
                  )
                )}
              </div>
            </section>
          )}

          {tab === 'runs' && (
            <section className="nu-shell-panel">
              <div className="nu-shell-card">
                <div className="nu-shell-kicker">Local SQLite Store · Verifiable Passports</div>
                <h2>Local Runs &amp; Passports</h2>
                {runs.length === 0 ? (
                  <p className="nu-shell-muted">
                    No local runs recorded yet. Run a smoke test, save an experiment plan, or prepare an HF fine-tune.
                  </p>
                ) : (
                  <table className="nu-shell-table">
                    <thead>
                      <tr>
                        <th>Job ID</th>
                        <th>Run Name</th>
                        <th>Kind</th>
                        <th>Status</th>
                        <th>Updated</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.map((r) => (
                        <tr key={r.job_id}>
                          <td><code>{r.job_id}</code></td>
                          <td><strong>{r.run_name}</strong></td>
                          <td>{r.kind}</td>
                          <td>{r.status}</td>
                          <td>{String(r.updated_at).slice(0, 19)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </section>
          )}
        </main>
      </div>
    </FactoryNavigationContext.Provider>
  );
}
