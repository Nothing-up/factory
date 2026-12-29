export interface LiveQueueJobView {
  job_id: string;
  text: string;
  payload?: string | null;
  lane: string;
  ship?: string | null;
  spec_id?: string | null;
}

export interface LiveAtSeaJobView {
  id: number;
  text: string;
  lane: string;
  name?: string | null;
  run_id?: string | null;
  gpu_name?: string | null;
  dph?: number | null;
  instance_id?: number | null;
  phase?: string | null;
  phase_detail?: string | null;
  tokens_seen?: number | null;
  wall_minutes?: number | null;
  hardware?: string | null;
}

export interface LiveHistoryRowView {
  id: number;
  text: string;
  lane?: string | null;
  started?: string | null;
  status?: string | null;
  run?: string | null;
  ship?: string | null;
  error_tail?: string | null;
}

export interface CoordinatorLaneView {
  lane: string;
  enabled: boolean;
  paused?: boolean;
  note?: string;
  breaker_state?: {
    box_failures?: number;
    paused_reason?: string | null;
  };
}

export interface CoordinatorView {
  active: boolean;
  last_heartbeat: string | null;
  age_s: number | null;
  lanes?: CoordinatorLaneView[];
}

const PHASE_STEPS: Array<{ key: string; label: string; aliases: string[] }> = [
  { key: 'hiring', label: 'hiring', aliases: ['hiring', 'provision', 'ssh'] },
  { key: 'sync_env', label: 'env', aliases: ['sync_code', 'sync_env', 'code', 'env'] },
  { key: 'pass_trial', label: 'trial', aliases: ['kernel_check', 'pass_trial', 'trial'] },
  { key: 'training', label: 'training', aliases: ['training', 'train', 'pulling_home', 'home'] },
];

function phaseStepIndex(phase?: string | null): number {
  const p = (phase || '').toLowerCase();
  if (!p) return -1;
  return PHASE_STEPS.findIndex((s) => s.aliases.includes(p));
}

function isHistoryFailure(h: LiveHistoryRowView): boolean {
  if (h.error_tail) return true;
  const st = (h.status || '').trim().toLowerCase();
  return !(!st || st === '0' || st === 'home' || st === 'done' || st === 'already-finished' || st === 'released');
}

function fmtTokensShort(n?: number | null): string {
  if (!n || n <= 0) return '0 tok';
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B tok`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M tok`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}k tok`;
  return `${n} tok`;
}

function fmtAgeShort(ageS?: number | null): string {
  if (ageS == null) return 'never';
  if (ageS < 60) return `${ageS}s ago`;
  if (ageS < 3600) return `${Math.floor(ageS / 60)}m ago`;
  if (ageS < 86400) return `${Math.floor(ageS / 3600)}h ago`;
  return `${Math.floor(ageS / 86400)}d ago`;
}

export interface ExperimentsQueueSectionProps {
  liveSignedIn: boolean | null;
  liveIsOperator: boolean;
  liveCoordinator: CoordinatorView | null;
  liveQueueTotals: { queued: number; at_sea: number } | null;
  liveJobs: LiveQueueJobView[];
  liveAtSea: LiveAtSeaJobView[];
  liveRecent: LiveHistoryRowView[];
  showRecent: boolean;
  onToggleRecent: () => void;
  queueLoading: boolean;
  onRefresh: () => void;
  reopeningLane: string | null;
  onReopenLane: (lane: string) => void;
  cancellingId: string | null;
  onCancelJob: (jobId: string) => void;
  retryingHistId: number | null;
  onRetryHistory: (row: LiveHistoryRowView) => void;
}

/**
 * Live Experiment Queue & S2 Coordinator monitoring panel extracted from ExperimentsStudio.tsx.
 */
export function ExperimentsQueueSection({
  liveSignedIn,
  liveIsOperator,
  liveCoordinator,
  liveQueueTotals,
  liveJobs,
  liveAtSea,
  liveRecent,
  showRecent,
  onToggleRecent,
  queueLoading,
  onRefresh,
  reopeningLane,
  onReopenLane,
  cancellingId,
  onCancelJob,
  retryingHistId,
  onRetryHistory,
}: ExperimentsQueueSectionProps) {
  return (
    <section
      className="bench-step"
      aria-label="Live Experiment Queue and Progress"
      style={{
        borderColor:
          liveSignedIn && (liveCoordinator?.lanes ?? []).some((l) => !l.enabled || l.paused)
            ? 'rgba(239, 68, 68, 0.55)'
            : liveAtSea.length > 0
              ? 'rgba(52, 211, 153, 0.45)'
              : liveJobs.length > 0 && liveCoordinator && !liveCoordinator.active
                ? 'rgba(251, 191, 36, 0.5)'
                : 'rgba(201, 162, 74, 0.28)',
      }}
    >
      <div
        className="bench-step-head"
        style={{
          marginBottom:
            liveSignedIn === false ||
            liveAtSea.length > 0 ||
            liveJobs.length > 0 ||
            (liveCoordinator && (!liveCoordinator.active || (liveCoordinator.lanes ?? []).some((l) => !l.enabled)))
              ? 10
              : 0,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <h2 style={{ margin: 0 }}>Live Experiment Queue &amp; Coordinator</h2>
          {liveSignedIn && liveCoordinator && (
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                padding: '3px 9px',
                borderRadius: 999,
                fontSize: 11.5,
                fontWeight: 600,
                background: liveCoordinator.active ? 'rgba(16, 185, 129, 0.16)' : 'rgba(245, 158, 11, 0.16)',
                border: liveCoordinator.active
                  ? '1px solid rgba(52, 211, 153, 0.5)'
                  : '1px solid rgba(251, 191, 36, 0.5)',
                color: liveCoordinator.active ? '#6ee7b7' : '#fcd34d',
              }}
            >
              <span
                style={{
                  width: 7,
                  height: 7,
                  borderRadius: '50%',
                  background: liveCoordinator.active ? '#34d399' : '#f59e0b',
                }}
              />
              {liveCoordinator.active
                ? `S2 Coordinator Online · ${fmtAgeShort(liveCoordinator.age_s)}`
                : `S2 Coordinator Offline${liveCoordinator.last_heartbeat ? ` · last seen ${fmtAgeShort(liveCoordinator.age_s)}` : ''}`}
            </span>
          )}
          {liveSignedIn && (
            <span style={{ fontSize: 12, color: '#a89a84' }}>
              {liveQueueTotals?.at_sea ?? liveAtSea.length} running · {liveQueueTotals?.queued ?? liveJobs.length} queued
            </span>
          )}
        </div>
        {liveSignedIn && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {liveRecent.length > 0 && (
              <button type="button" className="bench-tool" onClick={onToggleRecent}>
                {showRecent
                  ? 'Hide History'
                  : `Recent (${liveRecent.length}${liveRecent.some(isHistoryFailure) ? ' · failures' : ''})`}
              </button>
            )}
            <button type="button" className="bench-tool" disabled={queueLoading} onClick={onRefresh}>
              {queueLoading ? 'Refreshing…' : 'Refresh'}
            </button>
          </div>
        )}
      </div>

      {liveSignedIn === false && (
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 10,
            padding: '10px 12px',
            borderRadius: 8,
            background: 'rgba(201, 162, 74, 0.08)',
            border: '1px solid rgba(201, 162, 74, 0.28)',
            color: '#e7dcc8',
            fontSize: 12.5,
          }}
        >
          <span>Sign in as an operator to view live Vast.ai GPU phases, queue progress, and coordinator controls.</span>
          <a href="/login" className="bench-tool" style={{ textDecoration: 'none', padding: '4px 12px', fontSize: 12, fontWeight: 600 }}>
            Sign In
          </a>
        </div>
      )}

      {liveSignedIn === null && (
        <p style={{ margin: '6px 0 0', fontSize: 12, color: 'var(--sand)' }}>
          Checking live S2 coordinator &amp; Vast.ai queue status…
        </p>
      )}

      {liveSignedIn && (
        <>
          {(liveCoordinator?.lanes ?? [])
            .filter((l) => !l.enabled || l.paused)
            .map((pausedLane) => {
              const reason =
                pausedLane.breaker_state?.paused_reason ||
                pausedLane.note ||
                'Circuit breaker tripped after consecutive fit-out failures';
              const label =
                pausedLane.lane.toLowerCase() === 'vast'
                  ? 'Re-open Vast Lane'
                  : `Re-open ${pausedLane.lane} Lane`;
              return (
                <div
                  key={`paused-${pausedLane.lane}`}
                  role="alert"
                  style={{
                    marginBottom: 10,
                    padding: '10px 12px',
                    borderRadius: 8,
                    background: 'rgba(239, 68, 68, 0.14)',
                    border: '1px solid rgba(248, 113, 113, 0.55)',
                    color: '#fecaca',
                    fontSize: 12.5,
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 10,
                  }}
                >
                  <div>
                    <strong style={{ color: '#fca5a5' }}>PAUSED · {pausedLane.lane.toUpperCase()} LANE BREAKER:</strong>{' '}
                    <span>{reason}</span>
                    {pausedLane.breaker_state?.box_failures ? (
                      <span style={{ marginLeft: 8, opacity: 0.85, fontSize: 11.5 }}>
                        ({pausedLane.breaker_state.box_failures} box failure{pausedLane.breaker_state.box_failures === 1 ? '' : 's'})
                      </span>
                    ) : null}
                  </div>
                  {liveIsOperator && (
                    <button
                      type="button"
                      className="bench-tool"
                      disabled={reopeningLane === pausedLane.lane}
                      onClick={() => onReopenLane(pausedLane.lane)}
                      style={{
                        padding: '4px 12px',
                        fontSize: 12,
                        fontWeight: 700,
                        background: 'rgba(245, 158, 11, 0.25)',
                        borderColor: 'rgba(251, 191, 36, 0.7)',
                        color: '#fef3c7',
                      }}
                    >
                      {reopeningLane === pausedLane.lane ? 'Re-opening…' : label}
                    </button>
                  )}
                </div>
              );
            })}

          {liveJobs.length > 0 && liveCoordinator && !liveCoordinator.active && (
            <div
              role="status"
              style={{
                marginBottom: 10,
                padding: '9px 12px',
                borderRadius: 8,
                background: 'rgba(245, 158, 11, 0.12)',
                border: '1px solid rgba(251, 191, 36, 0.42)',
                color: '#fde68a',
                fontSize: 12.5,
              }}
            >
              <strong>Waiting for S2 Coordinator:</strong> {liveJobs.length} arm{liveJobs.length === 1 ? '' : 's'} are
              saved in Postgres and ready to sail, but no S2 coordinator heartbeat has been received in the last 3
              minutes. Start <code>thorp-coordinator</code> (or run <code>nothingup coordinator --keep</code>) with{' '}
              <code>VAST_API_KEY</code> to begin hiring Vast.ai GPUs.
            </div>
          )}

          {liveAtSea.length > 0 && (
            <div style={{ display: 'grid', gap: 6, marginBottom: liveJobs.length > 0 ? 10 : 0 }}>
              {liveAtSea.map((r) => {
                const activeIdx = phaseStepIndex(r.phase);
                const isFailedPhase = (r.phase || '').toLowerCase() === 'failed';
                const gpuLabel = r.gpu_name
                  ? `${r.gpu_name}${r.dph != null ? ` · $${r.dph.toFixed(3)}/hr` : ''}`
                  : r.hardware || null;
                return (
                  <div
                    key={`sea-${r.id}`}
                    style={{
                      display: 'grid',
                      gap: 6,
                      padding: '9px 12px',
                      borderRadius: 8,
                      background: isFailedPhase ? 'rgba(239, 68, 68, 0.1)' : 'rgba(16, 185, 129, 0.1)',
                      border: isFailedPhase ? '1px solid rgba(248, 113, 113, 0.45)' : '1px solid rgba(52, 211, 153, 0.35)',
                      fontSize: 12.5,
                    }}
                  >
                    <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                        <span
                          style={{
                            padding: '2px 7px',
                            borderRadius: 999,
                            fontSize: 11,
                            fontWeight: 700,
                            letterSpacing: '0.04em',
                            background: isFailedPhase ? 'rgba(239, 68, 68, 0.25)' : 'rgba(16, 185, 129, 0.25)',
                            color: isFailedPhase ? '#fca5a5' : '#6ee7b7',
                          }}
                        >
                          {(r.phase || 'RUNNING').toUpperCase()} · {r.lane.toUpperCase()}
                        </span>
                        <strong style={{ color: '#ecfdf5' }}>{r.name || r.text}</strong>
                        {gpuLabel && <span style={{ color: '#a7f3d0', fontSize: 11.5 }}>{gpuLabel}</span>}
                        {r.instance_id != null && <span style={{ color: '#86efac', opacity: 0.8, fontSize: 11 }}>#{r.instance_id}</span>}
                      </div>
                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          gap: 12,
                          fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
                          fontSize: 11.5,
                          color: '#d1fae5',
                        }}
                      >
                        {r.tokens_seen != null && <span>{fmtTokensShort(r.tokens_seen)}</span>}
                        {r.wall_minutes != null && <span>{r.wall_minutes.toFixed(1)} min</span>}
                        {r.run_id && <span style={{ opacity: 0.75 }}>{r.run_id.slice(0, 10)}</span>}
                      </div>
                    </div>

                    <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8, fontSize: 11.5 }}>
                      <div style={{ display: 'inline-flex', alignItems: 'center', gap: 4, flexWrap: 'wrap' }}>
                        {PHASE_STEPS.map((st, idx) => {
                          const done = activeIdx > idx;
                          const cur = activeIdx === idx;
                          return (
                            <span key={st.key} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                              <span
                                style={{
                                  padding: '1px 6px',
                                  borderRadius: 4,
                                  fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
                                  fontSize: 11,
                                  fontWeight: cur ? 700 : 500,
                                  background: cur ? 'rgba(52, 211, 153, 0.28)' : done ? 'rgba(52, 211, 153, 0.12)' : 'rgba(255, 255, 255, 0.05)',
                                  color: cur ? '#ecfdf5' : done ? '#6ee7b7' : '#8b9c94',
                                  border: cur ? '1px solid rgba(52, 211, 153, 0.6)' : '1px solid transparent',
                                }}
                              >
                                {st.label}
                              </span>
                              {idx < PHASE_STEPS.length - 1 && <span style={{ opacity: 0.45, color: '#a7f3d0' }}>→</span>}
                            </span>
                          );
                        })}
                      </div>
                      {r.phase_detail && (
                        <span
                          style={{
                            fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
                            fontSize: 11.5,
                            color: isFailedPhase ? '#fecaca' : '#d1fae5',
                          }}
                        >
                          {r.phase_detail}
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {liveJobs.length > 0 ? (
            <div style={{ display: 'grid', gap: 6 }}>
              {liveJobs.map((j, idx) => (
                <div
                  key={j.job_id}
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 8,
                    padding: '8px 12px',
                    borderRadius: 8,
                    background: 'rgba(201, 162, 74, 0.06)',
                    border: '1px solid rgba(201, 162, 74, 0.22)',
                    fontSize: 12.5,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <span
                      style={{
                        padding: '2px 7px',
                        borderRadius: 999,
                        fontSize: 11,
                        fontWeight: 700,
                        letterSpacing: '0.04em',
                        background: liveCoordinator && !liveCoordinator.active ? 'rgba(245, 158, 11, 0.2)' : 'rgba(201, 162, 74, 0.2)',
                        color: liveCoordinator && !liveCoordinator.active ? '#fcd34d' : '#f3d48a',
                      }}
                    >
                      #{idx + 1} · {liveCoordinator && !liveCoordinator.active ? 'WAITING' : 'QUEUED'} · {j.lane.toUpperCase()}
                    </span>
                    <code style={{ color: '#fff8ec', fontSize: 12 }}>{j.payload || j.text}</code>
                    {j.ship && <span style={{ color: '#a89a84', fontSize: 11.5 }}>{j.ship}</span>}
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    {j.spec_id && (
                      <span style={{ fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace', fontSize: 11, color: '#a89a84' }}>
                        spec {j.spec_id.slice(0, 10)}
                      </span>
                    )}
                    <button
                      type="button"
                      className="bench-tool"
                      disabled={cancellingId === j.job_id}
                      onClick={() => onCancelJob(j.job_id)}
                      style={{ padding: '3px 9px', fontSize: 11.5 }}
                    >
                      {cancellingId === j.job_id ? 'Cancelling…' : 'Cancel'}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          ) : liveAtSea.length === 0 ? (
            <p style={{ margin: '8px 0 0', fontSize: 12.5, color: 'var(--sand)' }}>
              No experiments currently queued or running. Configure arms below and click <b>Run Experiment</b> to queue a Vast.ai bake-off.
            </p>
          ) : null}

          {showRecent && liveRecent.length > 0 && (
            <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid rgba(201,162,74,0.16)', display: 'grid', gap: 6 }}>
              <div style={{ fontSize: 11.5, color: '#a89a84', fontWeight: 600 }}>Recent Completed / Ended Queue Lines</div>
              {liveRecent.map((h) => {
                const failed = isHistoryFailure(h);
                return (
                  <div
                    key={`hist-${h.id}`}
                    style={{
                      display: 'grid',
                      gap: 6,
                      fontSize: 11.5,
                      color: failed ? '#fecaca' : '#a89a84',
                      padding: '6px 9px',
                      background: failed ? 'rgba(239, 68, 68, 0.08)' : 'rgba(255,255,255,0.02)',
                      border: failed ? '1px solid rgba(248, 113, 113, 0.3)' : '1px solid transparent',
                      borderRadius: 6,
                    }}
                  >
                    <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                      <code style={{ color: failed ? '#fee2e2' : '#d4c8b4' }}>{h.text}</code>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <span>{h.status ?? 'done'} {h.started ? `· ${h.started}` : ''}</span>
                        {failed && liveIsOperator && (
                          <button
                            type="button"
                            className="bench-tool"
                            disabled={retryingHistId === h.id}
                            onClick={() => onRetryHistory(h)}
                            style={{ padding: '2px 8px', fontSize: 11 }}
                          >
                            {retryingHistId === h.id ? 'Retrying…' : 'Retry'}
                          </button>
                        )}
                      </div>
                    </div>
                    {failed && h.error_tail && (
                      <details>
                        <summary style={{ cursor: 'pointer', color: '#fca5a5', fontSize: 11, userSelect: 'none' }}>
                          Failure log (last 30 lines)
                        </summary>
                        <pre
                          style={{
                            margin: '6px 0 0',
                            padding: '8px 10px',
                            borderRadius: 6,
                            background: 'rgba(0, 0, 0, 0.45)',
                            color: '#fecaca',
                            fontSize: 11,
                            lineHeight: 1.45,
                            overflowX: 'auto',
                            whiteSpace: 'pre-wrap',
                            wordBreak: 'break-word',
                          }}
                        >
                          {h.error_tail}
                        </pre>
                      </details>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </>
      )}
    </section>
  );
}
