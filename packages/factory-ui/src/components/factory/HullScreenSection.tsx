import type { Dispatch, SetStateAction } from 'react';
import {
  composeShipSpec,
  type BaseId,
  type FitoutId,
  type HullOption,
  type ShipClassConfig,
  type ShipClassId,
} from '../../lib/factoryGlossary';
import { asObj, fmtDur, fmtTok } from '../../lib/factoryMath';
import {
  FITOUT_PHASES,
  PRETRAIN_STAGES,
  StageTimer,
  Tip,
  type HullScreenStatus,
} from './FactoryPrimitives';

export interface HullScreenSectionProps {
  shipClass: ShipClassConfig;
  shipClassId: ShipClassId;
  activeHullId: string | null;
  hullLocked: boolean;
  founderQuotaUsd: number;
  screenConfirmOpen: boolean;
  setScreenConfirmOpen: Dispatch<SetStateAction<boolean>>;
  screenLaunching: boolean;
  screenError: string;
  setScreenError: (msg: string) => void;
  screenStatus: HullScreenStatus | null;
  confirmAndLaunchScreen: () => Promise<void>;
  refreshScreenStatus: () => Promise<void>;
  applyHull: (hull: HullOption) => void;
  setBaseId: (id: BaseId) => void;
  setFitoutId: (id: FitoutId) => void;
  setSpec: Dispatch<SetStateAction<Record<string, unknown>>>;
  setNote: (note: string) => void;
}

export function HullScreenSection({
  shipClass,
  shipClassId,
  activeHullId,
  hullLocked,
  founderQuotaUsd,
  screenConfirmOpen,
  setScreenConfirmOpen,
  screenLaunching,
  screenError,
  setScreenError,
  screenStatus,
  confirmAndLaunchScreen,
  refreshScreenStatus,
  applyHull,
  setBaseId,
  setFitoutId,
  setSpec,
  setNote,
}: HullScreenSectionProps) {
  if (!shipClass.hullScreen) return null;
  const hullScreen = shipClass.hullScreen;

  return (
    <div className="ff-screen">
      <div className="ff-screen-head">
        <div>
          <div className="ff-screen-title">
            <span className="smallcaps">{hullScreen.title}</span>
            <span className="ff-badge good">
              ~${hullScreen.estTotalUsd.toFixed(2)} est · ${hullScreen.hardCapUsd.toFixed(2)} cap
            </span>
          </div>
          <p className="ff-screen-sub">{hullScreen.subtitle}</p>
        </div>
        <div className="ff-screen-actions">
          <a className="ff-winglink" href="/settings/training">
            ~{((hullScreen.estTotalUsd / founderQuotaUsd) * 100).toFixed(1)}% of ${founderQuotaUsd.toFixed(0)} Founder quota →
          </a>
          <button
            type="button"
            className="ff-btn"
            onClick={() => {
              setScreenError('');
              setScreenConfirmOpen((open) => !open);
            }}
          >
            {screenConfirmOpen
              ? 'Close Quote'
              : `Accept Quote ($${hullScreen.estTotalUsd.toFixed(2)}) →`}
          </button>
          <button
            type="button"
            className="ff-btn quiet"
            onClick={() => {
              const cmd = hullScreen.cliCommand;
              if (cmd) void navigator.clipboard?.writeText(cmd);
              setNote('Copied 3-arm fixed-cost hull screen command.');
            }}
          >
            Copy Screen Command
          </button>
        </div>
      </div>

      {/* Quote Confirmation Panel */}
      {screenConfirmOpen ? (
        <div className="ff-screen-confirm" role="region" aria-label="Confirm Vast.ai hull screen quote">
          <div className="ff-screen-confirm-body">
            <strong>Confirm 3-Arm Hull Screen on Vast.ai</strong>
            <p>
              This will hire <strong>3× 1× RTX 5090</strong> machines on Vast.ai in parallel (2.5B tokens/arm)
              for an estimated <strong>${hullScreen.estTotalUsd.toFixed(2)}</strong> (hard cap{' '}
              <strong>${hullScreen.hardCapUsd.toFixed(2)}</strong> · ~
              {((hullScreen.estTotalUsd / founderQuotaUsd) * 100).toFixed(1)}% of your $
              {founderQuotaUsd.toFixed(0)} Founder monthly quota).
            </p>
            {screenError ? (
              <p className="ff-screen-err" role="alert">
                {screenError}
              </p>
            ) : null}
          </div>
          <div className="ff-screen-confirm-actions">
            <button
              type="button"
              className="ff-btn ff-btn-launch"
              disabled={screenLaunching}
              onClick={() => void confirmAndLaunchScreen()}
            >
              {screenLaunching
                ? 'Launching 3 Vast Machines…'
                : `Confirm & Launch on Vast ($${hullScreen.estTotalUsd.toFixed(2)})`}
            </button>
            <button
              type="button"
              className="ff-btn quiet"
              disabled={screenLaunching}
              onClick={() => setScreenConfirmOpen(false)}
            >
              Cancel
            </button>
          </div>
        </div>
      ) : null}

      <div className="ff-screen-arms">
        {hullScreen.arms.map((arm) => {
          const matchedHull = shipClass.hulls.find((h) => h.id === arm.hullId);
          const isSelected = activeHullId === arm.hullId;
          return (
            <Tip key={arm.hullId} tip={arm.tip}>
              <button
                type="button"
                className={`ff-arm${isSelected ? ' active' : ''}`}
                onClick={() => {
                  if (matchedHull) {
                    if (hullLocked) {
                      setBaseId('base-b');
                      setFitoutId('pretrain');
                      const fresh = composeShipSpec('base-b', 'pretrain', shipClassId);
                      fresh.model = {
                        ...asObj(fresh.model),
                        pattern: matchedHull.pattern,
                        layers: matchedHull.layers,
                        width: matchedHull.width,
                        heads: matchedHull.heads,
                        kv_heads: matchedHull.kv_heads,
                        head_dim: matchedHull.head_dim,
                        ffn_ratio: matchedHull.ffn_ratio,
                        positions: matchedHull.positions,
                        feed_forward: matchedHull.feed_forward ?? 'swiglu',
                        ...(matchedHull.feed_forward === 'moe' && matchedHull.moe
                          ? { moe: JSON.parse(JSON.stringify(matchedHull.moe)) }
                          : {}),
                      };
                      if (!matchedHull.pattern) delete (fresh.model as Record<string, unknown>).pattern;
                      if (matchedHull.feed_forward === 'moe') {
                        delete (fresh.model as Record<string, unknown>).ffn_ratio;
                      } else {
                        delete (fresh.model as Record<string, unknown>).moe;
                      }
                      setSpec(fresh);
                    } else {
                      applyHull(matchedHull);
                    }
                    setNote(`Loaded screen arm: ${arm.label} (~$${arm.quoteUsd.toFixed(2)} quote).`);
                  }
                }}
              >
                <div className="ff-arm-top">
                  <strong>{arm.label}</strong>
                  <span className="ff-arm-quote">~${arm.quoteUsd.toFixed(2)}</span>
                </div>
                <div className="ff-arm-meta">
                  <span>{arm.params}</span>
                  <span>{arm.estHours}</span>
                  <span>{arm.gpu}</span>
                </div>
              </button>
            </Tip>
          );
        })}
      </div>

      <div className="ff-screen-metrics">
        {hullScreen.metrics.map((m) => (
          <Tip key={m.key} tip={m.tip}>
            <div className="ff-screen-metric">
              <div className="ff-screen-metric-top">
                <span>{m.label}</span>
                <span className="ff-screen-weight">{m.weight}</span>
              </div>
              <span className="ff-screen-target">{m.target}</span>
            </div>
          </Tip>
        ))}
      </div>

      {/* Live Vast.ai Screen Race Telemetry */}
      {screenStatus?.has_screen && screenStatus.arms.length > 0 ? (
        <div className="ff-race" aria-label="Live Vast.ai hull screen race">
          <div className="ff-race-head">
            <div className="ff-race-title">
              <span className="smallcaps">Live Vast Screen Race</span>
              <span className={`ff-badge${(screenStatus.active_machines ?? 0) > 0 ? ' good' : ''}`}>
                {(screenStatus.active_machines ?? 0) > 0
                  ? `${screenStatus.active_machines} machine${screenStatus.active_machines === 1 ? '' : 's'} active`
                  : 'settled'}
              </span>
              {screenStatus.lang_sep?.verdict ? (
                <span className={`ff-badge${screenStatus.lang_sep.separated ? ' good' : ''}`} title={screenStatus.lang_sep.verdict}>
                  lang: {screenStatus.lang_sep.separated ? 'separated' : 'inside noise'}
                </span>
              ) : null}
              <span className="ff-cardsub">
                ${(screenStatus.total_spent_usd ?? 0).toFixed(2)} / ${(screenStatus.hard_cap_usd ?? 5).toFixed(2)} cap ·{' '}
                <code>{screenStatus.screen_id}</code>
              </span>
            </div>
            <button type="button" className="ff-btn quiet" onClick={() => void refreshScreenStatus()}>
              Refresh
            </button>
          </div>

          {screenStatus.lane && screenStatus.lane.open === false ? (
            <div className="ff-race-lane-banner" role="status">
              <strong>Vast lane paused</strong> — {String(screenStatus.lane.note || '').split('|').pop()?.trim()}{' '}
              <span className="ff-race-lane-remedy">
                reopen with <code>thorp lane vast open --said …</code>
              </span>
            </div>
          ) : null}

          <div className="ff-race-grid">
            {screenStatus.arms.map((a) => {
              if (a.dropped) {
                return (
                  <div key={a.hull_id} className="ff-race-card" style={{ opacity: 0.7 }}>
                    <div className="ff-race-card-top">
                      <strong>{a.label}</strong>
                      <div className="ff-race-badges">
                        <span className="ff-badge">Withdrawn</span>
                      </div>
                    </div>
                    <p style={{ margin: '6px 0 0', fontSize: 12, lineHeight: 1.45, color: 'var(--muted, #6b7280)' }}>
                      {a.note || 'Withdrawn from this screen.'}
                    </p>
                  </div>
                );
              }
              const isLeader = Boolean(screenStatus.leader_hull_id && screenStatus.leader_hull_id === a.hull_id);
              const provisional = isLeader && Boolean(screenStatus.leader_provisional);
              const phaseGood = a.phase === 'sailing' || a.phase === 'completed';
              const phaseBad = a.phase === 'failed';
              const isPretrain = PRETRAIN_STAGES.has(a.stage ?? '');
              const isSearching = a.stage === 'queued' || a.stage === 'quoting';
              const curStageKey = ['preparing', 'quoting', 'library_fitout', 'hf_content', 'training'].includes(
                a.stage ?? ''
              )
                ? (a.stage as string)
                : null;
              const sc = a.scorecard;
              return (
                <div key={a.hull_id} className={`ff-race-card${isLeader ? ' leader' : ''}`}>
                  <div className="ff-race-card-top">
                    <strong>{a.label}</strong>
                    <div className="ff-race-badges">
                      {isLeader ? (
                        <span className={`ff-badge${provisional ? '' : ' good'}`}>
                          {provisional ? 'Leader (provisional)' : 'Leader'}
                        </span>
                      ) : null}
                      {a.rlvr_kv_ok === false ? <span className="ff-badge bad">RLVR KV &gt; 30MB</span> : null}
                      <span className={`ff-badge${phaseGood ? ' good' : phaseBad ? ' bad' : ''}`}>
                        {isPretrain && a.stage_label ? a.stage_label : a.phase.replace('_', ' ')}
                      </span>
                    </div>
                  </div>
                  <div className="ff-race-inst">
                    {a.instance_id
                      ? `Vast #${a.instance_id} · ${a.gpu}${a.dph ? ` · $${a.dph.toFixed(2)}/h` : ''}`
                      : `Pending Vast offer · ${a.gpu}`}
                  </div>
                  <div className="ff-race-bar" aria-hidden="true">
                    <span className="ff-race-barfill" style={{ width: `${Math.min(100, a.progress_pct)}%` }} />
                  </div>

                  {isPretrain ? (
                    <div className="ff-race-fitout" aria-label="launch fit-out stages">
                      {FITOUT_PHASES.map((p, i) => {
                        const activeIdx =
                          a.stage === 'preparing'
                            ? 0
                            : a.stage === 'quoting'
                              ? 1
                              : a.stage === 'library_fitout'
                                ? 2
                                : a.stage === 'hf_content'
                                  ? 3
                                  : a.stage === 'training'
                                    ? 4
                                    : -1;
                        const st = activeIdx === -1 ? 'pending' : i < activeIdx ? 'done' : i === activeIdx ? 'active' : 'pending';
                        return (
                          <div key={p.key} className={`ff-race-fitout-step ${st}`}>
                            <span className="ff-race-fitout-num">{i + 1}</span>
                            <span className="ff-race-fitout-name">{p.label}</span>
                            {(() => {
                              const ts = a.stages?.[p.key];
                              if (!ts) return null;
                              const live = st === 'active' && ts.start != null;
                              return <StageTimer start={live ? ts.start : null} fixed={live ? null : (ts.elapsed_s ?? null)} />;
                            })()}
                          </div>
                        );
                      })}
                      <div className="ff-race-fitout-detail" title={a.stage_detail || a.last_line}>
                        {a.stage_detail || a.last_line || 'waiting for the coordinator…'}
                      </div>
                      {a.cargo?.chunks ? (
                        <div className="ff-race-transfer" aria-label="HF content transfer">
                          <div className="ff-race-transfer-total">
                            {a.cargo.bytes_gb ?? '—'} GB · {a.cargo.files?.toLocaleString() ?? '—'} files ·{' '}
                            {a.cargo.chunks ?? '—'} chunks
                          </div>
                          <div className={`ff-race-pullbar${a.pull?.pct == null ? ' indeterminate' : ''}`}>
                            <span
                              style={
                                a.pull?.pct != null ? { width: `${Math.min(100, a.pull.pct)}%` } : undefined
                              }
                            />
                          </div>
                          <div className="ff-race-pull-label" title={a.pull?.label}>
                            {a.pull?.done
                              ? `pulled ${a.pull.gb ?? a.cargo.bytes_gb} GB · ${(a.pull.files ?? a.cargo.files)?.toLocaleString()} files in ${fmtDur(a.pull.seconds)}`
                              : a.pull?.chunk != null
                                ? `chunk ${a.pull.chunk}/${a.pull.chunks} · ${a.pull.chunk_mb} MB · ${a.pull.mbps} MB/s`
                                : 'waiting for the box to report transfer progress…'}
                            {a.pull?.pct != null && !a.pull?.done ? ` · ${Math.round(a.pull.pct)}%` : ''}
                          </div>
                          {a.pull?.shards?.length ? (
                            <div className="ff-race-transfer-shards" title={a.pull.shards.join('\n')}>
                              {a.pull.shards.join(' · ')}
                            </div>
                          ) : null}
                        </div>
                      ) : null}
                      {a.fitout?.avg_s != null ? (
                        <div className="ff-race-fitout-cmp" title="environment sync time against this size's past runs">
                          <span>
                            {a.fitout.synced_s != null
                              ? `fitout ${fmtDur(a.fitout.synced_s)}`
                              : `fitout ${fmtDur(a.fitout.elapsed_s)} so far`}
                            {' · '}70m avg {fmtDur(a.fitout.avg_s)} (n={a.fitout.n ?? 0})
                          </span>
                          <span className="ff-race-fitout-cmpbar">
                            <span
                              style={{
                                width: `${Math.min(
                                  100,
                                  (100 * (a.fitout.synced_s ?? a.fitout.elapsed_s ?? 0)) /
                                    Math.max(1, a.fitout.avg_s)
                                )}%`,
                              }}
                            />
                          </span>
                        </div>
                      ) : null}
                      {isSearching && a.search ? (
                        <div className="ff-race-search" aria-label="searching for a Vast box">
                          <div className="ff-race-search-head">Searching for a box</div>
                          <div className="ff-race-search-row">
                            <span>GPU</span>
                            <b>
                              {a.search.gpu} ×{a.search.cards}
                            </b>
                          </div>
                          <div className="ff-race-search-row">
                            <span>Ceiling</span>
                            <b>{a.search.ceiling_dph != null ? `$${a.search.ceiling_dph.toFixed(2)}/h` : '—'}</b>
                          </div>
                          <div className="ff-race-search-row">
                            <span>Host</span>
                            <b>
                              {a.search.verified ? 'verified' : 'any host'} · rel ≥ {a.search.min_reliability ?? '—'} ·{' '}
                              {a.search.min_inet_down_mbps ?? '—'}/{a.search.min_inet_up_mbps ?? '—'} Mbps · CUDA ≥{' '}
                              {a.search.min_cuda ?? '—'} · disk ≥ {a.search.disk_gb ?? '—'} GB
                            </b>
                          </div>
                          <div className="ff-race-search-row">
                            <span>Market</span>
                            <b>
                              {a.search.offers ?? 0} offer{(a.search.offers ?? 0) === 1 ? '' : 's'} seen
                              {a.search.offer_dph_min != null
                                ? ` · $${a.search.offer_dph_min.toFixed(2)}–$${(a.search.offer_dph_max ?? a.search.offer_dph_min).toFixed(2)}/h`
                                : ''}
                            </b>
                          </div>
                          <div className="ff-race-search-row">
                            <span>Excluded</span>
                            <b>{a.search.excluded ?? 0} boxes (168 h failure blacklist)</b>
                          </div>
                        </div>
                      ) : null}
                    </div>
                  ) : (
                    /* The tightened 35/25/25/15 scorecard: 4 slots, the canonical evaluators' clean signals */
                    <div className="ff-race-scorecard" aria-label="hull screen scorecard">
                      <span className={`ff-sc-slot${a.bpb_separated ? ' sep' : ''}`}>
                        <em>
                          1. Language · AU <b>35%</b>
                        </em>
                        <strong>{a.bpb != null ? a.bpb.toFixed(4) : '—'}</strong> BPB
                        <small title="70% hole-cards-unseen + 30% hole-cards-au, >2× SEED_FLOOR to separate">
                          {a.bpb_unseen != null && a.bpb_au != null
                            ? `${a.bpb_unseen.toFixed(3)} / ${a.bpb_au.toFixed(3)}`
                            : 'unseen / au'}
                        </small>
                        {sc?.language_au != null ? <i>{sc.language_au}</i> : null}
                      </span>
                      <span className="ff-sc-slot">
                        <em>
                          2. Task · Code <b>25%</b>
                        </em>
                        <strong>{a.task_bpb != null ? a.task_bpb.toFixed(3) : '—'}</strong> BPB
                        <small>{a.arc_acc != null ? `ARC ${(a.arc_acc * 100).toFixed(0)}%` : 'ARC —'}</small>
                        {sc?.task_code != null ? <i>{sc.task_code}</i> : null}
                      </span>
                      <span className="ff-sc-slot">
                        <em>
                          3. Recall · Extrap <b>25%</b>
                        </em>
                        <strong>{a.niah_gain != null ? a.niah_gain.toFixed(3) : '—'}</strong> gain
                        <small>
                          {a.niah_extrap_gain != null ? `ext ${a.niah_extrap_gain.toFixed(3)}` : 'ext —'}
                          {a.niah_extrap_4k_gain != null || a.niah_extrap_8k_gain != null
                            ? ` (4k ${a.niah_extrap_4k_gain != null ? a.niah_extrap_4k_gain.toFixed(2) : '—'} / 8k ${
                                a.niah_extrap_8k_gain != null ? a.niah_extrap_8k_gain.toFixed(2) : '—'
                              })`
                            : ''}
                          {' · '}
                          {a.copy_gain_bpb != null ? `copy ${a.copy_gain_bpb.toFixed(2)}` : 'copy —'}
                        </small>
                        {sc?.recall_extrap != null ? <i>{sc.recall_extrap}</i> : null}
                      </span>
                      <span className="ff-sc-slot">
                        <em>
                          4. Speed · State <b>15%</b>
                        </em>
                        <strong>
                          {a.norm_tok_s != null
                            ? `${fmtTok(a.norm_tok_s)}/s`
                            : a.tokens_per_s != null
                              ? `${fmtTok(a.tokens_per_s)}/s`
                              : '—'}
                        </strong>
                        <small>
                          {a.kv_state_8k_mb != null ? `${a.kv_state_8k_mb}MB KV` : 'KV —'}
                          {a.bench_decode_tok_s != null ? ` · dec ${fmtTok(a.bench_decode_tok_s)}/s` : ''}
                        </small>
                        {sc?.speed_state != null ? <i className={sc.rlvr_kv_ok === false ? ' gated' : ''}>{sc.speed_state}</i> : null}
                      </span>
                    </div>
                  )}

                  {a.error?.status || a.error?.reason ? (
                    <div className="ff-race-error" role="alert">
                      <div className="ff-race-error-head">
                        <strong>
                          {a.error?.retrying ? 'previous attempt: ' : ''}
                          {a.error?.status || 'failed'}
                        </strong>
                        {a.error?.retrying ? (
                          <span className="ff-race-error-retry">retrying · attempt {a.error?.attempt ?? 2}</span>
                        ) : null}
                      </div>
                      {a.error?.reason ? (
                        <div className="ff-race-error-reason" title={a.error.reason}>
                          {a.error.reason}
                        </div>
                      ) : null}
                      <div className="ff-race-error-meta">
                        {a.error?.instance ? `instance ${a.error.instance}` : ''}
                        {a.error?.cost != null ? ` · $${a.error.cost.toFixed(2)} spent` : ''}
                      </div>
                    </div>
                  ) : null}

                  <div className="ff-race-total">
                    <span>
                      <em>Scorecard</em> <strong>{sc?.total != null ? sc.total : '—'}</strong>
                    </span>
                    <span>
                      <em>$ / 80B</em> {a.proj_80b_usd != null ? `$${a.proj_80b_usd}` : '—'}
                    </span>
                    <span>
                      <em>Progress</em> {a.progress_pct.toFixed(1)}%
                    </span>
                    <span>
                      <em>Spend</em> ${a.spent_usd.toFixed(2)}
                    </span>
                    <span>
                      <em>ETA</em>{' '}
                      {a.eta_minutes != null
                        ? `${Math.floor(a.eta_minutes / 60)}h ${String(Math.round(a.eta_minutes % 60)).padStart(2, '0')}m`
                        : '—'}
                    </span>
                    <span>
                      <em>Projected</em> {a.projected_cost_usd != null ? `$${a.projected_cost_usd.toFixed(2)}` : '—'}
                    </span>
                    <span>
                      <em>{a.stage_label ?? 'Stage'}</em>{' '}
                      <StageTimer
                        start={curStageKey ? (a.stages?.[curStageKey]?.start ?? null) : null}
                        fixed={curStageKey ? (a.stages?.[curStageKey]?.elapsed_s ?? null) : null}
                      />
                    </span>
                  </div>
                  <div
                    className="ff-race-costbar"
                    title={`spent $${a.spent_usd.toFixed(2)} of the arm's $${(a.quote_usd ?? 1.4).toFixed(2)} quote`}
                  >
                    <span
                      className={a.quote_usd != null && a.spent_usd > a.quote_usd ? 'over' : ''}
                      style={{ width: `${Math.min(100, (a.spent_usd / Math.max(0.01, a.quote_usd ?? 1.4)) * 100)}%` }}
                    />
                  </div>

                  {a.last_line ? (
                    <div className="ff-race-log" title={a.last_line}>
                      {a.last_line}
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>
        </div>
      ) : null}
    </div>
  );
}
