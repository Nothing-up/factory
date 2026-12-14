import type { Dispatch, SetStateAction } from 'react';
import {
  FIELD_TIPS,
  type BaseId,
  type FitoutId,
  type ShipClassConfig,
  type ShipClassId,
} from '../../lib/factoryGlossary';
import { asObj } from '../../lib/factoryMath';
import type { Problem } from '../../lib/runSchema';
import { Tip, type PreflightResult } from './FactoryPrimitives';

export interface RegisterResult {
  registered: boolean;
  run_id?: string;
  name?: string;
  tagged_documents?: number;
  job?: { job_id?: string; position?: number; lane?: string; error?: string } | null;
  error?: string;
  login?: boolean;
}

export interface BlueprintSidebarProps {
  shipClass: ShipClassConfig;
  shipClassId: ShipClassId;
  spec: Record<string, unknown>;
  model: Record<string, unknown>;
  phases: Record<string, unknown>[] | null;
  vocabSize: number;
  found: Problem[];
  preflight: PreflightResult | null;
  clientRunId: string;
  clientMetrics: { total: number; fp8_coverage: number };
  charteredBaseBSpec: Record<string, unknown> | null;
  registering: boolean;
  registerResult: RegisterResult | null;
  setRegisterResult: (res: RegisterResult | null) => void;
  sailConfirmOpen: boolean;
  setSailConfirmOpen: Dispatch<SetStateAction<boolean>>;
  showJson: boolean;
  setShowJson: Dispatch<SetStateAction<boolean>>;
  note: string;
  text: string;
  onLoadCharteredBaseB: () => void;
  submitFactoryRegister: (sail: boolean) => Promise<void>;
  copy: () => void;
  save: () => void;
  openFile: (file: File) => Promise<void>;
  setBaseId?: (id: BaseId) => void;
  setFitoutId?: (id: FitoutId) => void;
}

export function BlueprintSidebar({
  shipClass,
  shipClassId,
  spec,
  model,
  phases,
  vocabSize,
  found,
  preflight,
  clientRunId,
  clientMetrics,
  charteredBaseBSpec,
  registering,
  registerResult,
  setRegisterResult,
  sailConfirmOpen,
  setSailConfirmOpen,
  showJson,
  setShowJson,
  note,
  text,
  onLoadCharteredBaseB,
  submitFactoryRegister,
  copy,
  save,
  openFile,
}: BlueprintSidebarProps) {
  return (
    <aside className="ff-doc bay" aria-label="Live preflight and ship JSON">
      <div className="ff-colhead">
        <span className="smallcaps">Ship Blueprint</span>
        <span
          className={`ff-verdict ${shipClass.gated ? 'bad' : found.length || (preflight && !preflight.valid) ? 'bad' : 'good'}`}
          role="status"
        >
          {shipClass.gated
            ? 'gated · 500m locked'
            : found.length
              ? `${found.length} schema issue${found.length === 1 ? '' : 's'}`
              : preflight && !preflight.valid
                ? 'preflight failed'
                : 'ready to sail'}
        </span>
      </div>

      {/* Live Preflight Metrics (instant client-side + upgraded by /api/factory/inspect when backend is running) */}
      <div className="ff-metrics">
        <Tip tip={FIELD_TIPS['preflight.params']} align="right">
          <div className="ff-metric">
            <span className="ff-metric-lbl">Parameters</span>
            <strong>{`${((preflight?.params?.total ?? clientMetrics.total) / 1e6).toFixed(1)}M`}</strong>
          </div>
        </Tip>
        <Tip tip={FIELD_TIPS['model.context']} align="right">
          <div className="ff-metric">
            <span className="ff-metric-lbl">Context</span>
            <strong>
              {phases && phases.length > 1
                ? `${Math.round(Number(phases[0].context ?? model.context ?? 2048) / 1024)}k → ${Math.round(Number(phases[phases.length - 1].context ?? 8192) / 1024)}k`
                : Number(model.context ?? 4096).toLocaleString()}
            </strong>
          </div>
        </Tip>
        <Tip tip={FIELD_TIPS['preflight.fp8']} align="right">
          <div className="ff-metric">
            <span className="ff-metric-lbl">FP8 Coverage</span>
            <strong
              className={
                (preflight?.params?.fp8_coverage ?? clientMetrics.fp8_coverage) >= 0.95 ? 'good' : ''
              }
            >
              {`${Math.round((preflight?.params?.fp8_coverage ?? clientMetrics.fp8_coverage) * 100)}%`}
            </strong>
          </div>
        </Tip>
        <Tip tip={FIELD_TIPS['preflight.run_id']} align="right">
          <div className="ff-metric">
            <span className="ff-metric-lbl">Run ID</span>
            <code>{(preflight?.run_id ?? clientRunId).slice(0, 10) || '…'}</code>
          </div>
        </Tip>
      </div>

      <div className="ff-actions">
        {charteredBaseBSpec && shipClassId === 'edith-70m' && String(spec.name ?? '') !== '70m@c30' ? (
          <button type="button" className="ff-btn" onClick={onLoadCharteredBaseB}>
            Load Chartered 70m@c30
          </button>
        ) : null}
        <button
          type="button"
          className="ff-btn"
          disabled={registering || Boolean(shipClass.gated) || found.length > 0 || (preflight != null && !preflight.valid)}
          onClick={() => void submitFactoryRegister(false)}
        >
          {registering ? 'Saving…' : 'Register Spec'}
        </button>
        <button
          type="button"
          className="ff-btn ff-btn-launch"
          disabled={registering || Boolean(shipClass.gated) || found.length > 0 || (preflight != null && !preflight.valid)}
          onClick={() => {
            setRegisterResult(null);
            setSailConfirmOpen((open) => !open);
          }}
        >
          Register &amp; Sail…
        </button>
      </div>

      {sailConfirmOpen ? (
        <div className="ff-screen-confirm" role="alertdialog" aria-label="Confirm voyage launch">
          <div className="ff-screen-confirm-body">
            <strong>
              Queue {String(spec.name ?? 'voyage')} ({(preflight?.run_id ?? clientRunId).slice(0, 12) || '…'}) to sail?
            </strong>
            <p>
              Hardware: <strong>{Number(spec.cards ?? 1)}× {String(spec.gpu ?? 'Mac')}</strong> · Licence:{' '}
              <strong>{String(asObj(spec.data).licence ?? 'research')}</strong> · Vocab:{' '}
              <strong>{vocabSize.toLocaleString()}</strong> ({String(asObj(spec.tokeniser).kind ?? 'spm-bpe')}).
              Enqueues on the <code>{spec.gpu || model.backend === 'torch' ? 'vast' : 'mac'}</code> lane under your
              signed-in account.
            </p>
          </div>
          <div className="ff-screen-confirm-actions">
            <button
              type="button"
              className="ff-btn ff-btn-launch"
              disabled={registering}
              onClick={() => void submitFactoryRegister(true)}
            >
              {registering ? 'Queueing…' : 'Confirm & Queue to Sail'}
            </button>
            <button
              type="button"
              className="ff-btn quiet"
              disabled={registering}
              onClick={() => setSailConfirmOpen(false)}
            >
              Cancel
            </button>
          </div>
        </div>
      ) : null}

      {registerResult ? (
        <p className={`ff-note${registerResult.registered ? '' : ' ff-screen-err'}`} role="status">
          {registerResult.registered ? (
            <>
              Registered <code>{registerResult.name}</code> (<code>{(registerResult.run_id || '').slice(0, 12)}</code>)
              {typeof registerResult.tagged_documents === 'number' && registerResult.tagged_documents > 0
                ? ` · ${registerResult.tagged_documents.toLocaleString()} docs tagged`
                : ''}
              {registerResult.job && !registerResult.job.error
                ? ` · queued on ${registerResult.job.lane || 'vast'} (#${registerResult.job.position ?? 0})`
                : registerResult.job?.error
                  ? ` · ${registerResult.job.error}`
                  : ''}
            </>
          ) : (
            <>
              {registerResult.error}
              {registerResult.login ? (
                <>
                  {' '}
                  <a href="/login">Log in →</a>
                </>
              ) : null}
            </>
          )}
        </p>
      ) : null}

      <div className="ff-actions">
        <button type="button" className="ff-btn" onClick={copy}>
          Copy JSON
        </button>
        <button type="button" className="ff-btn" onClick={save}>
          Save .json
        </button>
        <label className="ff-btn ff-filebtn quiet">
          Open…
          <input
            type="file"
            accept=".json,.yaml,.yml,application/json"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void openFile(f);
              e.target.value = '';
            }}
          />
        </label>
        <button type="button" className="ff-btn quiet" onClick={() => setShowJson((s) => !s)}>
          {showJson ? 'Hide JSON' : 'Show JSON'}
        </button>
      </div>

      {note ? (
        <p className="ff-note" role="status">
          {note}
        </p>
      ) : null}

      {found.length ? (
        <ul className="ff-problems">
          {found.map((p, i) => (
            <li key={i}>
              <code>{p.path || 'spec'}</code> {p.message}
            </li>
          ))}
        </ul>
      ) : null}

      {preflight && !preflight.valid && preflight.errors.length ? (
        <ul className="ff-problems">
          {preflight.errors.map((err, i) => (
            <li key={i}>{err}</li>
          ))}
        </ul>
      ) : null}

      {showJson ? (
        <pre className="ff-json" tabIndex={0} aria-label="Ship spec JSON">
          {text}
        </pre>
      ) : null}
    </aside>
  );
}
