// The Teacher Studio (3 December): the yard's teach block.
//
// The Intermediate Factory chooses among vetted options; the yard may also set the teacher's system prompt, its
// temperature and length, the grader's pass mark, the share of decline and comply twins, a teacher out of band, a
// logit-bridge teacher and the provider. The block is the spec's own `teach` field, so the yard's preflight judges it
// like any other field; previews and launches go to the same queue as the Intermediate page, and nothing is hired here.

import { useCallback, useMemo, useState } from 'react';
import { TeachingJobs, useTeachingJobs, useTeachingOptions } from './IntermediateFactory';
import { Select } from '../ui/select';
import { Tip } from '../ui/tooltip';

export type TeachValue = Record<string, unknown> | null;

const CHECKS = ['json_schema_ast', 'python_exec', 'v8_sandbox', 'if_constraints', 'epistemic_restraint', 'heldout_leak'];
const PROVIDERS: readonly { id: string; label: string }[] = [
  { id: 'auto', label: 'auto (by residency)' },
  { id: 'vast', label: 'Vast.ai' },
  { id: 'au-dc', label: 'Australian sovereign' },
  { id: 'azure-au', label: 'Azure australiaeast' },
];

interface Props {
  /** The student's size as the ladder names it, such as 70m. */
  size: string;
  /** The yard's spec: its shelves and tests decide the licence and the held-out scan. */
  spec: Record<string, unknown>;
  value: TeachValue;
  onChange: (next: TeachValue) => void;
}

function num(v: string): number | undefined {
  const n = Number(v);
  return v.trim() === '' || !Number.isFinite(n) ? undefined : n;
}

export default function TeacherStudio({ size, spec, value, onChange }: Props) {
  const teach = value;
  const recipe = String(teach?.recipe ?? 'domain_qa_abstain');
  const posture = String(teach?.licence_posture ?? 'commercial_clean');
  const residency = String(teach?.residency ?? 'any');
  const options = useTeachingOptions({ size, recipe, licence_posture: posture, residency });
  const { jobs, login, reload, cancel } = useTeachingJobs();
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [maxCost, setMaxCost] = useState('');

  const set = useCallback(
    (key: string, v: unknown) => {
      if (!teach) return;
      const next = { ...teach };
      if (v === undefined || v === null || v === '') delete next[key];
      else next[key] = v;
      onChange(next);
    },
    [teach, onChange],
  );

  const enable = (on: boolean) => {
    if (!on) {
      onChange(null);
      return;
    }
    const first = options?.teachers?.[0];
    onChange({
      recipe,
      licence_posture: posture,
      seed_refs: [],
      teacher: first?.model.id ?? '',
      ...(first?.graders?.[0] ? { model_grader: first.graders[0] } : {}),
      target_tokens: options?.token_steps?.[0] ?? 5_000_000,
      residency: 'any',
    });
  };

  const seeds = useMemo(() => (Array.isArray(teach?.seed_refs) ? (teach.seed_refs as string[]) : []), [teach]);
  const sieve = Array.isArray(teach?.deterministic_graders)
    ? (teach.deterministic_graders as string[])
    : (options?.sieve_defaults?.[recipe] ?? []);
  const allTeachers = options?.teachers ?? [];
  const teacher = allTeachers.find((t) => t.model.id === teach?.teacher);
  const quote = teacher?.quotes?.[String(teach?.target_tokens ?? '')];

  const send = useCallback(
    async (mode: 'preview' | 'launch') => {
      if (!teach) return;
      setBusy(true);
      setSaid(null);
      try {
        const body: Record<string, unknown> = { size, spec, teach, mode: 'advanced' };
        if (mode === 'launch') body.max_cost_usd = Number(maxCost);
        const res = await fetch(`/api/factory/teaching/${mode}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        const data = (await res.json()) as { ok?: boolean; error?: string; errors?: string[]; job?: { job_id: string } };
        if (!data.ok) setSaid({ ok: false, text: (data.errors ?? [data.error ?? 'refused']).join(' · ') });
        else {
          setSaid({ ok: true, text: `${mode === 'preview' ? 'Preview' : 'Lessons'} queued (${data.job?.job_id.slice(-8)}).` });
          void reload();
        }
      } catch (err: unknown) {
        setSaid({ ok: false, text: String(err) });
      } finally {
        setBusy(false);
      }
    },
    [teach, size, spec, maxCost, reload],
  );

  return (
    <div className="ff-subblock ff-subblock-post">
      <div className="ff-subhead">
        <span className="smallcaps">Teacher Studio · lessons from an open teacher</span>
        <label className="ff-switch">
          <input type="checkbox" checked={teach !== null} onChange={(e) => enable(e.target.checked)} />
          <span>{teach ? 'Teach block on' : 'Off (no taught lessons)'}</span>
        </label>
      </div>

      {!teach ? (
        <p className="ff-muted-note">
          Off. Turn on to have an open model write lessons from seeds, checked by code and graded by a model of another
          family. On a Rocket RLVR fit-out, the same checks reward her.
        </p>
      ) : (
        <>
          {options?.error && <p className="ff-muted-note">{options.error}</p>}
          <div className="ff-numgrid">
            <label className="ff-field">
              <span className="ff-lbl">Recipe</span>
              <Select value={recipe} onChange={(e) => set('recipe', e.target.value)}>
                {(options?.recipes ?? [recipe]).map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </Select>
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Licence posture</span>
              <Select value={posture} onChange={(e) => set('licence_posture', e.target.value)}>
                {(options?.postures ?? []).map((p) => (
                  <option key={p.id} value={p.id} disabled={!p.allowed}>
                    {p.id}
                    {p.allowed ? '' : ' (ruled out by her shelves)'}
                  </option>
                ))}
              </Select>
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Teacher</span>
              <Select value={String(teach.teacher ?? '')} onChange={(e) => set('teacher', e.target.value)}>
                {allTeachers.map((t) => (
                  <option key={t.model.id} value={t.model.id}>
                    {t.model.id} · {t.fit}
                  </option>
                ))}
                {teach.allow_out_of_band === true && Boolean(teach.teacher) && !teacher && (
                  <option value={String(teach.teacher)}>{String(teach.teacher)} · out of band</option>
                )}
              </Select>
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Grader</span>
              <Select value={String(teach.model_grader ?? '')} onChange={(e) => set('model_grader', e.target.value)}>
                <option value="">none (code checks only)</option>
                {(teacher?.graders ?? []).map((g) => (
                  <option key={g} value={g}>
                    {g}
                  </option>
                ))}
              </Select>
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Target kept tokens</span>
              <input
                type="number"
                min={1}
                step={1_000_000}
                value={Number(teach.target_tokens ?? 5_000_000)}
                onChange={(e) => set('target_tokens', Math.max(1, Math.round(Number(e.target.value) || 1)))}
              />
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Residency</span>
              <Select value={residency} onChange={(e) => set('residency', e.target.value)}>
                <option value="any">any</option>
                <option value="au-only">au-only</option>
              </Select>
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Provider</span>
              <Select value={String(teach.provider ?? 'auto')} onChange={(e) => set('provider', e.target.value === 'auto' ? undefined : e.target.value)}>
                {PROVIDERS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </Select>
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Temperature</span>
              <input
                type="number"
                step={0.05}
                min={0.05}
                max={2}
                value={teach.temperature == null ? '' : Number(teach.temperature)}
                placeholder="teacher default"
                onChange={(e) => set('temperature', num(e.target.value))}
              />
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Max lesson tokens</span>
              <input
                type="number"
                min={1}
                value={teach.max_completion_tokens == null ? '' : Number(teach.max_completion_tokens)}
                placeholder={options?.band ? `band cap ${options.band.completion_cap}` : ''}
                onChange={(e) => set('max_completion_tokens', num(e.target.value))}
              />
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Grader pass mark (0–1)</span>
              <input
                type="number"
                step={0.05}
                min={0}
                max={1}
                value={teach.min_grader_score == null ? '' : Number(teach.min_grader_score)}
                placeholder="0.80"
                onChange={(e) => set('min_grader_score', num(e.target.value))}
              />
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Decline twins share</span>
              <input
                type="number"
                step={0.05}
                min={0}
                max={1}
                value={teach.abstain_twin_share == null ? '' : Number(teach.abstain_twin_share)}
                placeholder="recipe default"
                onChange={(e) => set('abstain_twin_share', num(e.target.value))}
              />
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Comply twins share</span>
              <input
                type="number"
                step={0.05}
                min={0}
                max={1}
                value={teach.benign_twin_share == null ? '' : Number(teach.benign_twin_share)}
                placeholder="recipe default"
                onChange={(e) => set('benign_twin_share', num(e.target.value))}
              />
            </label>
            <label className="ff-field">
              <span className="ff-lbl">Logit-bridge teacher</span>
              <input
                type="text"
                value={String(teach.logit_bridge_teacher ?? '')}
                placeholder="none"
                onChange={(e) => set('logit_bridge_teacher', e.target.value.trim())}
              />
            </label>
          </div>

          <label className="ff-switch" style={{ marginTop: 10 }}>
            <input
              type="checkbox"
              checked={teach.allow_out_of_band === true}
              onChange={(e) => set('allow_out_of_band', e.target.checked ? true : undefined)}
            />
            <span>Allow a teacher outside her band (named by id)</span>
          </label>

          <label className="ff-field" style={{ marginTop: 10 }}>
            <span className="ff-lbl">Teacher system prompt (instructions only; the teacher writes every lesson sentence)</span>
            <textarea
              rows={3}
              value={String(teach.custom_system_prompt ?? '')}
              onChange={(e) => set('custom_system_prompt', e.target.value)}
            />
          </label>

          <div className="ff-verifiers">
            <span className="ff-lbl">Code checks</span>
            <div className="ff-chips">
              {CHECKS.map((c) => {
                const on = sieve.includes(c);
                return (
                  <button
                    key={c}
                    type="button"
                    className={`ff-vchip${on ? ' active' : ''}`}
                    onClick={() => set('deterministic_graders', on ? sieve.filter((x) => x !== c) : [...sieve, c])}
                  >
                    {on ? '✓ ' : '+ '}
                    {c}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="ff-verifiers">
            <span className="ff-lbl">Seeds ({seeds.length})</span>
            <div className="ff-chips">
              {seeds.map((s) => (
                <Tip key={s} label="remove"><button
                  type="button"
                  className="ff-vchip active"
                  onClick={() => set('seed_refs', seeds.filter((x) => x !== s))}
                >
                  ✕ {s.replace(/^lists\//, '')}
                </button></Tip>
              ))}
              <Select
                value=""
                aria-label="Add a Library shelf as seeds"
                onChange={(e) => e.target.value && set('seed_refs', [...seeds, e.target.value])}
              >
                <option value="">+ a Library shelf…</option>
                {(options?.library_lists ?? [])
                  .filter((l) => !seeds.includes(l))
                  .map((l) => (
                    <option key={l} value={l}>
                      {l.replace(/^lists\//, '')}
                    </option>
                  ))}
              </Select>
            </div>
            <p className="ff-muted-note">Upload your own seeds on the Intermediate page; they appear here as seed:… refs.</p>
          </div>

          <p className="ff-muted-note">
            {options?.band
              ? `Band for ${options.student_params_m}M: ideal ${options.band.ideal_lo_b}–${options.band.ideal_hi_b}B, stretch to ${options.band.stretch_b}B. `
              : ''}
            {quote
              ? quote.usd != null
                ? `Quote: ${quote.hours?.toFixed(1)} h on ${quote.cards} card(s), $${quote.usd.toFixed(2)}.`
                : `Quote: ${quote.why_blank}.`
              : ''}
          </p>

          <div className="ff-chips" style={{ alignItems: 'center' }}>
            <button type="button" className="ff-vchip" disabled={busy || login || !seeds.length} onClick={() => void send('preview')}>
              Preview 20 lessons
            </button>
            <input
              type="text"
              inputMode="decimal"
              aria-label="Most the full job may cost, US dollars"
              placeholder="max US$"
              value={maxCost}
              style={{ width: 90 }}
              onChange={(e) => setMaxCost(e.target.value.replace(/[^0-9.]/g, ''))}
            />
            <button
              type="button"
              className="ff-vchip active"
              disabled={busy || login || !seeds.length || !(Number(maxCost) > 0)}
              onClick={() => void send('launch')}
            >
              Queue the lessons
            </button>
            {login && <span className="ff-muted-note">Log in to queue lessons.</span>}
          </div>
          {said && <p className="ff-muted-note" style={{ color: said.ok ? '#8fb573' : '#e2a08d' }}>{said.text}</p>}
          {jobs && jobs.length > 0 && (
            <div className="bench" style={{ padding: 0, maxWidth: 'none' }}>
              <TeachingJobs jobs={jobs} onCancel={(id) => void cancel(id)} />
            </div>
          )}
        </>
      )}
    </div>
  );
}
