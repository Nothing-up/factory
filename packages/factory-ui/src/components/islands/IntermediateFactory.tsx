// The Intermediate Factory (/ends-of-invention/factory/intermediate).
//
// Shares the exact guided Bench flow with `/ends-of-invention/factory/begin`, adding vetted tokeniser selection
// and live performance-difference statistics (compression, total weights & embedding share, effective 8k context span,
// GPU step speed vs net KB/s text throughput, decode words/sec, and training quote delta).
//
// Also exports the shared `TeachingJobs`, `useTeachingJobs`, and `useTeachingOptions` helpers consumed by the
// Advanced Factory's `TeacherStudio`.

import { useCallback, useEffect, useState } from 'react';
import BeginnerBench from './BeginnerBench';
import '../../styles/bench.css';

interface TeachingModel {
  id: string;
  title: string;
  family: string;
  hf_repo: string;
  total_params_b: number;
  active_params_b: number | null;
  effective_band_b: number;
  min_vram_gb: number;
  licence_spdx: string;
  licence_posture: string;
}

interface Quote {
  cards: number;
  hours: number | null;
  usd: number | null;
  why_blank: string | null;
  written_tokens: number;
  accepted_tokens: number;
}

interface TeacherRow {
  model: TeachingModel;
  fit: 'ideal' | 'stretch';
  rank_score: number | null;
  usd_per_1m_accepted: number | null;
  unmeasured: string[];
  graders: string[];
  quotes: Record<string, Quote>;
}

interface Posture {
  id: string;
  plain: string;
  allowed: boolean;
  why_not: string[];
}

export interface TeachingOptions {
  error?: string;
  student_params_m?: number;
  band?: { ideal_lo_b: number; ideal_hi_b: number; stretch_b: number; completion_cap: number };
  recipes?: string[];
  postures?: Posture[];
  teachers?: TeacherRow[];
  sieve_defaults?: Record<string, string[]>;
  token_steps?: number[];
  providers?: { id: string; title: string; ready: boolean; sovereign: boolean }[];
  provider?: string | null;
  provider_error?: string | null;
  preview_max_cost_usd?: number;
  rights?: { id: string; posture: string }[];
  upload_formats?: string[];
  max_upload_chars?: number;
  library_lists?: string[];
  ingredients?: { kind: string; name: string; posture: string | null; rights: string | null }[];
}

interface SeedPack {
  pack_id: string;
  name: string;
  rights: string;
  rows: number;
  chars: number;
  ref?: string;
}

export interface TeachingJob {
  job_id: string;
  mode: 'preview' | 'full';
  tier: string;
  status: string;
  teacher_id: string;
  grader_id: string | null;
  provider: string;
  effective_licence: string;
  list_path: string | null;
  max_cost_usd: number;
  spent_usd: number;
  stats: Record<string, unknown>;
  preview_samples: unknown[];
  error: string | null;
  created_at: string;
}

interface JobsReply {
  jobs?: TeachingJob[];
  packs?: SeedPack[];
  username?: string;
  error?: string;
  login?: boolean;
}

async function postJson<T>(url: string, body: unknown): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return (await res.json()) as T;
}

/** The founder's own teaching jobs, with cancel. Used by the yard's Teacher Studio. */
export function TeachingJobs({ jobs, onCancel }: { jobs: TeachingJob[]; onCancel: (id: string) => void }) {
  if (!jobs.length) return null;
  return (
    <section className="bench-ships">
      <h2>Your lessons</h2>
      <p className="said">
        Only you can see this list. A queued job is dispatched by the coordinator; nothing is hired here. A finished
        job's lessons are filed in the Library as a list of their own.
      </p>
      <ul>
        {jobs.map((job) => {
          const stats = job.stats as { stage?: string; counts?: { accepted?: number; written?: number } };
          const counts = stats.counts ?? {};
          const samples = (job.preview_samples ?? []).slice(0, 3) as {
            kind?: string;
            written?: unknown;
            grade?: number | null;
          }[];
          return (
            <li key={job.job_id}>
              <b>
                {job.mode === 'preview' ? 'Preview' : 'Lessons'} · {job.teacher_id}
                {job.grader_id ? ` → ${job.grader_id}` : ''}
              </b>
              <span>
                {job.status}
                {stats.stage ? ` (${stats.stage})` : ''} · {job.provider} · ${job.spent_usd.toFixed(2)} of $
                {job.max_cost_usd.toFixed(2)}
                {counts.accepted != null ? ` · kept ${counts.accepted} of ${counts.written ?? '?'}` : ''}
                {job.list_path ? ` · filed as ${job.list_path}` : ''}
                {job.error ? ` · ${job.error}` : ''}
              </span>
              {job.status === 'queued' ? (
                <button type="button" onClick={() => onCancel(job.job_id)} aria-label={`Cancel job ${job.job_id}`}>
                  Cancel
                </button>
              ) : (
                <span />
              )}
              {samples.length > 0 && (
                <details className="bench-samples">
                  <summary>{job.preview_samples.length} sample lessons</summary>
                  {samples.map((x, i) => (
                    <pre key={i}>
                      {x.kind ?? 'lesson'}
                      {x.grade != null ? ` · graded ${x.grade.toFixed(2)}` : ''}
                      {'\n'}
                      {(typeof x.written === 'string' ? x.written : JSON.stringify(x.written, null, 1)).slice(0, 1200)}
                    </pre>
                  ))}
                </details>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

/** The founder's jobs and seed packs, reloaded on demand. A visitor (no login) gets nulls, not an error. */
export function useTeachingJobs() {
  const [jobs, setJobs] = useState<TeachingJob[] | null>(null);
  const [packs, setPacks] = useState<SeedPack[] | null>(null);
  const [login, setLogin] = useState(false);
  const reload = useCallback(async () => {
    try {
      const res = await fetch('/api/factory/teaching/jobs');
      const data = (await res.json()) as JobsReply;
      setLogin(Boolean(data.login));
      setJobs(data.login ? null : (data.jobs ?? []));
      setPacks(data.login ? null : (data.packs ?? []));
    } catch {
      setJobs(null);
      setPacks(null);
    }
  }, []);
  useEffect(() => {
    void reload();
  }, [reload]);
  const cancel = useCallback(
    async (jobId: string) => {
      await postJson('/api/factory/teaching/jobs/cancel', { job_id: jobId });
      void reload();
    },
    [reload],
  );
  return { jobs, packs, login, reload, cancel };
}

/** The band, the teachers and the licences for a student, refetched as her choices move. */
export function useTeachingOptions(query: Record<string, string | undefined>) {
  const [options, setOptions] = useState<TeachingOptions | null>(null);
  const key = new URLSearchParams(
    Object.entries(query).filter((kv): kv is [string, string] => Boolean(kv[1])),
  ).toString();
  useEffect(() => {
    if (!key) return;
    let live = true;
    fetch(`/api/factory/teaching/options?${key}`)
      .then((r) =>
        r.ok
          ? (r.json() as Promise<TeachingOptions>)
          : { error: `the teaching options are not answering (HTTP ${r.status}); the API may need a restart` },
      )
      .then((data) => {
        if (live) setOptions(data);
      })
      .catch((err: unknown) => {
        if (live) setOptions({ error: String(err) });
      });
    return () => {
      live = false;
    };
  }, [key]);
  return options;
}

export default function IntermediateFactory() {
  return <BeginnerBench mode="intermediate" />;
}
