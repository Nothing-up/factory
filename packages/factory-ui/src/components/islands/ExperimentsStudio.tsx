// Experiments Studio: goal-first bake-offs. Since 18 December 2026 it is embedded under "Screen first" (ScreenFirst.tsx)
// Cloud-GPU-only, goal-first controlled bake-offs (2–4 customisable arms under a hard USD cap)
// so builders can prove what improves speed, English, tool-calling, reasoning, or cost-per-quality
// before committing to a full pretrain or fine-tune.

import { useCallback, useEffect, useMemo, useState } from 'react';
import { writeFactoryDraft } from '../../lib/factoryDraft';
import '../../styles/bench.css';
import { Select } from '../ui/select';
import { Tip } from '../ui/tooltip';

import {
  CLOUD_CLASSES,
  GOALS,
  MIXER_OPTIONS,
  FFN_OPTIONS,
  TOKENISER_OPTIONS,
  DIET_OPTIONS,
  POST_TRAIN_METHODS,
  defaultArmsFor,
  flagship100mPreflightArms,
  armSummary,
  type GoalId,
  type CloudClassId,
  type CloudClassInfo,
  type GoalConfig,
  type CustomArm,
} from '../../lib/experimentsModel';

type LiveQueueJob = {
  job_id: string;
  position: number;
  text: string;
  kind?: string;
  payload?: string | null;
  lane: string;
  ship?: string | null;
  added_at?: string | null;
  spec_id?: string | null;
  visibility?: string;
};

type LiveAtSeaJob = {
  id: number;
  text: string;
  lane: string;
  seat?: number;
  kind?: string;
  name?: string | null;
  run_id?: string | null;
  started?: string | null;
  ship?: string | null;
  phase?: string | null;
  phase_detail?: string | null;
  instance_id?: number | null;
  gpu_name?: string | null;
  dph?: number | null;
  phase_updated_at?: string | null;
  run_status?: string | null;
  tokens_seen?: number | null;
  wall_minutes?: number | null;
  hardware?: string | null;
};

type LiveHistoryRow = {
  id: number;
  text: string;
  lane?: string | null;
  started?: string | null;
  status?: string | null;
  run?: string | null;
  ship?: string | null;
  error_tail?: string | null;
};

type CoordinatorLaneState = {
  lane: string;
  kind: string;
  enabled: boolean;
  paused?: boolean;
  note?: string;
  breaker_state?: {
    box_failures?: number;
    slow_failures?: number;
    paused_reason?: string | null;
  };
  seats: number;
  line: string | null;
  since: string | null;
  updated_at: string | null;
};

type CoordinatorState = {
  active: boolean;
  last_heartbeat: string | null;
  age_s: number | null;
  stale_after_s?: number;
  lanes?: CoordinatorLaneState[];
};

type LiveJobsPayload = {
  jobs?: LiveQueueJob[];
  at_sea?: LiveAtSeaJob[];
  recent?: LiveHistoryRow[];
  queue?: { queued?: number; at_sea?: number };
  coordinator?: CoordinatorState;
  username?: string;
  is_operator?: boolean;
  login?: boolean;
  error?: string;
};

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

function isHistoryFailure(h: LiveHistoryRow): boolean {
  if (h.error_tail) return true;
  const st = (h.status || '').trim().toLowerCase();
  if (!st || st === '0' || st === 'home' || st === 'done' || st === 'already-finished' || st === 'released') {
    return false;
  }
  return true;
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

interface ExperimentsStudioProps {
  /** The goals this screen offers (18 December 2026): Train from scratch embeds the four pre-training screens and
   *  Fine-tune the post-training bake-off, each under "Screen first". Omitted, all five (the desktop app's old tab). */
  goals?: readonly GoalId[];
  /** Embedded in another studio: drop the page header, since the host page already says where you are. */
  embedded?: boolean;
}

export default function ExperimentsStudio({ goals, embedded = false }: ExperimentsStudioProps = {}) {
  const offered = useMemo(
    () => (goals && goals.length ? GOALS.filter((g) => goals.includes(g.id)) : GOALS),
    [goals],
  );
  const [goalId, setGoalId] = useState<GoalId>(() => offered[0]?.id ?? 'hull');
  const [cloudClassId, setCloudClassId] = useState<CloudClassId>('flagship-100m');
  const [tokensPerArm, setTokensPerArm] = useState<'500M' | '1B' | '2B' | '5B'>('2B');
  const [hardCapUsd, setHardCapUsd] = useState<number>(5);
  const [seed, setSeed] = useState<number>(42);
  const [arms, setArms] = useState<CustomArm[]>(() => defaultArmsFor(offered[0]?.id ?? 'hull'));

  const [confirmOpen, setConfirmOpen] = useState(false);
  const [launching, setLaunching] = useState(false);
  const [notice, setNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [launchedScreen, setLaunchedScreen] = useState<{
    screen_id: string;
    ship: string;
    hard_cap_usd: number;
    arms: Array<{ hull_id: string; label: string; run_id: string; queue_line: string; target_tokens?: number }>;
  } | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);

  // Live S2 queue + running jobs + coordinator heartbeat
  const [liveJobs, setLiveJobs] = useState<LiveQueueJob[]>([]);
  const [liveAtSea, setLiveAtSea] = useState<LiveAtSeaJob[]>([]);
  const [liveRecent, setLiveRecent] = useState<LiveHistoryRow[]>([]);
  const [liveCoordinator, setLiveCoordinator] = useState<CoordinatorState | null>(null);
  const [liveQueueTotals, setLiveQueueTotals] = useState<{ queued: number; at_sea: number } | null>(null);
  const [liveSignedIn, setLiveSignedIn] = useState<boolean | null>(null);
  const [liveIsOperator, setLiveIsOperator] = useState<boolean>(false);
  const [queueLoading, setQueueLoading] = useState(false);
  const [cancellingId, setCancellingId] = useState<string | null>(null);
  const [reopeningLane, setReopeningLane] = useState<string | null>(null);
  const [retryingHistId, setRetryingHistId] = useState<number | null>(null);
  const [showRecent, setShowRecent] = useState(false);

  const loadLiveQueue = useCallback(async (showSpinner = false) => {
    if (showSpinner) setQueueLoading(true);
    try {
      const res = await fetch('/api/factory/jobs', { credentials: 'same-origin', cache: 'no-store' });
      if (!res.ok) {
        if (res.status === 401 || res.status === 403) setLiveSignedIn(false);
        return;
      }
      const data = (await res.json()) as LiveJobsPayload;
      if (data.login) {
        setLiveSignedIn(false);
        return;
      }
      setLiveSignedIn(true);
      setLiveIsOperator(Boolean(data.is_operator));
      setLiveJobs(data.jobs ?? []);
      setLiveAtSea(data.at_sea ?? []);
      setLiveRecent(data.recent ?? []);
      setLiveCoordinator(data.coordinator ?? null);
      setLiveQueueTotals({
        queued: data.queue?.queued ?? (data.jobs?.length ?? 0),
        at_sea: data.queue?.at_sea ?? (data.at_sea?.length ?? 0),
      });
    } catch {
      // backend offline / static preview
    } finally {
      if (showSpinner) setQueueLoading(false);
    }
  }, []);

  const reopenLane = useCallback(
    async (laneName: string) => {
      setReopeningLane(laneName);
      try {
        const res = await fetch(`/api/factory/lanes/${encodeURIComponent(laneName)}/open`, {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ why: 're-opened via Experiments Studio' }),
        });
        const data = (await res.json().catch(() => ({}))) as { opened?: boolean; error?: string };
        if (!res.ok || !data.opened) {
          setNotice({ ok: false, text: data.error || `Could not re-open ${laneName} lane.` });
        } else {
          setNotice({ ok: true, text: `Re-opened ${laneName} lane and reset breaker failure count.` });
          await loadLiveQueue(false);
        }
      } catch {
        setNotice({ ok: false, text: `Could not reach backend to re-open ${laneName} lane.` });
      } finally {
        setReopeningLane(null);
      }
    },
    [loadLiveQueue],
  );

  const retryHistoryJob = useCallback(
    async (row: LiveHistoryRow) => {
      setRetryingHistId(row.id);
      try {
        const res = await fetch('/api/factory/jobs/retry', {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            run_id: row.run || undefined,
            text: row.text,
            lane: row.lane || undefined,
          }),
        });
        const data = (await res.json().catch(() => ({}))) as {
          retried?: boolean;
          already_queued?: boolean;
          already_at_sea?: boolean;
          error?: string;
        };
        if (!res.ok || (!data.retried && !data.already_queued && !data.already_at_sea)) {
          setNotice({ ok: false, text: data.error || `Could not retry ${row.text}.` });
        } else if (data.already_queued || data.already_at_sea) {
          setNotice({ ok: true, text: `${row.text} is already ${data.already_at_sea ? 'running' : 'queued'}.` });
          await loadLiveQueue(false);
        } else {
          setNotice({ ok: true, text: `Re-queued ${row.text} onto ${row.lane || 'vast'}.` });
          await loadLiveQueue(false);
        }
      } catch {
        setNotice({ ok: false, text: 'Could not reach backend to retry job.' });
      } finally {
        setRetryingHistId(null);
      }
    },
    [loadLiveQueue],
  );

  useEffect(() => {
    void loadLiveQueue(true);
    const id = window.setInterval(() => {
      void loadLiveQueue(false);
    }, 10000);
    return () => window.clearInterval(id);
  }, [loadLiveQueue]);

  const cancelQueuedJob = useCallback(
    async (jobId: string) => {
      setCancellingId(jobId);
      try {
        const res = await fetch('/api/factory/jobs/cancel', {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ job_id: jobId }),
        });
        const data = (await res.json().catch(() => ({}))) as { cancelled?: boolean; error?: string };
        if (!res.ok || !data.cancelled) {
          setNotice({ ok: false, text: data.error || `Could not cancel job ${jobId}.` });
        } else {
          setNotice({ ok: true, text: `Cancelled queued job ${jobId.slice(0, 10)}.` });
          await loadLiveQueue(false);
        }
      } catch {
        setNotice({ ok: false, text: 'Could not reach backend to cancel job.' });
      } finally {
        setCancellingId(null);
      }
    },
    [loadLiveQueue],
  );

  const activeGoal = useMemo(() => offered.find((g) => g.id === goalId) ?? offered[0], [goalId, offered]);
  const offersHull = offered.some((g) => g.id === 'hull');
  const cloudClass = useMemo(
    () => CLOUD_CLASSES.find((c) => c.id === cloudClassId) ?? CLOUD_CLASSES[0],
    [cloudClassId],
  );

  const load100mMcpPreflight = () => {
    setGoalId('hull');
    setCloudClassId('flagship-100m');
    setTokensPerArm('2B');
    setHardCapUsd(15);
    setArms(flagship100mPreflightArms());
    setNotice({
      ok: true,
      text: 'Loaded 100M MCP Pre-Flight: Option C (4:1 GDN + NoPE, 25L) vs Safer Hybrid (3:1 GDN + NoPE, 24L) vs Pure GQA Control (25L) @ 2B tok/arm (~$6.60 est., $15 hard cap).',
    });
    setConfirmOpen(false);
  };

  const selectGoal = (next: GoalId) => {
    setGoalId(next);
    setArms(defaultArmsFor(next));
    setNotice(null);
    setConfirmOpen(false);
  };

  const tokenScale = goalId === 'post-train'
    ? 0.55
    : tokensPerArm === '500M' ? 0.35 : tokensPerArm === '1B' ? 0.6 : tokensPerArm === '2B' ? 1.0 : 2.3;

  const perArmUsd = useMemo(
    () => Number((cloudClass.usdPerArmBase * tokenScale).toFixed(2)),
    [cloudClass.usdPerArmBase, tokenScale],
  );

  const estTotalUsd = useMemo(
    () => Number((perArmUsd * arms.length).toFixed(2)),
    [perArmUsd, arms.length],
  );

  // Keep hard cap safely above estimated cost when user switches class/budget
  useEffect(() => {
    const suggested = estTotalUsd <= 4.5 ? 5 : estTotalUsd <= 13 ? 15 : estTotalUsd <= 22 ? 25 : estTotalUsd <= 45 ? 50 : 100;
    setHardCapUsd(suggested);
  }, [estTotalUsd]);

  const updateArm = (idx: number, patch: Partial<CustomArm>) => {
    setArms((prev) =>
      prev.map((a, i) => {
        if (i !== idx) return a;
        const next: CustomArm = { ...a, ...patch };
        // Enforce backend/thorp/kernel/models/components.py & gpt_torch_ext.py invariants
        const isHybridOrPattern =
          next.mixer === '4:1-gdn' ||
          next.mixer === '3:1-gdn' ||
          next.mixer === '4:1-kda' ||
          next.mixer === '3:1-mamba2' ||
          next.mixer === '3:1-swa512' ||
          next.mixer === 'custom-pattern';
        if (isHybridOrPattern) {
          next.shareEvery = 1; // model.share cannot combine with layout/pattern
        }
        if (next.mixer === 'mla') {
          next.positions = 'rope';
          next.valueResidual = false;
          if (next.sparseAttn === 'block') next.sparseAttn = 'none';
        }
        if (next.mixer === '3:1-swa512' && next.sparseAttn === 'block') {
          next.sparseAttn = 'none';
        }
        if (next.mixer === 'pure-deltanet' || next.mixer === 'pure-kda' || next.mixer === 'pure-mamba2') {
          next.sparseAttn = 'none';
          next.attnGate = 'none';
          next.attnSink = false;
          next.valueResidual = false;
        }
        // model.attn_res cannot combine with loop > 1, share > 1, or unet_skips (gpt_torch_ext.py:1799)
        if (patch.attnRes === true) {
          next.loop = 1;
          next.shareEvery = 1;
          next.unetSkips = false;
        } else if (next.loop > 1 || next.shareEvery > 1 || next.unetSkips) {
          next.attnRes = false;
        }
        return next;
      }),
    );
  };

  const addArm = () => {
    if (arms.length >= 4) return;
    const base = arms[arms.length - 1] ?? defaultArmsFor(goalId)[0];
    setArms((prev) => [
      ...prev,
      {
        ...base,
        id: `arm-${Date.now()}`,
        mixer: goalId === 'hull' ? 'pure-gqa' : base.mixer,
        tokeniser: goalId === 'tokeniser' ? 'byte-bpe-65k' : base.tokeniser,
        lr: goalId === 'lr-sweep' ? '2e-3' : base.lr,
        ftMethod: goalId === 'post-train' ? 'simpo' : base.ftMethod,
      },
    ]);
  };

  const removeArm = (idx: number) => {
    if (arms.length <= 2) return;
    setArms((prev) => prev.filter((_, i) => i !== idx));
  };

  const armSlugs = useMemo(
    () =>
      arms.map((a) => {
        if (goalId === 'hull') {
          const baseSlug = a.mixer === 'custom-pattern' ? 'custom-pattern' : a.mixer;
          const mods = [
            a.positions,
            a.depth.toLowerCase(),
            a.loop > 1 ? `loop${a.loop}` : '',
            a.shareEvery > 1 ? `share${a.shareEvery}` : '',
            a.feedForward !== 'swiglu' ? a.feedForward : '',
            a.attnGate !== 'none' ? `gate-${a.attnGate}` : '',
            a.sparseAttn !== 'none' ? `sparse-${a.sparseAttn}` : '',
            a.attnSink ? 'sink' : '',
            a.attnRes ? 'attnres' : '',
            a.unetSkips ? 'unet' : '',
            a.valueResidual ? 'vres' : '',
          ].filter(Boolean);
          return `${baseSlug}-${mods.join('-')}`;
        }
        if (goalId === 'tokeniser') return a.tokeniser;
        if (goalId === 'data-mix') return `${a.diet}+pipe${a.pipelineBlendPct}`;
        if (goalId === 'lr-sweep') {
          const flags = [a.useMtp ? 'mtp' : '', a.useQat ? 'qat' : '', a.useEma ? 'ema' : ''].filter(Boolean);
          return `${a.optimiser}-lr${a.lr}-${a.schedule}-${a.precision.replace(':', '_')}-b${a.batchTokens}${flags.length ? `-${flags.join('_')}` : ''}`;
        }
        const m = POST_TRAIN_METHODS.find((x) => x.id === a.ftMethod);
        const rlMods = [
          m?.isRl ? `g${a.rlGroupSize}` : '',
          m?.isRl ? `t${a.rlMaxTurns}` : '',
          m?.isRl && a.usePocketRl ? 'pocket' : '',
          a.useEmdSlot ? 'emd' : '',
        ].filter(Boolean);
        return `${a.ftMethod}-${a.ftFocus}${rlMods.length ? `-${rlMods.join('_')}` : ''}`;
      }),
    [arms, goalId],
  );

  const cliCommand = useMemo(
    () =>
      `nothingup experiment --axis ${goalId} --ship ${cloudClassId} --tokens ${
        goalId === 'post-train' ? '50M-ft' : tokensPerArm
      } --seed ${seed} --cap-usd ${hardCapUsd} --arms ${armSlugs.join(',')}`,
    [goalId, cloudClassId, tokensPerArm, seed, hardCapUsd, armSlugs],
  );

  const launchCloudExperiment = useCallback(async () => {
    setLaunching(true);
    setNotice(null);
    setConfirmOpen(false);
    try {
      const endpoint = goalId === 'hull' ? '/api/factory/hull-screen/launch' : '/api/factory/register';
      const body =
        goalId === 'hull'
          ? {
              ship: cloudClassId,
              tokens_per_arm: tokensPerArm,
              seed,
              quote_usd: estTotalUsd,
              hard_cap_usd: hardCapUsd,
              confirmed: true,
              arms: arms.map((a, i) => ({
                label: `Arm ${String.fromCharCode(65 + i)}`,
                mixer: a.mixer,
                pattern: a.mixer === 'custom-pattern' ? a.customPattern : undefined,
                positions: a.positions,
                depth: a.depth,
                loop: a.loop > 1 ? a.loop : undefined,
                share: a.shareEvery > 1 ? { every: a.shareEvery } : undefined,
                feed_forward: a.feedForward,
                attn_gate: a.attnGate !== 'none' ? a.attnGate : undefined,
                sparse_attn: a.sparseAttn !== 'none' ? a.sparseAttn : undefined,
                attn_sink: a.attnSink || undefined,
                attn_res: a.attnRes || undefined,
                unet_skips: a.unetSkips || undefined,
                value_residual: a.valueResidual || undefined,
              })),
            }
          : {
              experiment: {
                goal: goalId,
                ship: cloudClassId,
                tokens_per_arm: goalId === 'post-train' ? '50M-ft' : tokensPerArm,
                seed,
                hard_cap_usd: hardCapUsd,
                arms: armSlugs,
              },
            };

      const res = await fetch(endpoint, {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      });
      const txt = await res.text();
      let data: {
        launched?: boolean;
        registered?: boolean;
        screen_id?: string;
        error?: string;
        login?: boolean;
        status?: {
          ship?: string;
          hard_cap_usd?: number;
          arms?: Array<{ hull_id: string; label: string; run_id: string; queue_line: string; target_tokens?: number }>;
        };
      } = {};
      if (txt) {
        try {
          data = JSON.parse(txt);
        } catch {
          data = { error: txt.slice(0, 220) };
        }
      }
      if (!res.ok) {
        setLaunchedScreen(null);
        setNotice({
          ok: false,
          text:
            data.error ||
            (res.status === 401 || res.status === 403 || data.login
              ? 'Sign in as operator/founder first (/login) to launch Cloud GPU experiments.'
              : `Cloud Queue API returned HTTP ${res.status} — copy the CLI command above to run directly.`),
        });
        return;
      }
      if (data.launched || data.registered) {
        const sid = data.screen_id || goalId;
        setLaunchedScreen({
          screen_id: sid,
          ship: data.status?.ship || cloudClassId,
          hard_cap_usd: data.status?.hard_cap_usd ?? hardCapUsd,
          arms:
            data.status?.arms ||
            arms.map((a, i) => ({
              hull_id: armSlugs[i] || `arm-${i + 1}`,
              label: `Arm ${String.fromCharCode(65 + i)} (${armSummary(goalId, a)})`,
              run_id: '',
              queue_line: `vast: ${sid}/arm-${i + 1}`,
            })),
        });
        setNotice({
          ok: true,
          text: `✓ Queued ${arms.length}-arm Cloud GPU experiment (${sid}) under a $${hardCapUsd}.00 hard cap.`,
        });
        void loadLiveQueue(false);
      } else {
        setLaunchedScreen(null);
        setNotice({ ok: false, text: data.error || 'Launch declined by Cloud Queue API.' });
      }
    } catch (err) {
      setNotice({
        ok: false,
        text: `Cloud Queue API request failed (${err instanceof Error ? err.message : 'network error'}) — copy the CLI command above.`,
      });
    } finally {
      setLaunching(false);
    }
  }, [goalId, cloudClassId, estTotalUsd, hardCapUsd, arms, tokensPerArm, seed, armSlugs, loadLiveQueue]);

  // Promoting writes the winner into the shared draft and opens the full run's Advanced mode. Embedded on that same
  // page (Screen first), this reloads it with the draft carried over; the panel stays shut, so the form is in view.
  const promoteArm = (arm: CustomArm, idx: number) => {
    const label = `Arm ${String.fromCharCode(65 + idx)}: ${armSummary(goalId, arm)}`;
    writeFactoryDraft({
      scratchMode: 'advanced',
      finetuneMode: 'advanced',
      promotedHullId: goalId === 'hull' ? armSlugs[idx] : undefined,
      promotedTokeniserId: goalId === 'tokeniser' ? arm.tokeniser : undefined,
      promotedCorpusNote: `Promoted from Cloud Experiment (${activeGoal.experimentType}) — ${label}`,
    });
    window.location.href =
      activeGoal.promoteTarget === 'finetune'
        ? '/factory/finetune?mode=advanced'
        : '/factory/scratch?mode=advanced';
  };

  return (
    <div className="bench">
      {!embedded && (
      <header className="bench-head">
        <div className="bench-kicker">The Factory · Cloud GPU Experiments</div>
        <h1>What are you trying to improve?</h1>
        <p>
          Run a hard-capped Cloud GPU bake-off comparing <b>2 to 4 custom arm combinations</b> on the same byte stream
          and seed—prove what actually improves speed, English, tool-calling, reasoning, or cost-per-quality before
          paying for a full run.{' '}
          <span style={{ color: '#8b7a5e' }}>
            (For $0 local Mac/PC runs, use the Desktop App or <code>nothingup tui</code>.)
          </span>
        </p>
      </header>
      )}

      {/* LIVE EXPERIMENT QUEUE & S2 COORDINATOR PROGRESS */}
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
                <button type="button" className="bench-tool" onClick={() => setShowRecent((v) => !v)}>
                  {showRecent
                    ? 'Hide History'
                    : `Recent (${liveRecent.length}${liveRecent.some(isHistoryFailure) ? ' · failures' : ''})`}
                </button>
              )}
              <button type="button" className="bench-tool" disabled={queueLoading} onClick={() => void loadLiveQueue(true)}>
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
            <span>
              Sign in as an operator to view live Vast.ai GPU phases, queue progress, and coordinator controls.
            </span>
            <a
              href="/login"
              className="bench-tool"
              style={{ textDecoration: 'none', padding: '4px 12px', fontSize: 12, fontWeight: 600 }}
            >
              Sign In
            </a>
          </div>
        )}

        {liveSignedIn === null && (
          <p style={{ margin: '6px 0 0', fontSize: 12, color: '#8b7a5e' }}>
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
                      <strong style={{ color: '#fca5a5' }}>
                        PAUSED · {pausedLane.lane.toUpperCase()} LANE BREAKER:
                      </strong>{' '}
                      <span>{reason}</span>
                      {pausedLane.breaker_state?.box_failures ? (
                        <span style={{ marginLeft: 8, opacity: 0.85, fontSize: 11.5 }}>
                          ({pausedLane.breaker_state.box_failures} box failure
                          {pausedLane.breaker_state.box_failures === 1 ? '' : 's'})
                        </span>
                      ) : null}
                    </div>
                    {liveIsOperator && (
                      <button
                        type="button"
                        className="bench-tool"
                        disabled={reopeningLane === pausedLane.lane}
                        onClick={() => void reopenLane(pausedLane.lane)}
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
                        border: isFailedPhase
                          ? '1px solid rgba(248, 113, 113, 0.45)'
                          : '1px solid rgba(52, 211, 153, 0.35)',
                        fontSize: 12.5,
                      }}
                    >
                      <div
                        style={{
                          display: 'flex',
                          flexWrap: 'wrap',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          gap: 8,
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                          <span
                            style={{
                              padding: '2px 7px',
                              borderRadius: 999,
                              fontSize: 10.5,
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
                          {r.instance_id != null && (
                            <span style={{ color: '#86efac', opacity: 0.8, fontSize: 11 }}>
                              #{r.instance_id}
                            </span>
                          )}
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

                      <div
                        style={{
                          display: 'flex',
                          flexWrap: 'wrap',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          gap: 8,
                          fontSize: 11.5,
                        }}
                      >
                        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 4, flexWrap: 'wrap' }}>
                          {PHASE_STEPS.map((st, idx) => {
                            const done = activeIdx > idx;
                            const cur = activeIdx === idx;
                            return (
                              <span
                                key={st.key}
                                style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
                              >
                                <span
                                  style={{
                                    padding: '1px 6px',
                                    borderRadius: 4,
                                    fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
                                    fontSize: 10.5,
                                    fontWeight: cur ? 700 : 500,
                                    background: cur
                                      ? 'rgba(52, 211, 153, 0.28)'
                                      : done
                                        ? 'rgba(52, 211, 153, 0.12)'
                                        : 'rgba(255, 255, 255, 0.05)',
                                    color: cur ? '#ecfdf5' : done ? '#6ee7b7' : '#8b9c94',
                                    border: cur
                                      ? '1px solid rgba(52, 211, 153, 0.6)'
                                      : '1px solid transparent',
                                  }}
                                >
                                  {st.label}
                                </span>
                                {idx < PHASE_STEPS.length - 1 && (
                                  <span style={{ opacity: 0.45, color: '#a7f3d0' }}>→</span>
                                )}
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
                          fontSize: 10.5,
                          fontWeight: 700,
                          letterSpacing: '0.04em',
                          background:
                            liveCoordinator && !liveCoordinator.active
                              ? 'rgba(245, 158, 11, 0.2)'
                              : 'rgba(201, 162, 74, 0.2)',
                          color: liveCoordinator && !liveCoordinator.active ? '#fcd34d' : '#f3d48a',
                        }}
                      >
                        #{idx + 1} · {liveCoordinator && !liveCoordinator.active ? 'WAITING' : 'QUEUED'} ·{' '}
                        {j.lane.toUpperCase()}
                      </span>
                      <code style={{ color: '#fff8ec', fontSize: 12 }}>{j.payload || j.text}</code>
                      {j.ship && <span style={{ color: '#a89a84', fontSize: 11.5 }}>{j.ship}</span>}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      {j.spec_id && (
                        <span
                          style={{
                            fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
                            fontSize: 11,
                            color: '#a89a84',
                          }}
                        >
                          spec {j.spec_id.slice(0, 10)}
                        </span>
                      )}
                      <button
                        type="button"
                        className="bench-tool"
                        disabled={cancellingId === j.job_id}
                        onClick={() => void cancelQueuedJob(j.job_id)}
                        style={{ padding: '3px 9px', fontSize: 11.5 }}
                      >
                        {cancellingId === j.job_id ? 'Cancelling…' : 'Cancel'}
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            ) : liveAtSea.length === 0 ? (
              <p style={{ margin: '8px 0 0', fontSize: 12.5, color: '#8b7a5e' }}>
                No experiments currently queued or running. Configure arms below and click <b>Run Experiment</b> to queue a
                Vast.ai bake-off.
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
                          <span>
                            {h.status ?? 'done'} {h.started ? `· ${h.started}` : ''}
                          </span>
                          {failed && liveIsOperator && (
                            <button
                              type="button"
                              className="bench-tool"
                              disabled={retryingHistId === h.id}
                              onClick={() => void retryHistoryJob(h)}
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

      {/* STEP 1: GOAL-FIRST EXPERIMENT PICKER */}
      <section className="bench-step">
        <div className="bench-step-head" style={{ marginBottom: 12 }}>
          <h2>1 · Pick the outcome you want to optimise</h2>
          {offersHull && (
          <button
            type="button"
            className="bench-pill-btn"
            onClick={load100mMcpPreflight}
            title="Load the 3-arm 100M MCP Pre-Flight bake-off: 4:1 GDN vs 3:1 GDN vs Pure GQA"
          >
            ⚡ Load 100M MCP Pre-Flight (3-arm · ~$6.60)
          </button>
          )}
        </div>
        <div className="bench-classes" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))' }}>
          {offered.map((g) => (
            <button
              key={g.id}
              type="button"
              className="bench-class"
              aria-pressed={goalId === g.id}
              onClick={() => selectGoal(g.id)}
            >
              <div className="bench-class-top">
                <strong>{g.goalTitle}</strong>
              </div>
              <span style={{ color: '#c9a24a' }}>
                {g.experimentType} · {g.badge}
              </span>
              <em>{g.why}</em>
            </button>
          ))}
        </div>
      </section>

      {/* STEP 2: CLOUD GPU CLASS, BUDGET & HARD CAP */}
      <section className="bench-step">
        <h2>2 · Cloud GPU class, budget &amp; hard spend cap</h2>
        <div className="bench-grid2">
          <div className="bench-field">
            <label htmlFor="exp-cloud-class">Cloud model scale &amp; GPU</label>
            <Select
              id="exp-cloud-class"
              value={cloudClassId}
              onChange={(e) => setCloudClassId(e.target.value as CloudClassId)}
            >
              {CLOUD_CLASSES.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label} — {c.gpu}
                </option>
              ))}
            </Select>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 10 }}>
            <div className="bench-field">
              <label htmlFor="exp-tokens">{goalId === 'post-train' ? 'Sprint Size' : 'Tokens / arm'}</label>
              <Select
                id="exp-tokens"
                value={tokensPerArm}
                disabled={goalId === 'post-train'}
                onChange={(e) => setTokensPerArm(e.target.value as typeof tokensPerArm)}
              >
                <option value="500M">500M (Quick)</option>
                <option value="1B">1B (Fast)</option>
                <option value="2B">2B (Standard)</option>
                <option value="5B">5B (Deep)</option>
              </Select>
            </div>
            <div className="bench-field">
              <label htmlFor="exp-cap">Hard USD Cap</label>
              <Select
                id="exp-cap"
                value={hardCapUsd}
                onChange={(e) => setHardCapUsd(Number(e.target.value))}
              >
                {[5, 15, 25, 50, 100].map((v) => (
                  <option key={v} value={v}>
                    ${v}.00 hard stop
                  </option>
                ))}
              </Select>
            </div>
            <div className="bench-field">
              <label htmlFor="exp-seed">Shared Seed</label>
              <input
                id="exp-seed"
                type="text"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 42)}
              />
            </div>
          </div>
        </div>
      </section>

      {/* STEP 3: CUSTOM COMBINATION BUILDER (2–4 ARMS) */}
      <section className="bench-step">
        <div className="bench-step-head" style={{ marginBottom: 14 }}>
          <div>
            <h2>3 · Configure your arm combinations ({arms.length} of 4)</h2>
            <p className="said" style={{ marginBottom: 0 }}>
              Choose any combination you want to race side-by-side on <b>{cloudClass.gpu}</b>. Every arm receives
              identical data order (<code>seed={seed}</code>) and is automatically killed if total spend reaches{' '}
              <code>${hardCapUsd}.00</code>.
            </p>
          </div>
          <button type="button" className="bench-tool" disabled={arms.length >= 4} onClick={addArm}>
            + Add Custom Arm
          </button>
        </div>

        <div className="exp-arms-grid">
          {arms.map((arm, idx) => {
            const letter = String.fromCharCode(65 + idx);
            const baseLayers = parseInt(arm.depth, 10) || 10;
            const effLayers = baseLayers * arm.loop;
            const armSubtitle =
              goalId === 'hull'
                ? arm.loop > 1
                  ? `${arm.depth} × ${arm.loop} (${effLayers}L eff.)`
                  : arm.depth
                : goalId === 'lr-sweep'
                  ? `${arm.optimiser} · ${arm.schedule}`
                  : goalId === 'post-train'
                    ? arm.ftMethod
                    : '';
            return (
              <div key={arm.id} className="exp-arm-card">
                <div className="exp-arm-head">
                  <div className="exp-arm-title">
                    <strong>Arm {letter}</strong>
                    {armSubtitle && <span className="exp-arm-sub">{armSubtitle}</span>}
                  </div>
                  <b className="bench-badge">~${perArmUsd.toFixed(2)} · ~{Math.round(cloudClass.estMinsBase * tokenScale)}m</b>
                </div>

                {goalId === 'hull' && (() => {
                  const isPureLinear = arm.mixer === 'pure-deltanet' || arm.mixer === 'pure-kda' || arm.mixer === 'pure-mamba2';
                  const isMla = arm.mixer === 'mla';
                  const isHybridOrPattern =
                    arm.mixer === '4:1-gdn' ||
                    arm.mixer === '3:1-gdn' ||
                    arm.mixer === '4:1-kda' ||
                    arm.mixer === '3:1-mamba2' ||
                    arm.mixer === '3:1-swa512' ||
                    arm.mixer === 'custom-pattern';
                  const attnResBlocked = arm.loop > 1 || arm.shareEvery > 1 || arm.unetSkips;
                  return (
                    <>
                      <div className="exp-arm-field">
                        <label>Mixer Architecture</label>
                        <Select value={arm.mixer} onChange={(e) => updateArm(idx, { mixer: e.target.value })}>
                          {MIXER_OPTIONS.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
                        </Select>
                      </div>
                      {arm.mixer === 'custom-pattern' && (
                        <div className="exp-arm-field">
                          <label>
                            <span>Custom Pattern</span>
                            <span className="exp-arm-hint">components.py syntax</span>
                          </label>
                          <input
                            type="text"
                            value={arm.customPattern}
                            onChange={(e) => updateArm(idx, { customPattern: e.target.value })}
                            placeholder="4x(deltanet:neg_eigval) + 1x(attn:nope)"
                          />
                        </div>
                      )}
                      <div className="exp-arm-row">
                        <div className="exp-arm-field">
                          <label>
                            <span>Positions</span>
                            {isMla && <span className="exp-arm-hint">RoPE locked</span>}
                          </label>
                          <Select
                            value={arm.positions}
                            disabled={isMla}
                            onChange={(e) => updateArm(idx, { positions: e.target.value as CustomArm['positions'] })}
                          >
                            <option value="nope">NoPE (8k+ extrap)</option>
                            <option value="rope">RoPE</option>
                            <option value="alibi">ALiBi</option>
                            <option value="learned">Learned</option>
                          </Select>
                        </div>
                        <div className="exp-arm-field">
                          <label>Unique Depth</label>
                          <Select value={arm.depth} onChange={(e) => updateArm(idx, { depth: e.target.value as CustomArm['depth'] })}>
                            <option value="6L">6L (Loop-friendly)</option>
                            <option value="8L">8L (Loop-friendly)</option>
                            <option value="10L">10L Compact</option>
                            <option value="12L">12L Standard</option>
                            <option value="16L">16L Deep</option>
                            <option value="24L">24L (3:1 Hybrid)</option>
                            <option value="25L">25L (Option C 100M)</option>
                          </Select>
                        </div>
                      </div>
                      <div className="exp-arm-row">
                        <div className="exp-arm-field">
                          <label>
                            <span>Looped Passes</span>
                            {arm.loop > 1 && <span className="exp-arm-hint">{effLayers}L eff.</span>}
                          </label>
                          <Select
                            value={arm.loop}
                            onChange={(e) => updateArm(idx, { loop: Number(e.target.value) as CustomArm['loop'] })}
                          >
                            <option value={1}>1× Standard (no loop)</option>
                            <option value={2}>2× Looped ({baseLayers * 2}L eff.)</option>
                            <option value={3}>3× Looped ({baseLayers * 3}L eff.)</option>
                            <option value={4}>4× Looped ({baseLayers * 4}L eff.)</option>
                          </Select>
                        </div>
                        <div className="exp-arm-field">
                          <label>
                            <span>Block Sharing</span>
                            {isHybridOrPattern && <span className="exp-arm-hint">uniform only</span>}
                          </label>
                          <Select
                            value={arm.shareEvery}
                            disabled={isHybridOrPattern}
                            onChange={(e) => updateArm(idx, { shareEvery: Number(e.target.value) as CustomArm['shareEvery'] })}
                          >
                            <option value={1}>Off (unique blocks)</option>
                            <option value={2}>Share every 2 layers</option>
                            <option value={3}>Share every 3 layers</option>
                            <option value={4}>Share every 4 layers</option>
                          </Select>
                        </div>
                      </div>
                      <div className="exp-arm-row">
                        <div className="exp-arm-field">
                          <label>Feed-Forward / MoE</label>
                          <Select
                            value={arm.feedForward}
                            onChange={(e) => updateArm(idx, { feedForward: e.target.value as CustomArm['feedForward'] })}
                          >
                            {FFN_OPTIONS.map((f) => <option key={f.id} value={f.id}>{f.label}</option>)}
                          </Select>
                        </div>
                        <div className="exp-arm-field">
                          <label>Attn Gate (CUDA)</label>
                          <Select
                            value={arm.attnGate}
                            disabled={isPureLinear}
                            onChange={(e) => updateArm(idx, { attnGate: e.target.value as CustomArm['attnGate'] })}
                          >
                            <option value="none">None</option>
                            <option value="softplus">Softplus (K2)</option>
                            <option value="sigmoid">Sigmoid (K3 / MLA)</option>
                          </Select>
                        </div>
                      </div>
                      <div className="exp-arm-field">
                        <label>Sparse Attention (CUDA)</label>
                        <Select
                          value={arm.sparseAttn}
                          disabled={isPureLinear}
                          onChange={(e) => updateArm(idx, { sparseAttn: e.target.value as CustomArm['sparseAttn'] })}
                        >
                          <option value="none">Dense (Off)</option>
                          <option value="token">Token Top-K (DeepSeek V3.2)</option>
                          {!isMla && arm.mixer !== '3:1-swa512' && <option value="block">Block Top-K (MiniMax)</option>}
                        </Select>
                      </div>
                      <div className="exp-toggles-wrap">
                        <span className="exp-toggles-label">Residual &amp; Attention Switches</span>
                        <div className="exp-toggles">
                          <button
                            type="button"
                            className="exp-toggle"
                            disabled={isPureLinear}
                            aria-pressed={arm.attnSink}
                            onClick={() => updateArm(idx, { attnSink: !arm.attnSink })}
                          >
                            <span className="exp-toggle-dot" />
                            Attn Sink
                          </button>
                          <button
                            type="button"
                            className="exp-toggle"
                            disabled={attnResBlocked}
                            aria-pressed={arm.attnRes}
                            title={attnResBlocked ? 'Block AttnRes cannot combine with loop > 1, share, or U-Net skips' : ''}
                            onClick={() => updateArm(idx, { attnRes: !arm.attnRes })}
                          >
                            <span className="exp-toggle-dot" />
                            Block AttnRes
                          </button>
                          <button
                            type="button"
                            className="exp-toggle"
                            aria-pressed={arm.unetSkips}
                            onClick={() => updateArm(idx, { unetSkips: !arm.unetSkips })}
                          >
                            <span className="exp-toggle-dot" />
                            U-Net Skips
                          </button>
                          <button
                            type="button"
                            className="exp-toggle"
                            disabled={isPureLinear || isMla}
                            aria-pressed={arm.valueResidual}
                            onClick={() => updateArm(idx, { valueResidual: !arm.valueResidual })}
                          >
                            <span className="exp-toggle-dot" />
                            Value Residual
                          </button>
                        </div>
                      </div>
                    </>
                  );
                })()}

                {goalId === 'tokeniser' && (
                  <div className="exp-arm-field">
                    <label>Tokeniser Vocabulary</label>
                    <Select value={arm.tokeniser} onChange={(e) => updateArm(idx, { tokeniser: e.target.value })}>
                      {TOKENISER_OPTIONS.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
                    </Select>
                  </div>
                )}

                {goalId === 'data-mix' && (
                  <>
                    <div className="exp-arm-field">
                      <label>Library Diet Focus</label>
                      <Select value={arm.diet} onChange={(e) => updateArm(idx, { diet: e.target.value })}>
                        {DIET_OPTIONS.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
                      </Select>
                    </div>
                    <div className="exp-arm-field">
                      <label>Custom pipeline.yaml Blend</label>
                      <Select
                        value={arm.pipelineBlendPct}
                        onChange={(e) => updateArm(idx, { pipelineBlendPct: Number(e.target.value) })}
                      >
                        <option value={0}>0% (Library only · Control)</option>
                        <option value={10}>10% Custom Pipeline</option>
                        <option value={20}>20% Custom Pipeline</option>
                        <option value={35}>35% Custom Pipeline</option>
                      </Select>
                    </div>
                  </>
                )}

                {goalId === 'lr-sweep' && (
                  <>
                    <div className="exp-arm-row">
                      <div className="exp-arm-field">
                        <label>Optimiser</label>
                        <Select
                          value={arm.optimiser}
                          onChange={(e) => updateArm(idx, { optimiser: e.target.value as CustomArm['optimiser'] })}
                        >
                          <option value="adamw">AdamW (Baseline)</option>
                          <option value="adamw+muon">AdamW + Muon (Faster)</option>
                          <option value="muon">Full Muon</option>
                        </Select>
                      </div>
                      <div className="exp-arm-field">
                        <label>Peak LR</label>
                        <Select value={arm.lr} onChange={(e) => updateArm(idx, { lr: e.target.value })}>
                          {['3e-4', '5e-4', '8e-4', '1e-3', '1.5e-3', '2e-3', '3e-3'].map((v) => (
                            <option key={v} value={v}>{v}</option>
                          ))}
                        </Select>
                      </div>
                    </div>
                    <div className="exp-arm-field">
                      <label>
                        <span>LR Schedule</span>
                        <span className="exp-arm-hint">step-size curve</span>
                      </label>
                      <Select
                        value={arm.schedule}
                        onChange={(e) => updateArm(idx, { schedule: e.target.value as CustomArm['schedule'] })}
                      >
                        <option value="wsd-slope">WSD-Slope (Warmup → gentle slope → cooldown)</option>
                        <option value="wsd">WSD (Warmup → flat plateau → cooldown)</option>
                        <option value="cosine">Cosine Decay (Fixed-horizon curve)</option>
                        <option value="linear">Linear Decay (Straight-line to min LR)</option>
                        <option value="constant">Constant (Warmup → flat LR · Continual)</option>
                      </Select>
                    </div>
                    <div className="exp-arm-row">
                      <div className="exp-arm-field">
                        <label>Precision / FP8</label>
                        <Select
                          value={arm.precision}
                          onChange={(e) => updateArm(idx, { precision: e.target.value as CustomArm['precision'] })}
                        >
                          <option value="bf16">BF16 (Baseline)</option>
                          <option value="fp8:auto">FP8 · Auto</option>
                          <option value="fp8:rowwise">FP8 · Rowwise</option>
                          <option value="fp8:rowwise_with_gw_hp">FP8 · Rowwise + HP dW</option>
                          <option value="fp8:tensorwise">FP8 · Tensorwise (Fastest)</option>
                          <option value="fp8:mxfp8">MXFP8 (Blackwell / 5090)</option>
                        </Select>
                      </div>
                      <div className="exp-arm-field">
                        <label>Batch Tokens</label>
                        <Select
                          value={arm.batchTokens}
                          onChange={(e) => updateArm(idx, { batchTokens: e.target.value as CustomArm['batchTokens'] })}
                        >
                          <option value="32k">32k (Sample-efficient)</option>
                          <option value="64k">64k (Balanced)</option>
                          <option value="128k">128k (High GPU util)</option>
                          <option value="256k">256k (Max throughput)</option>
                        </Select>
                      </div>
                    </div>
                    <div className="exp-toggles-wrap">
                      <span className="exp-toggles-label">Extra Training Levers</span>
                      <div className="exp-toggles">
                        <button
                          type="button"
                          className="exp-toggle"
                          aria-pressed={arm.useMtp}
                          onClick={() => updateArm(idx, { useMtp: !arm.useMtp })}
                        >
                          <span className="exp-toggle-dot" />
                          MTP (Multi-Token)
                        </button>
                        <button
                          type="button"
                          className="exp-toggle"
                          aria-pressed={arm.useEma}
                          onClick={() => updateArm(idx, { useEma: !arm.useEma })}
                        >
                          <span className="exp-toggle-dot" />
                          EMA Weights
                        </button>
                        <button
                          type="button"
                          className="exp-toggle"
                          aria-pressed={arm.useQat}
                          onClick={() => updateArm(idx, { useQat: !arm.useQat })}
                        >
                          <span className="exp-toggle-dot" />
                          QAT (int8/int4 ready)
                        </button>
                      </div>
                    </div>
                  </>
                )}

                {goalId === 'post-train' && (() => {
                  const isRl = POST_TRAIN_METHODS.find((m) => m.id === arm.ftMethod)?.isRl ?? false;
                  const isGrpo = arm.ftMethod === 'rocket-rlvr-grpo' || arm.ftMethod === 'rft-then-grpo';
                  return (
                    <>
                      <div className="exp-arm-field">
                        <label>
                          <span>Post-Training / RSI Method</span>
                          {isRl && <span className="exp-arm-hint">RLSpec · verifier-guided</span>}
                        </label>
                        <Select value={arm.ftMethod} onChange={(e) => updateArm(idx, { ftMethod: e.target.value as CustomArm['ftMethod'] })}>
                          {POST_TRAIN_METHODS.map((m) => (
                            <option key={m.id} value={m.id}>{m.label}</option>
                          ))}
                        </Select>
                      </div>
                      <div className="exp-arm-field">
                        <label>Verifier Suite &amp; Eval Focus</label>
                        <Select value={arm.ftFocus} onChange={(e) => updateArm(idx, { ftFocus: e.target.value as CustomArm['ftFocus'] })}>
                          <option value="tools-json">Tool-Calling &amp; JSON (json_schema_ast + when2call)</option>
                          <option value="reasoning-code">Reasoning &amp; Code (v8_sandbox + python_exec)</option>
                          <option value="domain-abstention">Domain + Abstention (ontology_v2 + au_ratings)</option>
                          <option value="full-mix">Full 5-Verifier Rocket Suite</option>
                        </Select>
                      </div>
                      <div className="exp-arm-row">
                        <div className="exp-arm-field">
                          <label>
                            <span>Rollouts / Prompt</span>
                            {!isRl && <span className="exp-arm-hint">RL / RSI only</span>}
                          </label>
                          <Select
                            value={arm.rlGroupSize}
                            disabled={!isRl}
                            onChange={(e) => updateArm(idx, { rlGroupSize: Number(e.target.value) as CustomArm['rlGroupSize'] })}
                          >
                            <option value={4}>G=4 (Fast probe)</option>
                            <option value={8}>G=8 (Balanced)</option>
                            <option value={16}>G=16 (Standard RLVR)</option>
                            <option value={32}>G=32 (High-signal RSI)</option>
                          </Select>
                        </div>
                        <div className="exp-arm-field">
                          <label>
                            <span>Agentic Turns</span>
                            {!isRl && <span className="exp-arm-hint">RL / RSI only</span>}
                          </label>
                          <Select
                            value={arm.rlMaxTurns}
                            disabled={!isRl}
                            onChange={(e) => updateArm(idx, { rlMaxTurns: Number(e.target.value) as CustomArm['rlMaxTurns'] })}
                          >
                            <option value={1}>1 turn (Single-shot)</option>
                            <option value={3}>3 turns (Tool loop)</option>
                            <option value={6}>6 turns (Multi-step agent)</option>
                          </Select>
                        </div>
                      </div>
                      <div className="exp-toggles-wrap">
                        <span className="exp-toggles-label">Post-Training &amp; RLVR Switches</span>
                        <div className="exp-toggles">
                          <button
                            type="button"
                            className="exp-toggle"
                            disabled={!isRl}
                            aria-pressed={arm.usePocketRl}
                            title="PocketRL (ActGRA + quantized BF16 remainder) for low-VRAM full-weight RL"
                            onClick={() => updateArm(idx, { usePocketRl: !arm.usePocketRl })}
                          >
                            <span className="exp-toggle-dot" />
                            PocketRL (ActGRA)
                          </button>
                          <button
                            type="button"
                            className="exp-toggle"
                            disabled={!isGrpo}
                            aria-pressed={arm.useDrGrpo}
                            title="Dr. GRPO removes completion-length and std bias"
                            onClick={() => updateArm(idx, { useDrGrpo: !arm.useDrGrpo })}
                          >
                            <span className="exp-toggle-dot" />
                            Dr. GRPO
                          </button>
                          <button
                            type="button"
                            className="exp-toggle"
                            disabled={!isRl}
                            aria-pressed={arm.useZeroVarFilter}
                            title="Skip prompts where all G rollouts pass or all fail"
                            onClick={() => updateArm(idx, { useZeroVarFilter: !arm.useZeroVarFilter })}
                          >
                            <span className="exp-toggle-dot" />
                            Zero-Var Filter
                          </button>
                          <Tip label="Add Earth-Mover Distance ordinal calibration on <rate> decision slots"><button
                            type="button"
                            className="exp-toggle"
                            aria-pressed={arm.useEmdSlot}
                            onClick={() => updateArm(idx, { useEmdSlot: !arm.useEmdSlot })}
                          >
                            <span className="exp-toggle-dot" />
                            EMD &lt;rate&gt; Loss
                          </button></Tip>
                        </div>
                      </div>
                    </>
                  );
                })()}

                <div className="exp-arm-foot">
                  <button
                    type="button"
                    className="bench-tool"
                    style={{ color: '#c9a24a', borderColor: 'rgba(201,162,74,0.35)' }}
                    onClick={() => promoteArm(arm, idx)}
                  >
                    Promote to {activeGoal.promoteTarget === 'finetune' ? 'Fine-Tune' : 'Scratch'} →
                  </button>
                  {arms.length > 2 && (
                    <button type="button" className="bench-tool" onClick={() => removeArm(idx)}>
                      Remove
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Dynamic Goal-Weighted Scorecard Rubric */}
        <div className="bench-summary-strip" style={{ marginTop: 18 }}>
          {activeGoal.rubric.map((r) => (
            <div key={r.label}>
              <b>{r.weight}</b>
              <span>{r.label}</span>
            </div>
          ))}
          <div>
            <b>${hardCapUsd}.00 cap</b>
            <span>Auto-Kill Limit</span>
          </div>
        </div>

        {/* Reproducible CLI Preview */}
        <div style={{ marginTop: 14, display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
          <code
            style={{
              flex: 1,
              minWidth: 260,
              padding: '9px 12px',
              background: '#080706',
              border: '1px solid rgba(201,162,74,0.2)',
              overflowX: 'auto',
              whiteSpace: 'nowrap',
            }}
          >
            {cliCommand}
          </code>
          <button
            type="button"
            className="bench-tool"
            onClick={() => {
              void navigator.clipboard?.writeText(cliCommand);
              setCopiedCli(true);
              window.setTimeout(() => setCopiedCli(false), 2000);
            }}
          >
            {copiedCli ? 'Copied CLI ✓' : 'Copy CLI Command'}
          </button>
        </div>
      </section>

      {/* PROMINENT QUEUED EXPERIMENT CONFIRMATION CARD */}
      {launchedScreen && (
        <section
          role="status"
          aria-live="polite"
          style={{
            marginTop: 14,
            padding: '16px 18px',
            border: '1px solid rgba(52, 211, 153, 0.65)',
            borderRadius: 10,
            background: 'rgba(16, 185, 129, 0.12)',
            color: '#ecfdf5',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
            <div>
              <strong style={{ fontSize: 15, color: '#6ee7b7' }}>
                ✓ Experiment Queued on Vast.ai Lane — {launchedScreen.screen_id}
              </strong>
              <div style={{ fontSize: 12.5, opacity: 0.9, marginTop: 2 }}>
                {launchedScreen.arms.length} arms persisted to Postgres <code>fleet.run_specs</code> &amp; queued at top of S2 Vast lane (hard cap ${launchedScreen.hard_cap_usd}.00).
              </div>
            </div>
            <button type="button" className="bench-tool" onClick={() => setLaunchedScreen(null)}>
              Dismiss
            </button>
          </div>
          <div style={{ display: 'grid', gap: 6 }}>
            {launchedScreen.arms.map((a, idx) => (
              <div
                key={a.hull_id || idx}
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 8,
                  padding: '7px 10px',
                  borderRadius: 6,
                  background: 'rgba(6, 78, 59, 0.35)',
                  border: '1px solid rgba(52, 211, 153, 0.28)',
                  fontSize: 12.5,
                }}
              >
                <span>
                  <b style={{ color: '#a7f3d0' }}>#{idx + 1}</b> · {a.label}
                </span>
                <span style={{ fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace', fontSize: 11.5, opacity: 0.9 }}>
                  {a.run_id ? `run ${a.run_id.slice(0, 12)} · ` : ''}
                  {a.queue_line}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* COMPACT STICKY READOUT (includes inline confirmation & live status notice so feedback is always visible) */}
      <div className="bench-readout" style={{ flexDirection: 'column', alignItems: 'stretch', gap: 10 }}>
        {notice && (
          <div
            role="status"
            style={{
              padding: '8px 12px',
              borderRadius: 8,
              fontSize: 13,
              fontWeight: 600,
              border: notice.ok ? '1px solid rgba(52, 211, 153, 0.65)' : '1px solid rgba(248, 113, 113, 0.65)',
              background: notice.ok ? 'rgba(16, 185, 129, 0.18)' : 'rgba(239, 68, 68, 0.16)',
              color: notice.ok ? '#6ee7b7' : '#fca5a5',
            }}
          >
            {notice.text}
          </div>
        )}
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
          <div className="bench-facts">
            <div className="bench-fact">
              <b>{activeGoal.experimentType}</b>
              <span>Experiment</span>
            </div>
            <div className="bench-fact">
              <b>{arms.length} arms · {cloudClass.gpu.replace(' (Cloud)', '')}</b>
              <span>Cloud GPUs</span>
            </div>
            <div className="bench-fact">
              <b>~${estTotalUsd.toFixed(2)}</b>
              <span>Est. Cost</span>
            </div>
            <div className="bench-fact">
              <b>${hardCapUsd}.00 cap</b>
              <span>Hard Stop</span>
            </div>
          </div>
          {confirmOpen ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <span style={{ fontSize: 12.5, color: '#fff8ec' }}>
                Launch <b>{arms.length} arms</b> (~${estTotalUsd.toFixed(2)}, cap ${hardCapUsd})?
              </span>
              <button type="button" className="bench-sail" disabled={launching} onClick={() => void launchCloudExperiment()}>
                {launching ? 'Launching…' : 'Confirm Cloud Launch'}
              </button>
              <button type="button" className="bench-tool" onClick={() => setConfirmOpen(false)}>
                Cancel
              </button>
            </div>
          ) : (
            <button
              type="button"
              className="bench-sail"
              style={{ whiteSpace: 'nowrap', flexShrink: 0 }}
              disabled={launching}
              onClick={() => setConfirmOpen(true)}
            >
              {launching ? 'Launching…' : `Run Experiment · ~$${estTotalUsd.toFixed(2)}`}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
