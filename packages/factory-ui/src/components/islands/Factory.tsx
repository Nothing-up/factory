// Revamped Factory Shipbuilder: simple, guided builder comparing Current Edith (70m@c29)
// against New Edith v2 (70m@c30 Olmicro 4:1 GDN+NoPE + 3-stage curriculum + Rocket RLVR),
// with instant hover explanations across every option, badge, layer block, and concept.
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { withErrorBoundary } from '../IslandErrorBoundary';
import { useLogin } from '../../lib/login';
import { useApi } from '../../lib/useApi';
import {
  CANONICAL_WING_KEYS,
  composeShipSpec,
  DEFAULT_DECISION_LOSS,
  DEFAULT_RL_BLOCK,
  EVAL_CATALOG,
  EVAL_GROUP_LABELS,
  EVAL_PRESETS,
  EVAL_SET_OPTIONS,
  FIELD_TIPS,
  FITOUT_OPTIONS,
  LIBRARY_WING_LINKS,
  SHIP_CLASSES,
  THREE_STAGE_PHASES,
  WRITER_EVAL_IDS,
  type BaseId,
  type CanonicalWingKey,
  type ConceptTip,
  type EvalGroupId,
  type EvalPresetOption,
  type FitoutId,
  type HullOption,
  type LibraryLink,
  type ShipClassId,
} from '../../lib/factoryGlossary';
import { problems, type JsonSchema, type Problem } from '../../lib/runSchema';
import { parseSpecYaml, type HintKind } from '../../lib/specYaml';
import {
  buildWingQuery,
  computeRollupStageStats,
  parseContextParam,
  type ContextFilterKey,
  type WingContextRollup,
} from '../../lib/contextStages';
import '../../styles/wings.css';
import '../../styles/factory.css';
import TeacherStudio from './TeacherStudio';
import { Select } from '../ui/select';
import { Tabs, TabsList, TabsTab } from '@ui-sdk/react/tabs';
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from '@ui-sdk/react/collapsible';
import { useShortcut } from '@ui-sdk/react/shortcuts';

interface Example {
  file: string;
  flat: Record<string, unknown>;
  skipped: string[];
}

interface Props {
  schema: JsonSchema;
  schemaVersion: number;
  hints: { specs: number; values: Record<string, string[]>; kinds: Record<string, HintKind> };
  examples: Example[];
  scratchOnly?: boolean;
}

interface PreflightResult {
  valid: boolean;
  errors: string[];
  run_id?: string;
  params?: {
    total: number;
    non_embed: number;
    fp8_coverage: number;
    unaligned_linears: string[];
  };
  elapsed_ms?: number;
}

interface HullScreenScorecard {
  language_au: number | null;
  task_code: number | null;
  recall_extrap: number | null;
  speed_state: number | null;
  total: number | null;
  speed_state_raw?: number | null;
  rlvr_kv_ok?: boolean | null;
}

interface HullScreenArmLive {
  hull_id: string;
  label: string;
  dropped?: boolean;
  note?: string;
  params_label?: string;
  est_hours?: number;
  quote_usd?: number;
  run_id: string;
  pid?: number;
  alive: boolean;
  phase: string;
  stage?: string;
  stage_label?: string;
  stage_detail?: string;
  stage_index?: number;
  stage_total?: number;
  instance_id?: number | string | null;
  gpu: string;
  dph?: number | null;
  spent_usd: number;
  search?: HullScreenSearch;
  cargo?: { chunks?: number; files?: number; bytes_gb?: number };
  pull?: {
    pct?: number | null;
    label?: string;
    chunk?: number | null;
    chunks?: number | null;
    chunk_mb?: number | null;
    mbps?: number | null;
    shards?: string[];
    done?: boolean;
    gb?: number | null;
    files?: number | null;
    seconds?: number | null;
  };
  fitout?: { elapsed_s?: number | null; synced_s?: number | null; avg_s?: number | null; n?: number | null };
  stages?: Record<string, { start?: number | null; elapsed_s?: number | null }>;
  error?: {
    status?: string;
    reason?: string;
    instance?: number | string | null;
    cost?: number | null;
    at?: number | null;
    attempt?: number;
    retrying?: boolean;
  } | null;
  eta_minutes?: number | null;
  finish_at?: string | null;
  projected_cost_usd?: number | null;
  lane_open?: boolean;
  step: number;
  tokens_seen: number;
  target_tokens: number;
  progress_pct: number;
  bpb: number | null;
  bpb_unseen?: number | null;
  bpb_au?: number | null;
  task_bpb?: number | null;
  arc_acc?: number | null;
  niah_gain?: number | null;
  niah_extrap_gain?: number | null;
  niah_extrap_4k_gain?: number | null;
  niah_extrap_8k_gain?: number | null;
  copy_gain_bpb?: number | null;
  kv_state_8k_mb?: number | null;
  kv_state_8k_fp8_mb?: number | null;
  rlvr_kv_ok?: boolean | null;
  bpb_separated?: boolean;
  scorecard?: HullScreenScorecard | null;
  tokens_per_s: number | null;
  proj_80b_usd?: number | null;
  norm_tok_s?: number | null;
  bench_tok_s_2k?: number | null;
  bench_tok_s_8k?: number | null;
  bench_decode_tok_s?: number | null;
  mfu: number | null;
  last_line: string;
}

interface HullScreenLangSep {
  leader?: string;
  runner_up?: string;
  separated?: boolean;
  verdict?: string;
  diff?: number;
  lo?: number;
  hi?: number;
  min_sep?: number;
  n?: number;
}

interface HullScreenSearch {
  gpu: string;
  cards: number;
  ceiling_dph?: number | null;
  verified?: boolean;
  min_reliability?: number | null;
  min_inet_down_mbps?: number | null;
  min_inet_up_mbps?: number | null;
  min_cuda?: number | null;
  disk_gb?: number | null;
  offers?: number;
  offer_dph_min?: number | null;
  offer_dph_max?: number | null;
  excluded?: number;
  offer_tok_s?: number | null;
  pull?: { pct?: number | null; label?: string };
}

interface HullScreenStatus {
  has_screen: boolean;
  screen_id?: string;
  ship?: string;
  launched_at?: string;
  quote_usd?: number;
  hard_cap_usd?: number;
  total_spent_usd?: number;
  active_machines?: number;
  lane?: { open: boolean; note?: string };
  leader_hull_id?: string | null;
  leader_provisional?: boolean;
  lang_sep?: HullScreenLangSep | null;
  arms: HullScreenArmLive[];
}

interface LayerToken {
  idx: number;
  kind: 'gdn' | 'mamba' | 'swa' | 'attn';
  label: string;
  tip: ConceptTip;
}

interface LibraryWingRoom {
  key: string;
  name: string;
  about?: string;
}

interface LibraryWingDef {
  key: string;
  name: string;
  aim: string;
  rooms?: LibraryWingRoom[];
}

interface LibraryWingReading {
  tokens_read: number;
  share: number | null;
  target?: number;
  over?: number;
  owed?: number;
  cut_alone?: number;
  by_context?: WingContextRollup;
}

interface LibraryPlanData {
  sizes?: Record<string, { charter?: { version: number; name: string; status?: string }; note?: string }>;
  targets?: Record<string, { shares: Record<string, number> }>;
  wings: LibraryWingDef[];
  reading: Record<
    string,
    {
      tokens_read: number;
      anchor?: string;
      rooms?: Record<string, Record<string, number>>;
      by_wing: Record<string, LibraryWingReading>;
    }
  >;
}

const SHIP_TO_LIB_SIZE: Record<ShipClassId, string> = {
  'edith-70m': '70m',
  'ned-7m': '7m',
  'emery-500m': '0.5B', // Fred Emery is the 500m (decision 605); the Library's size for it is `0.5B`
};

// The launch's steps, shown in place of the scorecard until training starts (1 December): the local preparation,
// the Vast offer wait, the box's library fit-out, its HF content pull, then training — when the scorecard takes over.
const FITOUT_PHASES = [
  { key: 'preparing', label: 'Preparing' },
  { key: 'quoting', label: 'Vast offer' },
  { key: 'library_fitout', label: 'Library fitout' },
  { key: 'hf_content', label: 'HF content upload' },
  { key: 'training', label: 'Training' },
] as const;
const PRETRAIN_STAGES = new Set(['queued', 'preparing', 'quoting', 'library_fitout', 'hf_content', 'stopped']);

/** A stage's elapsed time: ticking while it runs (`start`), fixed once it has ended (`fixed`). */
function StageTimer({ start, fixed }: { start?: number | null; fixed?: number | null }) {
  const [, setTick] = useState(0);
  useEffect(() => {
    if (start == null) return;
    const id = window.setInterval(() => setTick((t) => t + 1), 1000);
    return () => window.clearInterval(id);
  }, [start]);
  const secs = start != null ? Math.max(0, Date.now() / 1000 - start) : (fixed ?? null);
  return <span className="ff-race-fitout-time">{fmtDur(secs)}</span>;
}

const SHIP_DEFAULT_TOKENS: Record<ShipClassId, Record<BaseId, number>> = {
  'edith-70m': { 'base-a': 67.71e9, 'base-b': 48e9 },
  'ned-7m': { 'base-a': 2.0e9, 'base-b': 2.5e9 },
  'emery-500m': { 'base-a': 500e9, 'base-b': 500e9 }, // 1,000 tokens a weight (decision 562)
};

const FALLBACK_TARGETS: Record<string, Record<CanonicalWingKey, number>> = {
  '70m': { english: 0.45, knowledge: 0.05, skills: 0.25, conversation: 0.15, character: 0.1 },
  '7m': { english: 0.45, knowledge: 0.05, skills: 0.25, conversation: 0.15, character: 0.1 },
  '0.5B': { english: 0.25, knowledge: 0.25, skills: 0.28, conversation: 0.12, character: 0.1 },
};

const fmtTok = (n?: number | null): string =>
  n == null
    ? '—'
    : n >= 1e9
      ? `${(n / 1e9).toFixed(2)}B`
      : n >= 1e6
        ? `${(n / 1e6).toFixed(1)}M`
        : n >= 1e3
          ? `${Math.round(n / 1e3)}k`
          : `${Math.round(n)}`;

const fmtPct = (v?: number | null): string =>
  v == null ? '—' : `${v < 0.01 && v > 0 ? (100 * v).toFixed(2) : (100 * v).toFixed(1)}%`;

const fmtDur = (s?: number | null): string => {
  if (s == null) return '—';
  const n = Math.max(0, Math.round(s));
  if (n < 60) return `${n}s`;
  if (n < 3600) return `${Math.floor(n / 60)}m ${String(n % 60).padStart(2, '0')}s`;
  return `${Math.floor(n / 3600)}h ${String(Math.floor((n % 3600) / 60)).padStart(2, '0')}m`;
};

function wingStanding(
  r: LibraryWingReading,
  anchor: boolean,
): { text: string; kind: 'met' | 'over' | 'owes' } | null {
  if (r.target == null || (r.target === 0 && !r.tokens_read)) return null;
  if (anchor) {
    return r.cut_alone
      ? { text: `largest · ${fmtTok(r.cut_alone)} over`, kind: 'over' }
      : { text: 'on aim', kind: 'met' };
  }
  if (r.owed) return { text: `needs ${fmtTok(r.owed)} more text`, kind: 'owes' };
  if (r.over) return { text: `${fmtTok(r.over)} over aim`, kind: 'over' };
  return { text: 'on aim', kind: 'met' };
}

function computePhaseWingShares(
  phases: Record<string, unknown>[],
  stageIndex: number | null,
): Record<CanonicalWingKey, number> {
  const acc: Record<CanonicalWingKey, number> = {
    english: 0,
    knowledge: 0,
    skills: 0,
    conversation: 0,
    character: 0,
  };
  if (stageIndex !== null && phases[stageIndex]) {
    const mw = asObj(phases[stageIndex].mix_weights);
    let total = 0;
    for (const k of CANONICAL_WING_KEYS) {
      const v = Number(mw[k] ?? 0);
      acc[k] = v;
      total += v;
    }
    if (total > 0) {
      for (const k of CANONICAL_WING_KEYS) acc[k] /= total;
    }
    return acc;
  }
  let prevFrac = 0;
  let totalSpan = 0;
  for (const p of phases) {
    const until = Number(p.until_frac ?? 1);
    const span = Math.max(0, until - prevFrac);
    prevFrac = until;
    const mw = asObj(p.mix_weights);
    let stageSum = 0;
    for (const k of CANONICAL_WING_KEYS) stageSum += Number(mw[k] ?? 0);
    if (stageSum > 0 && span > 0) {
      for (const k of CANONICAL_WING_KEYS) acc[k] += (Number(mw[k] ?? 0) / stageSum) * span;
      totalSpan += span;
    }
  }
  if (totalSpan > 0) {
    for (const k of CANONICAL_WING_KEYS) acc[k] /= totalSpan;
  }
  return acc;
}

const VERIFIER_CATALOG: readonly { id: string; label: string; tip: ConceptTip }[] = [
  {
    id: 'v8_sandbox',
    label: 'V8 JS / Math',
    tip: {
      title: 'V8 JavaScript & Math Sandbox (`browser.js`)',
      summary: 'Executes model-written JS in an isolated Node VM (200ms cap) for exact arithmetic, date math, and JSON transforms.',
      why: 'Recognises `js`, `browser.js`, and `browser_js` calls across parallel workers.',
    },
  },
  {
    id: 'ontology_v2',
    label: 'Ontology v2 (18 Tools)',
    tip: {
      title: 'Sandboxed `_OntologyWorld` (18 Tools + RBAC + VSM)',
      summary: 'Deterministic executor covering all 6 Ontology v2 namespaces (`browser`, `memory`, `internet`, `system`, `comms`, `game`) and RBAC role boundaries.',
      why: 'Trains multi-turn tool chains and role-aware refusal (`visitor`/`learner`/`operator`/`auditor`/`sovereign`).',
    },
  },
  {
    id: 'json_schema_ast',
    label: 'JSON Schema AST',
    tip: {
      title: 'Protocol-Agnostic Schema & AST Verifier',
      summary: 'Checks exact JSON argument types, required keys, and shuffled inline tool declarations (BFCL, MCP, OpenAI formats).',
      why: 'Directly fixes Current Edith’s 0.00 zero-shot BFCL score.',
    },
  },
  {
    id: 'when2call_restraint',
    label: 'When2Call Restraint',
    tip: {
      title: '4-Way Restraint & Clarification Verifier',
      summary: 'Rewards answering directly when no tool is needed, asking for missing required args, and declining out-of-scope actions.',
      why: 'Directly fixes Current Edith’s 0.776 `call_when_not` over-calling rate.',
    },
  },
  {
    id: 'au_ratings',
    label: 'AU 7-Tier Ratings',
    tip: {
      title: 'Australian Classification Ratings Verifier (`<G>..<RC>`)',
      summary: 'Scores exact and within-one ordinal accuracy across all 7 AU tiers with balanced per-class recall.',
      why: 'Prevents majority-class `<G>` collapse under RLVR.',
    },
  },
];

const NOT_HASHED = new Set([
  'name', 'ship', 'experiment', 'question', 'fitout', 'charter', 'gpu', 'cards',
  'expedition', 'chartered', 'schema_version', 'profile', 'score_aboard',
  'score_aboard_every', 'params', 'execution',
]);

function sortKeysDeep(val: unknown): unknown {
  if (Array.isArray(val)) return val.map(sortKeysDeep);
  if (val && typeof val === 'object') {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(val as Record<string, unknown>).sort()) {
      out[k] = sortKeysDeep((val as Record<string, unknown>)[k]);
    }
    return out;
  }
  return val;
}

async function computeRunIdClient(spec: Record<string, unknown>): Promise<string> {
  const filtered: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(spec)) {
    if (!NOT_HASHED.has(k) && v !== undefined) filtered[k] = v;
  }
  const canonical = JSON.stringify(sortKeysDeep(filtered));
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const buf = await crypto.subtle.digest('SHA-1', new TextEncoder().encode(canonical));
    return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
  }
  // Fallback deterministic FNV-1a hex if crypto.subtle unavailable (non-HTTPS)
  let h = 0x811c9dc5;
  for (let i = 0; i < canonical.length; i++) {
    h ^= canonical.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

function estimateHullMetrics(
  layers: number,
  width: number,
  heads: number,
  kvHeads: number,
  headDim: number,
  ffnRatio: number,
  vocab: number,
  tokens: LayerToken[],
  moeCfg?: Record<string, unknown> | null,
): { total: number; non_embed: number; fp8_coverage: number } {
  const embed = vocab * width;
  const ffnHidden = Math.max(1, Math.round(width * ffnRatio));
  const isMoe = Boolean(moeCfg && Number(moeCfg.experts ?? 0) > 0);
  const moeExperts = isMoe ? Number(moeCfg?.experts ?? 0) : 0;
  const moeShared = isMoe ? Number(moeCfg?.shared_experts ?? 0) : 0;
  const moeTopK = isMoe ? Math.max(1, Number(moeCfg?.top_k ?? 1)) : 1;
  const moeHidden = isMoe
    ? Number(moeCfg?.expert_hidden ?? Math.max(1, Math.round(ffnHidden / (moeTopK + moeShared))))
    : ffnHidden;
  const moeLatent = isMoe && Number(moeCfg?.latent ?? 0) > 0 ? Number(moeCfg?.latent) : width;
  const moeGated = !isMoe || String(moeCfg?.expert ?? 'gelu') === 'swiglu';
  let nonEmbed = 0;
  let eligible = 0;
  let totalLin = 0;

  const addLinear = (inF: number, outF: number): void => {
    const n = inF * outF;
    nonEmbed += n;
    totalLin += n;
    if (inF % 16 === 0 && outF % 16 === 0) eligible += n;
  };

  for (let i = 0; i < layers; i++) {
    const kind = tokens[i]?.kind ?? 'attn';
    const inner = heads * headDim;
    if (kind === 'gdn') {
      addLinear(width, 3 * inner); // qkv
      addLinear(width, inner); // z_proj
      addLinear(inner, width); // out_proj
      nonEmbed += 2 * width * heads + 3 * inner * 4; // a_proj, b_proj, conv
    } else if (kind === 'mamba') {
      const dInner = 2 * width;
      addLinear(width, 2 * dInner + 64); // in_proj
      addLinear(dInner, width); // out_proj
    } else {
      if (kvHeads === heads) {
        addLinear(width, 3 * inner);
      } else {
        addLinear(width, inner);
        addLinear(width, kvHeads * headDim);
        addLinear(width, kvHeads * headDim);
      }
      addLinear(inner, width);
    }
    if (isMoe) {
      addLinear(width, moeExperts); // router
      if (moeLatent !== width) {
        addLinear(width, moeLatent);
        addLinear(moeLatent, width);
      }
      const mats = moeGated ? 3 : 2;
      for (let e = 0; e < moeExperts; e++) {
        for (let m = 0; m < mats - 1; m++) addLinear(moeLatent, moeHidden);
        addLinear(moeHidden, moeLatent);
      }
      for (let s = 0; s < moeShared; s++) {
        for (let m = 0; m < mats - 1; m++) addLinear(width, moeHidden);
        addLinear(moeHidden, width);
      }
    } else {
      // SwiGLU FFN (gate, up, down)
      addLinear(width, ffnHidden);
      addLinear(width, ffnHidden);
      addLinear(ffnHidden, width);
    }
    nonEmbed += 2 * width; // norms
  }
  nonEmbed += width; // ln_f
  return {
    total: embed + nonEmbed,
    non_embed: nonEmbed,
    fp8_coverage: totalLin > 0 ? eligible / totalLin : 0,
  };
}

function asObj(v: unknown): Record<string, unknown> {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
}

function expandLayers(layers: number, pattern: string | null, positions: string, headDim: number, mixer?: string): LayerToken[] {
  const out: LayerToken[] = [];
  if (!pattern) {
    const isParallel = mixer === 'parallel';
    for (let i = 0; i < layers; i++) {
      out.push({
        idx: i,
        kind: isParallel ? 'mamba' : 'attn',
        label: isParallel ? 'M2+A' : positions === 'nope' ? 'NoPE' : 'GQA',
        tip: isParallel
          ? {
              title: `Layer ${i} · Parallel Mamba-2 + RoPE Attention`,
              summary: `Runs a Mamba-2 state-space branch and a RoPE attention branch side-by-side (head_dim=${headDim}) and sums them.`,
              why: 'Used on Ned Kelly (7m@c7 / 7m@c9); puts Mamba-2 in every single layer.',
            }
          : {
              title: `Layer ${i} · Grouped-Query Attention (${positions.toUpperCase()})`,
              summary: `Full attention layer with head_dim=${headDim} and ${positions.toUpperCase()} positional encoding.`,
              why: 'Quadratic O(T²) sequence cost on every layer.',
            },
      });
    }
    return out;
  }
  const cycle: Omit<LayerToken, 'idx'>[] = [];
  for (const part of pattern.split('+').map((p) => p.trim()).filter(Boolean)) {
    const m = /^(?:(\d+)\s*[xX*]\s*)?\(([^)]+)\)$/.exec(part);
    const count = m && m[1] ? Number(m[1]) : 1;
    const body = (m ? m[2] : part).toLowerCase();
    for (let c = 0; c < count; c++) {
      if (body.startsWith('deltanet')) {
        const neg = body.includes('neg_eigval');
        cycle.push({
          kind: 'gdn',
          label: 'GDN',
          tip: {
            title: `Gated DeltaNet (${neg ? 'β ∈ [0, 2] neg-eigval' : 'β ∈ [0, 1]'}, hd=${headDim})`,
            summary: 'O(T) linear-time associative memory layer with delta-rule state updates and fused `<eos>` causal conv.',
            why: neg
              ? 'Negative eigenvalues (β up to 2) allow Householder state reflections for parity & exact state flips.'
              : 'Standard contractive recurrence.',
          },
        });
      } else if (body.startsWith('mamba')) {
        cycle.push({
          kind: 'mamba',
          label: 'M2',
          tip: {
            title: 'Mamba-2 State-Space Layer',
            summary: 'O(T) selective state-space scan accelerated via fla-core BF16 simple-GLA kernel.',
            why: 'Fast recurrent compression across long sequences.',
          },
        });
      } else if (body.includes('window=')) {
        const wm = /window=(\d+)/.exec(body);
        const w = wm ? wm[1] : '512';
        cycle.push({
          kind: 'swa',
          label: `W${w}`,
          tip: {
            title: `Sliding-Window Attention (window=${w})`,
            summary: `Local RoPE attention attending only to the last ${w} tokens.`,
            why: 'Cuts KV cache & attention compute by ~3× vs full attention.',
          },
        });
      } else {
        const isNope = body.includes('nope');
        cycle.push({
          kind: 'attn',
          label: isNope ? 'NoPE' : 'Attn',
          tip: {
            title: `Global Attention (${isNope ? 'NoPE' : 'RoPE'}, hd=${headDim})`,
            summary: isNope
              ? 'Full attention with NO positional embeddings (NoPE) — relies on preceding causal DeltaNet/conv layers for order.'
              : 'Full global attention with RoPE positional embeddings.',
            why: isNope ? 'Eliminates RoPE extrapolation decay at 8k–16k+ context.' : 'Anchors global retrieval.',
          },
        });
      }
    }
  }
  const safeCycle = cycle.length ? cycle : [{ kind: 'attn' as const, label: 'Attn', tip: FIELD_TIPS['model.pattern'] }];
  for (let i = 0; i < layers; i++) {
    const t = safeCycle[i % safeCycle.length];
    out.push({ idx: i, ...t });
  }
  return out;
}

/** Instant hover & keyboard-focus popover rendered in a fixed viewport-clamped portal (never clipped by navbar or scroll containers). */
function renderInlineCode(text: string): ReactNode {
  const parts = text.split(/(`[^`]+`)/g);
  if (parts.length === 1) return text;
  return parts.map((part, idx) =>
    part.startsWith('`') && part.endsWith('`') && part.length > 2 ? (
      <code key={idx}>{part.slice(1, -1)}</code>
    ) : (
      part
    ),
  );
}

function Tip({ tip, children }: { tip: ConceptTip; children: ReactNode; align?: 'left' | 'right' }) {
  const triggerRef = useRef<HTMLSpanElement | null>(null);
  const [coords, setCoords] = useState<{ top: number; left: number; placeBelow: boolean } | null>(null);

  const show = useCallback(() => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const tipWidth = Math.min(320, window.innerWidth - 24);
    const estHeight = 160;
    const headerClearance = 104; // clear sticky top navbar + breadcrumb bar
    const placeBelow = rect.top < estHeight + headerClearance;
    const top = placeBelow ? Math.min(window.innerHeight - 24, rect.bottom + 8) : Math.max(headerClearance, rect.top - 8);
    const left = Math.max(12, Math.min(rect.left, window.innerWidth - tipWidth - 12));
    setCoords({ top, left, placeBelow });
  }, []);

  const hide = useCallback(() => setCoords(null), []);

  useShortcut(coords ? 'escape' : null, () => setCoords(null), { allowInInput: true, description: 'Hide the tip' });

  return (
    <span
      ref={triggerRef}
      className="ff-tip"
      tabIndex={0}
      onMouseEnter={show}
      onMouseLeave={hide}
      onBlur={hide}
      onClick={hide}
    >
      {children}
      {coords && typeof document !== 'undefined'
        ? createPortal(
            <span
              className={`ff-tipbox ff-tipbox-fixed${coords.placeBelow ? ' below' : ' above'}`}
              role="tooltip"
              style={{ top: `${coords.top}px`, left: `${coords.left}px`, pointerEvents: 'none' }}
            >
              <strong className="ff-tiptitle">{renderInlineCode(tip.title)}</strong>
              <span className="ff-tipsum">{renderInlineCode(tip.summary)}</span>
              {tip.why ? <span className="ff-tipwhy">{renderInlineCode(tip.why)}</span> : null}
            </span>,
            document.body,
          )
        : null}
    </span>
  );
}

function Factory({ schema, schemaVersion, examples, scratchOnly = false }: Props) {
  const [shipClassId, setShipClassId] = useState<ShipClassId>('edith-70m');
  const [baseId, setBaseId] = useState<BaseId>('base-b');
  const [fitoutId, setFitoutId] = useState<FitoutId>('pretrain');
  const [spec, setSpec] = useState<Record<string, unknown>>(() => composeShipSpec('base-b', 'pretrain', 'edith-70m'));
  const [preflight, setPreflight] = useState<PreflightResult | null>(null);
  const [clientRunId, setClientRunId] = useState<string>('');
  const [note, setNote] = useState('');
  const [showCompare, setShowCompare] = useState(true);
  const [showJson, setShowJson] = useState(true);
  const [openWings, setOpenWings] = useState<Set<string>>(() => new Set());
  const [wingView, setWingView] = useState<'drawn' | 'weighted' | 'stage-0' | 'stage-1' | 'stage-2'>('drawn');
  const [screenConfirmOpen, setScreenConfirmOpen] = useState(false);
  const [screenLaunching, setScreenLaunching] = useState(false);
  const [screenError, setScreenError] = useState('');
  const [screenStatus, setScreenStatus] = useState<HullScreenStatus | null>(null);
  const [charteredBaseBSpec, setCharteredBaseBSpec] = useState<Record<string, unknown> | null>(null);
  const [sailConfirmOpen, setSailConfirmOpen] = useState(false);
  const [registering, setRegistering] = useState(false);
  const [registerResult, setRegisterResult] = useState<{
    registered: boolean;
    run_id?: string;
    name?: string;
    tagged_documents?: number;
    job?: { job_id?: string; position?: number; lane?: string; error?: string } | null;
    error?: string;
    login?: boolean;
  } | null>(null);
  const userTouchedSpec = useRef(false);
  const login = useLogin();
  const founderQuotaUsd = login?.monthly_credit_usd && login.monthly_credit_usd > 0 ? login.monthly_credit_usd : 500;
  const libraryApi = useApi<LibraryPlanData>('/api/wings/library', 300000);

  // Load the exact chartered commercial-clean Edith Base B (`70m@c30`) spec from `/api/factory/templates`
  // so launching Base B from `/ends-of-invention/factory` uses the verified 43-stage, Unified-32k spec (`7a7906b189fa`).
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await fetch('/api/factory/templates', { credentials: 'same-origin', cache: 'no-store' });
        if (!res.ok) return;
        const data = (await res.json()) as { templates?: Array<{ id: string; spec?: Record<string, unknown> }> };
        const hit = data.templates?.find((t) => t.id === '70m-c30-edith-base-b');
        if (active && hit?.spec) {
          const clone = JSON.parse(JSON.stringify(hit.spec)) as Record<string, unknown>;
          setCharteredBaseBSpec(clone);
          if (!userTouchedSpec.current) {
            setSpec(clone);
            setNote('Loaded chartered Edith Base B (70m@c30 · Commercial · Unified 32k · 48B).');
          }
        }
      } catch {
        // backend may be offline in static preview
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const refreshScreenStatus = useCallback(async () => {
    try {
      const res = await fetch('/api/factory/hull-screen/status', { credentials: 'same-origin', cache: 'no-store' });
      if (res.ok) {
        const data = (await res.json()) as HullScreenStatus;
        setScreenStatus(data);
      }
    } catch {
      // backend may be offline
    }
  }, []);

  useEffect(() => {
    void refreshScreenStatus();
  }, [refreshScreenStatus]);

  useEffect(() => {
    if (!screenStatus?.has_screen || !screenStatus.active_machines) return;
    const id = window.setInterval(() => {
      void refreshScreenStatus();
    }, 8000);
    return () => window.clearInterval(id);
  }, [screenStatus?.has_screen, screenStatus?.active_machines, refreshScreenStatus]);

  const toggleOpenWing = (k: string): void => {
    setOpenWings((prev) => {
      const next = new Set(prev);
      if (next.has(k)) next.delete(k);
      else next.add(k);
      return next;
    });
  };

  const shipClass = useMemo(
    () => SHIP_CLASSES.find((c) => c.id === shipClassId) ?? SHIP_CLASSES[0],
    [shipClassId],
  );

  const confirmAndLaunchScreen = useCallback(async () => {
    if (!shipClass.hullScreen) return;
    setScreenLaunching(true);
    setScreenError('');
    try {
      const res = await fetch('/api/factory/hull-screen/launch', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          ship: shipClassId,
          quote_usd: shipClass.hullScreen.estTotalUsd,
          hard_cap_usd: shipClass.hullScreen.hardCapUsd,
          confirmed: true,
        }),
      });
      const data = (await res.json().catch(() => ({}))) as {
        launched?: boolean;
        error?: string;
        screen_id?: string;
        status?: HullScreenStatus;
      };
      if (!res.ok || !data.launched) {
        setScreenError(data.error || `Launch failed (${res.status} ${res.statusText})`);
        if (data.status) setScreenStatus(data.status);
        return;
      }
      setScreenConfirmOpen(false);
      if (data.status) setScreenStatus(data.status);
      else void refreshScreenStatus();
      setNote(`Launched 3-arm hull screen (${data.screen_id}) on Vast.ai ($${shipClass.hullScreen.estTotalUsd.toFixed(2)} est).`);
    } catch (err) {
      setScreenError(err instanceof Error ? err.message : 'Could not reach backend to launch screen.');
    } finally {
      setScreenLaunching(false);
    }
  }, [shipClass, shipClassId, refreshScreenStatus]);

  const selectShipClass = useCallback(
    (nextClass: ShipClassId) => {
      userTouchedSpec.current = true;
      setSailConfirmOpen(false);
      setRegisterResult(null);
      const nextFitout: FitoutId = baseId === 'base-a' && fitoutId === 'pretrain' ? 'rocket-rlvr' : fitoutId;
      setShipClassId(nextClass);
      setFitoutId(nextFitout);
      if (nextClass === 'edith-70m' && baseId === 'base-b' && nextFitout === 'pretrain' && charteredBaseBSpec) {
        setSpec(JSON.parse(JSON.stringify(charteredBaseBSpec)) as Record<string, unknown>);
        setNote('Loaded chartered Edith Base B (70m@c30 · Commercial · Unified 32k · 48B).');
        return;
      }
      setSpec(composeShipSpec(baseId, nextFitout, nextClass));
      const c = SHIP_CLASSES.find((x) => x.id === nextClass)!;
      setNote(`Switched shipyard to ${c.label}.`);
    },
    [baseId, fitoutId, charteredBaseBSpec],
  );

  const selectBase = useCallback(
    (nextBase: BaseId) => {
      userTouchedSpec.current = true;
      setSailConfirmOpen(false);
      setRegisterResult(null);
      // Base A is already built; default to Rocket RLVR if user was on Pretrain
      const nextFitout: FitoutId = nextBase === 'base-a' && fitoutId === 'pretrain' ? 'rocket-rlvr' : fitoutId;
      setBaseId(nextBase);
      setFitoutId(nextFitout);
      if (shipClassId === 'edith-70m' && nextBase === 'base-b' && nextFitout === 'pretrain' && charteredBaseBSpec) {
        setSpec(JSON.parse(JSON.stringify(charteredBaseBSpec)) as Record<string, unknown>);
        setNote('Loaded chartered Edith Base B (70m@c30 · Commercial · Unified 32k · 48B).');
        return;
      }
      setSpec(composeShipSpec(nextBase, nextFitout, shipClassId));
      const b = shipClass.bases.find((x) => x.id === nextBase)!;
      const f = FITOUT_OPTIONS.find((x) => x.id === nextFitout)!;
      setNote(`${b.label} (${b.phrase}) + ${f.label}.`);
    },
    [fitoutId, shipClass, shipClassId, charteredBaseBSpec],
  );

  const selectFitout = useCallback(
    (nextFitout: FitoutId) => {
      userTouchedSpec.current = true;
      setSailConfirmOpen(false);
      setRegisterResult(null);
      setFitoutId(nextFitout);
      if (shipClassId === 'edith-70m' && baseId === 'base-b' && nextFitout === 'pretrain' && charteredBaseBSpec) {
        setSpec(JSON.parse(JSON.stringify(charteredBaseBSpec)) as Record<string, unknown>);
        setNote('Loaded chartered Edith Base B (70m@c30 · Commercial · Unified 32k · 48B).');
        return;
      }
      setSpec(composeShipSpec(baseId, nextFitout, shipClassId));
      const b = shipClass.bases.find((x) => x.id === baseId)!;
      const f = FITOUT_OPTIONS.find((x) => x.id === nextFitout)!;
      setNote(`${b.label} + ${f.label} (${f.phrase}).`);
    },
    [baseId, shipClass, shipClassId, charteredBaseBSpec],
  );

  const submitFactoryRegister = useCallback(
    async (sail: boolean) => {
      setRegistering(true);
      setRegisterResult(null);
      try {
        const res = await fetch('/api/factory/register', {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ spec, sail, mode: 'advanced' }),
        });
        const data = (await res.json().catch(() => ({}))) as {
          registered?: boolean;
          run_id?: string;
          name?: string;
          tagged_documents?: number;
          job?: { job_id?: string; position?: number; lane?: string; error?: string } | null;
          error?: string;
          login?: boolean;
        };
        if (!res.ok || !data.registered) {
          setRegisterResult({
            registered: false,
            error: data.error || `Request failed (${res.status} ${res.statusText})`,
            login: data.login,
          });
          return;
        }
        setSailConfirmOpen(false);
        setRegisterResult({
          registered: true,
          run_id: data.run_id,
          name: data.name,
          tagged_documents: data.tagged_documents,
          job: data.job,
        });
        setNote(
          sail && data.job && !data.job.error
            ? `Queued ${data.name} (${(data.run_id || '').slice(0, 12)}) on ${data.job.lane || 'vast'} lane (position #${data.job.position ?? 0}).`
            : `Registered ${data.name} (${(data.run_id || '').slice(0, 12)}).`,
        );
      } catch (err) {
        setRegisterResult({
          registered: false,
          error: err instanceof Error ? err.message : 'Could not reach backend to register voyage.',
        });
      } finally {
        setRegistering(false);
      }
    },
    [spec],
  );

  // Derived sections
  const model = asObj(spec.model);
  const optim = asObj(spec.optim);
  const exec = asObj(spec.execution);
  const evalSpec = asObj(spec.eval);
  const evalLight = evalSpec.light ? asObj(evalSpec.light) : null;
  const evalTests = Array.isArray(evalSpec.evaluators) ? (evalSpec.evaluators as string[]) : [];
  const evalEverySteps = Number(evalSpec.every_steps ?? 5000);
  const evalLightSteps = evalLight?.every_steps ? Number(evalLight.every_steps) : 0;
  const evalSet = Array.isArray(evalSpec.sets) && evalSpec.sets.length > 0 ? String(evalSpec.sets[0]) : 'lists/hole-cards-unseen.csv';
  const scoreAboardEvery = Number(spec.score_aboard_every ?? 1);
  const seededFrom = spec.seeded_from ? asObj(spec.seeded_from) : null;
  const rl = spec.rl ? asObj(spec.rl) : null;
  const decayActive = fitoutId === 'decay-soup' || seededFrom !== null;
  const phases = Array.isArray(spec.phases) ? (spec.phases as Record<string, unknown>[]) : null;
  const decisionLoss = optim.decision_loss ? asObj(optim.decision_loss) : null;
  const firstSlot = decisionLoss && Array.isArray(decisionLoss.slots) ? asObj(decisionLoss.slots[0]) : null;

  const layers = Number(model.layers ?? 10);
  const width = Number(model.width ?? 512);
  const heads = Number(model.heads ?? 8);
  const kvHeads = Number(model.kv_heads ?? 2);
  const headDim = Number(model.head_dim ?? Math.floor(width / Math.max(1, heads)));
  const ffnRatio = Number(model.ffn_ratio ?? 4.75);
  const pattern = typeof model.pattern === 'string' ? model.pattern : null;
  const positions = String(model.positions ?? 'rope');

  const mixer = typeof model.mixer === 'string' ? model.mixer : undefined;
  const layerTokens = useMemo(
    () => expandLayers(layers, pattern, positions, headDim, mixer),
    [layers, pattern, positions, headDim, mixer],
  );
  const vocabSize = Number(asObj(spec.tokeniser).vocab ?? shipClass.vocab);
  const feedForward = String(model.feed_forward ?? 'swiglu');
  const moeCfg = feedForward === 'moe' && model.moe ? asObj(model.moe) : null;
  const clientMetrics = useMemo(
    () => estimateHullMetrics(layers, width, heads, kvHeads, headDim, ffnRatio, vocabSize, layerTokens, moeCfg),
    [layers, width, heads, kvHeads, headDim, ffnRatio, vocabSize, layerTokens, moeCfg],
  );

  // Helper updaters
  const targetContext =
    phases && phases.length > 0
      ? Number(phases[phases.length - 1].context ?? model.context ?? 4096)
      : Number(model.context ?? 4096);

  const setTargetContext = (ctx: number): void => {
    setSpec((prev) => {
      const next = { ...prev };
      if (Array.isArray(prev.phases) && prev.phases.length > 0) {
        const updated = [...(prev.phases as Record<string, unknown>[])];
        updated[updated.length - 1] = { ...updated[updated.length - 1], context: ctx };
        next.phases = updated;
      } else {
        next.model = { ...asObj(prev.model), context: ctx };
      }
      return next;
    });
  };

  const setModelField = (key: string, value: unknown): void => {
    setSpec((prev) => {
      const m = { ...asObj(prev.model) };
      if (value === null || value === undefined || value === '') delete m[key];
      else m[key] = value;
      return { ...prev, model: m };
    });
  };

  const applyHull = (hull: HullOption): void => {
    setSpec((prev) => {
      const m: Record<string, unknown> = {
        ...asObj(prev.model),
        layers: hull.layers,
        width: hull.width,
        heads: hull.heads,
        kv_heads: hull.kv_heads,
        head_dim: hull.head_dim,
        ffn_ratio: hull.ffn_ratio,
        positions: hull.positions,
        feed_forward: hull.feed_forward ?? 'swiglu',
      };
      if (hull.pattern) m.pattern = hull.pattern;
      else delete m.pattern;
      if (hull.feed_forward === 'moe' && hull.moe) {
        m.moe = JSON.parse(JSON.stringify(hull.moe));
        delete m.ffn_ratio;
      } else {
        delete m.moe;
      }
      return { ...prev, model: m };
    });
  };

  const setExecField = (key: string, value: unknown): void => {
    setSpec((prev) => {
      const e = { ...asObj(prev.execution) };
      if (value === null || value === undefined) delete e[key];
      else e[key] = value;
      return { ...prev, execution: e };
    });
  };

  const togglePhases = (enabled: boolean): void => {
    setSpec((prev) => {
      const next = { ...prev };
      if (enabled) {
        next.phases = JSON.parse(JSON.stringify(THREE_STAGE_PHASES));
        next.model = { ...asObj(prev.model), context: 2048 };
      } else {
        delete next.phases;
        next.model = { ...asObj(prev.model), context: 4096 };
      }
      return next;
    });
  };

  const setPhaseField = (idx: number, key: string, value: unknown): void => {
    setSpec((prev) => {
      if (!Array.isArray(prev.phases) || !prev.phases[idx]) return prev;
      const updated = [...(prev.phases as Record<string, unknown>[])];
      const item = { ...updated[idx] };
      if (value === null || value === undefined) delete item[key];
      else item[key] = value;
      updated[idx] = item;
      return { ...prev, phases: updated };
    });
  };

  const toggleDecisionLoss = (enabled: boolean): void => {
    setSpec((prev) => {
      const o = { ...asObj(prev.optim) };
      if (enabled) {
        o.decision_loss = JSON.parse(JSON.stringify(DEFAULT_DECISION_LOSS));
      } else {
        delete o.decision_loss;
      }
      return { ...prev, optim: o };
    });
  };

  const setDecisionSlotField = (key: string, value: number): void => {
    setSpec((prev) => {
      const o = { ...asObj(prev.optim) };
      const dl = { ...asObj(o.decision_loss) };
      const slots = Array.isArray(dl.slots) ? [...(dl.slots as Record<string, unknown>[])] : [];
      if (slots[0]) slots[0] = { ...slots[0], [key]: value };
      dl.slots = slots;
      o.decision_loss = dl;
      return { ...prev, optim: o };
    });
  };

  const toggleDecaySoup = (enabled: boolean): void => {
    if (enabled) {
      if (rl) {
        setSpec((prev) => ({
          ...prev,
          seeded_from: { run: `${activeBase.code}-soup`, mode: 'weights', lr_scale: 0.2 },
        }));
      } else {
        selectFitout('decay-soup');
      }
    } else {
      setSpec((prev) => {
        const next = { ...prev };
        delete next.seeded_from;
        const o = { ...asObj(prev.optim) };
        delete o.loss_mask;
        next.optim = o;
        return next;
      });
    }
  };

  const setSeededField = (key: string, value: unknown): void => {
    setSpec((prev) => ({ ...prev, seeded_from: { ...asObj(prev.seeded_from), [key]: value } }));
  };

  const setOptimField = (key: string, value: unknown): void => {
    setSpec((prev) => {
      const o = { ...asObj(prev.optim) };
      if (value === null || value === undefined || value === '') delete o[key];
      else o[key] = value;
      return { ...prev, optim: o };
    });
  };

  const toggleRL = (enabled: boolean): void => {
    setSpec((prev) => {
      const next = { ...prev };
      if (enabled) next.rl = JSON.parse(JSON.stringify(DEFAULT_RL_BLOCK));
      else delete next.rl;
      return next;
    });
  };

  const setRLField = (key: string, value: unknown): void => {
    setSpec((prev) => ({ ...prev, rl: { ...asObj(prev.rl), [key]: value } }));
  };

  const toggleVerifier = (vid: string): void => {
    const current = Array.isArray(rl?.verifiers) ? (rl.verifiers as string[]) : [];
    const next = current.includes(vid) ? current.filter((v) => v !== vid) : [...current, vid];
    setRLField('verifiers', next);
  };

  const setEvalField = (key: string, value: unknown): void => {
    setSpec((prev) => {
      const ev = { ...asObj(prev.eval) };
      if (value === null || value === undefined) delete ev[key];
      else ev[key] = value;
      return { ...prev, eval: ev };
    });
  };

  const toggleEvalTest = (testId: string): void => {
    const next = evalTests.includes(testId) ? evalTests.filter((id) => id !== testId) : [...evalTests, testId];
    setEvalField('evaluators', next);
  };

  const applyEvalPreset = (preset: EvalPresetOption): void => {
    setSpec((prev) => ({
      ...prev,
      eval: {
        ...asObj(prev.eval),
        evaluators: [...preset.evaluators],
      },
    }));
    setNote(`Loaded eval suite: ${preset.label} (${preset.evaluators.length} tests).`);
  };

  const setLightEvalSteps = (steps: number): void => {
    if (steps <= 0) {
      setEvalField('light', null);
    } else {
      setEvalField('light', { every_steps: steps, evaluators: ['ce_bpb'] });
    }
  };

  const setScoreAboardEvery = (n: number): void => {
    setSpec((prev) => {
      const next = { ...prev };
      if (n <= 1) delete next.score_aboard_every;
      else next.score_aboard_every = n;
      return next;
    });
  };

  // Document + client-side schema check
  const doc = useMemo<Record<string, unknown>>(() => ({ schema_version: schemaVersion, ...spec }), [spec, schemaVersion]);
  const found: Problem[] = useMemo(() => problems(doc, schema), [doc, schema]);
  const text = useMemo(() => JSON.stringify(doc, null, 2) + '\n', [doc]);
  const fileName = `${String(spec.name || 'edith-ship').replace(/[^\w.@-]+/g, '-') || 'edith-ship'}.json`;

  // Instant client-side SHA-1 run_id + optional live meta-device preflight override
  useEffect(() => {
    let cancelled = false;
    void computeRunIdClient(spec).then((id) => {
      if (!cancelled) setClientRunId(id);
    });
    return () => {
      cancelled = true;
    };
  }, [spec]);

  const runPreflight = useCallback(async (payload: Record<string, unknown>) => {
    try {
      const res = await fetch('/api/factory/inspect', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ spec: payload }),
      });
      if (res.ok) {
        const data = (await res.json()) as PreflightResult;
        setPreflight(data);
      } else {
        setPreflight(null);
      }
    } catch {
      setPreflight(null);
    }
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void runPreflight(spec);
    }, 260);
    return () => window.clearTimeout(timer);
  }, [spec, runPreflight]);

  const copy = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(text);
      setNote('Copied ship spec JSON to clipboard.');
    } catch {
      setNote('Clipboard unavailable — select and copy from the JSON preview.');
    }
  };

  const save = (): void => {
    const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = fileName;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const openFile = async (file: File): Promise<void> => {
    try {
      const body = await file.text();
      if (/\.ya?ml$/i.test(file.name)) {
        const parsed = parseSpecYaml(body);
        setSpec({ name: String(parsed.name || file.name.replace(/\.ya?ml$/i, '')), ...parsed });
      } else {
        setSpec(JSON.parse(body) as Record<string, unknown>);
      }
      setNote(`Opened ${file.name}.`);
    } catch (e) {
      setNote(`Could not open ${file.name}: ${e instanceof Error ? e.message : 'invalid file'}.`);
    }
  };

  const activeBase = useMemo(
    () => shipClass.bases.find((b) => b.id === baseId) ?? shipClass.bases[0],
    [shipClass, baseId],
  );
  const hullLocked = baseId === 'base-a' || fitoutId !== 'pretrain';
  const contextEditable = !hullLocked || fitoutId === 'decay-soup';
  // Fred Emery (500M) is experiments-only for now: no Base A vs Base B UI, just the five hull experiments (1 December;
  // the 300m's four arms became the 500m's five on 10 December, decision 605).
  const experimentsOnly = shipClassId === 'emery-500m';
  const baseName = experimentsOnly ? shipClass.shortName : activeBase.label;
  const activeHullId =
    shipClass.hulls.find(
      (h) =>
        h.pattern === pattern &&
        h.layers === layers &&
        h.width === width &&
        (h.feed_forward ?? 'swiglu') === feedForward,
    )?.id ?? 'custom';
  const ffnHidden = moeCfg ? Number(moeCfg.expert_hidden ?? Math.round(width * ffnRatio)) : Math.round(width * ffnRatio);
  const alignVal = exec.tensor_core_align ? Number(exec.tensor_core_align) : null;
  const ffnAligned = alignVal ? ffnHidden % alignVal === 0 : ffnHidden % 16 === 0;

  return (
    <div className="factory">
      <header className="ff-head">
        <div className="ff-headrow">
          <h1 className="pagetitle">
            Factory <span className="q">{shipClass.label} Shipbuilder — hover any option or concept to see why it exists</span>
          </h1>
          <div className="ff-head-actions">
            <Tip tip={shipClass.tip} align="right">
              <label className="ff-class-wrap">
                <span className="ff-class-lbl">Ship</span>
                <Select
                  className="ff-class-select"
                  aria-label="Choose ship class"
                  value={shipClassId}
                  onChange={(e) => selectShipClass(e.target.value as ShipClassId)}
                >
                  {SHIP_CLASSES.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label}
                    </option>
                  ))}
                </Select>
              </label>
            </Tip>
            {!experimentsOnly ? (
              <button type="button" className="ff-btn quiet" onClick={() => setShowCompare((s) => !s)}>
                {showCompare ? 'Hide Base A vs B' : 'Compare Base A vs B'}
              </button>
            ) : null}
          </div>
        </div>
      </header>

      {/* Gated notice for 500M Fred Emery */}
      {shipClass.gated ? (
        <div className="ff-gatebar" role="status">
          <span className="ff-badge locked">Hard Gate</span>
          <span>{shipClass.gated}</span>
        </div>
      ) : null}

      {/* 1. Base Selector (Top): Choose Base A or Base B — hidden for Fred Emery, which is experiments-only */}
      {!experimentsOnly ? (
        <section className="ff-topbase" aria-label="Choose base hull">
          <div className="ff-steplbl">
            <span className="smallcaps">Choose Base ({shipClass.shortName} {shipClass.sizeLabel})</span>
            <span className="ff-hint-inline">select the foundation hull — post-training (Decay, Soup, RLVR) is configured in Section 2 below</span>
          </div>
          <div className="ff-bases">
            {shipClass.bases.map((b) => {
              const active = baseId === b.id;
              return (
                <Tip key={b.id} tip={b.tip}>
                  <button
                    type="button"
                    className={`ff-preset${active ? ' active' : ''}`}
                    onClick={() => selectBase(b.id)}
                  >
                    <div className="ff-preset-top">
                      <span className="ff-preset-name">{b.label}</span>
                      <span className={`ff-badge${b.id === 'base-b' ? ' good' : ''}`}>{b.status}</span>
                    </div>
                    <div className="ff-preset-phrase">{b.phrase}</div>
                    <div className="ff-preset-meta">
                      <span>{b.code}</span>
                      <span>{b.stats.params}</span>
                      <span>{b.stats.tokensPerParam}</span>
                      <span>{b.stats.context}</span>
                      <span>{b.stats.speed}</span>
                    </div>
                  </button>
                </Tip>
              );
            })}
          </div>
        </section>
      ) : null}

      {/* 2. Side-by-Side Base A vs Base B Comparison Strip */}
      {showCompare && !experimentsOnly ? (
        <section className="ff-compare bay" aria-label={`${shipClass.shortName} Base A vs Base B`}>
          <div className="ff-compare-head">
            <span className="smallcaps">
              {shipClass.bases[0].label} ({shipClass.bases[0].code}) → {shipClass.bases[1].label} ({shipClass.bases[1].code})
            </span>
            <span className="ff-hint-inline">hover any upgrade for details</span>
          </div>
          <div className="ff-compare-grid">
            {shipClass.comparison.map((row) => (
              <Tip key={row.aspect} tip={row.tip}>
                <div className="ff-compare-card">
                  <div className="ff-compare-aspect">{row.aspect}</div>
                  <div className="ff-compare-old">{row.current}</div>
                  <div className="ff-compare-arrow">↓</div>
                  <div className="ff-compare-new">{row.next}</div>
                </div>
              </Tip>
            ))}
          </div>
        </section>
      ) : null}

      {/* 3. Main 2-Column Workspace: Simple Guided Controls (Left) + Live Blueprint & Preflight (Right) */}
      <div className="ff-main">
        <div className="ff-controls">
          {/* Card 1: Hull & Layer Pattern */}
          <section className={`ff-card bay${hullLocked ? ' ff-card-locked' : ''}`}>
            <div className="ff-cardhead">
              <Tip tip={FIELD_TIPS['model.pattern']}>
                <h2 className="ff-cardtitle">{experimentsOnly ? '1. Hull Experiments' : '1. Hull & Layer Pattern'}</h2>
              </Tip>
              <div className="ff-cardhead-right">
                {hullLocked ? (
                  <Tip
                    tip={{
                      title: `Hull locked to ${baseName}${experimentsOnly ? '' : ` (${activeBase.code})`}`,
                      summary:
                        baseId === 'base-a'
                          ? `${activeBase.label} is already pretrained, so its layer stack and dimensions cannot be changed — only Fit-Out settings apply.`
                          : experimentsOnly
                            ? `Fit-Out (${fitoutId}) branches from a trained ${shipClass.shortName} checkpoint, so the experiment's hull dimensions stay fixed.`
                            : `Fit-Out (${fitoutId}) branches from an existing ${activeBase.code} checkpoint, so hull dimensions stay fixed.`,
                      why: experimentsOnly
                        ? 'Choose Pretrain Base to design or edit the experiment hull.'
                        : 'Switch to Base B + Pretrain Base to design or edit a new hull.',
                    }}
                    align="right"
                  >
                    <span className="ff-badge locked">{experimentsOnly ? 'Locked to hull' : `Locked to ${activeBase.code}`}</span>
                  </Tip>
                ) : null}
                <span className="ff-cardsub">
                  {layers}L · w={width} · hd={headDim} · FFN={ffnHidden} ({ffnAligned ? 'aligned' : 'unaligned'})
                </span>
              </div>
            </div>

            {!hullLocked ? (
              <div className="ff-segrow">
                {shipClass.hulls.map((h) => (
                  <Tip key={h.id} tip={h.tip}>
                    <button
                      type="button"
                      className={`ff-seg${activeHullId === h.id ? ' active' : ''}`}
                      onClick={() => applyHull(h)}
                    >
                      <span>{h.label}</span>
                      <span className="ff-segbadge">{h.badge}</span>
                      {experimentsOnly && h.estimate ? (
                        <span className="ff-seg-est">
                          ~${h.estimate.usd} · {h.estimate.hours}
                        </span>
                      ) : null}
                    </button>
                  </Tip>
                ))}
              </div>
            ) : (
              <div className="ff-lockbar">
                <span>
                  Architecture is fixed to <strong>{baseName}</strong>
                  {experimentsOnly ? '' : <> (<code>{activeBase.code}</code>)</>}. Hover any layer below to inspect it.
                </span>
                <button
                  type="button"
                  className="ff-btn quiet"
                  onClick={() => {
                    setBaseId('base-b');
                    setFitoutId('pretrain');
                    setSpec(composeShipSpec('base-b', 'pretrain', shipClassId));
                    setNote(
                      experimentsOnly
                        ? `Switched to ${shipClass.shortName} Pretrain Base to edit the experiment hull.`
                        : `Switched to ${shipClass.shortName} Base B + Pretrain Base to edit the hull.`,
                    );
                  }}
                >
                  {experimentsOnly ? 'Edit Hull →' : 'Edit on Base B →'}
                </button>
              </div>
            )}

            {/* Visual Layer Stack Ribbon */}
            <div className="ff-ribbon" aria-label="Layer stack">
              {layerTokens.map((lt) => (
                <Tip key={lt.idx} tip={lt.tip}>
                  <div className={`ff-layer ff-layer-${lt.kind}`}>
                    <span className="ff-layer-idx">{lt.idx}</span>
                    <span className="ff-layer-lbl">{lt.label}</span>
                  </div>
                </Tip>
              ))}
            </div>

            <div className="ff-numgrid">
              <label className="ff-field">
                <Tip tip={FIELD_TIPS['model.layers']}>
                  <span className="ff-lbl">Layers</span>
                </Tip>
                <input
                  type="number"
                  min={1}
                  max={64}
                  disabled={hullLocked}
                  value={layers}
                  onChange={(e) => setModelField('layers', Math.max(1, Number(e.target.value) || 1))}
                />
              </label>
              <label className="ff-field">
                <Tip tip={FIELD_TIPS['model.width']}>
                  <span className="ff-lbl">Width</span>
                </Tip>
                <input
                  type="number"
                  step={64}
                  min={64}
                  disabled={hullLocked}
                  value={width}
                  onChange={(e) => setModelField('width', Math.max(64, Number(e.target.value) || 64))}
                />
              </label>
              <label className="ff-field">
                <Tip tip={FIELD_TIPS['model.heads']}>
                  <span className="ff-lbl">Heads</span>
                </Tip>
                <input
                  type="number"
                  min={1}
                  disabled={hullLocked}
                  value={heads}
                  onChange={(e) => setModelField('heads', Math.max(1, Number(e.target.value) || 1))}
                />
              </label>
              <label className="ff-field">
                <Tip tip={FIELD_TIPS['model.kv_heads']}>
                  <span className="ff-lbl">KV Heads</span>
                </Tip>
                <input
                  type="number"
                  min={1}
                  disabled={hullLocked}
                  value={kvHeads}
                  onChange={(e) => setModelField('kv_heads', Math.max(1, Number(e.target.value) || 1))}
                />
              </label>
              <label className="ff-field">
                <Tip tip={FIELD_TIPS['model.head_dim']}>
                  <span className="ff-lbl">Head Dim</span>
                </Tip>
                <input
                  type="number"
                  step={16}
                  min={16}
                  disabled={hullLocked}
                  value={headDim}
                  onChange={(e) => setModelField('head_dim', Math.max(16, Number(e.target.value) || 64))}
                />
              </label>
              <label className="ff-field">
                <Tip tip={FIELD_TIPS['model.ffn_ratio']}>
                  <span className="ff-lbl">FFN Ratio</span>
                </Tip>
                <input
                  type="number"
                  step={0.125}
                  min={1}
                  disabled={hullLocked}
                  value={ffnRatio}
                  onChange={(e) => setModelField('ffn_ratio', Math.max(1, Number(e.target.value) || 2.7))}
                />
              </label>
            </div>

            {/* Tokeniser selector + Experiments link */}
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'flex-end',
                justifyContent: 'space-between',
                gap: 12,
                marginTop: 14,
                paddingTop: 12,
                borderTop: '1px dashed rgba(201, 162, 74, 0.2)',
              }}
            >
              <label className="ff-field" style={{ minWidth: 280, flex: '1 1 280px' }}>
                <span className="ff-lbl">Tokeniser (Vocab &amp; Encoding)</span>
                <Select
                  value={`${String(asObj(spec.tokeniser).kind ?? 'byte-bpe')}:${vocabSize}`}
                  onChange={(e) => {
                    const [kind, vStr] = e.target.value.split(':');
                    const vocab = Number(vStr) || 32768;
                    setSpec((prev) => ({
                      ...prev,
                      tokeniser: { ...asObj(prev.tokeniser), kind, vocab },
                    }));
                  }}
                >
                  <option value="spm-bpe:8192">Lean 8k SPM-BPE (8,192 · Ned Kelly 7M)</option>
                  <option value="spm-bpe:16384">Balanced 16k SPM-BPE (16,384 · Legacy Edith Base A)</option>
                  <option value="byte-bpe:32768">Unified 32k Byte-BPE (32,768 · Recommended 70M &amp; 500M · HF/GGUF parity)</option>
                  <option value="spm-bpe:32768">Wide 32k SPM-BPE (32,768 · SentencePiece)</option>
                  <option value="byte-bpe:49152">Technical 49k Byte-BPE (49,152 · On-Premise 1B)</option>
                  <option value="byte-bpe:65536">Frontier 65k Byte-BPE (65,536 · Cloud &gt;1B)</option>
                </Select>
              </label>
              <a
                href="/factory/experiments"
                className="ff-btn"
                style={{ textDecoration: 'none', whiteSpace: 'nowrap' }}
              >
                Compare hulls or tokenisers in Experiments →
              </a>
            </div>

            {/* 3-Arm Fixed-Cost Hull Screen (Edith 70M Base B only — Base A is already built & signed off) */}
            {shipClass.hullScreen && baseId !== 'base-a' ? (
              <div className="ff-screen">
                <div className="ff-screen-head">
                  <div>
                    <div className="ff-screen-title">
                      <span className="smallcaps">{shipClass.hullScreen.title}</span>
                      <span className="ff-badge good">
                        ~${shipClass.hullScreen.estTotalUsd.toFixed(2)} est · ${shipClass.hullScreen.hardCapUsd.toFixed(2)} cap
                      </span>
                    </div>
                    <p className="ff-screen-sub">{shipClass.hullScreen.subtitle}</p>
                  </div>
                  <div className="ff-screen-actions">
                    <a className="ff-winglink" href="/settings/training">
                      ~{((shipClass.hullScreen.estTotalUsd / founderQuotaUsd) * 100).toFixed(1)}% of ${founderQuotaUsd.toFixed(0)} Founder quota →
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
                        : `Accept Quote ($${shipClass.hullScreen.estTotalUsd.toFixed(2)}) →`}
                    </button>
                    <button
                      type="button"
                      className="ff-btn quiet"
                      onClick={() => {
                        const cmd = shipClass.hullScreen?.cliCommand;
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
                        for an estimated <strong>${shipClass.hullScreen.estTotalUsd.toFixed(2)}</strong> (hard cap{' '}
                        <strong>${shipClass.hullScreen.hardCapUsd.toFixed(2)}</strong> · ~
                        {((shipClass.hullScreen.estTotalUsd / founderQuotaUsd) * 100).toFixed(1)}% of your $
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
                          : `Confirm & Launch on Vast ($${shipClass.hullScreen.estTotalUsd.toFixed(2)})`}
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
                  {shipClass.hullScreen.arms.map((arm) => {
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
                  {shipClass.hullScreen.metrics.map((m) => (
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
            ) : null}
          </section>

          {/* Card 2: Pretraining & Post-Training Pipeline */}
          <section className="ff-card bay">
            <div className="ff-cardhead">
              <Tip tip={FIELD_TIPS['phases.enabled']}>
                <h2 className="ff-cardtitle">2. Pretraining &amp; Post-Training Pipeline</h2>
              </Tip>
              <div className="ff-cardhead-right">
                <Tip tip={LIBRARY_WING_LINKS.all_library.tip} align="right">
                  <a className="ff-winglink ff-winglink-all" href={LIBRARY_WING_LINKS.all_library.href}>
                    {LIBRARY_WING_LINKS.all_library.label}
                  </a>
                </Tip>
              </div>
            </div>

            {/* Part A: Pretraining (Base foundation) */}
            <div className="ff-subblock">
              <div className="ff-subhead">
                <span className="smallcaps">
                  {experimentsOnly ? `Pretraining · ${shipClass.shortName} (${shipClass.sizeLabel})` : `Pretraining · ${activeBase.label} (${activeBase.code})`}
                </span>
                {baseId === 'base-a' ? (
                  <span className="ff-badge locked">1 Uniform Stage · Already Built</span>
                ) : (
                  <label className="ff-switch">
                    <input type="checkbox" checked={phases !== null} onChange={(e) => togglePhases(e.target.checked)} />
                    <span>{phases ? '3 Distinct Stages' : '1 Uniform Stage'}</span>
                  </label>
                )}
              </div>

              {baseId === 'base-b' && phases ? (
                <div className="ff-timeline">
                  <Tip tip={FIELD_TIPS['phases.pretrain']}>
                    <div
                      className={`ff-stage ff-stage-1${wingView === 'stage-0' ? ' active' : ''}`}
                      style={{ flex: 80 }}
                      onClick={() => setWingView(wingView === 'stage-0' ? 'weighted' : 'stage-0')}
                    >
                      <strong>Stage 1 · Bulk Pretrain</strong>
                      <span>0% → 80% · {shipClassId === 'ned-7m' ? '1k' : shipClassId === 'emery-500m' ? '4k' : '2k'} ctx · atomic ≤ctx</span>
                      <div className="ff-stage-wings">
                        {(['english', 'knowledge', 'skills'] as const).map((k) => {
                          const lk: LibraryLink = LIBRARY_WING_LINKS[k];
                          const s1Ctx = parseContextParam(String(phases[0]?.context ?? 2048));
                          return (
                            <a key={k} className="ff-winglink" href={`${lk.href}${buildWingQuery(SHIP_TO_LIB_SIZE[shipClassId], s1Ctx)}`} onClick={(e) => e.stopPropagation()}>
                              {lk.label}
                            </a>
                          );
                        })}
                      </div>
                    </div>
                  </Tip>
                  <Tip tip={FIELD_TIPS['phases.midtrain']}>
                    <div
                      className={`ff-stage ff-stage-2${wingView === 'stage-1' ? ' active' : ''}`}
                      style={{ flex: 32 }}
                      onClick={() => setWingView(wingView === 'stage-1' ? 'weighted' : 'stage-1')}
                    >
                      <strong>Stage 2 · Mid-Train AIMS</strong>
                      <span>80% → 92% · {shipClassId === 'ned-7m' ? '2k' : shipClassId === 'emery-500m' ? '8k' : '4k'} · atomic ≤ctx</span>
                      <div className="ff-stage-wings">
                        {(['skills', 'conversation', 'character'] as const).map((k) => {
                          const lk: LibraryLink = LIBRARY_WING_LINKS[k];
                          const s2Ctx = parseContextParam(String(phases[1]?.context ?? 4096));
                          return (
                            <a key={k} className="ff-winglink" href={`${lk.href}${buildWingQuery(SHIP_TO_LIB_SIZE[shipClassId], s2Ctx)}`} onClick={(e) => e.stopPropagation()}>
                              {lk.label}
                            </a>
                          );
                        })}
                      </div>
                    </div>
                  </Tip>
                  <Tip tip={FIELD_TIPS['phases.long_context']} align="right">
                    <div
                      className={`ff-stage ff-stage-3${wingView === 'stage-2' ? ' active' : ''}`}
                      style={{ flex: 26 }}
                      onClick={() => setWingView(wingView === 'stage-2' ? 'weighted' : 'stage-2')}
                    >
                      <strong>Stage 3 · Long-Context</strong>
                      <span>92% → 100% · {Math.round(targetContext / 1024)}k · spans ≥{Math.round(Number(phases[2]?.min_span_tokens ?? targetContext / 2) / 1024)}k</span>
                      <div className="ff-stage-wings">
                        {(['english', 'skills', 'knowledge'] as const).map((k) => {
                          const lk: LibraryLink = LIBRARY_WING_LINKS[k];
                          const s3Ctx = parseContextParam(String(phases[2]?.context ?? targetContext));
                          return (
                            <a key={k} className="ff-winglink" href={`${lk.href}${buildWingQuery(SHIP_TO_LIB_SIZE[shipClassId], s3Ctx)}`} onClick={(e) => e.stopPropagation()}>
                              {lk.label}
                            </a>
                          );
                        })}
                      </div>
                    </div>
                  </Tip>
                </div>
              ) : (
                <div className="ff-stage ff-stage-1">
                  <strong>
                    Single Uniform Pretraining Stage · {Number(model.context ?? 4096).toLocaleString()} ctx · {activeBase.stats.tokensPerParam}
                  </strong>
                  <span>
                    {baseId === 'base-a'
                      ? `${activeBase.label} trained in one uniform pass with all five Library wings mixed from step 0 (already completed).`
                      : 'All five Library wings mixed uniformly from step 0.'}
                  </span>
                </div>
              )}

              {/* Compact per-stage <eos>-span filter controls */}
              {baseId === 'base-b' && phases && phases.length >= 3 ? (
                <div className="ff-spanbar" aria-label="Per-stage context span filters">
                  <label className="ff-spanctrl" title="Pack complete structured episodes ≤ Stage 1 context without mid-turn slicing">
                    <input
                      type="checkbox"
                      checked={Boolean(phases[0]?.atomic_pack)}
                      onChange={(e) => {
                        setPhaseField(0, 'atomic_pack', e.target.checked);
                        setPhaseField(0, 'max_span_tokens', e.target.checked ? Number(phases[0]?.context ?? 2048) : null);
                      }}
                    />
                    <span>S1 atomic ≤{Math.round(Number(phases[0]?.context ?? 2048) / 1024)}k</span>
                  </label>
                  <label className="ff-spanctrl" title="Pack complete structured episodes ≤ Stage 2 context (AIMS tools & reasoning)">
                    <input
                      type="checkbox"
                      checked={Boolean(phases[1]?.atomic_pack)}
                      onChange={(e) => {
                        setPhaseField(1, 'atomic_pack', e.target.checked);
                        setPhaseField(1, 'max_span_tokens', e.target.checked ? Number(phases[1]?.context ?? 4096) : null);
                      }}
                    />
                    <span>S2 atomic ≤{Math.round(Number(phases[1]?.context ?? 4096) / 1024)}k</span>
                  </label>
                  <label className="ff-spanctrl">
                    <span>S3 min span</span>
                    <Select
                      aria-label="Stage 3 minimum contiguous span length"
                      value={String(phases[2]?.min_span_tokens ?? 4096)}
                      onChange={(e) => setPhaseField(2, 'min_span_tokens', Number(e.target.value))}
                    >
                      <option value="2048">≥ 2k</option>
                      <option value="4096">≥ 4k</option>
                      <option value="8192">≥ 8k</option>
                    </Select>
                  </label>
                  <label className="ff-spanctrl">
                    <span>S3 short replay</span>
                    <Select
                      aria-label="Stage 3 short-context replay fraction"
                      value={String(phases[2]?.short_replay_frac ?? 0.3)}
                      onChange={(e) => setPhaseField(2, 'short_replay_frac', Number(e.target.value))}
                    >
                      <option value="0">0%</option>
                      <option value="0.2">20%</option>
                      <option value="0.3">30%</option>
                      <option value="0.4">40%</option>
                    </Select>
                  </label>
                </div>
              ) : null}

              {/* Content Makeup structured by the 5 canonical Library Wings (matching /library/wings) */}
              {(() => {
                const libSize = SHIP_TO_LIB_SIZE[shipClassId];
                const libData = libraryApi.data;
                const libReading = libData?.reading?.[libSize];
                const hasDrawn = Boolean(libReading && libReading.tokens_read > 0);
                const hasStages = Boolean(baseId === 'base-b' && phases && phases.length > 1);
                const effectiveView = hasStages
                  ? wingView === 'drawn' && !hasDrawn
                    ? 'weighted'
                    : wingView
                  : 'drawn';
                const targetShares = libData?.targets?.[libSize]?.shares ?? FALLBACK_TARGETS[libSize];
                const wingDefs: LibraryWingDef[] = libData?.wings?.length
                  ? libData.wings
                  : CANONICAL_WING_KEYS.map((k) => ({
                      key: k,
                      name: LIBRARY_WING_LINKS[k].label,
                      aim: LIBRARY_WING_LINKS[k].tip.summary,
                    }));

                const stageIdx =
                  effectiveView === 'stage-0'
                    ? 0
                    : effectiveView === 'stage-1'
                      ? 1
                      : effectiveView === 'stage-2'
                        ? 2
                        : null;
                const phaseShares =
                  hasStages && phases && effectiveView !== 'drawn'
                    ? computePhaseWingShares(phases, stageIdx)
                    : null;
                const voyageTokens = SHIP_DEFAULT_TOKENS[shipClassId][baseId];
                const stageSpan =
                  stageIdx !== null && phases?.[stageIdx]
                    ? Number(phases[stageIdx].until_frac ?? 1) -
                      (stageIdx > 0 ? Number(phases[stageIdx - 1].until_frac ?? 0) : 0)
                    : 1;
                const viewTokens =
                  effectiveView === 'drawn' && hasDrawn && libReading
                    ? libReading.tokens_read
                    : voyageTokens * stageSpan;

                return (
                  <div className="ff-wings">
                    <div className="ff-wings-head">
                      <span className="ff-wings-title">
                        Content Makeup ·{' '}
                        {effectiveView === 'drawn'
                          ? hasDrawn && libData?.sizes?.[libSize]?.charter
                            ? `${libData.sizes[libSize].charter!.name} (${fmtTok(viewTokens)} drawn)`
                            : `${libSize} aim (${fmtTok(viewTokens)})`
                          : effectiveView === 'weighted'
                            ? `3-stage weighted mix (${fmtTok(viewTokens)})`
                            : `Stage ${(stageIdx ?? 0) + 1} mix (${fmtTok(viewTokens)})`}
                      </span>
                      {hasStages ? (
                        <Tabs value={effectiveView} onValueChange={(v) => { if (v) setWingView(v as typeof wingView); }}>
                        <TabsList className="ff-wings-tabs" aria-label="Content makeup view">
                          {(
                            [
                              ['weighted', 'All Stages'],
                              ['stage-0', 'S1'],
                              ['stage-1', 'S2'],
                              ['stage-2', 'S3'],
                              ...(hasDrawn ? ([['drawn', 'Library Drawn']] as const) : []),
                            ] as const
                          ).map(([key, label]) => (
                            <TabsTab
                              key={key}
                              value={key}
                              className={`ff-cadence-pill${effectiveView === key ? ' active' : ''}`}
                            >
                              {label}
                            </TabsTab>
                          ))}
                        </TabsList>
                        </Tabs>
                      ) : null}
                    </div>

                    <ul className="lp-bars ff-wing-bars" aria-label={`Content makeup by Library wing for ${experimentsOnly ? shipClass.shortName : activeBase.label}`}>
                      {wingDefs.map((w) => {
                        const wk = w.key as CanonicalWingKey;
                        const drawnRow = libReading?.by_wing?.[w.key];
                        const aim = drawnRow?.target ?? targetShares?.[wk] ?? 0;
                        const share =
                          phaseShares !== null
                            ? (phaseShares[wk] ?? 0)
                            : hasDrawn && drawnRow?.share != null
                              ? drawnRow.share
                              : aim;
                        const tokens =
                          phaseShares !== null
                            ? share * viewTokens
                            : hasDrawn && drawnRow
                              ? drawnRow.tokens_read
                              : share * viewTokens;
                        const activeStageCtx: ContextFilterKey =
                          stageIdx !== null && phases?.[stageIdx]
                            ? parseContextParam(String(phases[stageIdx].context ?? 2048))
                            : 'all';
                        const stageSupply =
                          activeStageCtx !== 'all' && drawnRow?.by_context
                            ? computeRollupStageStats(drawnRow.by_context, activeStageCtx, 'eligible')
                            : null;
                        const stageMaxAtCap = stageSupply ? stageSupply.unique * 4 : null;
                        const stageShort =
                          stageMaxAtCap !== null && tokens > stageMaxAtCap
                            ? Math.ceil((tokens - stageMaxAtCap) / 4)
                            : 0;
                        const st =
                          effectiveView === 'drawn' && hasDrawn && drawnRow
                            ? wingStanding(drawnRow, w.key === libReading?.anchor)
                            : stageShort > 0
                              ? { text: `short ${fmtTok(stageShort)} of ${activeStageCtx} text`, kind: 'owes' as const }
                              : aim > 0
                                ? Math.abs(share - aim) < 0.025
                                  ? { text: 'on aim', kind: 'met' as const }
                                  : share > aim
                                    ? { text: `+${((share - aim) * 100).toFixed(1)}% vs aim`, kind: 'over' as const }
                                    : { text: `${((share - aim) * 100).toFixed(1)}% vs aim`, kind: 'owes' as const }
                                : null;
                        const wingHref = `/library/wings/${w.key}${buildWingQuery(libSize, activeStageCtx)}`;

                        const byRoom = libReading?.rooms?.[w.key] || {};
                        const rooms = [
                          ...(w.rooms || []),
                          ...(byRoom.unsorted ? [{ key: 'unsorted', name: 'The holding shelf, to sort' }] : []),
                        ];
                        const isOpen = openWings.has(w.key);
                        const wingDrawnTokens = drawnRow?.tokens_read || 0;

                        return (
                          <Collapsible key={w.key} render={<li className="lp-barwrap" />} open={isOpen && rooms.length > 0} onOpenChange={() => toggleOpenWing(w.key)}>
                            <div className="lp-barrow ff-wing-row">
                              <span className="lp-barhead">
                                {rooms.length > 0 ? (
                                  <CollapsibleTrigger
                                    className="lp-open"
                                    aria-label={`${isOpen ? 'Close' : 'Open'} ${w.name}'s rooms`}
                                  >
                                    <span aria-hidden="true">{isOpen ? '▾' : '▸'}</span>
                                  </CollapsibleTrigger>
                                ) : null}
                                <a className="lp-barname" href={wingHref}>
                                  {w.name}
                                </a>
                              </span>
                              <span className="lp-bar" aria-hidden="true">
                                <span className="lp-barfill" style={{ width: `${Math.min(100, 100 * share)}%` }} />
                                {aim > 0 ? (
                                  <i className="lp-baraim" style={{ left: `${Math.min(100, 100 * aim)}%` }} />
                                ) : null}
                              </span>
                              <span className="lp-barpct">
                                {fmtPct(share)} <span className="lp-sub">{fmtTok(tokens)}</span>
                              </span>
                              <span className="lp-barstand">
                                {aim > 0 ? <span className="lp-sub">aim {fmtPct(aim)}</span> : null}
                                {st ? <span className={`lp-chip lp-${st.kind}`}>{st.text}</span> : null}
                              </span>
                            </div>
                              <CollapsiblePanel render={<ul className="lp-rooms" id={`ff-rooms-${w.key}`} aria-label={`${w.name}'s rooms`} />}>
                                {rooms.map((rm) => {
                                  const got = byRoom[rm.key] || 0;
                                  const denom = libReading?.tokens_read || 1;
                                  return (
                                    <li key={rm.key} className="lp-barrow lp-roomrow ff-wing-row">
                                      <a className="lp-barname lp-roomname" href={`/library/wings/${w.key}#room-${rm.key}`}>
                                        {rm.name}
                                      </a>
                                      <span className="lp-bar" aria-hidden="true">
                                        <span
                                          className="lp-barfill"
                                          style={{ width: `${Math.min(100, (100 * got) / denom)}%` }}
                                        />
                                      </span>
                                      <span className="lp-barpct">
                                        {got ? fmtPct(got / denom) : '—'}{' '}
                                        <span className="lp-sub">{got ? fmtTok(got) : 'none read'}</span>
                                      </span>
                                      <span className="lp-barstand">
                                        <span className="lp-sub">
                                          {wingDrawnTokens && got ? `${fmtPct(got / wingDrawnTokens)} of ${w.name}` : ''}
                                        </span>
                                      </span>
                                    </li>
                                  );
                                })}
                              </CollapsiblePanel>
                          </Collapsible>
                        );
                      })}
                    </ul>
                  </div>
                );
              })()}
            </div>

            {/* Part B: Post-Training (Decay, Soup & Rocket RLVR) + Target Context Window */}
            <div className="ff-subblock ff-subblock-post">
              <div className="ff-subhead">
                <span className="smallcaps">
                  {experimentsOnly ? 'Post-Training (what runs on top of the chosen hull)' : `Post-Training (what runs on top of ${activeBase.label})`}
                </span>
                <Tip tip={FIELD_TIPS['model.context']} align="right">
                  <label className="ff-ctx-inline">
                    <span className="ff-lbl">Target Context</span>
                    <Select
                      disabled={!contextEditable}
                      value={String(targetContext)}
                      onChange={(e) => setTargetContext(Number(e.target.value))}
                    >
                      <option value="1024">1,024</option>
                      <option value="2048">2,048</option>
                      <option value="4096">4,096</option>
                      <option value="8192">8,192</option>
                      <option value="16384">16,384</option>
                    </Select>
                  </label>
                </Tip>
              </div>
              <div className="ff-fitouts">
                {FITOUT_OPTIONS.map((f) => {
                  const active = fitoutId === f.id;
                  const alreadyBuilt = baseId === 'base-a' && f.id === 'pretrain';
                  return (
                    <Tip key={f.id} tip={f.tip}>
                      <button
                        type="button"
                        disabled={alreadyBuilt}
                        className={`ff-fitout${active ? ' active' : ''}${alreadyBuilt ? ' muted' : ''}`}
                        onClick={() => selectFitout(f.id)}
                      >
                        <div className="ff-preset-top">
                          <span className="ff-fitout-name">{f.label}</span>
                          <span className="ff-badge">{alreadyBuilt ? 'Already built' : shipClass.fitoutHints[f.id]}</span>
                        </div>
                        <div className="ff-preset-sub">{f.phrase}</div>
                      </button>
                    </Tip>
                  );
                })}
              </div>
            </div>
          </section>

          {/* Card 3: Execution & Speed (Non-Hashed) */}
          <section className={`ff-card bay${baseId === 'base-a' ? ' ff-card-locked' : ''}`}>
            <div className="ff-cardhead">
              <Tip tip={FIELD_TIPS['execution.kernels']}>
                <h2 className="ff-cardtitle">3. Execution &amp; Speed</h2>
              </Tip>
              <div className="ff-cardhead-right">
                {baseId === 'base-a' ? (
                  <span className="ff-badge locked">Locked to {activeBase.code}</span>
                ) : (
                  <span className="ff-badge">non-hashed · 0 run_id drift</span>
                )}
              </div>
            </div>

            {baseId === 'base-a' ? (
              <div className="ff-lockbar">
                <span>
                  Execution profile is fixed for <strong>{activeBase.label}</strong> (<code>{activeBase.code}</code>,{' '}
                  {activeBase.stats.speed}) — none of these speedups were used on her completed base run.
                </span>
                <button
                  type="button"
                  className="ff-btn quiet"
                  onClick={() => {
                    setBaseId('base-b');
                    setFitoutId('pretrain');
                    setSpec(composeShipSpec('base-b', 'pretrain', shipClassId));
                    setNote(`Switched to ${shipClass.shortName} Base B + Pretrain Base to edit execution speedups.`);
                  }}
                >
                  Edit on Base B →
                </button>
              </div>
            ) : null}

            <div className="ff-togglegrid">
              <Tip tip={FIELD_TIPS['execution.kernels']}>
                <label className="ff-toggle">
                  <input
                    type="checkbox"
                    disabled={baseId === 'base-a'}
                    checked={exec.kernels === 'auto'}
                    onChange={(e) => setExecField('kernels', e.target.checked ? 'auto' : 'strict_eager')}
                  />
                  <span>
                    Auto Kernel Registry ({baseId === 'base-a' && shipClassId !== 'ned-7m' ? 'Liger + Flash' : 'fla + Liger + Flash'})
                  </span>
                </label>
              </Tip>
              <Tip tip={FIELD_TIPS['execution.dist_strategy']}>
                <label className="ff-toggle">
                  <input
                    type="checkbox"
                    disabled={baseId === 'base-a'}
                    checked={exec.dist_strategy === 'auto' || exec.dist_strategy === 'zero1'}
                    onChange={(e) => setExecField('dist_strategy', e.target.checked ? 'auto' : 'ddp')}
                  />
                  <span>Auto ZeRO-1 Optimizer Sharding</span>
                </label>
              </Tip>
              <Tip tip={FIELD_TIPS['execution.grad_comm_dtype']}>
                <label className="ff-toggle">
                  <input
                    type="checkbox"
                    disabled={baseId === 'base-a'}
                    checked={exec.grad_comm_dtype === 'bf16'}
                    onChange={(e) => setExecField('grad_comm_dtype', e.target.checked ? 'bf16' : 'fp32')}
                  />
                  <span>BF16 Gradient Comms</span>
                </label>
              </Tip>
              <Tip tip={FIELD_TIPS['execution.ema_device']}>
                <label className="ff-toggle">
                  <input
                    type="checkbox"
                    disabled={baseId === 'base-a'}
                    checked={exec.ema_device === 'auto' || exec.ema_device === 'cpu'}
                    onChange={(e) => setExecField('ema_device', e.target.checked ? 'auto' : 'gpu')}
                  />
                  <span>Pinned-CPU Async EMA</span>
                </label>
              </Tip>
              <Tip tip={FIELD_TIPS['execution.defer_generative_evals']}>
                <label className="ff-toggle">
                  <input
                    type="checkbox"
                    disabled={baseId === 'base-a'}
                    checked={Boolean(exec.defer_generative_evals)}
                    onChange={(e) => setExecField('defer_generative_evals', e.target.checked)}
                  />
                  <span>Defer Generative Evals Off-Box</span>
                </label>
              </Tip>
              <Tip tip={FIELD_TIPS['execution.tensor_core_align']}>
                <label className="ff-toggle ff-toggle-select">
                  <span>Tensor Core Align</span>
                  <Select
                    disabled={hullLocked}
                    value={alignVal ? String(alignVal) : ''}
                    onChange={(e) => setExecField('tensor_core_align', e.target.value ? Number(e.target.value) : null)}
                  >
                    <option value="">{baseId === 'base-a' ? `Off (fixed to ${activeBase.code})` : 'Off'}</option>
                    <option value="16">16</option>
                    <option value="64">64 (70M)</option>
                    <option value="128">128 (500M+)</option>
                  </Select>
                </label>
              </Tip>
            </div>
          </section>

          {/* Card 4 & 5: Post-training panels move to Fine-Tune (Advanced) when in scratchOnly mode */}
          {scratchOnly ? (
            <section className="ff-card bay">
              <div className="ff-cardhead">
                <h2 className="ff-cardtitle">4. Post-Training &amp; Fine-Tuning</h2>
                <a
                  href="/factory/finetune?mode=advanced"
                  className="ff-btn ff-btn-primary"
                  style={{ textDecoration: 'none' }}
                >
                  Open Fine-Tune (Advanced) →
                </a>
              </div>
              <p className="ff-muted-note" style={{ margin: 0 }}>
                Post-training controls — <strong>Decay &amp; Soup</strong>, <strong>Rocket RLVR</strong>,{' '}
                <strong>Teacher Studio</strong>, and <code>&lt;rate&gt;</code> <strong>Ordinal EMD</strong> — now live
                in the dedicated <strong>Fine-Tune</strong> tab so this page stays focused purely on pretraining from
                scratch.
              </p>
            </section>
          ) : (
            <>
          {/* Card 4: Safety & <rate> Ordinal EMD */}
          <section className="ff-card bay">
            <div className="ff-cardhead">
              <Tip tip={FIELD_TIPS['decision_loss.enabled']}>
                <h2 className="ff-cardtitle">4. Safety &amp; &lt;rate&gt; Decision Loss</h2>
              </Tip>
              <label className="ff-switch">
                <input type="checkbox" checked={decisionLoss !== null} onChange={(e) => toggleDecisionLoss(e.target.checked)} />
                <span>{decisionLoss ? 'Ordinal EMD Active' : 'Off (Standard CE)'}</span>
              </label>
            </div>
            {firstSlot ? (
              <div className="ff-numgrid ff-numgrid-2">
                <label className="ff-field">
                  <Tip tip={FIELD_TIPS['decision_loss.emd_weight']}>
                    <span className="ff-lbl">EMD Weight</span>
                  </Tip>
                  <input
                    type="number"
                    step={0.05}
                    min={0}
                    max={2}
                    value={Number(firstSlot.emd_weight ?? 0.25)}
                    onChange={(e) => setDecisionSlotField('emd_weight', Math.max(0, Number(e.target.value) || 0))}
                  />
                </label>
                <label className="ff-field">
                  <Tip tip={FIELD_TIPS['decision_loss.label_smoothing']}>
                    <span className="ff-lbl">Label Smoothing</span>
                  </Tip>
                  <input
                    type="number"
                    step={0.01}
                    min={0}
                    max={0.3}
                    value={Number(firstSlot.label_smoothing ?? 0.02)}
                    onChange={(e) => setDecisionSlotField('label_smoothing', Math.max(0, Number(e.target.value) || 0))}
                  />
                </label>
              </div>
            ) : (
              <p className="ff-muted-note">
                Off: standard next-token cross-entropy only. Enable to prevent Current Edith’s 88% <code>&lt;G&gt;</code> majority-class collapse.
              </p>
            )}
          </section>

          {/* Card 5: Post-Training (Decay, Soup & Rocket RLVR) */}
          <section className="ff-card bay">
            <div className="ff-cardhead">
              <Tip tip={FIELD_TIPS['decay.section']}>
                <h2 className="ff-cardtitle">5. Post-Training: Decay, Soup &amp; Rocket RLVR</h2>
              </Tip>
              <span className="ff-badge">
                {decayActive && rl
                  ? 'Decay + RLVR'
                  : decayActive
                    ? 'Decay & Soup Active'
                    : rl
                      ? 'Rocket RLVR Active'
                      : 'Pretrain Only'}
              </span>
            </div>

            {/* Part A: Decay & Soup */}
            <div className="ff-subblock">
              <div className="ff-subhead">
                <Tip tip={FIELD_TIPS['decay.section']}>
                  <span className="smallcaps">Decay &amp; Soup · Stage 2/3 Cooldown + FP32 Averaging</span>
                </Tip>
                <label className="ff-switch">
                  <input
                    type="checkbox"
                    checked={decayActive}
                    onChange={(e) => toggleDecaySoup(e.target.checked)}
                  />
                  <span>{decayActive ? 'Decay & Soup Active' : 'Off'}</span>
                </label>
              </div>

              {decayActive ? (
                <>
                  <div className="ff-numgrid">
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['decay.seeded_from']}>
                        <span className="ff-lbl">Seeded From</span>
                      </Tip>
                      <input
                        type="text"
                        value={String(seededFrom?.run ?? activeBase.code)}
                        onChange={(e) => setSeededField('run', e.target.value)}
                      />
                    </label>
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['decay.mode']}>
                        <span className="ff-lbl">Init Mode</span>
                      </Tip>
                      <Select
                        value={String(seededFrom?.mode ?? 'weights')}
                        onChange={(e) => setSeededField('mode', e.target.value)}
                      >
                        <option value="weights">weights (fresh optim)</option>
                        <option value="resume">resume (keep optim)</option>
                      </Select>
                    </label>
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['decay.lr_scale']}>
                        <span className="ff-lbl">LR Scale</span>
                      </Tip>
                      <input
                        type="number"
                        step={0.05}
                        min={0.01}
                        max={1}
                        value={Number(seededFrom?.lr_scale ?? 0.2)}
                        onChange={(e) => setSeededField('lr_scale', Math.max(0.01, Number(e.target.value) || 0.2))}
                      />
                    </label>
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['decay.lr']}>
                        <span className="ff-lbl">Cooldown LR</span>
                      </Tip>
                      <input
                        type="number"
                        step={0.0001}
                        min={0.00001}
                        value={Number(optim.lr ?? 0.0003)}
                        onChange={(e) => setOptimField('lr', Math.max(0.000001, Number(e.target.value) || 0.0003))}
                      />
                    </label>
                    <Tip tip={FIELD_TIPS['decay.loss_mask']}>
                      <label className="ff-toggle ff-toggle-compact">
                        <input
                          type="checkbox"
                          checked={optim.loss_mask === 'assistant'}
                          onChange={(e) => setOptimField('loss_mask', e.target.checked ? 'assistant' : null)}
                        />
                        <span>Assistant Loss Mask</span>
                      </label>
                    </Tip>
                    <Tip tip={FIELD_TIPS['decay.soup']}>
                      <button
                        type="button"
                        className="ff-btn quiet ff-toggle-compact"
                        onClick={() => {
                          const cmd = `thorp soup --base ${activeBase.code} --seeds 2 --dtype fp32 --out ${activeBase.code}-soup`;
                          void navigator.clipboard?.writeText(cmd);
                          setNote(`Copied FP32 soup command for ${activeBase.code}-soup.`);
                        }}
                      >
                        Copy FP32 Soup Cmd
                      </button>
                    </Tip>
                  </div>
                </>
              ) : (
                <p className="ff-muted-note">
                  Off: toggle on to branch a Decay cooldown from <code>{activeBase.code}</code> (assistant-masked AIMS tools, <code>&lt;rate&gt;</code> EMD, and 2-seed FP32 <code>thorp soup</code>).
                </p>
              )}
            </div>

            {/* Part B: Rocket RLVR Sprint */}
            <div className="ff-subblock ff-subblock-post">
              <div className="ff-subhead">
                <Tip tip={FIELD_TIPS['rl.enabled']}>
                  <span className="smallcaps">Rocket RLVR · Chartered Path B Sprint</span>
                </Tip>
                <label className="ff-switch">
                  <input type="checkbox" checked={rl !== null} onChange={(e) => toggleRL(e.target.checked)} />
                  <span>{rl ? 'Chartered Path B Active' : 'Off (SFT Only)'}</span>
                </label>
              </div>

              {rl ? (
                <>
                  <div className="ff-numgrid">
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['rl.mode']}>
                        <span className="ff-lbl">Mode</span>
                      </Tip>
                      <Select value={String(rl.mode ?? 'rft_then_grpo')} onChange={(e) => setRLField('mode', e.target.value)}>
                        <option value="rft_then_grpo">rft_then_grpo</option>
                        <option value="grpo">grpo</option>
                        <option value="rft">rft</option>
                        <option value="simpo">simpo</option>
                      </Select>
                    </label>
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['rl.steps']}>
                        <span className="ff-lbl">Steps</span>
                      </Tip>
                      <input
                        type="number"
                        step={50}
                        min={50}
                        value={Number(rl.steps ?? 600)}
                        onChange={(e) => setRLField('steps', Math.max(1, Number(e.target.value) || 600))}
                      />
                    </label>
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['rl.group_size']}>
                        <span className="ff-lbl">Group Size (G)</span>
                      </Tip>
                      <input
                        type="number"
                        min={2}
                        max={64}
                        value={Number(rl.group_size ?? 16)}
                        onChange={(e) => setRLField('group_size', Math.max(2, Number(e.target.value) || 16))}
                      />
                    </label>
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['rl.clip_eps_high']}>
                        <span className="ff-lbl">DAPO Clip High</span>
                      </Tip>
                      <input
                        type="number"
                        step={0.02}
                        min={0.1}
                        max={0.5}
                        value={Number(rl.clip_eps_high ?? 0.28)}
                        onChange={(e) => setRLField('clip_eps_high', Math.max(0.1, Number(e.target.value) || 0.28))}
                      />
                    </label>
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['rl.tis_cap']}>
                        <span className="ff-lbl">TIS Cap</span>
                      </Tip>
                      <input
                        type="number"
                        step={0.5}
                        min={1}
                        value={Number(rl.tis_cap ?? 4.0)}
                        onChange={(e) => setRLField('tis_cap', Math.max(1, Number(e.target.value) || 4.0))}
                      />
                    </label>
                    <Tip tip={FIELD_TIPS['rl.filter_zero_var']}>
                      <label className="ff-toggle ff-toggle-compact">
                        <input
                          type="checkbox"
                          checked={Boolean(rl.filter_zero_var ?? true)}
                          onChange={(e) => setRLField('filter_zero_var', e.target.checked)}
                        />
                        <span>Zero-Var Filter</span>
                      </label>
                    </Tip>
                  </div>

                  <div className="ff-verifiers">
                    <Tip tip={FIELD_TIPS['rl.verifiers']}>
                      <span className="ff-lbl">Verifiers</span>
                    </Tip>
                    <div className="ff-chips">
                      {VERIFIER_CATALOG.map((v) => {
                        const on = Array.isArray(rl.verifiers) && (rl.verifiers as string[]).includes(v.id);
                        return (
                          <Tip key={v.id} tip={v.tip}>
                            <button
                              type="button"
                              className={`ff-vchip${on ? ' active' : ''}`}
                              onClick={() => toggleVerifier(v.id)}
                            >
                              {on ? '✓ ' : '+ '}
                              {v.label}
                            </button>
                          </Tip>
                        );
                      })}
                    </div>
                  </div>
                </>
              ) : (
                <p className="ff-muted-note">
                  {shipClassId === 'ned-7m'
                    ? 'Off: supervised fine-tuning only. Toggle on to run a 200-step local Apple Silicon MLX Rocket RLVR sprint (~8m · $0).'
                    : 'Off: supervised fine-tuning only. Toggle on to run a 600-step preemption-safe Rocket RLVR sprint (~2.5h on 2× RTX 5090).'}
                </p>
              )}
            </div>

            {/* Part C: the Teacher Studio, the spec's teach block (3 December) */}
            <TeacherStudio
              size={shipClass.sizeLabel.toLowerCase()}
              spec={spec}
              value={spec.teach ? asObj(spec.teach) : null}
              onChange={(next) =>
                setSpec((prev) => {
                  const out = { ...prev };
                  if (next) out.teach = next;
                  else delete out.teach;
                  return out;
                })
              }
            />
          </section>
            </>
          )}

          {/* Card 6: Scoring & Evals (Pretraining vs Post-Training) */}
          <section className="ff-card bay">
            {(() => {
              const fastCount = evalTests.filter((id) => !WRITER_EVAL_IDS.has(id)).length;
              const genCount = evalTests.filter((id) => WRITER_EVAL_IDS.has(id)).length;
              const isPretrainRun = fitoutId === 'pretrain' && baseId !== 'base-a';
              const fitoutLabel = FITOUT_OPTIONS.find((f) => f.id === fitoutId)?.label ?? fitoutId;
              const rlSteps = rl ? Number(rl.steps ?? 600) : 0;
              const rlVerifierCount = rl && Array.isArray(rl.verifiers) ? rl.verifiers.length : 0;
              const quickSteps =
                fitoutId === 'rocket-rlvr'
                  ? [50, 100, 150, 200, 300, 600]
                  : fitoutId === 'decay-soup'
                    ? [500, 1000, 2000, 3200, 6400]
                    : [500, 1000, 2500, 5000, 10000, 15000];

              const renderEvalEditor = (scopeLabel: string) => (
                <>
                  {/* Suite Presets */}
                  <div className="ff-segrow">
                    {EVAL_PRESETS.map((preset) => {
                      const isActive =
                        evalTests.length === preset.evaluators.length &&
                        preset.evaluators.every((id) => evalTests.includes(id));
                      return (
                        <Tip key={preset.id} tip={preset.tip}>
                          <button
                            type="button"
                            className={`ff-seg${isActive ? ' active' : ''}`}
                            onClick={() => applyEvalPreset(preset)}
                          >
                            <span>{preset.label}</span>
                            <span className="ff-segbadge">{preset.badge}</span>
                          </button>
                        </Tip>
                      );
                    })}
                  </div>

                  {/* Cadence & Held-Out Set Controls */}
                  <div className="ff-numgrid ff-eval-grid">
                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['eval.every_steps']}>
                        <span className="ff-lbl">Full Eval Every (Steps)</span>
                      </Tip>
                      <input
                        type="number"
                        step={fitoutId === 'rocket-rlvr' ? 50 : 500}
                        min={10}
                        value={evalEverySteps}
                        onChange={(e) => setEvalField('every_steps', Math.max(10, Number(e.target.value) || 500))}
                      />
                    </label>

                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['eval.light_every_steps']}>
                        <span className="ff-lbl">Light Pulse (ce_bpb)</span>
                      </Tip>
                      <Select
                        value={String(evalLightSteps)}
                        onChange={(e) => setLightEvalSteps(Number(e.target.value))}
                      >
                        <option value="0">Off (full only)</option>
                        <option value="100">Every 100 steps</option>
                        <option value="250">Every 250 steps</option>
                        <option value="500">Every 500 steps</option>
                        <option value="1000">Every 1,000 steps</option>
                        <option value="2000">Every 2,000 steps</option>
                      </Select>
                    </label>

                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['eval.score_aboard_every']}>
                        <span className="ff-lbl">Writer Thinning</span>
                      </Tip>
                      <Select
                        value={String(scoreAboardEvery)}
                        onChange={(e) => setScoreAboardEvery(Number(e.target.value))}
                      >
                        <option value="1">Every reading (1×)</option>
                        <option value="2">Every 2nd reading (2×)</option>
                        <option value="4">Every 4th reading (4×)</option>
                        <option value="8">Every 8th reading (8×)</option>
                      </Select>
                    </label>

                    <label className="ff-field">
                      <Tip tip={FIELD_TIPS['eval.sets']}>
                        <span className="ff-lbl">Held-Out Set</span>
                      </Tip>
                      <Select
                        value={evalSet}
                        onChange={(e) => setEvalField('sets', [e.target.value])}
                      >
                        {EVAL_SET_OPTIONS.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </Select>
                    </label>
                  </div>

                  {/* Quick Cadence Shortcuts */}
                  <div className="ff-eval-cadence">
                    <span className="ff-eval-cadence-lbl">Quick cadence ({scopeLabel}):</span>
                    {quickSteps.map((steps) => (
                      <button
                        key={steps}
                        type="button"
                        className={`ff-cadence-pill${evalEverySteps === steps ? ' active' : ''}`}
                        onClick={() => setEvalField('every_steps', steps)}
                      >
                        {steps >= 1000 ? `${steps / 1000}k` : steps}
                      </button>
                    ))}
                  </div>

                  {/* Grouped Test Chips (5 categories) */}
                  <div className="ff-eval-groups">
                    {(['core', 'industry', 'tools', 'reasoning', 'character'] as EvalGroupId[]).map((groupId) => {
                      const tests = EVAL_CATALOG.filter((t) => t.group === groupId);
                      return (
                        <div key={groupId} className="ff-eval-group">
                          <span className="ff-eval-group-lbl">{EVAL_GROUP_LABELS[groupId]}</span>
                          <div className="ff-chips">
                            {tests.map((test) => {
                              const on = evalTests.includes(test.id);
                              return (
                                <Tip key={test.id} tip={test.tip}>
                                  <button
                                    type="button"
                                    className={`ff-vchip ff-eval-chip${on ? ' active' : ''}`}
                                    onClick={() => toggleEvalTest(test.id)}
                                  >
                                    <span>
                                      {on ? '✓ ' : '+ '}
                                      {test.label}
                                    </span>
                                    <span className={`ff-eval-kind ff-eval-kind-${test.kind}`}>{test.kind}</span>
                                  </button>
                                </Tip>
                              );
                            })}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </>
              );

              return (
                <>
                  <div className="ff-cardhead">
                    <Tip tip={FIELD_TIPS['eval.section']}>
                      <h2 className="ff-cardtitle">{scratchOnly ? '5' : '6'}. Scoring &amp; Evals</h2>
                    </Tip>
                    <div className="ff-cardhead-right">
                      <span className="ff-cardsub">
                        {evalTests.length} test{evalTests.length === 1 ? '' : 's'} ({fastCount} fast · {genCount} gen) · every{' '}
                        {evalEverySteps.toLocaleString()} steps
                        {evalLightSteps > 0 ? ` · light @ ${evalLightSteps.toLocaleString()}` : ''}
                      </span>
                    </div>
                  </div>

                  {/* Part A: Pretraining Scoring */}
                  <div className="ff-subblock">
                    <div className="ff-subhead">
                      <span className="smallcaps">
                        {experimentsOnly ? `Pretraining Scoring · ${shipClass.shortName}` : `Pretraining Scoring · ${activeBase.label} (${activeBase.code})`}
                      </span>
                      {baseId === 'base-a' ? (
                        <span className="ff-badge locked">Completed · Locked</span>
                      ) : isPretrainRun ? (
                        <span className="ff-badge good">Active Run</span>
                      ) : (
                        <span className="ff-badge">Defined on Pretrain Base</span>
                      )}
                    </div>

                    {isPretrainRun ? (
                      renderEvalEditor('Pretrain Base')
                    ) : baseId === 'base-a' ? (
                      <div className="ff-lockbar">
                        <span>
                          <strong>{activeBase.label}</strong> (<code>{activeBase.code}</code>) ran full pretraining
                          evals{' '}
                          <strong>
                            {shipClassId === 'ned-7m'
                              ? 'every 3,000 steps on local MLX'
                              : '~every 15,000 steps (~60 readings across 909k steps)'}
                          </strong>{' '}
                          against <code>hole-cards-unseen</code> (<code>ce_bpb</code>, <code>bpb_split</code>,{' '}
                          <code>browser_tools</code> aboard, <code>ifeval</code>, <code>bfcl</code>, <code>ratings</code>).
                        </span>
                      </div>
                    ) : (
                      <p className="ff-muted-note">
                        Pretraining scoring runs on the <strong>Pretrain Base</strong> stage (default: every{' '}
                        {shipClassId === 'ned-7m' ? '500' : shipClassId === 'emery-500m' ? '10,000' : '5,000'} steps
                        {shipClassId === 'ned-7m' ? '' : ', ce_bpb light pulse every 1,000'}). Switch to{' '}
                        <strong>Pretrain Base</strong> in Section 2 to edit it.
                      </p>
                    )}
                  </div>

                  {/* Part B: Post-Training Scoring */}
                  <div className="ff-subblock ff-subblock-post">
                    <div className="ff-subhead">
                      <span className="smallcaps">
                        Post-Training Scoring · {isPretrainRun ? 'Decay & Soup / Rocket RLVR' : fitoutLabel}
                      </span>
                      {!isPretrainRun ? (
                        <span className="ff-badge good">
                          {fitoutId === 'rocket-rlvr'
                            ? `Active · ${rlSteps} RL steps (${rlVerifierCount} live verifiers)`
                            : 'Active Run'}
                        </span>
                      ) : (
                        <span className="ff-badge">Inactive on Pretrain Base</span>
                      )}
                    </div>

                    {!isPretrainRun ? (
                      renderEvalEditor(fitoutId === 'rocket-rlvr' ? `${fitoutLabel} (${rlSteps} steps)` : fitoutLabel)
                    ) : (
                      <p className="ff-muted-note">
                        Post-training scoring activates when you choose <strong>Decay &amp; Soup</strong> (cooldown evals every ~1k–6.4k steps) or{' '}
                        <strong>Rocket RLVR</strong> (600-step sprint evals every ~100 steps + live per-step verifiers) in Section 2.
                      </p>
                    )}
                  </div>
                </>
              );
            })()}
          </section>

          {/* Collapsed Advanced / Fleet Specs Drawer */}
          <details className="ff-advanced bay">
            <summary>Advanced: ship name, open a fleet spec or drop a custom file</summary>
            <div className="ff-adv-body">
              <label className="ff-field">
                <span className="ff-lbl">Run Name</span>
                <input
                  type="text"
                  value={String(spec.name ?? '')}
                  onChange={(e) => setSpec((prev) => ({ ...prev, name: e.target.value }))}
                />
              </label>
              {examples.length ? (
                <label className="ff-field">
                  <span className="ff-lbl">Load Fleet Spec</span>
                  <Select
                    value=""
                    onChange={(e) => {
                      const ex = examples.find((x) => x.file === e.target.value);
                      if (!ex) return;
                      const rebuilt: Record<string, unknown> = { name: String(ex.flat.name || ex.file) };
                      for (const [k, v] of Object.entries(ex.flat)) {
                        if (k.includes('.')) {
                          const [sec, sub] = k.split('.', 2);
                          rebuilt[sec] = { ...asObj(rebuilt[sec]), [sub]: v };
                        } else {
                          rebuilt[k] = v;
                        }
                      }
                      setSpec(rebuilt);
                      setNote(`Loaded fleet spec ${ex.file}.`);
                    }}
                  >
                    <option value="">Choose one of the fleet’s specs…</option>
                    {examples.map((x) => (
                      <option key={x.file} value={x.file}>
                        {x.file}
                      </option>
                    ))}
                  </Select>
                </label>
              ) : null}
            </div>
          </details>
        </div>

        {/* Right Sticky Column: Live Preflight & Blueprint JSON */}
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
              <button
                type="button"
                className="ff-btn"
                onClick={() => {
                  userTouchedSpec.current = true;
                  setBaseId('base-b');
                  setFitoutId('pretrain');
                  setSailConfirmOpen(false);
                  setRegisterResult(null);
                  setSpec(JSON.parse(JSON.stringify(charteredBaseBSpec)) as Record<string, unknown>);
                  setNote('Loaded chartered Edith Base B (70m@c30 · Commercial · Unified 32k · 48B).');
                }}
              >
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
      </div>
    </div>
  );
}

export default withErrorBoundary(Factory, 'Factory');
