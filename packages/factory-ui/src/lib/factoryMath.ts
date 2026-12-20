/**
 * Pure domain math, formatting, layer-pattern expansion, and RunSpec client hashing
 * factored out of `Factory.tsx` so hull sizing and `run_id` hashing are zero-React and unit-testable.
 */
import {
  CANONICAL_WING_KEYS,
  FIELD_TIPS,
  type CanonicalWingKey,
  type ConceptTip,
} from './factoryGlossary';
import type { WingContextRollup } from './contextStages';

export interface LayerToken {
  idx: number;
  kind: 'gdn' | 'mamba' | 'swa' | 'attn';
  label: string;
  tip: ConceptTip;
}

export interface LibraryWingReading {
  tokens_read: number;
  share: number | null;
  target?: number;
  over?: number;
  owed?: number;
  cut_alone?: number;
  by_context?: WingContextRollup;
}

export const fmtTok = (n?: number | null): string =>
  n == null
    ? '—'
    : n >= 1e9
      ? `${(n / 1e9).toFixed(2)}B`
      : n >= 1e6
        ? `${(n / 1e6).toFixed(1)}M`
        : n >= 1e3
          ? `${Math.round(n / 1e3)}k`
          : `${Math.round(n)}`;

export const fmtPct = (v?: number | null): string =>
  v == null ? '—' : `${v < 0.01 && v > 0 ? (100 * v).toFixed(2) : (100 * v).toFixed(1)}%`;

export const fmtDur = (s?: number | null): string => {
  if (s == null) return '—';
  const n = Math.max(0, Math.round(s));
  if (n < 60) return `${n}s`;
  if (n < 3600) return `${Math.floor(n / 60)}m ${String(n % 60).padStart(2, '0')}s`;
  return `${Math.floor(n / 3600)}h ${String(Math.floor((n % 3600) / 60)).padStart(2, '0')}m`;
};

export function asObj(v: unknown): Record<string, unknown> {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
}

export function wingStanding(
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

export function computePhaseWingShares(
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

export const VERIFIER_CATALOG: readonly { id: string; label: string; tip: ConceptTip }[] = [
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
      why: 'Directly fixes zero-shot BFCL tool-calling schema errors.',
    },
  },
  {
    id: 'when2call_restraint',
    label: 'When2Call Restraint',
    tip: {
      title: '4-Way Restraint & Clarification Verifier',
      summary: 'Rewards answering directly when no tool is needed, asking for missing required args, and declining out-of-scope actions.',
      why: 'Directly fixes over-calling (`call_when_not`) on direct-answer prompts.',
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

/** Mirrors `nothingup.kernel.spec.NOT_HASHED` (all 19 envelope/routing keys excluded from scientific `run_id`). */
export const NOT_HASHED = new Set([
  'name', 'scratch', 'ship', 'experiment', 'question', 'fitout', 'charter', 'gpu', 'cards',
  'expedition', 'chartered', 'schema_version', 'profile', 'score_aboard',
  'score_aboard_every', 'params', 'execution', 'residency', 'provider',
]);

export function sortKeysDeep(val: unknown): unknown {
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

export async function computeRunIdClient(spec: Record<string, unknown>): Promise<string> {
  const filtered: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(spec)) {
    if (!NOT_HASHED.has(k) && v !== undefined) filtered[k] = v;
  }
  const canonical = JSON.stringify(sortKeysDeep(filtered));
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const buf = await crypto.subtle.digest('SHA-1', new TextEncoder().encode(canonical));
    return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
  }
  let h = 0x811c9dc5;
  for (let i = 0; i < canonical.length; i++) {
    h ^= canonical.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

export function estimateHullMetrics(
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
      addLinear(width, 3 * inner);
      addLinear(width, inner);
      addLinear(inner, width);
      nonEmbed += 2 * width * heads + 3 * inner * 4;
    } else if (kind === 'mamba') {
      const dInner = 2 * width;
      addLinear(width, 2 * dInner + 64);
      addLinear(dInner, width);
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
      addLinear(width, moeExperts);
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
      addLinear(width, ffnHidden);
      addLinear(width, ffnHidden);
      addLinear(ffnHidden, width);
    }
    nonEmbed += 2 * width;
  }
  nonEmbed += width;
  return {
    total: embed + nonEmbed,
    non_embed: nonEmbed,
    fp8_coverage: totalLin > 0 ? eligible / totalLin : 0,
  };
}

export function expandLayers(
  layers: number,
  pattern: string | null,
  positions: string,
  headDim: number,
  mixer?: string,
): LayerToken[] {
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
