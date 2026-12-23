// Plain-English hover explanations, ship Base A / Base B definitions, and interchangeable
// Fit-Out stages for the Factory Shipbuilder. Pure data, zero `any`.

export interface ConceptTip {
  title: string;
  summary: string;
  why?: string;
}

export interface HullOption {
  id: string;
  label: string;
  badge: string;
  pattern: string | null;
  layers: number;
  width: number;
  heads: number;
  kv_heads: number;
  head_dim: number;
  ffn_ratio: number;
  positions: 'rope' | 'nope';
  feed_forward?: 'swiglu' | 'moe' | 'gelu' | 'relu2';
  moe?: Record<string, unknown>;
  tip: ConceptTip;
  /** Fixed-cost experiment estimate (Fred Emery 500M screen): 10B tokens on 1× RTX 5090, evals included. */
  estimate?: { hours: string; usd: number };
}

export type ShipClassId = 'ned-100m' | 'ned-7m' | 'emery-500m';
export type BaseId = 'base-a' | 'base-b';
export type FitoutId = 'pretrain' | 'decay-soup' | 'rocket-rlvr';

export interface HullScreenArm {
  hullId: string;
  label: string;
  pattern: string;
  params: string;
  estHours: string;
  quoteUsd: number;
  gpu: string;
  tip: ConceptTip;
}

export interface HullScreenMetric {
  key: string;
  label: string;
  weight: string;
  target: string;
  tip: ConceptTip;
}

export interface HullScreenPlan {
  title: string;
  subtitle: string;
  tokensPerArm: string;
  estTotalUsd: number;
  hardCapUsd: number;
  cliCommand: string;
  arms: readonly HullScreenArm[];
  metrics: readonly HullScreenMetric[];
}

/** The per-class numbers `composeShipSpec` used to switch on with ternaries (2 December).
 *
 *  Every value here was previously a branch on the class id inside the composer, which meant a fourth class was a
 *  code change in three places. As data it is one object, and the composer reads it. Exported to the registry it
 *  will be one row. */
export interface ShipShape {
  shipSlug: string;
  shipSize: string;
  stageCtx: [number, number, number];
  evalEvery: Record<FitoutId, number>;
  evalPreset: Record<FitoutId, number>;
  gpu: string;
  cards: Record<FitoutId, number>;
  lr: Record<FitoutId, number>;
  batchTokens: Record<FitoutId, number>;
  /** Whether the non-RLVR fit-outs carry the micro-batch, warmup and z-loss settings. */
  microBatchExtras: boolean;
  execution: { distStrategy: string; emaDevice: string; deferGenerativeEvals: boolean; align: number };
  rl: { steps: number; groupSize: number };
  tokeniserTrainOn?: string;
}

export interface ShipClassConfig {
  id: ShipClassId;
  label: string;
  shortName: string;
  sizeLabel: string;
  vocab: number;
  gated?: string;
  bases: readonly ShipBaseConfig[];
  hulls: readonly HullOption[];
  comparison: readonly {
    aspect: string;
    current: string;
    next: string;
    tip: ConceptTip;
  }[];
  fitoutHints: Record<FitoutId, string>;
  shape: ShipShape;
  hullScreen?: HullScreenPlan;
  tip: ConceptTip;
}

export interface ShipBaseConfig {
  id: BaseId;
  label: string;
  phrase: string; // 3–5 word human phrase
  code: string;
  status: string;
  stats: {
    params: string;
    tokensPerParam: string;
    speed: string;
    context: string;
  };
  tip: ConceptTip;
  model: Record<string, unknown>;
  defaultExecution?: Record<string, unknown>;
}

export interface FitoutOption {
  id: FitoutId;
  label: string;
  phrase: string;
  costHint: string;
  tip: ConceptTip;
}


import { EVAL_PRESETS } from './factoryEvalCatalog';

export {
  EVAL_GROUP_LABELS,
  EVAL_SET_OPTIONS,
  EVAL_CATALOG,
  EVAL_PRESETS,
  WRITER_EVAL_IDS,
  type EvalGroupId,
  type EvalTestOption,
  type EvalPresetOption,
} from './factoryEvalCatalog';

export const NED_100M_BASES: readonly ShipBaseConfig[] = [
  {
    id: 'base-a',
    label: 'Ned Kelly 100M Base A',
    phrase: 'Pure GQA control hull',
    code: '100m@c5',
    status: 'Control',
    stats: { params: '103.1M', tokensPerParam: '~970 tok/p (100B)', speed: '2× 5090 · ~24h', context: '4k RoPE' },
    tip: {
      title: 'Ned Kelly 100M Base A (100m@c5) — Pure GQA control hull',
      summary: 'Control 100M baseline using pure GQA attention at 4k context for apples-to-apples comparison against the 4:1 GDN+NoPE flagship.',
      why: 'Bolt Decay & Soup or Rocket RLVR directly onto a control base to measure post-training gains.',
    },
    model: {
      family: 'gpt',
      preset: '100m',
      layers: 20,
      width: 512,
      heads: 4,
      kv_heads: 2,
      head_dim: 128,
      ffn_ratio: 2.75,
      context: 4096,
      mixer: 'attention',
      feed_forward: 'swiglu',
      norm: 'rmsnorm',
      positions: 'rope',
      qk_norm: true,
      attn_gate: 'softplus',
      value_residual: true,
      mtp: 1,
      doc_mask: true,
    },
  },
  {
    id: 'base-b',
    label: 'Ned Kelly 100M Flagship',
    phrase: 'Commercial 4:1 GDN+NoPE · Unified 32k',
    code: '100m@c6',
    status: 'Commercial · Flagship',
    stats: { params: '103.1M', tokensPerParam: '~970 tok/p (100B)', speed: '2× 5090 · ~20h', context: '2k → 4k → 8k NoPE' },
    tip: {
      title: 'Ned Kelly 100M (100m@c6) — Commercial 4:1 GDN+NoPE + Unified 32k',
      summary: '25-layer 4:1 Gated DeltaNet (allow_neg_eigval β ∈ [0, 2], head_dim=128) + gated NoPE GQA hybrid at width=512 (ffn_ratio=2.75) with Unified 32k Byte-BPE, MTP=1, and commercial-clean WSD trunk.',
      why: '100% commercial-clean MCP tool-calling flagship sized for ~60 MB Q4 in-browser WebGPU execution.',
    },
    model: {
      family: 'gpt',
      preset: '100m',
      backend: 'torch',
      layers: 25,
      width: 512,
      heads: 4,
      kv_heads: 2,
      head_dim: 128,
      ffn_ratio: 2.75,
      context: 2048,
      pattern: '4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)',
      attn_gate: 'softplus',
      value_residual: true,
      feed_forward: 'swiglu',
      norm: 'rmsnorm',
      positions: 'nope',
      qk_norm: true,
      doc_mask: true,
      mtp: 1,
    },
    defaultExecution: {
      kernels: 'auto',
      dist_strategy: 'auto',
      grad_comm_dtype: 'bf16',
      sync_every: 16,
      ema_device: 'auto',
      defer_generative_evals: true,
      tensor_core_align: 64,
    },
  },
];

export const FITOUT_OPTIONS: readonly FitoutOption[] = [
  {
    id: 'pretrain',
    label: 'Pretrain Base',
    phrase: 'Lay the raw foundation keel',
    costHint: 'Base B ~20h · ~$28',
    tip: {
      title: 'Pretrain Base (Full 3-Stage Keel)',
      summary: 'Trains the base hull from scratch through Bulk Pretrain (2k) → High-Purity Mid-Train (4k) → Long-Context Extension (8k).',
      why: 'Only needed when pouring a new Base (Base B). Base A is already pretrained.',
    },
  },
  {
    id: 'decay-soup',
    label: 'Decay & Soup',
    phrase: 'Anneal tools, ratings & long docs',
    costHint: '~4–6h · ~$8',
    tip: {
      title: 'Decay & Soup (Stage 2/3 Cooldown)',
      summary: 'Branches from an existing Base checkpoint to run high-purity AIMS tools (inline schemas), <rate> ordinal EMD loss, and contiguous 4k–8k long docs, then averages 2 seeds via FP32 `thorp soup`.',
      why: 'Works on either Base A (`step-908986`) or Base B without re-pretraining.',
    },
  },
  {
    id: 'rocket-rlvr',
    label: 'Rocket RLVR',
    phrase: '600-step tool & reasoning sprint',
    costHint: '~2.5h · ~$6',
    tip: {
      title: 'Rocket RLVR (Chartered Path B)',
      summary: 'Runs 600 steps of Dr.GRPO/DAPO with FP32 master weights, <end> stop gradient, zero-variance group filtering, TIS cap, and parallel V8 + 18-tool Ontology v2 + When2Call + AU ratings verifiers.',
      why: 'Can run immediately on Base A’s soup (Gate A) and later on Base B’s soup (Gate B) for a clean apples-to-apples comparison.',
    },
  },
];

export const HULL_OPTIONS: readonly HullOption[] = [
  {
    id: 'pure-gqa-12l',
    label: 'Pure GQA · 12L',
    badge: 'Base A',
    pattern: null,
    layers: 12,
    width: 640,
    heads: 8,
    kv_heads: 2,
    head_dim: 80,
    ffn_ratio: 2.667,
    positions: 'rope',
    tip: {
      title: '12-Layer Pure Grouped-Query Attention (Base A)',
      summary: 'Standard Transformer stack with 8 query heads, 2 KV heads, head_dim=80, and RoPE on every layer.',
      why: 'Proven baseline on 70m@c29, but pays quadratic attention cost on every layer and uses an unaligned SwiGLU width (1,707).',
    },
  },
  {
    id: 'olmicro-4to1-gdn-nope',
    label: '4:1 GDN + NoPE · 10L',
    badge: 'Base B',
    pattern: '4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)',
    layers: 10,
    width: 576,
    heads: 8,
    kv_heads: 2,
    head_dim: 128,
    ffn_ratio: 3.3333,
    positions: 'nope',
    tip: {
      title: 'Olmicro 4:1 Gated DeltaNet + NoPE Hybrid (Base B)',
      summary: 'Four linear-time Gated DeltaNet layers (β ∈ [0, 2] state reflections) per one full NoPE attention layer, all at wide head_dim=128 (width=576, ffn=1,920).',
      why: '80.0M inference params with Unified 32k vocab, 128×128 recurrent state per head, and 99.9% 64-aligned Tensor Core tiles.',
    },
  },
  {
    id: 'hybrid-3to1-mamba2',
    label: '3:1 Mamba-2 + RoPE · 12L',
    badge: 'Screen Arm',
    pattern: '3x(mamba2) + 1x(attn:rope)',
    layers: 12,
    width: 640,
    heads: 8,
    kv_heads: 2,
    head_dim: 128,
    ffn_ratio: 2.6,
    positions: 'rope',
    tip: {
      title: '3:1 Mamba-2 + Attention Hybrid',
      summary: 'Three Mamba-2 state-space layers (fla-core BF16 simple-GLA kernel) per one RoPE attention layer.',
      why: 'Equal-parameter challenger arm testing whether Mamba-2 SSMs beat Gated DeltaNet at 70M.',
    },
  },
  {
    id: 'swa-nope-12l',
    label: '3:1 SWA-512 + NoPE · 12L',
    badge: 'Screen Arm',
    pattern: '3x(attn:window=512,rope) + 1x(attn:nope)',
    layers: 12,
    width: 640,
    heads: 8,
    kv_heads: 2,
    head_dim: 128,
    ffn_ratio: 2.7,
    positions: 'rope',
    tip: {
      title: '3:1 Sliding-Window (512) + Global NoPE Attention',
      summary: 'Three local 512-token RoPE attention layers for every one global NoPE attention layer.',
      why: 'Pure-attention fast baseline cutting long-context KV cache and compute by ~3× without recurrent state.',
    },
  },
];

export const THREE_STAGE_PHASES: readonly Record<string, unknown>[] = [
  {
    name: 'pretrain',
    until_frac: 0.62, // Ned Kelly's split, 62 / 26 / 12 (scratchPlannerModel STAGE_SHARES)
    save_checkpoint: true,
    context: 2048,
    positions: 'nope',
    schedule: 'wsd-slope',
    lr_scale: [1.0, 0.85],
    fp8: 'auto',
    mtp_weight: 0.3,
    max_span_tokens: 2048,
    atomic_pack: true,
    mix_weights: { english: 0.4, knowledge: 0.33, skills: 0.255, conversation: 0.01, character: 0.005 },
  },
  {
    name: 'midtrain_aims',
    until_frac: 0.88,
    save_checkpoint: true,
    context: 4096,
    positions: 'nope',
    schedule: 'linear',
    lr_scale: [0.85, 0.45],
    fp8: false,
    mtp_weight: 0.15,
    min_span_tokens: 2048,
    short_replay_frac: 0.3,
    atomic_pack: true,
    mix_weights: { english: 0.34, knowledge: 0.3, skills: 0.305, conversation: 0.035, character: 0.02 },
  },
  {
    name: 'long_context',
    until_frac: 1.0,
    save_checkpoint: true,
    context: 8192,
    positions: 'nope',
    schedule: 'linear',
    lr_scale: [0.45, 0.1],
    fp8: false,
    mtp_weight: 0.05,
    min_span_tokens: 4096,
    short_replay_frac: 0.3,
    mix_weights: { english: 0.3, knowledge: 0.28, skills: 0.355, conversation: 0.04, character: 0.025 },
  },
];

export const DEFAULT_RL_BLOCK: Record<string, unknown> = {
  mode: 'rft_then_grpo',
  steps: 600,
  group_size: 16,
  max_turns: 3,
  clip_eps: 0.2,
  clip_eps_high: 0.28,
  kl_beta: 0.01,
  dr_grpo: true,
  staleness_max: 4,
  sync_weights_every: 2,
  filter_zero_var: true,
  tis_cap: 4.0,
  verifiers: ['v8_sandbox', 'ontology_v2', 'json_schema_ast', 'when2call_restraint', 'au_ratings'],
};

export const DEFAULT_DECISION_LOSS: Record<string, unknown> = {
  weight: 1.0,
  slots: [
    {
      trigger_token: '<rate>',
      classes: ['<G>', '<PG>', '<M>', '<MA15+>', '<R18+>', '<X18+>', '<RC>'],
      ordered: true,
      emd_weight: 0.25,
      label_smoothing: 0.02,
    },
  ],
};

export const CANONICAL_CONTROL_TOKENS: readonly string[] = [
  '<bos>',
  '<eos>',
  '<question>',
  '<answer>',
  '<end>',
  '<tool_call>',
  '</tool_call>',
  '<tool_response>',
  '</tool_response>',
  '<think>',
  '</think>',
  '<rate>',
  '<G>',
  '<PG>',
  '<M>',
  '<MA15+>',
  '<R18+>',
  '<X18+>',
  '<RC>',
];

/** The part of a class the composer needs. A literal `ShipClassConfig` satisfies it, and so does a registry row
 *  (whose bases and shape come from `s1.ship_bases` and `defaults.shape`) — which is what lets the Yard compose from
 *  the API without a second composer. */
export type ShipClassLike = Pick<ShipClassConfig, 'id' | 'label' | 'vocab' | 'bases' | 'shape'>;

export function composeShipSpecFor(
  cls: ShipClassLike,
  baseId: BaseId,
  fitoutId: FitoutId,
): Record<string, unknown> {
  const base = cls.bases.find((b) => b.id === baseId) ?? cls.bases[1];
  const shape = cls.shape;
  const isBaseB = base.id === 'base-b';
  const model = JSON.parse(JSON.stringify(base.model)) as Record<string, unknown>;
  const name = `${base.code}-${fitoutId}`;
  const charterMatch = /@c(\d+)/.exec(base.code);
  const charterVersion = charterMatch ? Number(charterMatch[1]) : 1;

  const defaultEvalEvery = shape.evalEvery[fitoutId];
  const defaultEvaluators = [...EVAL_PRESETS[shape.evalPreset[fitoutId]].evaluators];

  const useUnified32k = (cls.id === 'ned-100m' && isBaseB) || cls.id === 'emery-500m';
  const spec: Record<string, unknown> = {
    name,
    ship: cls.label,
    chartered: {
      size: shape.shipSize,
      version: charterVersion,
      arm: fitoutId,
      seed: 42,
      model: shape.shipSlug,
      base: baseId,
      kind: fitoutId === 'pretrain' ? 'base' : 'fitout',
    },
    gpu: shape.gpu,
    cards: shape.cards[fitoutId],
    seed: 42,
    data: {
      ...(useUnified32k ? { licence: 'commercial' } : {}),
      recipe: 'english',
      passes: 1,
      clean: 'unwrap-v2',
      turns: 'marks',
      refuse: [
        'lists/hole-cards.csv',
        'lists/hole-cards-v2.csv',
        'lists/hole-cards-unseen.csv',
        'lists/hole-cards-au.csv',
      ],
    },
    tokeniser: useUnified32k
      ? {
          kind: 'byte-bpe',
          id: '6f872e7d723cfafef392de49e0d53a0bbfb35ba2',
          vocab: 32768,
          byte_fallback: true,
          train_on: 'lists/unified-32k-tokeniser-v1.csv',
          symbols: [...CANONICAL_CONTROL_TOKENS],
        }
      : {
          kind: 'spm-bpe',
          vocab: cls.vocab,
          byte_fallback: true,
          ...(shape.tokeniserTrainOn ? { train_on: shape.tokeniserTrainOn } : {}),
          symbols: [...CANONICAL_CONTROL_TOKENS],
        },
    model,
    optim: {
      ...(fitoutId !== 'rocket-rlvr' && isBaseB ? { name: 'adamw+muon' } : {}),
      lr: shape.lr[fitoutId],
      betas: [0.9, 0.95],
      weight_decay: fitoutId === 'rocket-rlvr' ? 0.01 : 0.1,
      grad_clip: 1.0,
      precision: 'bf16',
      batch_tokens: shape.batchTokens[fitoutId],
      ...(fitoutId !== 'rocket-rlvr' && shape.microBatchExtras
        ? {
            micro_batch: 32768,
            warmup_steps: fitoutId === 'decay-soup' ? 500 : 2000,
            z_loss: 0.0001,
          }
        : {}),
      ...(fitoutId !== 'rocket-rlvr' && isBaseB
        ? {
            mtp_weight: 0.3,
            ema: { decay: 0.9999, start_frac: fitoutId === 'decay-soup' ? 0.5 : 0.9, every_steps: 1 },
            muon: { lr: 0.002, momentum: 0.95, rms_match: true, decoupled_wd: true, weight_decay: 0.05 },
          }
        : {}),
      schedule: isBaseB ? 'wsd-slope' : 'wsd',
    },
    eval: {
      sets: ['lists/hole-cards-unseen.csv'],
      every_steps: defaultEvalEvery,
      evaluators: defaultEvaluators,
      ...(fitoutId === 'pretrain' && shape.microBatchExtras
        ? { light: { every_steps: Math.max(250, Math.round(defaultEvalEvery / 5)), evaluators: ['ce_bpb'] } }
        : {}),
    },
  };

  if (base.defaultExecution) {
    spec.execution = {
      kernels: 'auto',
      dist_strategy: shape.execution.distStrategy,
      grad_comm_dtype: 'bf16',
      sync_every: 16,
      ema_device: shape.execution.emaDevice,
      defer_generative_evals: shape.execution.deferGenerativeEvals,
      tensor_core_align: shape.execution.align,
    };
  }

  const phasesSrc = THREE_STAGE_PHASES.map((p, idx) => {
    const ctxVal = shape.stageCtx[idx] ?? 8192;
    if (idx === 2) {
      return { ...p, context: ctxVal, min_span_tokens: shape.stageCtx[1] ?? 4096 };
    }
    return { ...p, context: ctxVal, max_span_tokens: ctxVal };
  });

  if (fitoutId === 'pretrain' && isBaseB) {
    spec.phases = JSON.parse(JSON.stringify(phasesSrc));
    (spec.optim as Record<string, unknown>).decision_loss = JSON.parse(JSON.stringify(DEFAULT_DECISION_LOSS));
  } else if (fitoutId === 'decay-soup') {
    spec.seeded_from = { run: base.code, mode: 'weights', lr_scale: 0.2 };
    (spec.optim as Record<string, unknown>).loss_mask = 'assistant';
    (spec.optim as Record<string, unknown>).decision_loss = JSON.parse(JSON.stringify(DEFAULT_DECISION_LOSS));
    spec.phases = JSON.parse(JSON.stringify(phasesSrc.slice(1)));
  } else if (fitoutId === 'rocket-rlvr') {
    spec.seeded_from = { run: `${base.code}-soup`, mode: 'weights' };
    spec.rl = {
      ...JSON.parse(JSON.stringify(DEFAULT_RL_BLOCK)),
      steps: shape.rl.steps,
      group_size: shape.rl.groupSize,
    };
  }

  return spec;
}

/** Compose from the built-in classes. Kept so existing callers keep working while the Yard moves to the registry. */
export function composeShipSpec(
  baseId: BaseId,
  fitoutId: FitoutId,
  shipClassId: ShipClassId = 'ned-100m',
): Record<string, unknown> {
  const cls = SHIP_CLASSES.find((c) => c.id === shipClassId) ?? SHIP_CLASSES[0];
  return composeShipSpecFor(cls, baseId, fitoutId);
}

export const NED_BASES: readonly ShipBaseConfig[] = [
  {
    id: 'base-a',
    label: 'Ned Kelly Base A',
    phrase: '8-layer parallel Mamba-2 + attention hull',
    code: '7m@c9',
    status: 'Built · Control',
    stats: { params: '7.1M', tokensPerParam: '~280 tok/p (2.0B)', speed: 'Local MLX · ~18m', context: '4k RoPE' },
    tip: {
      title: 'Ned Kelly Base A (7m@c9) — 8-layer parallel Mamba-2 + attention hull',
      summary: 'Your actual 7m@c7 / 7m@c9 hull: 8 layers running Mamba-2 and RoPE attention in parallel side-by-side (`mixer: parallel`), width=192, head_dim=48, 4k context.',
      why: 'Great local baseline; Base B tests replacing parallel Mamba+Attention in every layer with Olmicro’s leaner 4:1 Gated DeltaNet + NoPE.',
    },
    model: {
      family: 'gpt',
      preset: '9m',
      layers: 8,
      width: 192,
      heads: 4,
      kv_heads: 4,
      head_dim: 48,
      ffn_ratio: 2.667,
      context: 4096,
      mixer: 'parallel',
      feed_forward: 'swiglu',
      norm: 'rmsnorm',
      positions: 'rope',
      qk_norm: true,
    },
  },
  {
    id: 'base-b',
    label: 'Ned Kelly Base B',
    phrase: 'Compact hybrid memory testbed hull',
    code: '7m@c10',
    status: 'New · Fast Probe',
    stats: { params: '7.0M', tokensPerParam: '~360 tok/p (2.5B)', speed: 'Local MLX · ~12m', context: '1k → 2k → 4k NoPE' },
    tip: {
      title: 'Ned Kelly Base B (7m@c10) — Compact hybrid memory testbed hull',
      summary: '5-layer miniature of Ned Kelly 100M: 4× Gated DeltaNet (allow_neg_eigval β ∈ [0, 2], hd=64) + 1× NoPE attention.',
      why: 'Proves the exact 4:1 GDN+NoPE math, 3-stage curriculum, and Rocket RLVR loop locally in ~12 minutes for $0.',
    },
    model: {
      family: 'gpt',
      preset: '7m',
      layers: 5,
      width: 192,
      heads: 4,
      kv_heads: 2,
      head_dim: 64,
      ffn_ratio: 4.0,
      context: 1024,
      pattern: '4x(deltanet:neg_eigval,hd=64) + 1x(attn:nope,hd=64)',
      feed_forward: 'swiglu',
      norm: 'rmsnorm',
      positions: 'nope',
      qk_norm: true,
      doc_mask: true,
      mtp: 1,
    },
    defaultExecution: {
      kernels: 'auto',
      dist_strategy: 'ddp',
      grad_comm_dtype: 'bf16',
      sync_every: 16,
      ema_device: 'gpu',
      defer_generative_evals: false,
      tensor_core_align: 16,
    },
  },
];

export const NED_HULL_OPTIONS: readonly HullOption[] = [
  {
    id: 'ned-gqa-6l',
    label: 'Pure GQA · 6L',
    badge: 'Base A',
    pattern: null,
    layers: 6,
    width: 256,
    heads: 4,
    kv_heads: 2,
    head_dim: 64,
    ffn_ratio: 2.75,
    positions: 'rope',
    tip: {
      title: '6-Layer Pure GQA (Ned Kelly Base A)',
      summary: 'Compact 7M pure-attention Transformer with 4 query heads, 2 KV heads, and head_dim=64.',
      why: 'Matches your existing 7m@c9 local Mac baseline.',
    },
  },
  {
    id: 'ned-4to1-gdn-nope',
    label: '4:1 GDN + NoPE · 5L',
    badge: 'Base B',
    pattern: '4x(deltanet:neg_eigval,hd=64) + 1x(attn:nope,hd=64)',
    layers: 5,
    width: 192,
    heads: 4,
    kv_heads: 2,
    head_dim: 64,
    ffn_ratio: 4.0,
    positions: 'nope',
    tip: {
      title: 'Mini Olmicro 4:1 Gated DeltaNet + NoPE (Ned Kelly Base B)',
      summary: 'One full 5-layer cycle of 4× Gated DeltaNet (β ∈ [0, 2]) + 1× NoPE attention scaled down to 7M.',
      why: 'Fastest way to verify every Ned Kelly 100M upgrade locally on Apple Silicon.',
    },
  },
];

export const NED_COMPARISON_ROWS: readonly {
  aspect: string;
  current: string;
  next: string;
  tip: ConceptTip;
}[] = [
  {
    aspect: 'Hull',
    current: '8L Parallel Mamba-2 + Attn (hd=48)',
    next: '5L 4:1 GDN + NoPE (hd=64)',
    tip: {
      title: 'Miniature 4:1 Hybrid Testbed',
      summary: 'Mirrors Ned Kelly 100M’s exact 4:1 Gated DeltaNet (β ∈ [0, 2]) + NoPE ratio at 7M scale.',
      why: 'Lets you validate recurrent state parity and curriculum transitions locally in minutes.',
    },
  },
  {
    aspect: 'Runtime',
    current: 'Local Mac (~18m)',
    next: 'Local Mac (~12m · $0)',
    tip: {
      title: 'Zero-Cost Local Iteration',
      summary: 'Runs on Apple Silicon MLX or local PyTorch without hiring a Vast GPU.',
      why: 'Catch data, schema, or verifier bugs before spending money on 70M.',
    },
  },
  {
    aspect: 'Context',
    current: '1k RoPE',
    next: '1k → 2k → 4k NoPE',
    tip: {
      title: 'Scaled 3-Stage Curriculum',
      summary: 'Tests the exact same Pretrain → Mid-Train → Long-Context phase transitions at 1k/2k/4k.',
      why: 'Verifies phase-boundary checkpoint pinning and DroPE/NoPE before 70M.',
    },
  },
  {
    aspect: 'AU Ratings',
    current: 'Verbatim leak risk',
    next: '<rate> EMD + Anti-Leak Gate',
    tip: {
      title: 'Clean Held-Out Safety Verification',
      summary: 'Fixes the 87% held-out leakage discovered on early 7m runs and trains balanced `<G>..<RC>` ratings.',
      why: 'Proves zero `<G>` collapse before scaling to 100M.',
    },
  },
  {
    aspect: 'Fit-Out',
    current: 'Short SFT only',
    next: '200-Step Local Rocket RLVR',
    tip: {
      title: 'Fast Local RLVR Smoke Test',
      summary: 'Runs 200 steps of Dr.GRPO (G=8) with FP32 masters, `<end>` stop gradient, and Ontology v2 verifiers.',
      why: 'Confirms reward curves climb cleanly without verbose `<think>` collapse.',
    },
  },
];

export const COMPARISON_ROWS: readonly {
  aspect: string;
  current: string;
  next: string;
  tip: ConceptTip;
}[] = [
  {
    aspect: 'Hull',
    current: '12L Pure GQA (hd=80)',
    next: '10L 4:1 GDN + NoPE (hd=128)',
    tip: {
      title: 'Base A vs Base B Architecture',
      summary: 'Base B replaces 80% of quadratic attention layers with linear-time Gated DeltaNet layers at wide head_dim=128 and allow_neg_eigval=True (β ∈ [0, 2]).',
      why: 'Unlocks Householder state reflections (parity, exact state flips) while holding 128×128 associative memory per head.',
    },
  },
  {
    aspect: 'Speed / MFU',
    current: '12% MFU (79.2 h)',
    next: '50%+ MFU (~20 h)',
    tip: {
      title: 'Self-Negotiating ExecutionProfile',
      summary: 'Activates BF16 fla-core kernels, Liger FLCE, FlashAttention varlen, ZeRO-1, BF16 grad comms, sync_every=16, CPU EMA, and 64-aligned Tensor Core dims.',
      why: 'Non-hashed (`x-hashed: false`) so hardware auto-tuning never alters scientific `run_id`s.',
    },
  },
  {
    aspect: 'Long Context',
    current: '4k RoPE (0% @ 3.5k NIAH)',
    next: '2k → 4k → 8k NoPE / DroPE',
    tip: {
      title: '3-Stage Curriculum + Contiguous Long-Doc Wing',
      summary: 'Bulk pretrains fast at 2k, anneals high-purity AIMS/tools at 4k, then extends to 8k–16k with ≥40% contiguous long documents and NoPE.',
      why: 'Prevents short-document RoPE starvation and saves ~35% compute in Stage 1.',
    },
  },
  {
    aspect: 'AU Ratings',
    current: '88% G-collapse',
    next: '<rate> Ordinal EMD + Leak Gate',
    tip: {
      title: 'StructuredDecisionLoss + Pre-Quote Leak Gate',
      summary: 'Applies inverse-frequency CE + squared Earth-Mover Distance on <rate> trigger tokens and hard-refuses any quote with held-out leaks > 0.',
      why: 'Penalises predicting <G> on <RC> far more than <X18+> on <RC>, eliminating majority-class collapse.',
    },
  },
  {
    aspect: 'Fit-Out',
    current: 'SFT only',
    next: 'Interchangeable Decay + Rocket RLVR',
    tip: {
      title: 'Same Fit-Out Works on Both Bases',
      summary: 'Run Decay & Soup or Rocket RLVR on Base A right now (~$6), then bolt the exact same fit-out onto Base B for an apples-to-apples race.',
      why: 'Separates the expensive 70B-token Base from the fast post-training Fit-Out.',
    },
  },
];

export const NED_100M_HULL_SCREEN: HullScreenPlan = {
  title: '3-Arm Fixed-Cost Hull Screen',
  subtitle: 'Race all 3 challenger hulls head-to-head on 2.5B identical tokens before spending on the full 100B flagship voyage.',
  tokensPerArm: '2.5B tokens / arm (~38k steps · identical seed, batch & corpus)',
  estTotalUsd: 4.2,
  hardCapUsd: 5.0,
  cliCommand: 'thorp hull-screen --ship ned-100m --arms gdn-nope-10l,mamba2-rope-12l,swa-nope-12l --tokens 2.5B --budget-usd 5.00',
  arms: [
    {
      hullId: 'gdn-nope-10l',
      label: '4:1 GDN + NoPE · 10L',
      pattern: '4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)',
      params: '69.5M',
      estHours: '~2.1h',
      quoteUsd: 1.4,
      gpu: '1× RTX 5090',
      tip: {
        title: 'Arm 1 · 4:1 Gated DeltaNet + NoPE (Default Favourite)',
        summary: 'Active write/erase recurrent memory with allow_neg_eigval (β ∈ [0,2]) + global NoPE recall every 5th layer.',
        why: 'Expected winner on copying/NIAH and 8k+ extrapolation; ~$1.40 for 2.5B screen tokens.',
      },
    },
    {
      hullId: 'mamba2-rope-12l',
      label: '3:1 Mamba-2 + RoPE · 12L',
      pattern: '3x(mamba2) + 1x(attn:rope)',
      params: '70.1M',
      estHours: '~2.3h',
      quoteUsd: 1.5,
      gpu: '1× RTX 5090',
      tip: {
        title: 'Arm 2 · 3:1 Mamba-2 + RoPE (SSM Challenger)',
        summary: 'Proven state-space mixer (3 Mamba-2 layers per 1 RoPE attention layer) at matched 70M parameters.',
        why: 'Tests whether classic Mamba-2 SSMs beat Gated DeltaNet at 70M scale; ~$1.50 for 2.5B screen tokens.',
      },
    },
    {
      hullId: 'swa-nope-12l',
      label: '3:1 SWA-512 + NoPE · 12L',
      pattern: '3x(attn:window=512,rope) + 1x(attn:nope)',
      params: '70.2M',
      estHours: '~1.9h',
      quoteUsd: 1.3,
      gpu: '1× RTX 5090',
      tip: {
        title: 'Arm 3 · 3:1 Sliding-Window (512) + NoPE (Pure-Attention Control)',
        summary: 'Zero recurrent state: 3 local 512-token attention layers per 1 global NoPE layer.',
        why: 'Fastest raw FlashAttention speed; tests if recurrent memory truly beats pure local+global attention (~$1.30).',
      },
    },
  ],
  metrics: [
    {
      key: 'bpb',
      label: 'Unseen BPB',
      weight: 'Primary (50%)',
      target: 'Lowest bits/byte on held-out English, Code & AU',
      tip: {
        title: 'hole-cards-unseen/bpb_mean (Primary Tie-Breaker)',
        summary: 'Compression accuracy on completely unseen held-out documents across English, Code, and Australian prose.',
        why: 'Lower is strictly better; a ≥0.015 BPB lead at 2.5B tokens reliably predicts the 80B Base B winner.',
      },
    },
    {
      key: 'recall',
      label: 'Copying & NIAH',
      weight: 'Recall (25%)',
      target: 'Highest exact key-value & 4k→8k needle recall',
      tip: {
        title: 'copying/exact & niah/zero_shot_extrap',
        summary: 'Tests whether the hull can retrieve exact tool arguments, quotes, and needles beyond its 2k training window.',
        why: 'Catches SSM/recurrent hulls that have low perplexity but forget exact strings.',
      },
    },
    {
      key: 'speed',
      label: 'Tokens/s · MFU',
      weight: 'Efficiency (15%)',
      target: '≥45% MFU on RTX 5090 (lowest $/80B)',
      tip: {
        title: 'Sustained Throughput (tokens/s & % MFU)',
        summary: 'Real wall-clock training throughput on RTX 5090 with auto-selected fla-core / FlashAttention / FP8 kernels.',
        why: 'Determines the final dollar cost of the full 80B-token Base B pretraining run.',
      },
    },
    {
      key: 'kv',
      label: 'KV Cache @ 8k',
      weight: 'Memory (10%)',
      target: '≤15 MB KV/state per 8k rollout',
      tip: {
        title: 'Inference & RLVR Rollout Memory Footprint',
        summary: 'Measures live KV cache + recurrent state size at 8,192 tokens for G=16 Rocket RLVR rollouts and browser inference.',
        why: 'Smaller KV cache lets Rocket RLVR run 3–4× larger rollout batches on the same GPU.',
      },
    },
  ],
};

// Fred Emery is the 500m since 10 December (decision 605: the 300m retired; Mobile widened to 500M, decision 606);
// the first public model (decision 562),
// read at 1,000 tokens a weight (~500B). Shapes are the 500m hull screen's (backend/scripts/make/make_500m_hull_screen.py);
// estimates are the 300m screen's scaled by size, until the screen's measured rate replaces them.
export const EMERY_BASES: readonly ShipBaseConfig[] = [
  {
    id: 'base-a',
    label: 'Fred Emery Base A',
    phrase: '24-layer pure GQA baseline (500M)',
    code: '500m@c1',
    status: 'Gated · Control',
    stats: { params: '494M', tokensPerParam: '1,000 tok/p (500B)', speed: 'measured in the hull screen', context: '4k RoPE' },
    tip: {
      title: 'Fred Emery Base A (500m@c1) — Pure GQA 500M Reference',
      summary: 'Standard 24-layer 128-aligned GQA transformer (w=1280, 20 heads, 4 KV heads, 32k vocab): the screen\'s control arm.',
      why: 'Reference baseline only; hard-gated until Ned Kelly 100M clears its flagship release gate.',
    },
    model: {
      family: 'gpt',
      preset: '500m',
      layers: 24,
      width: 1280,
      heads: 20,
      kv_heads: 4,
      head_dim: 64,
      ffn_ratio: 2.7,
      context: 4096,
      mixer: 'attention',
      feed_forward: 'swiglu',
      norm: 'rmsnorm',
      positions: 'rope',
      qk_norm: true,
      doc_mask: true,
    },
  },
  {
    id: 'base-b',
    label: 'Fred Emery Base B',
    phrase: '128-aligned 4:1 GDN + NoPE hull',
    code: '500m@c2',
    status: 'Gated · Target',
    stats: { params: '491M', tokensPerParam: '1,000 tok/p (500B)', speed: 'measured in the hull screen', context: '4k → 8k → 16k NoPE' },
    tip: {
      title: 'Fred Emery Base B (500m@c2) — 500M Hybrid Flagship',
      summary: '20-layer 4:1 Gated DeltaNet (allow_neg_eigval) + NoPE hybrid with 128-aligned Tensor Core widths and 32k vocab.',
      why: 'Hard-gated: zero 500M GPU spend until Ned Kelly 100M proves the full 4:1 GDN + Rocket RLVR stack.',
    },
    model: {
      family: 'gpt',
      preset: '500m',
      layers: 20,
      width: 1280,
      heads: 10,
      kv_heads: 2,
      head_dim: 128,
      ffn_ratio: 3.0,
      context: 4096,
      pattern: '4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)',
      feed_forward: 'swiglu',
      norm: 'rmsnorm',
      positions: 'nope',
      qk_norm: true,
      doc_mask: true,
      mtp: 1,
    },
    defaultExecution: {
      kernels: 'auto',
      dist_strategy: 'auto',
      grad_comm_dtype: 'bf16',
      sync_every: 16,
      ema_device: 'auto',
      defer_generative_evals: true,
      tensor_core_align: 128,
    },
  },
];

export const EMERY_HULL_OPTIONS: readonly HullOption[] = [
  {
    id: 'emery-gdn-nope-20l',
    label: '4:1 GDN + NoPE · 20L',
    badge: '500M Default',
    pattern: '4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)',
    layers: 20,
    width: 1280,
    heads: 10,
    kv_heads: 2,
    head_dim: 128,
    ffn_ratio: 3.0,
    positions: 'nope',
    estimate: { hours: '~66h', usd: 45 },
    tip: {
      title: 'Fred Emery 4:1 Gated DeltaNet + NoPE (20L · 128-aligned · 491M)',
      summary:
        'Four cycles of 4 DeltaNet layers + 1 global NoPE attention layer at width=1280 and head_dim=128. Screen estimate: ~$45 · ~66h (10B tokens, 1× RTX 5090).',
      why: 'Scales the Ned Kelly 100M winning recipe to 500M with 16k+ context headroom and the smallest dense KV cache.',
    },
  },
  {
    id: 'emery-swa-nope-24l',
    label: '3:1 SWA-1024 + NoPE · 24L',
    badge: '500M Pure-Attn',
    pattern: '3x(attn:window=1024,rope) + 1x(attn:nope)',
    layers: 24,
    width: 1280,
    heads: 10,
    kv_heads: 2,
    head_dim: 128,
    ffn_ratio: 2.7,
    positions: 'nope',
    estimate: { hours: '~71h', usd: 48 },
    tip: {
      title: 'Fred Emery 3:1 Sliding-Window (1024) + NoPE (24L · 494M)',
      summary:
        'Wider 1,024-token local attention windows paired with global NoPE layers every 4th block. Screen estimate: ~$48 · ~71h (10B tokens, 1× RTX 5090).',
      why: 'Pure FlashAttention alternative at 500M with a much smaller KV cache than full GQA.',
    },
  },
  {
    id: 'emery-gqa-24l',
    label: 'Pure GQA · 24L',
    badge: '500M Control',
    pattern: null,
    layers: 24,
    width: 1280,
    heads: 20,
    kv_heads: 4,
    head_dim: 64,
    ffn_ratio: 2.7,
    positions: 'rope',
    estimate: { hours: '~88h', usd: 59 },
    tip: {
      title: 'Fred Emery Pure GQA (24L Control · 494M)',
      summary:
        'Conventional 24-layer GQA transformer with a 128-aligned FFN (3,456). Screen estimate: ~$59 · ~88h (10B tokens, 1× RTX 5090).',
      why: 'Standard dense transformer baseline for 500M comparisons, and the shape Qwen and Gemma use at this size.',
    },
  },
  {
    id: 'emery-moe-16l',
    label: 'Fine-Grained MoE · 14L',
    badge: '500M-A115M',
    pattern: '3x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)',
    layers: 14,
    width: 768,
    heads: 6,
    kv_heads: 2,
    head_dim: 128,
    ffn_ratio: 0.8,
    positions: 'nope',
    feed_forward: 'moe',
    moe: {
      experts: 24,
      top_k: 2,
      shared_experts: 1,
      expert: 'swiglu',
      expert_hidden: 512,
      dispatch: 'grouped',
      balance: 'quantile',
      scores: 'sigmoid',
    },
    estimate: { hours: '~22h', usd: 15 },
    tip: {
      title: 'Fine-Grained MoE (477M Total / ~114M Active)',
      summary:
        'Sparse Mixture-of-Experts FFN (E=24, top_k=2 + 1 shared, F.grouped_mm + quantile balancing) on a 128-aligned 3:1 GDN+NoPE backbone: about the dense arms\' total params at ~114M active compute.',
      why: 'Cuts scratch training FLOPs by ~75%. Whether an MoE counts as "the 500m" (total vs active weights) is Justin\'s call before the screen sails.',
    },
  },
  {
    id: 'emery-deep-gqa-32l',
    label: 'Deep-narrow GQA · 32L',
    badge: '500M Deep',
    pattern: null,
    layers: 32,
    width: 1024,
    heads: 16,
    kv_heads: 4,
    head_dim: 64,
    ffn_ratio: 3.375,
    positions: 'rope',
    estimate: { hours: '~90h', usd: 61 },
    tip: {
      title: 'Fred Emery Deep-narrow GQA (32L · 491M)',
      summary:
        'Thirty-two 1,024-wide GQA layers with a 128-aligned FFN (3,456). Screen estimate: ~$61 · ~90h (10B tokens, 1× RTX 5090).',
      why: 'Tests whether depth beats width at 500M for code and reasoning (MobileLLM\'s finding for sub-billion models).',
    },
  },
];

export const EMERY_COMPARISON_ROWS: readonly {
  aspect: string;
  current: string;
  next: string;
  tip: ConceptTip;
}[] = [
  {
    aspect: 'Gate Status',
    current: 'Locked ($0 spend)',
    next: 'Unlocks after Ned Kelly 100M Gate',
    tip: {
      title: 'Hard 500M Spend Gate',
      summary: 'Zero GPU budget may be spent on Fred Emery (500M) until Ned Kelly (100M) proves every upgrade.',
      why: 'Protects your Founder quota from expensive unvalidated runs.',
    },
  },
  {
    aspect: 'Alignment & Vocab',
    current: '16k vocab · 64-align',
    next: '32k vocab · 128-align FP8',
    tip: {
      title: '500M Hardware Geometry',
      summary: 'Upgrades to a 32,768 tokeniser and strict 128-multiple GEMMs for full Blackwell MXFP8 / FP8 utilization.',
      why: 'Better code/Australian compression and >55% MFU on multi-GPU boxes.',
    },
  },
  {
    aspect: 'Context Window',
    current: '4k RoPE',
    next: '4k → 8k → 16k NoPE',
    tip: {
      title: '16k Long-Context Curriculum',
      summary: 'Pretrains at 4k, mid-trains AIMS/tools at 8k, and extends to 16k with NoPE.',
      why: 'Full parliamentary speeches, multi-file code, and long multi-turn tool sessions.',
    },
  },
  {
    aspect: 'Sparse Option',
    current: 'Dense only',
    next: 'Dense 500M or MoE 500M-A115M',
    tip: {
      title: 'A Scale Where MoE Can Pay Off',
      summary: 'At ~480M total / ~115M active, fine-grained MoE stores more facts while running near 100M-class latency.',
      why: 'At 70M, MoE routing overhead outweighs its gains; at 500M the screen measures whether it wins.',
    },
  },
];

export const SHIP_CLASSES: readonly ShipClassConfig[] = [
  {
    id: 'ned-100m',
    shape: {
      shipSlug: 'ned-kelly-100m',
      shipSize: '100m',
      stageCtx: [2048, 4096, 8192],
      evalEvery: { pretrain: 5000, 'decay-soup': 1000, 'rocket-rlvr': 100 },
      evalPreset: { pretrain: 1, 'decay-soup': 1, 'rocket-rlvr': 2 },
      gpu: 'RTX 5090',
      cards: { pretrain: 2, 'decay-soup': 2, 'rocket-rlvr': 1 },
      lr: { pretrain: 0.002, 'decay-soup': 0.0003, 'rocket-rlvr': 0.00001 },
      batchTokens: { pretrain: 131072, 'decay-soup': 65536, 'rocket-rlvr': 16384 },
      microBatchExtras: true,
      execution: { distStrategy: 'auto', emaDevice: 'auto', deferGenerativeEvals: true, align: 64 },
      rl: { steps: 600, groupSize: 16 },
      tokeniserTrainOn: 'lists/unified-32k-tokeniser-v1.csv',
    },
    label: 'Ned Kelly (100M)',
    shortName: 'Ned Kelly 100M',
    sizeLabel: '100M',
    vocab: 32768,
    bases: NED_100M_BASES,
    hulls: HULL_OPTIONS,
    comparison: COMPARISON_ROWS,
    fitoutHints: {
      pretrain: 'Flagship ~20h · ~$28',
      'decay-soup': '~3–4h · ~$5',
      'rocket-rlvr': '~2.5h · ~$6',
    },
    hullScreen: NED_100M_HULL_SCREEN,
    tip: {
      title: 'Ned Kelly (100M) — Flagship MCP Tool-Calling Ship',
      summary: 'Your primary 100M cloud-trained flagship: 25L×512w 4:1 GDN+NoPE built to call MCP tools locally in the browser.',
      why: 'Unified 32k tokeniser, 2k→4k→8k context, ~60 MB Q4 WebGPU footprint.',
    },
  },
  {
    id: 'ned-7m',
    shape: {
      shipSlug: 'ned-kelly',
      shipSize: '7m',
      stageCtx: [1024, 2048, 4096],
      evalEvery: { pretrain: 500, 'decay-soup': 500, 'rocket-rlvr': 50 },
      evalPreset: { pretrain: 3, 'decay-soup': 3, 'rocket-rlvr': 3 },
      gpu: 'RTX 5090',
      cards: { pretrain: 1, 'decay-soup': 1, 'rocket-rlvr': 1 },
      lr: { pretrain: 0.002, 'decay-soup': 0.0003, 'rocket-rlvr': 0.00001 },
      batchTokens: { pretrain: 16384, 'decay-soup': 16384, 'rocket-rlvr': 4096 },
      microBatchExtras: false,
      execution: { distStrategy: 'ddp', emaDevice: 'gpu', deferGenerativeEvals: false, align: 16 },
      rl: { steps: 200, groupSize: 8 },
    },
    label: 'Ned Kelly (7M)',
    shortName: 'Ned Kelly',
    sizeLabel: '7M',
    vocab: 8192,
    bases: NED_BASES,
    hulls: NED_HULL_OPTIONS,
    comparison: NED_COMPARISON_ROWS,
    fitoutHints: {
      pretrain: 'Local Mac · ~12m',
      'decay-soup': 'Local Mac · ~4m',
      'rocket-rlvr': '200 steps · ~8m',
    },
    tip: {
      title: 'Ned Kelly (7M) — Local Mac Testbed Ship',
      summary: 'Your tiny 7M local class for $0 rapid iteration on Apple Silicon (8k tokeniser, 1k→2k→4k context).',
      why: 'Great for smoke-testing new hulls, verifiers, and `<rate>` EMD locally in minutes.',
    },
  },
  {
    id: 'emery-500m',
    shape: {
      shipSlug: 'fred-emery',
      shipSize: '500m',
      stageCtx: [4096, 8192, 16384],
      evalEvery: { pretrain: 10000, 'decay-soup': 2000, 'rocket-rlvr': 100 },
      evalPreset: { pretrain: 1, 'decay-soup': 1, 'rocket-rlvr': 2 },
      gpu: 'RTX 5090',
      cards: { pretrain: 4, 'decay-soup': 2, 'rocket-rlvr': 1 },
      lr: { pretrain: 0.0006, 'decay-soup': 0.0003, 'rocket-rlvr': 0.00001 },
      batchTokens: { pretrain: 262144, 'decay-soup': 131072, 'rocket-rlvr': 16384 },
      microBatchExtras: true,
      execution: { distStrategy: 'auto', emaDevice: 'auto', deferGenerativeEvals: true, align: 128 },
      rl: { steps: 600, groupSize: 16 },
    },
    label: 'Fred Emery (500M · Gated)',
    shortName: 'Fred Emery',
    sizeLabel: '500M',
    vocab: 32768,
    gated: 'Hard-gated: zero 500M GPU spend until Ned Kelly (100M) clears its flagship release gate.',
    bases: EMERY_BASES,
    hulls: EMERY_HULL_OPTIONS,
    comparison: EMERY_COMPARISON_ROWS,
    fitoutHints: {
      pretrain: 'Gated · ~500B tokens · ~$1,500–3,000',
      'decay-soup': 'Gated · ~24h · ~$37',
      'rocket-rlvr': 'Gated · ~14h · ~$27',
    },
    tip: {
      title: 'Fred Emery (500M) — The First Public Flagship (Gated)',
      summary: '500M class with 128-aligned Tensor Core geometry, 32k vocab, 4k→16k context, and optional MoE 500M-A115M.',
      why: 'You can inspect and configure 500M blueprints here, but GPU hiring stays locked until Ned Kelly 100M proves out.',
    },
  },
];


export {
  CANONICAL_WING_KEYS,
  LIBRARY_WING_LINKS,
  FIELD_TIPS,
  type CanonicalWingKey,
  type LibraryLink,
} from './factoryTips';
