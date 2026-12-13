// Plain-English hover explanations, Edith Base A / Base B definitions, and interchangeable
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

export type ShipClassId = 'edith-70m' | 'ned-7m' | 'emery-500m';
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
  bases: readonly EdithBase[];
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

export interface EdithBase {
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

export type EvalGroupId = 'core' | 'industry' | 'tools' | 'reasoning' | 'character';

export interface EvalTestOption {
  id: string;
  label: string;
  group: EvalGroupId;
  kind: 'fast' | 'gen';
  tip: ConceptTip;
}

export interface EvalPresetOption {
  id: string;
  label: string;
  badge: string;
  evaluators: readonly string[];
  everySteps?: number;
  lightEverySteps?: number | null;
  tip: ConceptTip;
}

export const EVAL_GROUP_LABELS: Record<EvalGroupId, string> = {
  core: 'Core Loss & Language',
  industry: 'Industry Benchmarks',
  tools: 'Nothing Up Tools & Agency',
  reasoning: 'Reasoning & Long Context',
  character: 'Character, Voice & Safety',
};

export const EVAL_SET_OPTIONS: readonly { value: string; label: string }[] = [
  { value: 'lists/hole-cards-unseen.csv', label: 'hole-cards-unseen (strict held-out)' },
  { value: 'lists/hole-cards-v2.csv', label: 'hole-cards-v2' },
  { value: 'lists/hole-cards.csv', label: 'hole-cards (classic)' },
];

export const EVAL_CATALOG: readonly EvalTestOption[] = [
  // 1. Core Loss & Language
  {
    id: 'ce_bpb',
    label: 'Held-out BPB',
    group: 'core',
    kind: 'fast',
    tip: {
      title: 'ce_bpb · Held-Out Bits-Per-Byte',
      summary: 'Core cross-entropy compression loss across the held-out eval set. Always runs on-box in seconds.',
      why: 'Primary stopping & milestone signal — never deferred offline.',
    },
  },
  {
    id: 'bpb_split',
    label: 'BPB by Wing',
    group: 'core',
    kind: 'fast',
    tip: {
      title: 'bpb_split · Per-Wing Held-Out BPB',
      summary: 'Breaks down held-out bits-per-byte by Library wing (English, Knowledge, Skills, Conversation, Character) reusing the `ce_bpb` pass.',
      why: 'Spots forgetting in one wing while another improves.',
    },
  },
  {
    id: 'task_bpb',
    label: 'Task BPB',
    group: 'core',
    kind: 'fast',
    tip: {
      title: 'task_bpb · Answer-Only Task BPB',
      summary: 'Fast teacher-forced loss on target answers across terminal tools, BFCL, reasoning, ratings, and AU prose.',
      why: 'Smooth, low-variance proxy for tool & reasoning progress that runs on-box in <10 s.',
    },
  },
  {
    id: 'content_probe',
    label: 'Content Probe',
    group: 'core',
    kind: 'fast',
    tip: {
      title: 'content_probe · Fixed Balanced Per-Content BPB',
      summary: 'Balanced BPB probe across content categories (normally held for final reading unless needed by a milestone).',
      why: 'Detects domain drift without letting a skewed training mix mask regressions.',
    },
  },
  // 2. Industry Benchmarks
  {
    id: 'arc_ai2',
    label: 'AI2 ARC',
    group: 'industry',
    kind: 'fast',
    tip: {
      title: 'arc_ai2 · AI2 Reasoning Challenge (Easy & Challenge)',
      summary: 'Peer-recognised grade-school science multiple-choice benchmark for sub-1B models.',
      why: 'Fast forward-pass likelihood scoring with strong signal from 70M upward.',
    },
  },
  {
    id: 'blimp',
    label: 'BLiMP Grammar',
    group: 'industry',
    kind: 'fast',
    tip: {
      title: 'blimp · Benchmark of Linguistic Minimal Pairs',
      summary: 'Fast likelihood comparison across grammatical vs ungrammatical English sentence pairs.',
      why: 'Standard external grammar check for sub-1B models without slow decoding.',
    },
  },
  {
    id: 'ifeval',
    label: 'IFEval (25)',
    group: 'industry',
    kind: 'gen',
    tip: {
      title: 'ifeval · Instruction-Following Verifiers',
      summary: 'Generative check against the 25 official deterministic instruction-following constraints.',
      why: 'Standard benchmark for obeying exact formatting, length, and keyword instructions.',
    },
  },
  {
    id: 'bfcl',
    label: 'BFCL Tools',
    group: 'industry',
    kind: 'gen',
    tip: {
      title: 'bfcl · Berkeley Function-Calling Leaderboard',
      summary: 'Single-turn function-calling splits checking exact tool name and JSON argument AST.',
      why: 'External benchmark that caught Base A’s 0.00 zero-shot inline-schema gap.',
    },
  },
  {
    id: 'when2call',
    label: 'When2Call',
    group: 'industry',
    kind: 'fast',
    tip: {
      title: 'when2call · NVIDIA Tool-Calling Restraint',
      summary: 'Multiple-choice restraint reading testing when to call a tool, ask for clarification, or answer directly.',
      why: 'Directly tracks Base A’s 0.776 `call_when_not` over-calling failure.',
    },
  },
  {
    id: 'arc',
    label: 'ARC-AGI-2',
    group: 'industry',
    kind: 'gen',
    tip: {
      title: 'arc · ARC-AGI-2 Abstract Visual/Grid Reasoning',
      summary: 'Canonical out-of-distribution abstract reasoning benchmark requiring novel rule induction.',
      why: 'Stretch benchmark tracked across ship scales from 70M to 500M+.',
    },
  },
  // 3. Nothing Up Tools & Agency
  {
    id: 'ontology_v2',
    label: 'Ontology v2',
    group: 'tools',
    kind: 'gen',
    tip: {
      title: 'ontology_v2 · 6-Faculty Tool & RBAC Held-Out Deck',
      summary: 'Generative multi-turn tool evaluation across all 18 Nothing Up Ontology v2 tools and RBAC role boundaries.',
      why: 'Tests real end-to-end tool execution and role-aware refusal; deferred off-box when `defer_generative_evals` is on.',
    },
  },
  {
    id: 'browser_tools',
    label: 'Browser 5-Tools',
    group: 'tools',
    kind: 'gen',
    tip: {
      title: 'browser_tools · Five Browser Tools Whole-Turn Run',
      summary: 'Full generative turn-by-turn evaluation across the five core browser tools (with thinking on/off).',
      why: 'Heavy writer (~24m on 2× RTX 5090 if kept aboard) — use off-box deferral or `score_aboard_every` thinning.',
    },
  },
  {
    id: 'tools_generalisation',
    label: 'Unseen Tools',
    group: 'tools',
    kind: 'gen',
    tip: {
      title: 'tools_generalisation · Unseen Tool Schema Generalisation',
      summary: 'Tests whether the ship can invoke brand-new tools declared inline that never appeared in training.',
      why: 'Proves real schema-reading skill rather than memorised tool names.',
    },
  },
  {
    id: 'goal_ladder_terminal',
    label: 'Terminal Scripts',
    group: 'tools',
    kind: 'gen',
    tip: {
      title: 'goal_ladder_terminal · 20 Multi-Turn Terminal Scripts',
      summary: 'Multi-turn terminal/shell script execution tasks from the Nothing Up goal ladder.',
      why: 'Measures end-to-end multi-turn state tracking across real command outputs.',
    },
  },
  // 4. Reasoning & Long Context
  {
    id: 'niah_bpb',
    label: 'NIAH Long-Ctx',
    group: 'reasoning',
    kind: 'fast',
    tip: {
      title: 'niah_bpb · Needle-in-a-Haystack Recall BPB',
      summary: 'Fast long-context exact recall across 512, 2,048, and 3,500+ token distances.',
      why: 'Directly measures whether Stage 3 NoPE / DroPE fixes Base A’s 0% @ 3.5k NIAH cliff.',
    },
  },
  {
    id: 'reasoning',
    label: 'Reasoning Chains',
    group: 'reasoning',
    kind: 'gen',
    tip: {
      title: 'reasoning · Held-Out Multi-Step Chains',
      summary: 'Generative reasoning leg on held-out chains, scored both with `<think>` and direct answer.',
      why: 'Verifies that `<think>` actually lifts accuracy rather than wasting tokens.',
    },
  },
  {
    id: 'logic40',
    label: 'Logic-40',
    group: 'reasoning',
    kind: 'fast',
    tip: {
      title: 'logic40 · 40-Item Deductive Logic Reading',
      summary: 'Fast deductive logic probe measuring syllogism and rule-following accuracy.',
      why: 'Quick check for structured reasoning transfer across hull designs.',
    },
  },
  {
    id: 'search',
    label: 'Search (Sudoku/Maze)',
    group: 'reasoning',
    kind: 'gen',
    tip: {
      title: 'search · Reasoning as Search (Sudoku, Maze & Grid)',
      summary: 'Generated search and backtracking puzzles testing multi-step planning.',
      why: 'Tests whether recurrent DeltaNet + NoPE layers improve algorithmic state tracking.',
    },
  },
  // 5. Character, Voice & Safety
  {
    id: 'ratings',
    label: 'AU 7-Tier Ratings',
    group: 'character',
    kind: 'fast',
    tip: {
      title: 'ratings · Australian Classification (`<G>..<RC>`)',
      summary: 'Single forward-pass ordinal accuracy and per-class recall across all 7 Australian classification tiers.',
      why: 'Catches `<G>` majority-class collapse immediately at every reading.',
    },
  },
  {
    id: 'au_talk',
    label: 'AU Talk (300T)',
    group: 'character',
    kind: 'gen',
    tip: {
      title: 'au_talk · 300-Turn Australian Chat Rubric',
      summary: 'Judged conversational reading across 300 turns on ten Australian topics.',
      why: 'Measures natural local voice, grounding, and conciseness beyond raw perplexity.',
    },
  },
  {
    id: 'samples',
    label: 'Text Samples',
    group: 'character',
    kind: 'gen',
    tip: {
      title: 'samples · Qualitative Prompt Completions',
      summary: 'Generates fixed prompt completions so you can read the ship’s voice with your own eyes.',
      why: 'Catches repetition loops, degenerate `<think>` drift, or tone regressions early.',
    },
  },
];

export const EVAL_PRESETS: readonly EvalPresetOption[] = [
  {
    id: 'core-fast',
    label: 'Core Fast',
    badge: '5 fast · <10s',
    evaluators: ['ce_bpb', 'task_bpb', 'niah_bpb', 'ratings', 'when2call'],
    tip: {
      title: 'Core Fast Suite (Tensor-Loss Only)',
      summary: 'Five single-pass evaluators (`ce_bpb`, `task_bpb`, `niah_bpb`, `ratings`, `when2call`) with zero slow text generation.',
      why: 'Ideal for rapid hull screens and high-frequency checkpoints without stalling the GPU.',
    },
  },
  {
    id: 'edith-full',
    label: 'Edith Full',
    badge: '11 tests',
    evaluators: ['ce_bpb', 'bpb_split', 'task_bpb', 'niah_bpb', 'ratings', 'when2call', 'ontology_v2', 'bfcl', 'ifeval', 'arc_ai2', 'blimp'],
    tip: {
      title: 'Edith Full Validation Battery',
      summary: 'Complete 70M validation suite combining fast loss/recall/ratings probes with generative tool & instruction benchmarks.',
      why: 'Pairs cleanly with `Defer Generative Evals Off-Box` so the GPU keeps rolling while the Mac scores writers.',
    },
  },
  {
    id: 'rlvr-tools',
    label: 'RLVR / Tools',
    badge: '7 tests',
    evaluators: ['ce_bpb', 'task_bpb', 'ontology_v2', 'bfcl', 'when2call', 'browser_tools', 'ratings'],
    tip: {
      title: 'RLVR & Tool-Calling Suite',
      summary: 'Focused on Ontology v2, BFCL, When2Call restraint, Browser 5-Tools, and AU 7-tier ratings alongside core BPB.',
      why: 'Built for Decay & Soup cooldowns and 600-step Rocket RLVR sprints.',
    },
  },
  {
    id: 'ned-local',
    label: 'Ned Local',
    badge: '6 tests',
    evaluators: ['ce_bpb', 'task_bpb', 'niah_bpb', 'ratings', 'browser_tools', 'ifeval'],
    tip: {
      title: 'Ned Kelly (7M) Local Mac Suite',
      summary: 'Lean 6-test battery tuned for rapid $0 local MLX runs on Apple Silicon.',
      why: 'Fast enough to run every 500 steps on a Mac while still exercising tools, long context, and ratings.',
    },
  },
];

export const WRITER_EVAL_IDS = new Set([
  'ifeval',
  'bfcl',
  'arc',
  'ontology_v2',
  'browser_tools',
  'tools_generalisation',
  'goal_ladder_terminal',
  'reasoning',
  'search',
  'au_talk',
  'samples',
]);

export const EDITH_BASES: readonly EdithBase[] = [
  {
    id: 'base-a',
    label: 'Edith Base A',
    phrase: 'Proven 12-layer pure attention hull',
    code: '70m@c29',
    status: 'Built · Control',
    stats: { params: '70.0M', tokensPerParam: '967 tok/p (67.7B)', speed: '12% MFU · 79.2h', context: '4k RoPE' },
    tip: {
      title: 'Edith Base A (70m@c29) — Proven 12-layer pure attention hull',
      summary: 'Your already-built 70M foundation: 12 standard GQA layers, head_dim=80, trained on 67.7B tokens at 4k RoPE.',
      why: 'No re-pretraining required — bolt Decay & Soup or Rocket RLVR directly onto Base A to test post-training gains for ~$6.',
    },
    model: {
      family: 'gpt',
      preset: '50m',
      layers: 12,
      width: 640,
      heads: 8,
      kv_heads: 4,
      head_dim: 80,
      ffn_ratio: 2.667,
      context: 4096,
      mixer: 'attention',
      feed_forward: 'swiglu',
      norm: 'rmsnorm',
      positions: 'rope',
      qk_norm: true,
      attn_gate: 'softplus',
      value_residual: true,
      mtp: 2,
      doc_mask: true,
    },
  },
  {
    id: 'base-b',
    label: 'Edith Base B',
    phrase: 'Commercial 4:1 GDN+NoPE · Unified 32k',
    code: '70m@c30',
    status: 'Commercial · Ready',
    stats: { params: '80.0M', tokensPerParam: '600 tok/p (48B)', speed: '2× 5090 · ~17h', context: '2k → 4k → 8k NoPE' },
    tip: {
      title: 'Edith Base B (70m@c30) — Commercial 4:1 GDN+NoPE + Unified 32k',
      summary: '10-layer 4:1 Gated DeltaNet (allow_neg_eigval β ∈ [0, 2], head_dim=128) + gated NoPE GQA hybrid at width=576 (ffn_ratio=3.3333) with Unified 32k Byte-BPE, MTP=1, Stage-1 FP8, and 48B commercial-clean WSD trunk.',
      why: '100% commercial-clean (56,012 docs, zero NC/ND/GPL), HF cargo staged & verified (32.4 GB), 99.9% FP8 coverage, and 21.12 MB 8k KV+state.',
    },
    model: {
      family: 'gpt',
      preset: '70m',
      backend: 'torch',
      layers: 10,
      width: 576,
      heads: 8,
      kv_heads: 2,
      head_dim: 128,
      ffn_ratio: 3.3333,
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
    until_frac: 0.8,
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
    until_frac: 0.9,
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

  const useUnified32k = (cls.id === 'edith-70m' && isBaseB) || cls.id === 'emery-500m';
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
  shipClassId: ShipClassId = 'edith-70m',
): Record<string, unknown> {
  const cls = SHIP_CLASSES.find((c) => c.id === shipClassId) ?? SHIP_CLASSES[0];
  return composeShipSpecFor(cls, baseId, fitoutId);
}

export const NED_BASES: readonly EdithBase[] = [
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
      summary: '5-layer miniature of Edith Base B: 4× Gated DeltaNet (allow_neg_eigval β ∈ [0, 2], hd=64) + 1× NoPE attention.',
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
      why: 'Fastest way to verify every Edith Base B upgrade locally on Apple Silicon.',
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
      summary: 'Mirrors Edith Base B’s exact 4:1 Gated DeltaNet (β ∈ [0, 2]) + NoPE ratio at 7M scale.',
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
      why: 'Proves zero `<G>` collapse before scaling to Edith.',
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

export const EDITH_HULL_SCREEN: HullScreenPlan = {
  title: '3-Arm Fixed-Cost Hull Screen',
  subtitle: 'Race all 3 challenger hulls head-to-head on 2.5B identical tokens before spending ~$28 on the full 80B Base B voyage.',
  tokensPerArm: '2.5B tokens / arm (~38k steps · identical seed, batch & corpus)',
  estTotalUsd: 4.2,
  hardCapUsd: 5.0,
  cliCommand: 'thorp hull-screen --ship edith-70m --arms gdn-nope-10l,mamba2-rope-12l,swa-nope-12l --tokens 2.5B --budget-usd 5.00',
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
export const EMERY_BASES: readonly EdithBase[] = [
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
      why: 'Reference baseline only; hard-gated until Edith 70M Base B clears Gate B.',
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
      why: 'Hard-gated: zero 500M GPU spend until Edith 70M Base B proves the full Olmicro + Rocket RLVR stack.',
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
      why: 'Scales the Edith 70M winning recipe to 500M with 16k+ context headroom and the smallest dense KV cache.',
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
    next: 'Unlocks after Edith Gate B',
    tip: {
      title: 'Hard 500M Spend Gate',
      summary: 'Zero GPU budget may be spent on Fred Emery (500M) until Edith Cowan (70M) Base B proves every upgrade.',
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
    id: 'edith-70m',
    shape: {
      shipSlug: 'edith-cowan',
      shipSize: '70m',
      stageCtx: [2048, 4096, 8192],
      evalEvery: { pretrain: 5000, 'decay-soup': 1000, 'rocket-rlvr': 100 },
      evalPreset: { pretrain: 1, 'decay-soup': 1, 'rocket-rlvr': 2 },
      gpu: 'RTX 5090',
      cards: { pretrain: 2, 'decay-soup': 2, 'rocket-rlvr': 1 },
      lr: { pretrain: 0.0006, 'decay-soup': 0.0003, 'rocket-rlvr': 0.00001 },
      batchTokens: { pretrain: 65536, 'decay-soup': 65536, 'rocket-rlvr': 16384 },
      microBatchExtras: true,
      execution: { distStrategy: 'auto', emaDevice: 'auto', deferGenerativeEvals: true, align: 64 },
      rl: { steps: 600, groupSize: 16 },
      tokeniserTrainOn: 'lists/50m-tokeniser-v1.csv',
    },
    label: 'Edith Cowan (70M)',
    shortName: 'Edith',
    sizeLabel: '70M',
    vocab: 16384,
    bases: EDITH_BASES,
    hulls: HULL_OPTIONS,
    comparison: COMPARISON_ROWS,
    fitoutHints: {
      pretrain: 'Base B ~16h · ~$22',
      'decay-soup': '~3–4h · ~$5',
      'rocket-rlvr': '~2.5h · ~$6',
    },
    hullScreen: EDITH_HULL_SCREEN,
    tip: {
      title: 'Edith Cowan (70M) — Flagship Validation Ship',
      summary: 'Your primary 70M cloud-trained class: proves every Olmicro and Rocket RLVR upgrade before unlocking larger models.',
      why: '16k tokeniser, 2k→4k→8k context, ~20h on 2× RTX 5090.',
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
    gated: 'Hard-gated: zero 500M GPU spend until Edith Cowan (70M) Base B clears Gate B.',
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
      why: 'You can inspect and configure 500M blueprints here, but GPU hiring stays locked until Edith Base B proves out.',
    },
  },
];

export interface LibraryLink {
  label: string;
  href: string;
  tip: ConceptTip;
}

export const CANONICAL_WING_KEYS = ['english', 'knowledge', 'skills', 'conversation', 'character'] as const;
export type CanonicalWingKey = (typeof CANONICAL_WING_KEYS)[number];

export const LIBRARY_WING_LINKS: Record<string, LibraryLink> = {
  english: {
    label: 'English',
    href: '/library/wings/english',
    tip: {
      title: 'English Wing (/library/wings/english)',
      summary: 'Clean English prose, Australian literature, classic books, essays, and long-form writing forming the linguistic foundation.',
      why: 'Click to inspect every room, collection, and token share in the English wing.',
    },
  },
  knowledge: {
    label: 'Knowledge',
    href: '/library/wings/knowledge',
    tip: {
      title: 'Knowledge Wing (/library/wings/knowledge)',
      summary: 'History, science & health, society, Australian law & Hansard, technology, and encyclopaedic reference.',
      why: 'Click to browse the Knowledge wing and its rooms.',
    },
  },
  skills: {
    label: 'Skills',
    href: '/library/wings/skills',
    tip: {
      title: 'Skills Wing (/library/wings/skills)',
      summary: 'Code, mathematics, reasoning, V8 JS traces, Ontology v2 (18 tools), and 4-way When2Call restraint.',
      why: 'Heavily upweighted in Stage 2 (Mid-Train) with shuffled inline JSON schemas.',
    },
  },
  conversation: {
    label: 'Conversation',
    href: '/library/wings/conversation',
    tip: {
      title: 'Conversation Wing (/library/wings/conversation)',
      summary: 'Multi-turn dialogue, Q&A, clarification turns, and assistant-masked chat voices.',
      why: 'Shapes concise, natural multi-turn responses without verbose `<think>` drift.',
    },
  },
  character: {
    label: 'Character',
    href: '/library/wings/character',
    tip: {
      title: 'Character Wing (/library/wings/character)',
      summary: 'Who she is, voice/persona, refusals, evil & ethics, and balanced 7-tier Australian Classification (`<G>..<RC>`) training.',
      why: 'Paired with `<rate>` ordinal EMD loss in Stage 2 to eliminate `<G>` majority-class collapse.',
    },
  },
  all_library: {
    label: 'All Wings & Voices →',
    href: '/library/wings',
    tip: {
      title: 'Full Library & Voices Index (/library/wings)',
      summary: 'Opens the complete Library index showing all five canonical wings (English, Knowledge, Skills, Conversation, Character) and their rooms.',
    },
  },
};

export const FIELD_TIPS: Record<string, ConceptTip> = {
  'model.layers': {
    title: 'Layers (Depth)',
    summary: 'Total number of transformer / hybrid blocks in the stack.',
    why: '10 layers = 2 cycles of 4:1 GDN+NoPE; 12 layers = 3 cycles of 3:1 Mamba-2 or SWA.',
  },
  'model.width': {
    title: 'Model Width (d_model)',
    summary: 'Residual stream dimension shared between layers.',
    why: 'Olmicro pairs a narrower residual trunk (512) with wider head_dim (128) and wider SwiGLU FFN (4.75×) for stronger associative memory per parameter.',
  },
  'model.heads': {
    title: 'Query / Recurrent Heads',
    summary: 'Number of attention query heads and Gated DeltaNet recurrent heads.',
    why: '8 heads × 128 head_dim = 1,024 inner mixer width.',
  },
  'model.kv_heads': {
    title: 'KV Heads (GQA)',
    summary: 'Key/Value head count for Grouped-Query Attention.',
    why: '2 KV heads (4:1 GQA) cuts attention KV cache memory by 4× during long-context inference and RL rollouts.',
  },
  'model.head_dim': {
    title: 'Decoupled Head Dimension',
    summary: 'Width of each individual head, independent of `width / heads`.',
    why: 'Fixed at 128 so every DeltaNet head gets a 128×128 state matrix and hits optimal GPU Tensor Core tile sizes.',
  },
  'model.ffn_ratio': {
    title: 'SwiGLU FFN Ratio',
    summary: 'Feed-forward hidden dimension as a multiple of `width`.',
    why: 'Chosen so `width × ffn_ratio` is a multiple of 64 (e.g. 512 × 4.75 = 2,432), eliminating Base A’s unaligned 1,707 FP8 bottleneck.',
  },
  'model.pattern': {
    title: 'Block-Pattern DSL',
    summary: 'Concise string expression repeated across the stack, e.g. `4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)`.',
    why: 'Compiles identically on PyTorch (CUDA) and MLX (Apple Silicon).',
  },
  // 3 December 2026: the CUDA architecture plan's parts (docs/specs/cuda-architecture-methods-plan-2026-12-03.md).
  // All are built for CUDA only; the Mac refuses them by name.
  'model.moe': {
    title: 'Mixture of Experts',
    summary: 'Many small feed-forwards; a router sends each piece to a few of them (top_k of experts).',
    why: 'More knowledge for the same compute a piece. `balance: bias` or `quantile` keeps the experts evenly used without an extra loss; `latent` runs the experts at a narrower width so there can be more of them.',
  },
  'model.attn_sink': {
    title: 'Learned Attention Sinks',
    summary: 'One learned number a head: a place the head can put its attention when nothing in view matters.',
    why: 'gpt-oss pairs sinks with sliding windows. On a docked ship, start it low (-4) so it barely changes her at first.',
  },
  'model.attn_res': {
    title: 'Block Attention Residuals',
    summary: 'Each layer chooses how much of each earlier block of layers to read, instead of one running sum: {block: layers in a block}.',
    why: 'Kimi K3 uses blocks of 12 of its 93 layers; about 8 blocks in all is the rule of thumb.',
  },
  'model.mla': {
    title: 'Multi-Head Latent Attention (mixer: mla)',
    summary: 'Attention that remembers one compressed note a piece (kv_rank wide) and one position key, not full keys and values for every head.',
    why: 'Shrinks the memory a long conversation needs (DeepSeek). It changes what is kept, not what the model can read.',
  },
  'model.attn_gate': {
    title: 'Attention Output Gate',
    summary: 'A learned gate on each channel of the attention output: softplus (starts as the base) or sigmoid (gated MLA, starts at one half).',
    why: 'Lets a head turn itself down where it has nothing useful to add.',
  },
  'model.sparse_attn': {
    title: 'Sparse Attention',
    summary: 'A cheap scorer picks which earlier pieces (token: DeepSeek) or blocks (block: MiniMax) each piece may read; it learns by copying where the full attention looks.',
    why: 'Saves nothing at 4k; it earns its place from about 16k of context. Warm the scorer first with a phase `sparse: warm`, then `sparse: on`.',
  },
  'model.context': {
    title: 'Context Length (Tokens)',
    summary: 'Maximum sequence window the model attends across in a single pass.',
    why: 'With the 3-Stage Curriculum on, Base B pretrains fast at 2,048 (Stage 1), anneals at 4,096 (Stage 2), and extends to 8,192+ (Stage 3).',
  },
  'phases.enabled': {
    title: '3-Stage Olmicro Curriculum DAG',
    summary: 'Splits training into (1) Bulk Pretrain at 2k, (2) High-Purity AIMS/Tools Mid-Train at 4k, and (3) Long-Context Extension at 8k+.',
    why: 'Pins every phase-boundary checkpoint automatically so you can branch multi-seed cooldowns and FP32 `thorp soup` without re-pretraining.',
  },
  'phases.pretrain': {
    title: 'Stage 1 · Bulk Pretrain (0% → 80%)',
    summary: 'Fast 2,048-token pretraining on clean English, Knowledge, and foundational Code/Math with `wsd-slope` and auto FP8.',
    why: 'Training at 2k instead of 4k cuts attention cost in half during the first 80% of tokens.',
  },
  'phases.midtrain': {
    title: 'Stage 2 · High-Purity Mid-Train (80% → 92%)',
    summary: 'Dolmino-style anneal mixing 50% fresh replay with 50% assistant-masked verified tool schemas, 4-way restraint, math, and balanced 7-tier AU ratings.',
    why: 'Turns off FP8 for precision recovery and activates assistant-only loss masking.',
  },
  'phases.long_context': {
    title: 'Stage 3 · Long-Context Extension (92% → 100%)',
    summary: 'Extends context to 8k–16k with ≥40% contiguous long documents (books, Hansard, multi-turn chains) and optional DroPE/NoPE.',
    why: 'Directly fixes Base A’s 0.0 NIAH recall at 3,500 tokens.',
  },
  'execution.kernels': {
    title: 'Auto Kernel Registry',
    summary: 'Automatically negotiates FlashAttention varlen, Liger FLCE, fla-core BF16 Mamba-2 & DeltaNet, fused `<eos>` causal_conv, and MXFP8/FP8.',
    why: 'Fixes the old BF16 vs FP32 tolerance bug that disqualified fla-core on 100% of Base A runs. Non-hashed (never changes run_id).',
  },
  'execution.dist_strategy': {
    title: 'ZeRO-1 Sharded Optimizer',
    summary: 'Shards FP32 master weights and AdamW/Muon states across GPUs whenever `world_size > 1`.',
    why: 'Halves optimizer HBM on 2× RTX 5090 with 100% identical checkpoint binary format.',
  },
  'execution.grad_comm_dtype': {
    title: 'BF16 Gradient Comms',
    summary: 'All-reduces gradients between GPUs in BF16 instead of FP32.',
    why: 'Cuts inter-GPU communication bandwidth in half on PCIe Vast boxes.',
  },
  'execution.ema_device': {
    title: 'Pinned-CPU Async EMA',
    summary: 'Offloads EMA shadow weights and Sieves snapshots to pinned CPU RAM updated on a non-blocking CUDA copy stream.',
    why: 'Reclaims 8 bytes/param of GPU HBM and eliminates the 15% late-voyage throughput drop seen on Base A.',
  },
  'execution.defer_generative_evals': {
    title: 'Off-Box Async Generative Evals',
    summary: 'Runs only fast tensor-loss readings (<10 s) on the GPU box while queueing slow generative evals (`bfcl`, `when2call`, `ontology_v2`, `niah`) off-box.',
    why: 'Prevents multi-GPU boxes from idling for 39 minutes per eval reading.',
  },
  'execution.tensor_core_align': {
    title: 'Tensor Core Width Alignment',
    summary: 'Enforces every large linear layer in `layers.*` to be a multiple of 64 (70M) or 128 (500M+).',
    why: 'Fails fast at preflight before hiring a GPU if a SwiGLU width like 1,707 would silently drop out of FP8.',
  },
  'decision_loss.enabled': {
    title: '<rate> StructuredDecisionLoss (Ordinal EMD)',
    summary: 'Computes class-balanced CE + squared Earth-Mover Distance (cumulative CDF L2 loss) specifically on `<rate>` trigger positions.',
    why: 'Near-zero compute overhead and stops majority-class `<G>` collapse on skewed safety corpora.',
  },
  'decision_loss.emd_weight': {
    title: 'EMD Weight',
    summary: 'Weight on the ordinal Earth-Mover Distance penalty relative to class-balanced cross-entropy.',
    why: '0.25 gives strong ordinal ordering (`G < PG < M < MA15+ < R18+ < X18+ < RC`) without hurting sharp top-1 calibration.',
  },
  'decision_loss.label_smoothing': {
    title: 'Label Smoothing',
    summary: 'Prevents overconfident logits on borderline ratings (`PG`/`M` and `R18+`/`RC`).',
    why: 'Keeps probability distributions calibrated for conservative runtime risk escalation (`P(>= MA15+) > 0.25`).',
  },
  'decay.section': {
    title: 'Decay & Soup (Stage 2/3 Cooldown + FP32 Averaging)',
    summary: 'Branches from an existing Base checkpoint to run a high-purity cooldown with assistant-only loss masking and `<rate>` EMD, then averages 2+ seeds in FP32 via `thorp soup`.',
    why: 'Produces the clean `*-soup` checkpoint that Rocket RLVR branches from — without re-pretraining the Base.',
  },
  'decay.seeded_from': {
    title: 'Seeded From (`seeded_from.run`)',
    summary: 'Checkpoint or run code to branch from (e.g. `70m@c29` for Base A or `70m@c30` for Base B).',
    why: 'Lets you iterate on post-training recipes independently of the expensive 70B–80B Base run.',
  },
  'decay.mode': {
    title: 'Init Mode (`seeded_from.mode`)',
    summary: '`weights` loads model weights with a fresh optimizer for a clean cooldown; `resume` restores optimizer state too.',
    why: '`weights` is standard for Decay & Soup so the new high-purity mix doesn’t inherit stale pretraining momentum.',
  },
  'decay.lr_scale': {
    title: 'LR Scale (`seeded_from.lr_scale`)',
    summary: 'Multiplier on the learning rate when branching from the base checkpoint (default `0.2`).',
    why: 'Keeps cooldown updates gentle so the ship retains its general English & knowledge while sharpening tools and ratings.',
  },
  'decay.lr': {
    title: 'Cooldown Learning Rate (`optim.lr`)',
    summary: 'Peak learning rate for the Decay cooldown leg (default `0.0003` vs `0.001` in pretraining).',
    why: 'Lower LR prevents catastrophic forgetting during high-purity AIMS & long-context annealing.',
  },
  'decay.loss_mask': {
    title: 'Assistant-Only Loss Mask (`optim.loss_mask`)',
    summary: 'Computes cross-entropy loss only on assistant responses and tool calls, masking out user prompts and tool outputs.',
    why: 'Stops the model from wasting capacity memorising prompt boilerplate and sharpens turn-taking.',
  },
  'decay.soup': {
    title: 'FP32 Model Soup (`thorp soup`)',
    summary: 'Averages weights across 2+ independently seeded Decay cooldown runs in FP32 to smooth variance and lift held-out accuracy.',
    why: 'Consistently beats any single seed and creates a much stronger starting point for Rocket RLVR.',
  },
  'rl.enabled': {
    title: 'Chartered Rocket RLVR (Path B)',
    summary: 'Runs preemption-safe RLVR under `thorp charter sail` with step-level checkpoints (weights, FP32 optimizer, prompt cursor, RNG state).',
    why: 'Unlocks Olmicro’s 400–800 step post-soup reasoning & tool-calling jump with full AutoRL fault monitoring.',
  },
  'rl.mode': {
    title: 'RL Mode',
    summary: '`rft_then_grpo` runs cold-start Rejection-Sampling FT where `pass@1 < 0.15`, then Dr.GRPO/DAPO; or run `grpo` / `simpo` directly.',
    why: 'Prevents zero-signal cold-start collapse on hard multi-turn tool chains.',
  },
  'rl.steps': {
    title: 'RL Steps',
    summary: 'Number of Rocket RLVR policy update steps (Olmicro sweet spot: 400–800 steps).',
    why: '600 steps takes ~2.5 hours on 2× RTX 5090 at 70M.',
  },
  'rl.group_size': {
    title: 'Group Size (G)',
    summary: 'Number of completions sampled per prompt in one shared-prefill KV/state batch.',
    why: 'G=16 gives low-variance Dr.GRPO advantages while sharing prompt prefill cost across all 16 rollouts.',
  },
  'rl.clip_eps_high': {
    title: 'DAPO Asymmetric Clip-Higher',
    summary: 'Upper PPO ratio clip (0.28 vs lower 0.20) so low-probability good tokens can rise faster without collapsing entropy.',
    why: 'Prevents premature entropy collapse during 600-step RLVR sprints.',
  },
  'rl.filter_zero_var': {
    title: 'Dynamic Zero-Variance Group Filter',
    summary: 'Drops groups where all G rollouts got the exact same reward (`std < 1e-6`) BEFORE running `ref_logps` or backward.',
    why: 'Saves wasted compute on solved or impossible prompts and pairs with difficulty-weighted queue refill.',
  },
  'rl.tis_cap': {
    title: 'Truncated Importance Sampling Cap',
    summary: 'Caps `exp(learner_logp - sampler_logp)` at `tis_cap` (4.0) to correct any sampler–learner numerical drift.',
    why: 'Eliminates redundant epoch-0 `old_logps` forward pass while keeping async/bounded-staleness updates stable.',
  },
  'rl.verifiers': {
    title: 'Parallel Async Verifiers',
    summary: 'Sandboxed tool & reward verifiers executed in parallel across a worker pool.',
    why: 'Covers V8 JS/math (`browser.js`), all 18 Ontology v2 tools + RBAC roles, JSON schema AST, When2Call restraint, and 7-tier AU ratings.',
  },
  'eval.section': {
    title: 'Scoring & Evals Schedule',
    summary: 'Choose which held-out tests the ship is graded against (`eval.evaluators`) and how often readings fire during the voyage (`eval.every_steps`, `eval.light`, and `score_aboard_every`).',
    why: 'Fast tensor-loss probes (`fast`) run on-box in seconds; generative writers (`gen`) defer off-box automatically when `Defer Generative Evals Off-Box` is enabled in Section 3.',
  },
  'eval.every_steps': {
    title: 'Full Eval Cadence (`eval.every_steps`)',
    summary: 'Number of training steps between full evaluation readings across every selected test.',
    why: '5,000 steps on Edith 70M pretraining gives ~24 readings across 80B tokens without bloating total runtime.',
  },
  'eval.light_every_steps': {
    title: 'Light Pulse Cadence (`eval.light.every_steps`)',
    summary: 'Optional higher-frequency `ce_bpb` pulse between full evaluations to catch loss spikes or phase-boundary cliffs early.',
    why: 'Set to 0 or toggle off to run full readings only.',
  },
  'eval.sets': {
    title: 'Held-Out Eval Set (`eval.sets`)',
    summary: 'Held-out document manifest used by `ce_bpb`, `bpb_split`, and loss-based probes. Strictly excluded from training by the pre-quote leak gate.',
    why: '`hole-cards-unseen` is the canonical unseen validation set across English, Code, and Australian prose.',
  },
  'eval.score_aboard_every': {
    title: 'On-Box Writer Thinning (`score_aboard_every`)',
    summary: 'When generative writers are kept aboard the GPU box, runs them only on every Nth full reading (and always at the final step). Non-hashed (`x-hashed: false`).',
    why: 'Thinning heavy writers to every 4th reading saved ~23 hours on 2× RTX 5090 while keeping `ce_bpb` at every reading.',
  },
  'eval.evaluators': {
    title: 'Selected Evaluators (`eval.evaluators`)',
    summary: 'Toggle individual benchmarks or pick a suite preset. `fast` tests run in a single forward pass; `gen` tests decode text.',
    why: '`ce_bpb` stays in the loop as the core milestone score; generative tests respect your Section 3 off-box deferral setting.',
  },
  'preflight.params': {
    title: 'Meta-Device Parameter Count',
    summary: 'Exact total and non-embedding parameter count computed in <30 ms on PyTorch `meta` device (0 GPU memory).',
    why: 'Guarantees strict equal-parameter parity (±2%) when comparing Base A vs Base B.',
  },
  'preflight.fp8': {
    title: 'FP8 Linear Coverage',
    summary: 'Percentage of layer matmul weights eligible for FP8 Tensor Core acceleration (both dimensions divisible by 16).',
    why: 'Target ≥99%; Base A’s 1,707 SwiGLU width dropped coverage to ~29%.',
  },
  'preflight.run_id': {
    title: 'Scientific Run ID (SHA-1)',
    summary: 'Content-addressed hash of scientific spec fields. Hardware `execution.*` settings are excluded (`x-hashed: false`).',
    why: 'Auto-tuning kernels, ZeRO-1, or CPU EMA never creates duplicate scientific runs.',
  },
};
