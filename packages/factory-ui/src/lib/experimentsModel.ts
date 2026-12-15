// Pure domain models, presets, and helpers extracted from components/islands/ExperimentsStudio.tsx.

export type GoalId = 'hull' | 'data-mix' | 'tokeniser' | 'lr-sweep' | 'post-train';
export type CloudClassId = 'edith-70m' | 'flagship-100m' | 'emery-500m' | 'onprem-1b';

export interface CloudClassInfo {
  id: CloudClassId;
  label: string;
  size: string;
  gpu: string;
  usdPerArmBase: number; // for 2B tokens (or standard post-train sprint)
  estMinsBase: number;
}

export const CLOUD_CLASSES: readonly CloudClassInfo[] = [
  {
    id: 'edith-70m',
    label: 'Edith Cowan (70M)',
    size: '70M',
    gpu: '1× RTX 5090 (Cloud)',
    usdPerArmBase: 1.4,
    estMinsBase: 35,
  },
  {
    id: 'flagship-100m',
    label: 'Flagship MCP (100M · Option C)',
    size: '100M',
    gpu: '1× RTX 5090 (Cloud)',
    usdPerArmBase: 2.2,
    estMinsBase: 50,
  },
  {
    id: 'emery-500m',
    label: 'Fred Emery (500M)',
    size: '500M',
    gpu: '2× RTX 5090 (Cloud)',
    usdPerArmBase: 8.0, // the 300M's 4.8 scaled by size (decision 605)
    estMinsBase: 125,
  },
  {
    id: 'onprem-1b',
    label: 'On-Premise (1B · Probe)',
    size: '1B',
    gpu: '4× H100 SXM (Cloud)',
    usdPerArmBase: 11.5,
    estMinsBase: 65,
  },
];

export interface GoalConfig {
  id: GoalId;
  goalTitle: string;
  experimentType: string;
  badge: string;
  why: string;
  promoteTarget: 'scratch' | 'finetune';
  rubric: readonly { weight: string; label: string }[];
}

export const GOALS: readonly GoalConfig[] = [
  {
    id: 'hull',
    goalTitle: 'Faster inference & long context (8k+)',
    experimentType: 'Hull Architecture Screen',
    badge: 'Speed · KV-State',
    why: 'Mix & match candidate attention/SSM mixers, looped depths, positional encodings, and MoE/skip switches to find the fastest hull with clean 8k extrapolation.',
    promoteTarget: 'scratch',
    rubric: [
      { weight: '35%', label: 'Speed & KV-State' },
      { weight: '30%', label: 'Recall / 8k Extrap' },
      { weight: '25%', label: 'Language AU (BPB)' },
      { weight: '10%', label: 'Task & Code' },
    ],
  },
  {
    id: 'data-mix',
    goalTitle: 'Better English, domain knowledge, or code',
    experimentType: 'Data-Mix & Pipeline Ablation',
    badge: 'Quality · Provenance',
    why: 'Race corpus recipes on the exact same hull & seed to prove your domain mix or pipeline.yaml lifts target evals without hurting English.',
    promoteTarget: 'scratch',
    rubric: [
      { weight: '40%', label: 'Language AU (BPB)' },
      { weight: '30%', label: 'Domain / Pipeline Eval' },
      { weight: '20%', label: 'Task & Code' },
      { weight: '10%', label: 'Zero-Regression Guard' },
    ],
  },
  {
    id: 'tokeniser',
    goalTitle: 'More text per window & lower decode cost',
    experimentType: 'Tokeniser A/B (Fair BPB)',
    badge: 'Compression · Throughput',
    why: 'Compare vocabularies fairly in bits-per-byte on identical raw bytes to maximise effective 8k context span and net KB/s.',
    promoteTarget: 'scratch',
    rubric: [
      { weight: '40%', label: 'Bits-per-Byte (BPB)' },
      { weight: '30%', label: 'Effective 8k Span' },
      { weight: '20%', label: 'Net KB/s Throughput' },
      { weight: '10%', label: 'Embed Param Share' },
    ],
  },
  {
    id: 'lr-sweep',
    goalTitle: 'Cheaper training without losing quality',
    experimentType: 'LR, Schedule & Precision Sweep',
    badge: 'Cost / Quality',
    why: 'Test peak learning rates, decay schedules, and BF16 vs. FP8 to reach lower loss per GPU-dollar with zero gradient spikes.',
    promoteTarget: 'scratch',
    rubric: [
      { weight: '45%', label: 'BPB per GPU-Dollar' },
      { weight: '25%', label: 'Convergence Speed' },
      { weight: '20%', label: 'Grad-Norm Stability' },
      { weight: '10%', label: 'Held-Out Generalisation' },
    ],
  },
  {
    id: 'post-train',
    goalTitle: 'Better tool-calling, reasoning, or abstention',
    experimentType: 'Post-Training & RSI Bake-Off',
    badge: 'RSI · RLVR · Distill',
    why: 'Race SFT, LoRA, RSI (Iterative RFT / STaR), Dr. GRPO, SimPO, Top-K Distillation, and Soups to prove exact Before → After gains.',
    promoteTarget: 'finetune',
    rubric: [
      { weight: '35%', label: 'Tool-Calling (BFCL)' },
      { weight: '30%', label: 'Reasoning & Code' },
      { weight: '20%', label: 'Abstention & <rate>' },
      { weight: '15%', label: 'Zero English Drift' },
    ],
  },
];

export interface CustomArm {
  id: string;
  // Hull options (aligned with backend/thorp/kernel/models/components.py & gpt_torch_ext.py)
  mixer: string;
  customPattern: string;
  positions: 'nope' | 'rope' | 'alibi' | 'learned';
  depth: '6L' | '8L' | '10L' | '12L' | '16L' | '24L' | '25L';
  loop: 1 | 2 | 3 | 4;
  shareEvery: 1 | 2 | 3 | 4;
  feedForward: 'swiglu' | 'relu2' | 'geglu' | 'gelu' | 'moe' | 'latent-moe';
  attnGate: 'none' | 'softplus' | 'sigmoid';
  sparseAttn: 'none' | 'token' | 'block';
  attnSink: boolean;
  attnRes: boolean;
  unetSkips: boolean;
  valueResidual: boolean;
  // Tokeniser option
  tokeniser: string;
  // Data-Mix options
  diet: string;
  pipelineBlendPct: number;
  // Cheaper-training / Optimiser Sweep options (aligned with OptimSpec in spec.py)
  optimiser: 'adamw' | 'adamw+muon' | 'muon';
  lr: string;
  schedule: 'wsd-slope' | 'wsd' | 'cosine' | 'linear' | 'constant';
  precision: 'bf16' | 'fp8:auto' | 'fp8:rowwise' | 'fp8:tensorwise' | 'fp8:rowwise_with_gw_hp' | 'fp8:mxfp8';
  batchTokens: '32k' | '64k' | '128k' | '256k';
  useMtp: boolean;
  useQat: boolean;
  useEma: boolean;
  // Post-Training & RSI options (aligned with RLSpec, TeachSpec, distill.py, pocket_rl.py, soup.py)
  ftMethod:
    | 'rft-rsi'
    | 'rft-then-grpo'
    | 'rocket-rlvr-grpo'
    | 'simpo'
    | 'distill-topk'
    | 'teach-sft'
    | 'full-sft'
    | 'lora-r64'
    | 'lora-r16'
    | 'decision-emd'
    | 'model-soup';
  ftFocus: 'tools-json' | 'reasoning-code' | 'domain-abstention' | 'full-mix';
  rlGroupSize: 4 | 8 | 16 | 32;
  rlMaxTurns: 1 | 3 | 6;
  usePocketRl: boolean;
  useDrGrpo: boolean;
  useZeroVarFilter: boolean;
  useEmdSlot: boolean;
}

export const MIXER_OPTIONS = [
  { id: '4:1-gdn', label: '4:1 Gated DeltaNet + Attn (GDN)' },
  { id: '3:1-gdn', label: '3:1 Gated DeltaNet + Attn (GDN · Higher Recall)' },
  { id: '4:1-kda', label: '4:1 Kimi Delta Attention + Attn (KDA)' },
  { id: 'mla', label: 'Multi-Head Latent Attention (MLA · DeepSeek)' },
  { id: 'pure-gqa', label: 'Pure GQA Attention' },
  { id: '3:1-mamba2', label: '3:1 Mamba-2 + Attn Hybrid' },
  { id: '3:1-swa512', label: '3:1 Sliding Window (SWA-512) + Attn' },
  { id: 'parallel-mamba', label: 'Parallel Mamba-2 + Attn' },
  { id: 'branch', label: 'Multi-Branch Transformer (branch)' },
  { id: 'pure-deltanet', label: 'Pure Gated DeltaNet (100% linear)' },
  { id: 'pure-kda', label: 'Pure Kimi Delta Attention (100% KDA)' },
  { id: 'pure-mamba2', label: 'Pure Mamba-2 (100% SSM)' },
  { id: 'custom-pattern', label: 'Custom Pattern String…' },
];

export const FFN_OPTIONS = [
  { id: 'swiglu', label: 'SwiGLU (Default)' },
  { id: 'relu2', label: 'ReLU²' },
  { id: 'geglu', label: 'GeGLU' },
  { id: 'gelu', label: 'GELU' },
  { id: 'moe', label: 'MoE (8 experts · top-2)' },
  { id: 'latent-moe', label: 'LatentMoE (CUDA)' },
];

export const TOKENISER_OPTIONS = [
  { id: 'spm-bpe-8k', label: 'Lean 8k SPM-BPE' },
  { id: 'spm-bpe-16k', label: 'Balanced 16k SPM-BPE' },
  { id: 'byte-bpe-32k', label: 'Unified 32k Byte-BPE (Recommended)' },
  { id: 'spm-bpe-32k', label: 'Wide 32k SPM-BPE' },
  { id: 'byte-bpe-49k', label: 'Technical 49k Byte-BPE' },
  { id: 'byte-bpe-65k', label: 'Frontier 65k Byte-BPE' },
];

export const DIET_OPTIONS = [
  { id: 'canonical-5wing', label: 'Canonical 5-Wing Library' },
  { id: 'english-heavy', label: 'English Prose & Books (+20%)' },
  { id: 'skills-code-heavy', label: 'Skills, Systems Code & Tools (+20%)' },
  { id: 'robotics-vertical', label: 'Robotics (ROS 2 / PX4 / MAVLink)' },
  { id: 'health-vertical', label: 'Health (OpenFDA / FHIR / PMC OA)' },
];

export const POST_TRAIN_METHODS: readonly { id: CustomArm['ftMethod']; label: string; isRl?: boolean }[] = [
  { id: 'rft-rsi', label: 'RSI · Iterative RFT (STaR Self-Play)', isRl: true },
  { id: 'rft-then-grpo', label: 'RSI Warmup → Dr. GRPO (rft_then_grpo)', isRl: true },
  { id: 'rocket-rlvr-grpo', label: 'Dr. GRPO / Rocket RLVR (Online RL)', isRl: true },
  { id: 'simpo', label: 'SimPO Preference (+ SFT Anchor)', isRl: true },
  { id: 'distill-topk', label: 'Top-K Logit Distillation (Teacher KL)' },
  { id: 'teach-sft', label: 'Synthetic Teacher + Cross-Family Grader SFT' },
  { id: 'full-sft', label: 'Full-Weight SFT (Baseline)' },
  { id: 'lora-r64', label: 'LoRA Adapter (r=64)' },
  { id: 'lora-r16', label: 'LoRA Adapter (r=16)' },
  { id: 'decision-emd', label: 'Structured Decision / EMD (<rate>)' },
  { id: 'model-soup', label: 'Checkpoint Soup (Weight Merge)' },
];

export function defaultArmsFor(goal: GoalId): CustomArm[] {
  const base = (id: string, patch: Partial<CustomArm>): CustomArm => ({
    id,
    mixer: '4:1-gdn',
    customPattern: '4x(deltanet:neg_eigval) + 1x(attn:nope)',
    positions: 'nope',
    depth: '10L',
    loop: 1,
    shareEvery: 1,
    feedForward: 'swiglu',
    attnGate: 'none',
    sparseAttn: 'none',
    attnSink: false,
    attnRes: false,
    unetSkips: false,
    valueResidual: false,
    tokeniser: 'byte-bpe-32k',
    diet: 'canonical-5wing',
    pipelineBlendPct: 0,
    optimiser: 'adamw',
    lr: '1e-3',
    schedule: 'wsd-slope',
    precision: 'bf16',
    batchTokens: '64k',
    useMtp: false,
    useQat: false,
    useEma: false,
    ftMethod: 'full-sft',
    ftFocus: 'tools-json',
    rlGroupSize: 16,
    rlMaxTurns: 3,
    usePocketRl: false,
    useDrGrpo: true,
    useZeroVarFilter: true,
    useEmdSlot: false,
    ...patch,
  });

  if (goal === 'hull') {
    return [
      base('arm-1', { mixer: '4:1-gdn', positions: 'nope', depth: '10L', loop: 1 }),
      base('arm-2', { mixer: 'mla', positions: 'rope', depth: '12L', attnGate: 'sigmoid' }),
      base('arm-3', { mixer: '4:1-gdn', positions: 'nope', depth: '8L', loop: 2, unetSkips: true }),
    ];
  }
  if (goal === 'data-mix') {
    return [
      base('arm-1', { diet: 'canonical-5wing', pipelineBlendPct: 0 }),
      base('arm-2', { diet: 'skills-code-heavy', pipelineBlendPct: 0 }),
      base('arm-3', { diet: 'canonical-5wing', pipelineBlendPct: 20 }),
    ];
  }
  if (goal === 'tokeniser') {
    return [
      base('arm-1', { tokeniser: 'spm-bpe-16k' }),
      base('arm-2', { tokeniser: 'byte-bpe-32k' }),
      base('arm-3', { tokeniser: 'byte-bpe-49k' }),
    ];
  }
  if (goal === 'lr-sweep') {
    return [
      base('arm-1', { optimiser: 'adamw', lr: '1e-3', schedule: 'cosine', precision: 'bf16', batchTokens: '64k' }),
      base('arm-2', { optimiser: 'adamw+muon', lr: '1e-3', schedule: 'wsd-slope', precision: 'fp8:rowwise_with_gw_hp', batchTokens: '64k', useMtp: true }),
      base('arm-3', { optimiser: 'adamw+muon', lr: '1.5e-3', schedule: 'wsd', precision: 'fp8:mxfp8', batchTokens: '128k', useMtp: true, useEma: true }),
    ];
  }
  return [
    base('arm-1', { ftMethod: 'full-sft', ftFocus: 'tools-json' }),
    base('arm-2', { ftMethod: 'rft-rsi', ftFocus: 'tools-json', rlGroupSize: 16, rlMaxTurns: 3, useZeroVarFilter: true }),
    base('arm-3', { ftMethod: 'rft-then-grpo', ftFocus: 'tools-json', rlGroupSize: 16, rlMaxTurns: 3, useDrGrpo: true, usePocketRl: true, useZeroVarFilter: true }),
  ];
}

/** 1-click 100M MCP Pre-Flight Bake-Off: Option C (4:1 GDN) vs Safer Hybrid (3:1 GDN) vs Pure GQA control. */
export function flagship100mPreflightArms(): CustomArm[] {
  const hullDefaults = defaultArmsFor('hull')[0];
  return [
    {
      ...hullDefaults,
      id: 'preflight-option-c-4to1',
      mixer: '4:1-gdn',
      positions: 'nope',
      depth: '25L',
      feedForward: 'swiglu',
      attnGate: 'softplus',
      valueResidual: true,
      optimiser: 'adamw+muon',
      useMtp: true,
    },
    {
      ...hullDefaults,
      id: 'preflight-safe-3to1',
      mixer: '3:1-gdn',
      positions: 'nope',
      depth: '24L',
      feedForward: 'swiglu',
      attnGate: 'softplus',
      valueResidual: true,
      optimiser: 'adamw+muon',
      useMtp: true,
    },
    {
      ...hullDefaults,
      id: 'preflight-pure-gqa',
      mixer: 'pure-gqa',
      positions: 'rope',
      depth: '25L',
      feedForward: 'swiglu',
      attnGate: 'none',
      valueResidual: false,
      optimiser: 'adamw+muon',
      useMtp: true,
    },
  ];
}

export function armSummary(goal: GoalId, arm: CustomArm): string {
  if (goal === 'hull') {
    const m = arm.mixer === 'custom-pattern'
      ? arm.customPattern
      : (MIXER_OPTIONS.find((x) => x.id === arm.mixer)?.label ?? arm.mixer);
    const baseLayers = parseInt(arm.depth, 10) || 10;
    const depthLabel = arm.loop > 1 ? `${arm.depth}×${arm.loop} (${baseLayers * arm.loop}L eff.)` : arm.depth;
    const extras = [
      arm.shareEvery > 1 ? `share:${arm.shareEvery}` : '',
      arm.feedForward !== 'swiglu' ? arm.feedForward : '',
      arm.attnGate !== 'none' ? `gate:${arm.attnGate}` : '',
      arm.sparseAttn !== 'none' ? `sparse:${arm.sparseAttn}` : '',
      arm.attnSink ? 'sink' : '',
      arm.attnRes ? 'attn_res' : '',
      arm.unetSkips ? 'unet_skips' : '',
      arm.valueResidual ? 'value_res' : '',
    ].filter(Boolean);
    return `${depthLabel} · ${m} · ${arm.positions.toUpperCase()}${extras.length ? ` (${extras.join(', ')})` : ''}`;
  }
  if (goal === 'tokeniser') {
    return TOKENISER_OPTIONS.find((x) => x.id === arm.tokeniser)?.label ?? arm.tokeniser;
  }
  if (goal === 'data-mix') {
    const d = DIET_OPTIONS.find((x) => x.id === arm.diet)?.label ?? arm.diet;
    return arm.pipelineBlendPct > 0 ? `${d} + ${arm.pipelineBlendPct}% pipeline.yaml` : d;
  }
  if (goal === 'lr-sweep') {
    const flags = [arm.useMtp ? 'MTP' : '', arm.useQat ? 'QAT' : '', arm.useEma ? 'EMA' : ''].filter(Boolean);
    return `${arm.optimiser} · LR ${arm.lr} · ${arm.schedule} · ${arm.precision} · batch ${arm.batchTokens}${flags.length ? ` (${flags.join('+')})` : ''}`;
  }
  const m = POST_TRAIN_METHODS.find((x) => x.id === arm.ftMethod);
  const rlExtras = m?.isRl
    ? [
        `G=${arm.rlGroupSize}`,
        `${arm.rlMaxTurns}t`,
        arm.usePocketRl ? 'PocketRL' : '',
        arm.useDrGrpo && (arm.ftMethod === 'rocket-rlvr-grpo' || arm.ftMethod === 'rft-then-grpo') ? 'Dr.GRPO' : '',
        arm.useZeroVarFilter ? 'zero-var' : '',
      ].filter(Boolean)
    : [];
  if (arm.useEmdSlot) rlExtras.push('EMD');
  return `${m?.label ?? arm.ftMethod} · ${arm.ftFocus}${rlExtras.length ? ` (${rlExtras.join(', ')})` : ''}`;
}
