// Experiments Studio (/ends-of-invention/factory/experiments):
// Cloud-GPU-only, goal-first controlled bake-offs (2–4 customisable arms under a hard USD cap)
// so builders can prove what improves speed, English, tool-calling, reasoning, or cost-per-quality
// before committing to a full pretrain or fine-tune.

import { useCallback, useEffect, useMemo, useState } from 'react';
import { writeFactoryDraft } from '../../lib/factoryDraft';
import '../../styles/bench.css';
import { Select } from '../ui/select';
import { Tip } from '../ui/tooltip';

type GoalId = 'hull' | 'data-mix' | 'tokeniser' | 'lr-sweep' | 'post-train';
type CloudClassId = 'edith-70m' | 'emery-500m' | 'onprem-1b';

interface CloudClassInfo {
  id: CloudClassId;
  label: string;
  size: string;
  gpu: string;
  usdPerArmBase: number; // for 2B tokens (or standard post-train sprint)
  estMinsBase: number;
}

const CLOUD_CLASSES: readonly CloudClassInfo[] = [
  {
    id: 'edith-70m',
    label: 'Edith Cowan (70M)',
    size: '70M',
    gpu: '1× RTX 5090 (Cloud)',
    usdPerArmBase: 1.4,
    estMinsBase: 35,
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

interface GoalConfig {
  id: GoalId;
  goalTitle: string;
  experimentType: string;
  badge: string;
  why: string;
  promoteTarget: 'scratch' | 'finetune';
  rubric: readonly { weight: string; label: string }[];
}

const GOALS: readonly GoalConfig[] = [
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

interface CustomArm {
  id: string;
  // Hull options (aligned with backend/thorp/kernel/models/components.py & gpt_torch_ext.py)
  mixer: string;
  customPattern: string;
  positions: 'nope' | 'rope' | 'alibi' | 'learned';
  depth: '6L' | '8L' | '10L' | '12L' | '16L';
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

const MIXER_OPTIONS = [
  { id: '4:1-gdn', label: '4:1 Gated DeltaNet + Attn (GDN)' },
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

const FFN_OPTIONS = [
  { id: 'swiglu', label: 'SwiGLU (Default)' },
  { id: 'relu2', label: 'ReLU²' },
  { id: 'geglu', label: 'GeGLU' },
  { id: 'gelu', label: 'GELU' },
  { id: 'moe', label: 'MoE (8 experts · top-2)' },
  { id: 'latent-moe', label: 'LatentMoE (CUDA)' },
];

const TOKENISER_OPTIONS = [
  { id: 'spm-bpe-8k', label: 'Lean 8k SPM-BPE' },
  { id: 'spm-bpe-16k', label: 'Balanced 16k SPM-BPE' },
  { id: 'byte-bpe-32k', label: 'Unified 32k Byte-BPE (Recommended)' },
  { id: 'spm-bpe-32k', label: 'Wide 32k SPM-BPE' },
  { id: 'byte-bpe-49k', label: 'Technical 49k Byte-BPE' },
  { id: 'byte-bpe-65k', label: 'Frontier 65k Byte-BPE' },
];

const DIET_OPTIONS = [
  { id: 'canonical-5wing', label: 'Canonical 5-Wing Library' },
  { id: 'english-heavy', label: 'English Prose & Books (+20%)' },
  { id: 'skills-code-heavy', label: 'Skills, Systems Code & Tools (+20%)' },
  { id: 'robotics-vertical', label: 'Robotics (ROS 2 / PX4 / MAVLink)' },
  { id: 'health-vertical', label: 'Health (OpenFDA / FHIR / PMC OA)' },
];

const POST_TRAIN_METHODS: readonly { id: CustomArm['ftMethod']; label: string; isRl?: boolean }[] = [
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

function defaultArmsFor(goal: GoalId): CustomArm[] {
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

function armSummary(goal: GoalId, arm: CustomArm): string {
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

export default function ExperimentsStudio() {
  const [goalId, setGoalId] = useState<GoalId>('hull');
  const [cloudClassId, setCloudClassId] = useState<CloudClassId>('edith-70m');
  const [tokensPerArm, setTokensPerArm] = useState<'500M' | '1B' | '2B' | '5B'>('2B');
  const [hardCapUsd, setHardCapUsd] = useState<number>(5);
  const [seed, setSeed] = useState<number>(42);
  const [arms, setArms] = useState<CustomArm[]>(() => defaultArmsFor('hull'));

  const [confirmOpen, setConfirmOpen] = useState(false);
  const [launching, setLaunching] = useState(false);
  const [notice, setNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);

  const activeGoal = useMemo(() => GOALS.find((g) => g.id === goalId) ?? GOALS[0], [goalId]);
  const cloudClass = useMemo(
    () => CLOUD_CLASSES.find((c) => c.id === cloudClassId) ?? CLOUD_CLASSES[0],
    [cloudClassId],
  );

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
      `uv run --project backend thorp experiment --goal ${goalId} --ship ${cloudClassId} --tokens ${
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
      if (!res.ok || !txt) {
        setNotice({
          ok: false,
          text: `Live Cloud Queue API (:8787) is offline — your ${arms.length}-arm Cloud GPU command is ready to copy below.`,
        });
        return;
      }
      const data = JSON.parse(txt) as { launched?: boolean; registered?: boolean; screen_id?: string; error?: string };
      if (data.launched || data.registered) {
        setNotice({
          ok: true,
          text: `${arms.length}-arm Cloud GPU experiment queued (${data.screen_id || goalId}) under a $${hardCapUsd} hard cap.`,
        });
      } else {
        setNotice({ ok: false, text: data.error || 'Sign in as founder/operator to launch cloud experiments.' });
      }
    } catch {
      setNotice({
        ok: false,
        text: 'Cloud Queue API unreachable — copy the reproducible CLI command below to run on Vast.ai.',
      });
    } finally {
      setLaunching(false);
    }
  }, [goalId, cloudClassId, estTotalUsd, hardCapUsd, arms, tokensPerArm, seed, armSlugs]);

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

      {/* STEP 1: GOAL-FIRST EXPERIMENT PICKER */}
      <section className="bench-step">
        <h2>1 · Pick the outcome you want to optimise</h2>
        <div className="bench-classes" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))' }}>
          {GOALS.map((g) => (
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

      {confirmOpen && (
        <div
          style={{
            marginTop: 14,
            padding: '14px 16px',
            border: '1px solid #c9a24a',
            background: 'rgba(201,162,74,0.08)',
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 12,
          }}
        >
          <span style={{ fontSize: 13, color: '#fff8ec' }}>
            Confirm launching <b>{arms.length} Cloud GPU arms</b> ({activeGoal.experimentType}) on{' '}
            <b>{cloudClass.label}</b> — est. <b>${estTotalUsd.toFixed(2)}</b> (hard cap <b>${hardCapUsd}.00</b>)?
          </span>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="bench-sail" disabled={launching} onClick={() => void launchCloudExperiment()}>
              {launching ? 'Launching…' : 'Confirm Cloud Launch'}
            </button>
            <button type="button" className="bench-tool" onClick={() => setConfirmOpen(false)}>
              Cancel
            </button>
          </div>
        </div>
      )}

      {/* COMPACT STICKY READOUT */}
      <div className="bench-readout">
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
        <button
          type="button"
          className="bench-sail"
          style={{ whiteSpace: 'nowrap', flexShrink: 0 }}
          disabled={launching}
          onClick={() => setConfirmOpen(true)}
        >
          Run Experiment · ~${estTotalUsd.toFixed(2)}
        </button>
      </div>

      {notice && <p className={notice.ok ? 'bench-ok' : 'bench-error'}>{notice.text}</p>}
    </div>
  );
}
