// Pure domain model for /factory/scratch Simple mode (100M -> 7B continuous slider,
// opinionated 4:1 GDN+NoPE hull & auto Byte-BPE tokeniser, capability purposes + domain tags,
// world-leader-competitive tokens-per-parameter recommendations, and dynamic Wing -> Room -> Bookcase
// Postgres Library allocation). 1:1 mirror of `nothingup.viable.scratch_planner`.

import {
  TOKENISER_PRESET_MAP,
  type ComputeTierKey,
  type ComputeTierQuote,
  type LicenceKey,
  type QuotesPayload,
  type TokeniserPresetKey,
} from './beginnerBenchModel';

export const MIN_TARGET_PARAMS = 100_000_000;
export const MAX_TARGET_PARAMS = 7_000_000_000;
export const MAX_PASSES_CAP = 4.0;

export type WingKey = 'english' | 'knowledge' | 'skills' | 'conversation' | 'character';
export type TokenRegimeKey = 'chinchilla' | 'competitive' | 'frontier' | 'custom';
export type ControlTokenStandardKey =
  | 'nothingup-qwen3'
  | 'chatml'
  | 'harmony'
  | 'llama3'
  | 'gemma'
  | 'deepseek'
  | 'minimal';

export interface ControlTokenStandardDef {
  id: ControlTokenStandardKey;
  label: string;
  shortLabel: string;
  about: string;
  base: readonly string[];
  toolCalling: readonly string[];
  reasoning: readonly string[];
}

export const CONTROL_TOKEN_STANDARDS: readonly ControlTokenStandardDef[] = [
  {
    id: 'nothingup-qwen3',
    label: 'Nothing Up / Qwen 3 (Default)',
    shortLabel: 'Nothing Up / Qwen 3',
    about: 'Canonical Nothing Up dialect aligned with Qwen 3 (<tools>, <tool_call>, <tool_response>, <think>).',
    base: ['<bos>', '<eos>', '<question>', '<answer>', '<end>'],
    toolCalling: ['<tools>', '</tools>', '<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>'],
    reasoning: ['<think>', '</think>'],
  },
  {
    id: 'chatml',
    label: 'ChatML (OpenAI / Qwen)',
    shortLabel: 'ChatML',
    about: 'Standard <|im_start|>/<|im_end|> role framing with XML tool and <think> spans.',
    base: ['<|endoftext|>', '<|im_start|>', '<|im_end|>'],
    toolCalling: ['<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>'],
    reasoning: ['<think>', '</think>'],
  },
  {
    id: 'harmony',
    label: 'OpenAI Harmony (gpt-oss)',
    shortLabel: 'OpenAI Harmony',
    about: 'Channel-based OpenAI Harmony wire format (<|start|>, <|channel|>, <|message|>, <|call|>).',
    base: ['<|start|>', '<|end|>', '<|message|>', '<|channel|>', '<|return|>'],
    toolCalling: ['<|call|>', '<|constrain|>'],
    reasoning: ['<|channel|>analysis', '<|channel|>final'],
  },
  {
    id: 'llama3',
    label: 'Meta Llama 3 / 3.2',
    shortLabel: 'Llama 3',
    about: 'Llama 3 header framing (<|start_header_id|>, <|eot_id|>) with <|python_tag|> tool calls.',
    base: ['<|begin_of_text|>', '<|end_of_text|>', '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>'],
    toolCalling: ['<|python_tag|>', '<|eom_id|>'],
    reasoning: ['<think>', '</think>'],
  },
  {
    id: 'gemma',
    label: 'Google Gemma 2 / 3',
    shortLabel: 'Gemma 2/3',
    about: 'Gemma turn framing (<start_of_turn>/<end_of_turn>) with <start_function_call> and <thought>.',
    base: ['<bos>', '<eos>', '<start_of_turn>', '<end_of_turn>'],
    toolCalling: ['<start_function_call>', '<end_function_call>', '<start_function_response>', '<end_function_response>'],
    reasoning: ['<thought>', '</thought>'],
  },
  {
    id: 'deepseek',
    label: 'DeepSeek R1 / V3',
    shortLabel: 'DeepSeek R1/V3',
    about: 'Full-width sentence/role delimiters with DeepSeek structured tool blocks and <think>.',
    base: ['<｜begin▁of▁sentence｜>', '<｜end▁of▁sentence｜>', '<｜User｜>', '<｜Assistant｜>'],
    toolCalling: [
      '<｜tool▁calls▁begin｜>',
      '<｜tool▁calls▁end｜>',
      '<｜tool▁call▁begin｜>',
      '<｜tool▁call▁end｜>',
      '<｜tool▁outputs▁begin｜>',
      '<｜tool▁outputs▁end｜>',
    ],
    reasoning: ['<think>', '</think>'],
  },
  {
    id: 'minimal',
    label: 'Minimal (Base Pretraining Only)',
    shortLabel: 'Minimal',
    about: 'Bare <bos>/<eos> document boundaries only — no chat, tool-calling, or reasoning tokens.',
    base: ['<bos>', '<eos>'],
    toolCalling: [],
    reasoning: [],
  },
];

export const CONTROL_TOKEN_STANDARD_MAP: Record<ControlTokenStandardKey, ControlTokenStandardDef> = Object.fromEntries(
  CONTROL_TOKEN_STANDARDS.map((s) => [s.id, s]),
) as Record<ControlTokenStandardKey, ControlTokenStandardDef>;

export function controlTokensFor(
  standard: ControlTokenStandardKey = 'nothingup-qwen3',
  opts: { toolCalling?: boolean; reasoning?: boolean } = {},
): string[] {
  const std = CONTROL_TOKEN_STANDARD_MAP[standard] ?? CONTROL_TOKEN_STANDARD_MAP['nothingup-qwen3'];
  const toolCalling = opts.toolCalling ?? true;
  const reasoning = opts.reasoning ?? true;
  const out = [...std.base];
  if (toolCalling) {
    for (const t of std.toolCalling) if (!out.includes(t)) out.push(t);
  }
  if (reasoning) {
    for (const t of std.reasoning) if (!out.includes(t)) out.push(t);
  }
  return out;
}

export function detectControlTokenStandard(symbols: readonly string[] | undefined): ControlTokenStandardKey | 'custom' {
  if (!symbols || symbols.length === 0) return 'nothingup-qwen3';
  const target = symbols.join('\0');
  for (const std of CONTROL_TOKEN_STANDARDS) {
    for (const tc of [true, false]) {
      for (const re of [true, false]) {
        if (controlTokensFor(std.id, { toolCalling: tc, reasoning: re }).join('\0') === target) {
          return std.id;
        }
      }
    }
  }
  return 'custom';
}

export const WING_KEYS: readonly WingKey[] = ['english', 'knowledge', 'skills', 'conversation', 'character'];

export const SIZE_SNAP_STOPS: readonly { params: number; label: string; short: string }[] = [
  { params: 100_000_000, label: '100M', short: '100M' },
  { params: 250_000_000, label: '250M', short: '250M' },
  { params: 500_000_000, label: '500M', short: '500M' },
  { params: 1_000_000_000, label: '1B', short: '1B' },
  { params: 2_000_000_000, label: '2B', short: '2B' },
  { params: 3_000_000_000, label: '3B', short: '3B' },
  { params: 4_000_000_000, label: '4B', short: '4B' },
  { params: 7_000_000_000, label: '7B', short: '7B' },
];

export function paramsToSlider(params: number): number {
  const clamped = Math.max(MIN_TARGET_PARAMS, Math.min(MAX_TARGET_PARAMS, params));
  const lo = Math.log(MIN_TARGET_PARAMS);
  const hi = Math.log(MAX_TARGET_PARAMS);
  return Math.round(((Math.log(clamped) - lo) / (hi - lo)) * 1000);
}

export function sliderToParams(sliderVal: number): number {
  const frac = Math.max(0, Math.min(1, sliderVal / 1000));
  const lo = Math.log(MIN_TARGET_PARAMS);
  const hi = Math.log(MAX_TARGET_PARAMS);
  const raw = Math.exp(lo + frac * (hi - lo));
  // Gentle magnetic snap within 2% of canonical stops
  for (const stop of SIZE_SNAP_STOPS) {
    if (Math.abs(raw - stop.params) / stop.params <= 0.022) return stop.params;
  }
  if (raw < 1_000_000_000) return Math.round(raw / 10_000_000) * 10_000_000;
  return Math.round(raw / 100_000_000) * 100_000_000;
}

export function formatParamSize(params: number): string {
  if (params >= 1_000_000_000) {
    const b = params / 1e9;
    return `${b >= 10 ? b.toFixed(0) : Number(b.toFixed(2))}B`;
  }
  return `${Math.round(params / 1e6)}M`;
}

// ---------------------------------------------------------------------------- Hull Synthesis

export interface SynthesizedHull {
  targetParams: number;
  actualParams: number;
  embedParams: number;
  nonEmbedParams: number;
  embedSharePct: number;
  ffnHidden: number;
  tokeniserPreset: TokeniserPresetKey;
  tokeniserLabel: string;
  vocab: number;
  classLabel: string;
  hardwareHint: string;
  q4Mb: number;
  bf16Mb: number;
  rationale: string;
  model: {
    family: 'gpt';
    preset: string;
    layers: number;
    width: number;
    heads: number;
    kv_heads: number;
    head_dim: number;
    ffn_ratio: number;
    context: number;
    pattern: string;
    attn_gate: 'softplus';
    value_residual: true;
    feed_forward: 'swiglu';
    norm: 'rmsnorm';
    positions: 'nope';
    qk_norm: true;
    doc_mask: true;
    mtp?: number;
  };
  optim: {
    name: 'adamw';
    lr: number;
    betas: [number, number];
    weight_decay: number;
    grad_clip: number;
    batch_tokens: number;
    schedule: 'wsd-slope';
  };
}

interface HullAnchor {
  targetParams: number;
  preset: string;
  layers: number;
  width: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  ffnRatio: number;
  tokeniser: TokeniserPresetKey;
  vocab: number;
  mtp: number;
  lr: number;
  batchTokens: number;
}

const HULL_ANCHORS: readonly HullAnchor[] = [
  { targetParams: 100_000_000, preset: '100m', layers: 25, width: 512, heads: 4, kvHeads: 2, headDim: 128, ffnRatio: 2.75, tokeniser: 'byte-bpe-32k', vocab: 32768, mtp: 1, lr: 2e-3, batchTokens: 131072 },
  { targetParams: 250_000_000, preset: '250m', layers: 25, width: 768, heads: 6, kvHeads: 2, headDim: 128, ffnRatio: 3.5, tokeniser: 'byte-bpe-32k', vocab: 32768, mtp: 1, lr: 1.2e-3, batchTokens: 262144 },
  { targetParams: 500_000_000, preset: '500m', layers: 25, width: 1152, heads: 10, kvHeads: 2, headDim: 128, ffnRatio: 3.0, tokeniser: 'byte-bpe-32k', vocab: 32768, mtp: 1, lr: 8e-4, batchTokens: 262144 },
  { targetParams: 1_000_000_000, preset: '1b', layers: 25, width: 1664, heads: 14, kvHeads: 2, headDim: 128, ffnRatio: 3.0, tokeniser: 'byte-bpe-49k', vocab: 49152, mtp: 1, lr: 5e-4, batchTokens: 262144 },
  { targetParams: 2_000_000_000, preset: '1b', layers: 30, width: 2176, heads: 17, kvHeads: 2, headDim: 128, ffnRatio: 3.0, tokeniser: 'byte-bpe-49k', vocab: 49152, mtp: 0, lr: 4e-4, batchTokens: 524288 },
  { targetParams: 3_000_000_000, preset: '3b', layers: 30, width: 2560, heads: 20, kvHeads: 4, headDim: 128, ffnRatio: 3.0, tokeniser: 'byte-bpe-65k', vocab: 65536, mtp: 0, lr: 3e-4, batchTokens: 524288 },
  { targetParams: 4_000_000_000, preset: '3b', layers: 35, width: 2816, heads: 22, kvHeads: 4, headDim: 128, ffnRatio: 3.0, tokeniser: 'byte-bpe-65k', vocab: 65536, mtp: 0, lr: 2.5e-4, batchTokens: 524288 },
  { targetParams: 7_000_000_000, preset: '7b', layers: 40, width: 3584, heads: 28, kvHeads: 4, headDim: 128, ffnRatio: 3.0, tokeniser: 'byte-bpe-65k', vocab: 65536, mtp: 0, lr: 2e-4, batchTokens: 1048576 },
];

export function countGdnNopeParams(
  layers: number,
  width: number,
  heads: number,
  kvHeads: number,
  headDim: number,
  ffnRatio: number,
  vocab: number,
): { total: number; embed: number; nonEmbed: number; ffnHidden: number } {
  const embed = vocab * width;
  const ffnHidden = Math.max(128, Math.round((width * ffnRatio) / 128) * 128);
  const inner = heads * headDim;
  let nonEmbed = 0;
  for (let i = 0; i < layers; i++) {
    const isAttn = i % 5 === 4;
    if (!isAttn) {
      nonEmbed += width * (3 * inner) + width * inner + inner * width;
      nonEmbed += 2 * width * heads + 3 * inner * 4;
    } else {
      nonEmbed += width * inner + 2 * width * (kvHeads * headDim) + inner * width;
    }
    nonEmbed += 3 * width * ffnHidden + 2 * width;
  }
  nonEmbed += width;
  return { total: embed + nonEmbed, embed, nonEmbed, ffnHidden };
}

function roundMult(val: number, step: number, min: number): number {
  return Math.max(min, Math.round(val / step) * step);
}

function presetForParams(params: number): string {
  if (params < 175_000_000) return '100m';
  if (params < 375_000_000) return '250m';
  if (params < 750_000_000) return '500m';
  if (params < 2_200_000_000) return '1b';
  if (params < 5_000_000_000) return '3b';
  return '7b';
}

function tokeniserForParams(params: number): { id: TokeniserPresetKey; vocab: number } {
  if (params < 850_000_000) return { id: 'byte-bpe-32k', vocab: 32768 };
  if (params < 2_400_000_000) return { id: 'byte-bpe-49k', vocab: 49152 };
  return { id: 'byte-bpe-65k', vocab: 65536 };
}

export function synthesizeHull(targetParams: number): SynthesizedHull {
  const clamped = Math.max(MIN_TARGET_PARAMS, Math.min(MAX_TARGET_PARAMS, Math.round(targetParams)));
  let layers: number;
  let width: number;
  let heads: number;
  let kvHeads: number;
  let headDim: number;
  let ffnRatio: number;
  let tokId: TokeniserPresetKey;
  let vocab: number;
  let mtp: number;
  let lr: number;
  let batchTokens: number;

  const exactAnchor = HULL_ANCHORS.find((a) => Math.abs(clamped - a.targetParams) / a.targetParams <= 0.03);
  if (exactAnchor) {
    layers = exactAnchor.layers;
    width = exactAnchor.width;
    heads = exactAnchor.heads;
    kvHeads = exactAnchor.kvHeads;
    headDim = exactAnchor.headDim;
    ffnRatio = exactAnchor.ffnRatio;
    tokId = exactAnchor.tokeniser;
    vocab = exactAnchor.vocab;
    mtp = exactAnchor.mtp;
    lr = exactAnchor.lr;
    batchTokens = exactAnchor.batchTokens;
  } else {
    let lo = HULL_ANCHORS[0];
    let hi = HULL_ANCHORS[HULL_ANCHORS.length - 1];
    for (let i = 0; i < HULL_ANCHORS.length - 1; i++) {
      if (HULL_ANCHORS[i].targetParams <= clamped && clamped <= HULL_ANCHORS[i + 1].targetParams) {
        lo = HULL_ANCHORS[i];
        hi = HULL_ANCHORS[i + 1];
        break;
      }
    }
    const t =
      (Math.log(clamped) - Math.log(lo.targetParams)) /
      Math.max(1e-9, Math.log(hi.targetParams) - Math.log(lo.targetParams));
    const tok = tokeniserForParams(clamped);
    tokId = tok.id;
    vocab = tok.vocab;
    layers = roundMult(lo.layers + t * (hi.layers - lo.layers), 5, 25);
    width = roundMult(lo.width + t * (hi.width - lo.width), 128, 512);
    headDim = 128;
    heads = Math.max(4, Math.floor(width / headDim));
    kvHeads = heads >= 20 ? 4 : 2;
    ffnRatio = 3.0;
    mtp = clamped <= 1_100_000_000 ? 1 : 0;
    lr = Number(Math.exp(Math.log(lo.lr) + t * (Math.log(hi.lr) - Math.log(lo.lr))).toFixed(5));
    batchTokens =
      clamped < 200_000_000 ? 131072 : clamped < 1_500_000_000 ? 262144 : clamped < 5_000_000_000 ? 524288 : 1048576;

    let bestWidth = width;
    let bestErr = Math.abs(countGdnNopeParams(layers, width, heads, kvHeads, headDim, ffnRatio, vocab).total - clamped);
    for (const delta of [-256, -128, 128, 256]) {
      const wTry = Math.max(512, width + delta);
      const hTry = Math.max(4, Math.floor(wTry / headDim));
      const kvTry = hTry >= 20 ? 4 : 2;
      const totTry = countGdnNopeParams(layers, wTry, hTry, kvTry, headDim, ffnRatio, vocab).total;
      const err = Math.abs(totTry - clamped);
      if (err < bestErr) {
        bestErr = err;
        bestWidth = wTry;
        heads = hTry;
        kvHeads = kvTry;
      }
    }
    width = bestWidth;
  }

  const counts = countGdnNopeParams(layers, width, heads, kvHeads, headDim, ffnRatio, vocab);
  const pattern = `4x(deltanet:neg_eigval,hd=${headDim}) + 1x(attn:nope,hd=${headDim})`;
  const preset = presetForParams(counts.total);
  const q4Mb = Math.round(((counts.total * 0.5625) / (1024 * 1024)) * 10) / 10;
  const bf16Mb = Math.round(((counts.total * 2.0) / (1024 * 1024)) * 10) / 10;
  const classLabel =
    counts.total <= 200_000_000
      ? 'Edge & Browser'
      : counts.total <= 650_000_000
        ? 'Mobile & Laptop'
        : counts.total <= 2_200_000_000
          ? 'Workstation / On-Premise'
          : 'Desktop GPU & Cloud';
  const hardwareHint =
    counts.total <= 200_000_000
      ? 'Embedded boards, drones, WebGPU browsers'
      : counts.total <= 650_000_000
        ? 'Phones, tablets, and offline laptops'
        : counts.total <= 2_200_000_000
          ? 'Local desktop GPUs & private office servers'
          : 'High-VRAM workstation GPUs or dedicated cloud nodes';

  const tokCard = TOKENISER_PRESET_MAP[tokId];
  return {
    targetParams: clamped,
    actualParams: counts.total,
    embedParams: counts.embed,
    nonEmbedParams: counts.nonEmbed,
    embedSharePct: Math.round((1000 * counts.embed) / Math.max(1, counts.total)) / 10,
    ffnHidden: counts.ffnHidden,
    tokeniserPreset: tokId,
    tokeniserLabel: tokCard?.label ?? tokId,
    vocab,
    classLabel,
    hardwareHint,
    q4Mb,
    bf16Mb,
    rationale: `Deep-and-thin 4:1 Gated DeltaNet (neg-eigval, hd=128) + Gated NoPE (${layers}L × ${width}w, Softplus Attn-Gate, Value Residual, SwiGLU, RMSNorm, QK-Norm${mtp ? ', MTP-1' : ''}) trained with AdamW, as Ned Kelly 100M was (Muon tied with AdamW in his bake-off, so the simpler optimiser stayed) — full 128-dim GDN associative state, ~5× smaller KV cache, every width a multiple of 128, and no position encoding to stretch at 8k+ context.`,
    model: {
      family: 'gpt',
      preset,
      layers,
      width,
      heads,
      kv_heads: kvHeads,
      head_dim: headDim,
      ffn_ratio: ffnRatio,
      context: 8192,
      pattern,
      attn_gate: 'softplus',
      value_residual: true,
      feed_forward: 'swiglu',
      norm: 'rmsnorm',
      positions: 'nope',
      qk_norm: true,
      doc_mask: true,
      ...(mtp > 0 ? { mtp } : {}),
    },
    optim: {
      name: 'adamw',
      lr,
      betas: [0.9, 0.95],
      weight_decay: 0.1,
      grad_clip: 1.0,
      batch_tokens: batchTokens,
      schedule: 'wsd-slope',
    },
  };
}

// ---------------------------------------------------------------------------- Competitive Token Curve

export interface TokenRegimeOption {
  id: Exclude<TokenRegimeKey, 'custom'>;
  label: string;
  badge: string;
  tokensPerParam: number;
  tokens: number;
  peers: string;
  note: string;
}

const COMPETITIVE_TPP_ANCHORS: readonly [params: number, comp: number, frontier: number][] = [
  [100_000_000, 1000, 2500],
  [250_000_000, 1000, 2000],
  [500_000_000, 1000, 2000],
  [1_000_000_000, 800, 2000],
  [3_000_000_000, 500, 1000],
  [7_000_000_000, 350, 570],
];

function interpTpp(params: number, col: 1 | 2): number {
  const clamped = Math.max(MIN_TARGET_PARAMS, Math.min(MAX_TARGET_PARAMS, params));
  for (let i = 0; i < COMPETITIVE_TPP_ANCHORS.length - 1; i++) {
    const a = COMPETITIVE_TPP_ANCHORS[i];
    const b = COMPETITIVE_TPP_ANCHORS[i + 1];
    if (a[0] <= clamped && clamped <= b[0]) {
      const t = (Math.log(clamped) - Math.log(a[0])) / Math.max(1e-9, Math.log(b[0]) - Math.log(a[0]));
      return a[col] + t * (b[col] - a[col]);
    }
  }
  return COMPETITIVE_TPP_ANCHORS[COMPETITIVE_TPP_ANCHORS.length - 1][col];
}

function niceTokens(raw: number): number {
  if (raw >= 1e12) return Math.round(raw / 5e10) * 5e10;
  if (raw >= 1e11) return Math.round(raw / 1e10) * 1e10;
  if (raw >= 1e10) return Math.round(raw / 1e9) * 1e9;
  return Math.max(5e8, Math.round(raw / 1e8) * 1e8);
}

function peerReferenceForSize(params: number): string {
  if (params < 200_000_000) return 'SmolLM2-135M · MobileLLM-125M (Ned Kelly 100M was pretrained on 65B)';
  if (params < 420_000_000) return 'SmolLM2-360M · Gemma 3-270M';
  if (params < 850_000_000) return 'Qwen3-0.6B';
  if (params < 2_200_000_000) return 'Gemma 3-1B · OLMo 2-1B · Llama 3.2-1B';
  if (params < 5_000_000_000) return 'Gemma 3-4B · Phi-4-mini · Llama 3.2-3B';
  return 'OLMo 2-7B · Mistral 7B · Qwen2.5-7B';
}

export function competitiveTokenBudgets(params: number): Record<Exclude<TokenRegimeKey, 'custom'>, TokenRegimeOption> {
  const p = Math.max(MIN_TARGET_PARAMS, Math.min(MAX_TARGET_PARAMS, Math.round(params)));
  const compTpp = Math.round(interpTpp(p, 1));
  const frontTpp = Math.round(interpTpp(p, 2));
  const compTokens = niceTokens(p * compTpp);
  const frontTokens = niceTokens(p * frontTpp);
  // badges show the ratio of the rounded budget actually used, so they match the summary below the cards
  const compShown = Math.round(compTokens / p);
  const frontShown = Math.round(frontTokens / p);
  const peers = peerReferenceForSize(p);
  return {
    chinchilla: {
      id: 'chinchilla',
      label: 'Compute-Optimal (Chinchilla)',
      badge: '20 tok / param',
      tokensPerParam: 20,
      tokens: niceTokens(p * 20),
      peers: 'Hoffmann et al. (2022)',
      note: 'Lowest compute cost per loss point — ideal for fast iteration, ablations, or tight budgets.',
    },
    competitive: {
      id: 'competitive',
      label: 'Competitive (Recommended)',
      badge: `${compShown.toLocaleString()} tok / param`,
      tokensPerParam: compShown,
      tokens: compTokens,
      peers,
      note: 'Pragmatic inference-optimal target calibrated so this model size competes with current world leaders.',
    },
    frontier: {
      id: 'frontier',
      label: 'Frontier Overtrain',
      badge: `${frontShown.toLocaleString()} tok / param`,
      tokensPerParam: frontShown,
      tokens: frontTokens,
      peers,
      note: 'Heavy overtraining (Sardana et al. 2024 / SmolLM2 / OLMo 2 scale) for maximum quality per parameter at inference.',
    },
  };
}

// ---------------------------------------------------------------------------- Capability Purposes & Domain Tags

export interface CapabilityPurposeDef {
  id: string;
  label: string;
  badge: string;
  about: string;
  wingWeights: Record<WingKey, number>;
  priorityRooms: readonly string[];
}

export interface DomainTagDef {
  id: string;
  label: string;
  badge: string;
  wingBoost: Partial<Record<WingKey, number>>;
  bookcases: readonly string[];
}

export const CAPABILITY_PURPOSES: readonly CapabilityPurposeDef[] = [
  {
    id: 'general-assistant',
    label: 'General Assistant & Chat',
    badge: 'English · Conversation · Character',
    about: 'Natural Australian English fluency, helpful multi-turn conversation, and steady tone.',
    wingWeights: { english: 0.42, knowledge: 0.16, skills: 0.14, conversation: 0.18, character: 0.10 },
    priorityRooms: ['english/australian-english', 'english/everyday-writing', 'conversation/everyday-talk', 'conversation/what-she-talks-about', 'character/character-and-compass'],
  },
  {
    id: 'coding',
    label: 'Coding & Software',
    badge: 'Python · JS · Systems · Docs',
    about: 'Code generation, debugging, systems programming, and technical interface standards.',
    wingWeights: { english: 0.20, knowledge: 0.15, skills: 0.50, conversation: 0.10, character: 0.05 },
    priorityRooms: ['skills/code', 'skills/tools-and-the-web', 'knowledge/technology', 'skills/logic-and-reasoning'],
  },
  {
    id: 'maths-reasoning',
    label: 'Maths & Reasoning',
    badge: 'Proofs · Logic · Chains of Thought',
    about: 'Step-by-step mathematical reasoning, logic verification, and analytical problem solving.',
    wingWeights: { english: 0.18, knowledge: 0.22, skills: 0.48, conversation: 0.07, character: 0.05 },
    priorityRooms: ['skills/mathematics', 'skills/logic-and-reasoning', 'knowledge/science-and-health'],
  },
  {
    id: 'tool-calling',
    label: 'Tool-Calling & Agents',
    badge: 'JSON Schemas · Restraint · APIs',
    about: 'Accurate function calling, strict JSON arguments, and knowing when not to invoke a tool.',
    wingWeights: { english: 0.22, knowledge: 0.12, skills: 0.44, conversation: 0.14, character: 0.08 },
    priorityRooms: ['skills/tools-and-the-web', 'skills/code', 'conversation/questions-and-answers', 'character/rating-and-declining'],
  },
  {
    id: 'science-reference',
    label: 'Science, History & Reference',
    badge: 'STEM · History · Encyclopaedias',
    about: 'Broad factual grounding across natural science, world & Australian history, and textbooks.',
    wingWeights: { english: 0.26, knowledge: 0.46, skills: 0.16, conversation: 0.07, character: 0.05 },
    priorityRooms: ['knowledge/science-and-health', 'knowledge/history', 'knowledge/society-law-culture', 'knowledge/technology'],
  },
  {
    id: 'australian-sovereign',
    label: 'Australian Sovereign & Civic',
    badge: 'AU English · Parliament · Law',
    about: 'Deep Australian voice, literature, legislation, parliamentary record, and history.',
    wingWeights: { english: 0.44, knowledge: 0.26, skills: 0.08, conversation: 0.12, character: 0.10 },
    priorityRooms: ['english/australian-english', 'english/speech', 'knowledge/history', 'knowledge/society-law-culture', 'character/harm-evil-children'],
  },
  {
    id: 'character-safety',
    label: 'Character, Safety & Classification',
    badge: 'AU Ratings · Restraint · Ethics',
    about: 'Australian Classification ratings (G–RC), child safety, honest refusal, and moral compass.',
    wingWeights: { english: 0.30, knowledge: 0.14, skills: 0.12, conversation: 0.16, character: 0.28 },
    priorityRooms: ['character/rating-and-declining', 'character/harm-evil-children', 'character/character-and-compass', 'character/who-she-is'],
  },
];

export const DOMAIN_TAGS: readonly DomainTagDef[] = [
  {
    id: 'robotics',
    label: 'Robotics',
    badge: 'ROS 2 · PX4 · MAVLink',
    wingBoost: { skills: 0.12, knowledge: 0.06 },
    bookcases: [
      'skills/robotics-and-machines/ros2',
      'skills/robotics-and-machines/px4-and-ardupilot',
      'skills/robotics-and-machines/mavlink',
      'skills/robotics-and-machines/simulators',
      'skills/robotics-and-machines/builders-questions',
      'knowledge/technology/robotics-research',
      'knowledge/technology/electronics',
    ],
  },
  {
    id: 'agriculture',
    label: 'Agriculture',
    badge: 'USDA · ABARES · Soil & Water',
    wingBoost: { knowledge: 0.14 },
    bookcases: ['knowledge/the-land/agriculture', 'knowledge/the-land/water', 'knowledge/the-land/environment-and-geography'],
  },
  {
    id: 'mining',
    label: 'Mining',
    badge: 'USGS · GA · Metallurgy',
    wingBoost: { knowledge: 0.14 },
    bookcases: ['knowledge/the-land/mining', 'knowledge/technology/industry-and-engineering', 'knowledge/the-land/energy'],
  },
  {
    id: 'health',
    label: 'Health',
    badge: 'openFDA · FHIR · Clinical',
    wingBoost: { knowledge: 0.14 },
    bookcases: ['knowledge/science-and-health/medicine-and-health', 'knowledge/science-and-health/life-sciences'],
  },
  {
    id: 'law-governance',
    label: 'Law & Governance',
    badge: 'Statutes · Courts · Parliament',
    wingBoost: { knowledge: 0.10, english: 0.06 },
    bookcases: [
      'knowledge/society-law-culture/law',
      'knowledge/society-law-culture/politics-and-government',
      'english/speech/parliaments',
      'english/speech/hearings-and-committees',
    ],
  },
  {
    id: 'energy-water',
    label: 'Energy & Water',
    badge: 'Grid · Catchments · Land',
    wingBoost: { knowledge: 0.14 },
    bookcases: ['knowledge/the-land/energy', 'knowledge/the-land/water', 'knowledge/the-land/environment-and-geography'],
  },
];

const BULK_BOOKCASES = new Set<string>([
  'english/australian-english/web',
  'english/literature/general-shelf',
  'english/news-and-the-press/american',
  'knowledge/society-law-culture/education-and-work',
  'knowledge/society-law-culture/encyclopaedias-and-reference',
  'knowledge/science-and-health/science-on-the-web',
  'skills/mathematics/maths-on-the-web',
]);

// ---------------------------------------------------------------------------- Postgres Library Tree & Dynamic Matcher

export interface TreeBookcase {
  key: string;
  name: string;
  documents: number;
  chars: number;
  licence?: Record<string, number>;
  licence_chars?: Record<string, number>;
  commercial_chars?: number;
  research_chars?: number;
  tokens?: number;
  commercial_tokens?: number;
  research_tokens?: number;
}

export interface TreeRoom {
  key: string;
  name: string;
  about: string;
  documents: number;
  chars: number;
  licence?: Record<string, number>;
  licence_chars?: Record<string, number>;
  commercial_chars?: number;
  research_chars?: number;
  tokens?: number;
  commercial_tokens?: number;
  research_tokens?: number;
  bookcases: TreeBookcase[];
}

export interface TreeWing {
  key: WingKey;
  name: string;
  about: string;
  documents: number;
  chars: number;
  licence?: Record<string, number>;
  licence_chars?: Record<string, number>;
  commercial_chars?: number;
  research_chars?: number;
  tokens?: number;
  commercial_tokens?: number;
  research_tokens?: number;
  rooms: TreeRoom[];
}

export interface LibraryTreePayload {
  wings: TreeWing[];
  library?: { documents: number; placed_documents: number; awaiting_documents: number };
  unsorted?: Array<{ key: string; name: string; reason: string; documents: number; chars: number }>;
}

export type BookcaseAllocState = 'included' | 'sampled' | 'repeated' | 'capped_4x' | 'reserve' | 'empty' | 'excluded';

export interface BookcaseAllocation {
  bookcaseKey: string;
  wingKey: WingKey;
  roomKey: string;
  roomName: string;
  key: string;
  name: string;
  availableTokens: number;
  allocatedTokens: number;
  passes: number;
  sampleFrac: number;
  state: BookcaseAllocState;
  tier: number;
  isBulk: boolean;
  isPinned: boolean;
  isExcluded: boolean;
  isDomainMatch: boolean;
}

export interface RoomAllocation {
  key: string;
  roomKey: string;
  name: string;
  about: string;
  availableTokens: number;
  allocatedTokens: number;
  bookcases: BookcaseAllocation[];
}

export interface WingAllocation {
  key: WingKey;
  name: string;
  about: string;
  selected: boolean;
  targetShare: number;
  budgetTokens: number;
  allocatedTokens: number;
  availableTokens: number;
  max4xTokens: number;
  gapTokens: number;
  status: 'trimmed' | 'balanced' | 'gap' | 'excluded';
  effectivePasses: number;
  rooms: RoomAllocation[];
}

export interface LibraryAllocationPlan {
  targetTokens: number;
  allocatedTokens: number;
  availableUniqueTokens: number;
  available4xTokens: number;
  gapTokens: number;
  coveragePct: number;
  hasGap: boolean;
  gapNotice: string | null;
  shares: Record<string, number>;
  wings: WingAllocation[];
  bookcases: Array<{ bookcase: string; tokens: number; passes: number; sample_frac: number; state: BookcaseAllocState }>;
}

const UNSORTED_FALLBACK_TARGET: Record<string, { wing: WingKey; room: string; bookcase: string; bookcaseName: string; commercialRatio: number }> = {
  'wikipedia-en-2026': { wing: 'knowledge', room: 'society-law-culture', bookcase: 'encyclopaedias-and-reference', bookcaseName: 'Encyclopaedias and reference', commercialRatio: 1.0 },
  'wikipedia-en': { wing: 'knowledge', room: 'society-law-culture', bookcase: 'encyclopaedias-and-reference', bookcaseName: 'Encyclopaedias and reference', commercialRatio: 1.0 },
  'wikipedia-simple': { wing: 'knowledge', room: 'society-law-culture', bookcase: 'encyclopaedias-and-reference', bookcaseName: 'Encyclopaedias and reference', commercialRatio: 1.0 },
  'fineweb-edu': { wing: 'knowledge', room: 'society-law-culture', bookcase: 'education-and-work', bookcaseName: 'Education and work', commercialRatio: 1.0 },
  'dolma3-longmino-synth': { wing: 'knowledge', room: 'science-and-health', bookcase: 'science-papers', bookcaseName: 'Science papers', commercialRatio: 1.0 },
};

/** Fold any unsorted packed volumes from an older `/api/library/tree` deploy into their canonical bookcases. */
export function normalizeLibraryTree(raw: LibraryTreePayload): LibraryTreePayload {
  const wings: TreeWing[] = (raw.wings ?? []).map((w) => ({
    ...w,
    rooms: (w.rooms ?? []).map((r) => ({
      ...r,
      bookcases: (r.bookcases ?? []).map((b) => ({ ...b })),
    })),
  }));

  for (const u of raw.unsorted ?? []) {
    const dest = UNSORTED_FALLBACK_TARGET[u.key];
    if (!dest || !u.chars) continue;
    const wing = wings.find((w) => w.key === dest.wing);
    const room = wing?.rooms.find((r) => r.key === dest.room);
    if (!wing || !room) continue;
    let bc = room.bookcases.find((b) => b.key === dest.bookcase);
    if (!bc) {
      bc = { key: dest.bookcase, name: dest.bookcaseName, documents: 0, chars: 0, commercial_tokens: 0, research_tokens: 0 };
      room.bookcases.push(bc);
    }
    const addToks = Math.floor(u.chars / 4);
    const addComm = Math.floor(addToks * dest.commercialRatio);
    bc.documents += u.documents;
    bc.chars += u.chars;
    if (bc.commercial_tokens !== undefined) bc.commercial_tokens += addComm;
    if (bc.research_tokens !== undefined) bc.research_tokens += addToks;
    room.documents += u.documents;
    room.chars += u.chars;
    wing.documents += u.documents;
    wing.chars += u.chars;
  }

  return { ...raw, wings };
}

function estimateBookcaseTokens(bc: TreeBookcase, room: TreeRoom, wing: TreeWing, licence: LicenceKey): number {
  if (licence === 'commercial' && typeof bc.commercial_tokens === 'number') return bc.commercial_tokens;
  if (licence === 'research' && typeof bc.research_tokens === 'number') return bc.research_tokens;
  const totalToks = typeof bc.tokens === 'number' ? bc.tokens : Math.floor((bc.chars || 0) / 4);
  if (totalToks <= 0) return 0;
  // Estimate commercial vs research share from room/wing doc licence counts when querying an older API server
  const lic = bc.licence ?? room.licence ?? wing.licence;
  if (!lic) return totalToks;
  const free = Number(lic.free ?? 0);
  const credit = Number(lic.credit ?? 0);
  const nc = Number(lic.noncommercial ?? 0);
  const unrec = Number(lic.unrecorded ?? 0);
  const denom = free + credit + nc + unrec;
  if (denom <= 0) return totalToks;
  const ratio = licence === 'commercial' ? (free + credit) / denom : (free + credit + nc) / denom;
  return Math.floor(totalToks * ratio);
}

export function computeTargetWingShares(
  purposes: string[],
  domainTags: string[],
  selectedWings: WingKey[],
  opts: { toolCalling?: boolean; reasoning?: boolean } = {},
): Record<string, number> {
  const pMap = new Map(CAPABILITY_PURPOSES.map((p) => [p.id, p]));
  const dMap = new Map(DOMAIN_TAGS.map((d) => [d.id, d]));
  const activeP = purposes.map((id) => pMap.get(id)).filter((x): x is CapabilityPurposeDef => Boolean(x));
  const chosenP = activeP.length > 0 ? activeP : [CAPABILITY_PURPOSES[0]];

  const acc: Record<WingKey, number> = { english: 0, knowledge: 0, skills: 0, conversation: 0, character: 0 };
  for (const p of chosenP) {
    for (const w of WING_KEYS) acc[w] += p.wingWeights[w] / chosenP.length;
  }
  for (const did of domainTags) {
    const d = dMap.get(did);
    if (!d) continue;
    for (const [w, boost] of Object.entries(d.wingBoost)) {
      if (boost) acc[w as WingKey] += boost;
    }
  }
  if (opts.toolCalling ?? true) acc.skills += 0.06;
  if (opts.reasoning ?? true) acc.skills += 0.06;
  const allowed = new Set(selectedWings);
  let total = 0;
  for (const w of WING_KEYS) {
    if (!allowed.has(w)) acc[w] = 0;
    total += acc[w];
  }
  const out: Record<string, number> = {};
  if (total > 0) {
    for (const w of WING_KEYS) {
      if (acc[w] > 0) out[w] = Number((acc[w] / total).toFixed(6));
    }
  }
  return out;
}

export function allocateLibrary(
  rawTree: LibraryTreePayload,
  opts: {
    targetTokens: number;
    licence: LicenceKey;
    purposes: string[];
    domainTags: string[];
    selectedWings: WingKey[];
    pinnedBookcases: string[];
    excludedBookcases: string[];
    toolCalling?: boolean;
    reasoning?: boolean;
  },
): LibraryAllocationPlan {
  const tree = normalizeLibraryTree(rawTree);
  const pMap = new Map(CAPABILITY_PURPOSES.map((p) => [p.id, p]));
  const dMap = new Map(DOMAIN_TAGS.map((d) => [d.id, d]));
  const toolCalling = opts.toolCalling ?? true;
  const reasoning = opts.reasoning ?? true;

  const priorityRooms = new Set<string>();
  for (const pid of opts.purposes) {
    const p = pMap.get(pid);
    if (p) for (const rk of p.priorityRooms) priorityRooms.add(rk);
  }
  if (toolCalling) priorityRooms.add('skills/tools-and-the-web');
  if (reasoning) {
    priorityRooms.add('skills/logic-and-reasoning');
    priorityRooms.add('skills/mathematics');
  }
  const priorityBookcases = new Set<string>();
  for (const did of opts.domainTags) {
    const d = dMap.get(did);
    if (d) for (const bk of d.bookcases) priorityBookcases.add(bk);
  }

  const pinned = new Set(opts.pinnedBookcases);
  const excluded = new Set(opts.excludedBookcases);
  const activeWings = new Set(opts.selectedWings);
  const shares = computeTargetWingShares(opts.purposes, opts.domainTags, opts.selectedWings, {
    toolCalling,
    reasoning,
  });

  const wingsOut: WingAllocation[] = [];
  const flatPlan: LibraryAllocationPlan['bookcases'] = [];
  let totalAllocated = 0;
  let totalAvailableUnique = 0;
  let totalAvailable4x = 0;

  for (const w of tree.wings) {
    const wKey = w.key;
    const isSelected = activeWings.has(wKey) && (shares[wKey] ?? 0) > 0;
    const wingBudget = isSelected ? Math.round(opts.targetTokens * (shares[wKey] ?? 0)) : 0;

    const allBcs: BookcaseAllocation[] = [];
    for (const r of w.rooms) {
      const rKey = `${wKey}/${r.key}`;
      for (const b of r.bookcases) {
        const bcKey = `${rKey}/${b.key}`;
        const isExcl = excluded.has(bcKey);
        const isPin = pinned.has(bcKey) && !isExcl;
        const isDomain = priorityBookcases.has(bcKey);
        const isRoomPrio = priorityRooms.has(rKey);
        const isBulk = BULK_BOOKCASES.has(bcKey);
        const avail = estimateBookcaseTokens(b, r, w, opts.licence);
        const tier = isPin ? 0 : isDomain ? 1 : isRoomPrio && !isBulk ? 2 : !isBulk ? 3 : 4;
        allBcs.push({
          bookcaseKey: bcKey,
          wingKey: wKey,
          roomKey: r.key,
          roomName: r.name,
          key: b.key,
          name: b.name,
          availableTokens: avail,
          allocatedTokens: 0,
          passes: 0,
          sampleFrac: 0,
          state: isExcl ? 'excluded' : avail <= 0 ? 'empty' : 'reserve',
          tier,
          isBulk,
          isPinned: isPin,
          isExcluded: isExcl,
          isDomainMatch: isDomain,
        });
      }
    }

    const activeCandidates = allBcs.filter((c) => !c.isExcluded);
    const wingAvailUnique = activeCandidates.reduce((s, c) => s + c.availableTokens, 0);
    const wingAvail4x = Math.round(wingAvailUnique * MAX_PASSES_CAP);

    let status: WingAllocation['status'] = 'excluded';
    let wingAlloc = 0;
    let effPasses = 0;

    if (isSelected && wingBudget > 0) {
      totalAvailableUnique += wingAvailUnique;
      totalAvailable4x += wingAvail4x;

      if (wingAvailUnique <= 0) {
        status = 'gap';
      } else if (wingAvailUnique > wingBudget) {
        status = 'trimmed';
        effPasses = 1.0;
        const ordered = [...activeCandidates].sort(
          (a, b) => a.tier - b.tier || a.availableTokens - b.availableTokens,
        );
        let remaining = wingBudget;
        for (const c of ordered) {
          if (c.availableTokens <= 0) {
            c.state = 'empty';
          } else if (remaining <= 0) {
            c.state = 'reserve';
          } else if (c.availableTokens <= remaining) {
            c.allocatedTokens = c.availableTokens;
            c.passes = 1.0;
            c.sampleFrac = 1.0;
            c.state = 'included';
            remaining -= c.availableTokens;
          } else {
            c.allocatedTokens = remaining;
            c.passes = 1.0;
            c.sampleFrac = Number((remaining / c.availableTokens).toFixed(4));
            c.state = 'sampled';
            remaining = 0;
          }
        }
        wingAlloc = wingBudget - remaining;
      } else if (wingAvail4x >= wingBudget) {
        status = 'balanced';
        const passes = Math.round((wingBudget / Math.max(1, wingAvailUnique)) * 100) / 100;
        effPasses = passes;
        for (const c of activeCandidates) {
          if (c.availableTokens <= 0) {
            c.state = 'empty';
          } else {
            c.allocatedTokens = Math.round(c.availableTokens * passes);
            c.passes = passes;
            c.sampleFrac = 1.0;
            c.state = passes > 1.02 ? 'repeated' : 'included';
            wingAlloc += c.allocatedTokens;
          }
        }
      } else {
        status = 'gap';
        effPasses = MAX_PASSES_CAP;
        for (const c of activeCandidates) {
          if (c.availableTokens <= 0) {
            c.state = 'empty';
          } else {
            c.allocatedTokens = Math.round(c.availableTokens * MAX_PASSES_CAP);
            c.passes = MAX_PASSES_CAP;
            c.sampleFrac = 1.0;
            c.state = 'capped_4x';
            wingAlloc += c.allocatedTokens;
          }
        }
      }
      totalAllocated += wingAlloc;
    }

    const byRoom = new Map<string, BookcaseAllocation[]>();
    for (const bc of allBcs) {
      if (bc.allocatedTokens > 0) {
        flatPlan.push({
          bookcase: bc.bookcaseKey,
          tokens: bc.allocatedTokens,
          passes: bc.passes,
          sample_frac: bc.sampleFrac,
          state: bc.state,
        });
      }
      const list = byRoom.get(bc.roomKey) ?? [];
      list.push(bc);
      byRoom.set(bc.roomKey, list);
    }

    const roomsOut: RoomAllocation[] = w.rooms.map((r) => {
      const bcs = byRoom.get(r.key) ?? [];
      return {
        key: r.key,
        roomKey: `${wKey}/${r.key}`,
        name: r.name,
        about: r.about,
        availableTokens: bcs.reduce((s, c) => s + c.availableTokens, 0),
        allocatedTokens: bcs.reduce((s, c) => s + c.allocatedTokens, 0),
        bookcases: bcs,
      };
    });

    wingsOut.push({
      key: wKey,
      name: w.name,
      about: w.about,
      selected: isSelected,
      targetShare: shares[wKey] ?? 0,
      budgetTokens: wingBudget,
      allocatedTokens: wingAlloc,
      availableTokens: wingAvailUnique,
      max4xTokens: wingAvail4x,
      gapTokens: Math.max(0, wingBudget - wingAlloc),
      status,
      effectivePasses: effPasses,
      rooms: roomsOut,
    });
  }

  const hasWingGap = wingsOut.some((w) => w.status === 'gap');
  const rawGap = Math.max(0, opts.targetTokens - totalAllocated);
  const gapTokens = hasWingGap && rawGap >= Math.max(1, Math.round(opts.targetTokens * 0.001)) ? rawGap : 0;
  const coveragePct = gapTokens === 0 ? 100 : Math.round(Math.min(1, totalAllocated / Math.max(1, opts.targetTokens)) * 1000) / 10;

  return {
    targetTokens: opts.targetTokens,
    allocatedTokens: totalAllocated,
    availableUniqueTokens: totalAvailableUnique,
    available4xTokens: totalAvailable4x,
    gapTokens,
    coveragePct,
    hasGap: gapTokens > 0,
    gapNotice:
      gapTokens > 0
        ? 'We can still train at this size and token target — our Library is currently being populated with more content to fill the remaining gap at the 4× repetition ceiling (you can also attach custom HF shard packs below).'
        : null,
    shares,
    wings: wingsOut,
    bookcases: flatPlan,
  };
}

// ---------------------------------------------------------------------------- Continuous Compute Quotes

const TIER_META: Record<ComputeTierKey, { id: ComputeTierKey; label: string; badge: string; tagline: string }> = {
  economy: {
    id: 'economy',
    label: 'Economy',
    badge: 'Lowest cost · Longest',
    tagline: 'Spot/bid GPU cluster — stretches wall-clock time to keep compute spend minimal.',
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced',
    badge: 'Recommended',
    tagline: 'Multi-GPU sweet spot balancing turnaround speed against $/token.',
  },
  fast: {
    id: 'fast',
    label: 'Express',
    badge: 'Quickest · Premium',
    tagline: 'On-demand high-bandwidth NVLink cluster — finishes in a fraction of the time.',
  },
};

// The per-card TFLOPs below are what each card could do. A real voyage gets less: Ned Kelly 100M's Stage 1 (Charter v12,
// 4× RTX 5090 on bid at about $2.04/h) cost about $16.70 for its first 10B tokens, about 340k tokens/s once boots, slow
// hosts (good boxes ran 400-418k, others 250-318k), saves and evals are counted. Every tier is scaled by what that run
// measured against what the table promised for it (4 × 88 TFLOPs). Mirrors scratch_planner.MEASURED_EFFICIENCY.
export const NED_MEASURED_TOK_S = 340_000;
const NED_HULL_PARAMS = 101_200_000; // the planner's 100M hull
export const MEASURED_EFFICIENCY = (NED_MEASURED_TOK_S * 6 * NED_HULL_PARAMS) / (4 * 88e12);

/** Ned Kelly's pretraining split (Charter v12: 40.0B at 2k, 16.8B at 4k, 8.0B at 8k of 64.8B). Mirrors scratch_planner.STAGE_SHARES. */
export const STAGE_SHARES: readonly [number, number, number] = [0.62, 0.26, 0.12];

/** Cumulative `until_tokens` of the three pretraining stages for `totalTokens`. */
export function stageBounds(totalTokens: number): [number, number, number] {
  const t3 = Math.round(totalTokens);
  return [Math.round(t3 * STAGE_SHARES[0]), Math.round(t3 * (STAGE_SHARES[0] + STAGE_SHARES[1])), t3];
}

function hardwareForSizeTier(
  params: number,
  tier: ComputeTierKey,
): [gpu: string, cards: number, offerType: string, dph: number, effTflopsCard: number] {
  if (params < 200_000_000) {
    if (tier === 'economy') return ['RTX 5090', 1, 'bid', 0.5, 95];
    if (tier === 'balanced') return ['RTX 5090', 4, 'bid', 2.04, 88];
    return ['H100 SXM', 8, 'ondemand', 19.6, 290];
  }
  if (params < 750_000_000) {
    if (tier === 'economy') return ['RTX 5090', 4, 'bid', 1.96, 105];
    if (tier === 'balanced') return ['H100 SXM', 4, 'bid', 7.6, 340];
    return ['B200', 8, 'ondemand', 34.0, 720];
  }
  if (params < 2_200_000_000) {
    if (tier === 'economy') return ['H100 PCIe', 4, 'bid', 6.2, 260];
    if (tier === 'balanced') return ['H100 SXM', 8, 'bid', 15.2, 360];
    return ['B200', 8, 'ondemand', 34.0, 760];
  }
  if (params < 4_500_000_000) {
    if (tier === 'economy') return ['H100 PCIe', 8, 'bid', 12.4, 270];
    if (tier === 'balanced') return ['H200 SXM', 8, 'bid', 19.8, 385];
    return ['B200', 16, 'ondemand', 68.0, 780];
  }
  if (tier === 'economy') return ['B200', 8, 'bid', 24.0, 740];
  if (tier === 'balanced') return ['B200', 16, 'bid', 54.0, 760];
  return ['B200', 32, 'ondemand', 136.0, 780];
}

export function computeContinuousScratchQuotes(
  params: number,
  targetTokens: number,
  selectedTier: ComputeTierKey,
): QuotesPayload {
  const flopsPerTok = 6.0 * Math.max(1, params);
  const tiers: ComputeTierQuote[] = (['economy', 'balanced', 'fast'] as const).map((tId) => {
    const [gpu, cards, offerType, dph, effTflopsCard] = hardwareForSizeTier(params, tId);
    const clusterFlops = cards * effTflopsCard * 1e12 * MEASURED_EFFICIENCY;
    const tokPerSec = Math.max(1, Math.round(clusterFlops / flopsPerTok));
    const trainHrs = targetTokens / tokPerSec / 3600 + 0.6;
    const trainUsd = Math.round(trainHrs * dph * 100) / 100;
    return {
      ...TIER_META[tId],
      selected: tId === selectedTier,
      gpu,
      cards,
      hardware_label: cards > 1 ? `${cards}× ${gpu}` : `1× ${gpu}`,
      offer_type: offerType,
      dph_usd: dph,
      tok_per_sec: tokPerSec,
      train_tokens: targetTokens,
      train_hours: Math.round(trainHrs * 10) / 10,
      train_usd: trainUsd,
      teaching_hours: 0,
      teaching_usd: 0,
      total_hours: Math.round(trainHrs * 10) / 10,
      total_usd: trainUsd,
    };
  });
  const selectedQuote = tiers.find((t) => t.id === selectedTier) ?? tiers[1];
  return {
    mode: 'from_scratch',
    selected_tier: selectedTier,
    selected_quote: selectedQuote,
    teaching_leg: {
      writer_model: 'Inkling 2 Mini (Apache-2.0)',
      grader_model: 'Olmo 3.1 32B Instruct (Apache-2.0)',
      gpu: '1× H100 SXM',
      items: [],
      cached_count: 0,
      queued_count: 0,
      uncached_count: 0,
      all_cached_free: true,
      hours: 0,
      cost_usd: 0,
    },
    tiers,
  };
}

/** Build a complete Advanced-compatible RunSpec from Simple mode choices for seamless handoff. */
export function buildSimpleScratchSpec(opts: {
  name: string;
  hull: SynthesizedHull;
  targetTokens: number;
  licence: LicenceKey;
  purposes: string[];
  domainTags: string[];
  toolCalling?: boolean;
  reasoning?: boolean;
  controlTokenStandard?: ControlTokenStandardKey;
  plan: LibraryAllocationPlan;
  selectedQuote: ComputeTierQuote;
  userPacks?: string[];
}): Record<string, unknown> {
  const [t1, t2, t3] = stageBounds(opts.targetTokens);
  const toolCalling = opts.toolCalling ?? true;
  const reasoning = opts.reasoning ?? true;
  const symbols = controlTokensFor(opts.controlTokenStandard ?? 'nothingup-qwen3', {
    toolCalling,
    reasoning,
  });
  return {
    name: opts.name.trim() || `${opts.hull.model.preset}-scratch`,
    seed: 42,
    fitout: 'pretrain',
    scratch: true,
    ship: `${opts.hull.model.preset}/scratch`,
    gpu: opts.selectedQuote.gpu,
    cards: opts.selectedQuote.cards,
    model: { ...opts.hull.model },
    tokeniser: {
      kind: 'byte-bpe',
      vocab: opts.hull.vocab,
      byte_fallback: opts.hull.vocab <= 32768,
      split_digits: true,
      symbols,
    },
    optim: { ...opts.hull.optim },
    data: {
      recipe: 'english',
      passes: 1,
      licence: opts.licence,
      target_tokens: t3,
      purposes: opts.purposes,
      tool_calling: toolCalling,
      reasoning,
      ...(opts.domainTags.length > 0 ? { domain_tags: opts.domainTags } : {}),
      shares: opts.plan.shares,
      library_plan: {
        shares: opts.plan.shares,
        target_tokens: t3,
        allocated_tokens: opts.plan.allocatedTokens,
        bookcases: opts.plan.bookcases,
      },
      ...(opts.userPacks && opts.userPacks.length > 0 ? { user_packs: opts.userPacks } : {}),
    },
    phases: [
      {
        name: 'stage1_foundation',
        until_tokens: t1,
        save_checkpoint: true,
        context: 2048,
        positions: 'nope',
        schedule: 'wsd-slope',
        lr_scale: [1.0, 0.85],
        max_span_tokens: 2048,
        atomic_pack: true,
        mix_weights: opts.plan.shares,
      },
      {
        name: 'stage2_mid_context',
        until_tokens: t2,
        save_checkpoint: true,
        context: 4096,
        positions: 'nope',
        schedule: 'linear',
        lr_scale: [0.85, 0.45],
        fp8: false,
        min_span_tokens: 2048,
        short_replay_frac: 0.3,
        atomic_pack: true,
        mix_weights: opts.plan.shares,
      },
      {
        name: 'stage3_long_anneal',
        until_tokens: t3,
        save_checkpoint: true,
        context: 8192,
        positions: 'nope',
        schedule: 'linear',
        lr_scale: [0.45, 0.1],
        fp8: false,
        min_span_tokens: 4096,
        short_replay_frac: 0.3,
        mix_weights: opts.plan.shares,
      },
    ],
    execution: {
      kernels: 'auto',
      dist_strategy: 'auto',
      grad_comm_dtype: 'bf16',
      sync_every: 16,
      ema_device: 'cpu',
      defer_generative_evals: true,
      tensor_core_align: 128,
    },
  };
}

/** Offline fallback tree (5 wings × 5 rooms × bookcases) matching `library_tree.py` when Postgres API is unreachable. */
export const OFFLINE_LIBRARY_TREE: LibraryTreePayload = {
  wings: [
    {
      key: 'english',
      name: 'English',
      about: "Read and write Australian English: the country's own words, its press and its writers, and the world's English.",
      documents: 0,
      chars: 0,
      rooms: [
        {
          key: 'australian-english',
          name: 'Australian English',
          about: "The country's own words: its web, its spoken record, its press and its writers.",
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'literature', name: 'Australian literature', documents: 0, chars: 365_000_000, commercial_tokens: 91_250_000, research_tokens: 91_250_000 },
            { key: 'spoken-record', name: "Australia's spoken record", documents: 0, chars: 4_658_000_000, commercial_tokens: 0, research_tokens: 1_164_500_000 },
            { key: 'press', name: 'The Australian press', documents: 0, chars: 120_000_000, commercial_tokens: 30_000_000, research_tokens: 30_000_000 },
            { key: 'web', name: 'The Australian web', documents: 0, chars: 27_731_000_000, commercial_tokens: 6_932_750_000, research_tokens: 6_932_750_000 },
          ],
        },
        {
          key: 'literature',
          name: 'Literature',
          about: "The world's books in English.",
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'world-fiction', name: 'World fiction', documents: 0, chars: 1_600_000_000, commercial_tokens: 400_000_000, research_tokens: 400_000_000 },
            { key: 'verse', name: 'Verse', documents: 0, chars: 240_000_000, commercial_tokens: 60_000_000, research_tokens: 60_000_000 },
            { key: 'drama', name: 'Drama', documents: 0, chars: 180_000_000, commercial_tokens: 45_000_000, research_tokens: 45_000_000 },
            { key: 'childrens-books', name: "Children's books", documents: 0, chars: 220_000_000, commercial_tokens: 55_000_000, research_tokens: 55_000_000 },
            { key: 'essays-and-letters', name: 'Essays and letters', documents: 0, chars: 560_000_000, commercial_tokens: 140_000_000, research_tokens: 140_000_000 },
            { key: 'general-shelf', name: 'The general shelf', documents: 0, chars: 5_200_000_000, commercial_tokens: 1_300_000_000, research_tokens: 1_300_000_000 },
          ],
        },
        {
          key: 'news-and-the-press',
          name: 'News and the press',
          about: 'Newspapers of the world, as they were printed.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'british', name: 'British', documents: 0, chars: 400_000_000, commercial_tokens: 100_000_000, research_tokens: 100_000_000 },
            { key: 'american', name: 'American', documents: 0, chars: 3_600_000_000, commercial_tokens: 900_000_000, research_tokens: 900_000_000 },
            { key: 'new-zealand', name: 'New Zealand', documents: 0, chars: 200_000_000, commercial_tokens: 50_000_000, research_tokens: 50_000_000 },
            { key: 'world', name: "The world's", documents: 0, chars: 120_000_000, commercial_tokens: 30_000_000, research_tokens: 30_000_000 },
          ],
        },
        {
          key: 'speech',
          name: 'Speech',
          about: 'What was said aloud and written down: parliaments, hearings, lectures and transcripts.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'parliaments', name: 'Parliaments', documents: 0, chars: 600_000_000, commercial_tokens: 150_000_000, research_tokens: 150_000_000 },
            { key: 'hearings-and-committees', name: 'Hearings and committees', documents: 0, chars: 280_000_000, commercial_tokens: 70_000_000, research_tokens: 70_000_000 },
            { key: 'speeches-and-lectures', name: 'Speeches and lectures', documents: 0, chars: 120_000_000, commercial_tokens: 30_000_000, research_tokens: 30_000_000 },
            { key: 'transcripts', name: 'Transcripts', documents: 0, chars: 120_000_000, commercial_tokens: 30_000_000, research_tokens: 30_000_000 },
          ],
        },
        {
          key: 'everyday-writing',
          name: 'Everyday writing',
          about: 'How people write about their days: sport, food, travel, home, play and life.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'sport', name: 'Sport', documents: 0, chars: 240_000_000, commercial_tokens: 60_000_000, research_tokens: 60_000_000 },
            { key: 'food', name: 'Food', documents: 0, chars: 200_000_000, commercial_tokens: 50_000_000, research_tokens: 50_000_000 },
            { key: 'travel', name: 'Travel', documents: 0, chars: 200_000_000, commercial_tokens: 50_000_000, research_tokens: 50_000_000 },
            { key: 'home-and-hobbies', name: 'Home and hobbies', documents: 0, chars: 240_000_000, commercial_tokens: 60_000_000, research_tokens: 60_000_000 },
            { key: 'entertainment-and-games', name: 'Entertainment and games', documents: 0, chars: 240_000_000, commercial_tokens: 60_000_000, research_tokens: 60_000_000 },
            { key: 'life-and-style', name: 'Life and style', documents: 0, chars: 200_000_000, commercial_tokens: 50_000_000, research_tokens: 50_000_000 },
          ],
        },
      ],
    },
    {
      key: 'knowledge',
      name: 'Knowledge',
      about: "Know what is true and what happened: the world's facts and its history.",
      documents: 0,
      chars: 0,
      rooms: [
        {
          key: 'history',
          name: 'History',
          about: 'When and why things happened and how the past differs from now.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'ancient-and-classical', name: 'Ancient and classical', documents: 0, chars: 320_000_000, commercial_tokens: 80_000_000, research_tokens: 80_000_000 },
            { key: 'britain-and-europe', name: 'Britain and Europe', documents: 0, chars: 440_000_000, commercial_tokens: 110_000_000, research_tokens: 110_000_000 },
            { key: 'the-americas', name: 'The Americas', documents: 0, chars: 360_000_000, commercial_tokens: 90_000_000, research_tokens: 90_000_000 },
            { key: 'asia-africa-pacific', name: 'Asia, Africa and the Pacific', documents: 0, chars: 280_000_000, commercial_tokens: 70_000_000, research_tokens: 70_000_000 },
            { key: 'australias-past', name: "Australia's past", documents: 0, chars: 260_000_000, commercial_tokens: 65_000_000, research_tokens: 65_000_000 },
            { key: 'primary-record', name: 'The primary record', documents: 0, chars: 220_000_000, commercial_tokens: 55_000_000, research_tokens: 55_000_000 },
            { key: 'history-of-science', name: 'The history of science', documents: 0, chars: 180_000_000, commercial_tokens: 45_000_000, research_tokens: 45_000_000 },
            { key: 'general-history', name: 'History in general', documents: 0, chars: 600_000_000, commercial_tokens: 150_000_000, research_tokens: 150_000_000 },
          ],
        },
        {
          key: 'science-and-health',
          name: 'Science and health',
          about: 'The natural world, the body, illness, medicines and care.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'physics-and-chemistry', name: 'Physics and chemistry', documents: 0, chars: 800_000_000, commercial_tokens: 200_000_000, research_tokens: 200_000_000 },
            { key: 'life-sciences', name: 'Life sciences', documents: 0, chars: 520_000_000, commercial_tokens: 130_000_000, research_tokens: 130_000_000 },
            { key: 'earth-and-space', name: 'Earth and space', documents: 0, chars: 480_000_000, commercial_tokens: 120_000_000, research_tokens: 120_000_000 },
            { key: 'medicine-and-health', name: 'Medicine and health', documents: 0, chars: 640_000_000, commercial_tokens: 140_000_000, research_tokens: 160_000_000 },
            { key: 'science-papers', name: 'Science papers', documents: 0, chars: 1_600_000_000, commercial_tokens: 400_000_000, research_tokens: 400_000_000 },
            { key: 'science-on-the-web', name: 'Science on the web', documents: 0, chars: 2_000_000_000, commercial_tokens: 500_000_000, research_tokens: 500_000_000 },
          ],
        },
        {
          key: 'society-law-culture',
          name: 'Society, law and culture',
          about: 'Law and the courts, government, economics, belief, the arts and schooling.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'law', name: 'Law', documents: 0, chars: 6_520_000_000, commercial_tokens: 120_000_000, research_tokens: 1_630_000_000 },
            { key: 'politics-and-government', name: 'Politics and government', documents: 0, chars: 480_000_000, commercial_tokens: 120_000_000, research_tokens: 120_000_000 },
            { key: 'economics-and-business', name: 'Economics and business', documents: 0, chars: 520_000_000, commercial_tokens: 130_000_000, research_tokens: 130_000_000 },
            { key: 'religion-and-belief', name: 'Religion and belief', documents: 0, chars: 360_000_000, commercial_tokens: 90_000_000, research_tokens: 90_000_000 },
            { key: 'arts-and-design', name: 'Arts and design', documents: 0, chars: 320_000_000, commercial_tokens: 80_000_000, research_tokens: 80_000_000 },
            { key: 'education-and-work', name: 'Education and work', documents: 0, chars: 18_496_000_000, commercial_tokens: 4_624_000_000, research_tokens: 4_624_000_000 },
            { key: 'encyclopaedias-and-reference', name: 'Encyclopaedias and reference', documents: 0, chars: 12_094_000_000, commercial_tokens: 3_023_500_000, research_tokens: 3_023_500_000 },
          ],
        },
        {
          key: 'technology',
          name: 'Technology',
          about: 'Machines, computing and how things are built, as writing about them.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'computing-and-ai', name: 'Computing and AI', documents: 0, chars: 640_000_000, commercial_tokens: 160_000_000, research_tokens: 160_000_000 },
            { key: 'electronics', name: 'Electronics', documents: 0, chars: 240_000_000, commercial_tokens: 60_000_000, research_tokens: 60_000_000 },
            { key: 'industry-and-engineering', name: 'Industry and engineering', documents: 0, chars: 320_000_000, commercial_tokens: 80_000_000, research_tokens: 80_000_000 },
            { key: 'transport', name: 'Transport', documents: 0, chars: 200_000_000, commercial_tokens: 50_000_000, research_tokens: 50_000_000 },
            { key: 'robotics-research', name: 'Robotics research', documents: 0, chars: 240_000_000, commercial_tokens: 40_000_000, research_tokens: 60_000_000 },
          ],
        },
        {
          key: 'the-land',
          name: 'The land',
          about: 'Farming, mining, water, energy and the places they happen.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'agriculture', name: 'Agriculture', documents: 0, chars: 480_000_000, commercial_tokens: 110_000_000, research_tokens: 120_000_000 },
            { key: 'mining', name: 'Mining', documents: 0, chars: 360_000_000, commercial_tokens: 85_000_000, research_tokens: 90_000_000 },
            { key: 'water', name: 'Water', documents: 0, chars: 160_000_000, commercial_tokens: 40_000_000, research_tokens: 40_000_000 },
            { key: 'energy', name: 'Energy', documents: 0, chars: 200_000_000, commercial_tokens: 50_000_000, research_tokens: 50_000_000 },
            { key: 'environment-and-geography', name: 'Environment and geography', documents: 0, chars: 280_000_000, commercial_tokens: 70_000_000, research_tokens: 70_000_000 },
          ],
        },
      ],
    },
    {
      key: 'skills',
      name: 'Skills',
      about: 'Think it through and get it done: the maths, the logic and the code right, the web understood, the tools called well.',
      documents: 0,
      chars: 0,
      rooms: [
        {
          key: 'mathematics',
          name: 'Mathematics',
          about: 'Maths done and explained, from word problems to proofs.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'maths-textbooks', name: 'Maths textbooks', documents: 0, chars: 320_000_000, commercial_tokens: 40_000_000, research_tokens: 80_000_000 },
            { key: 'word-problems', name: 'Word problems', documents: 0, chars: 990_000_000, commercial_tokens: 20_000_000, research_tokens: 247_500_000 },
            { key: 'model-written-maths', name: 'Model-written maths', documents: 0, chars: 480_000_000, commercial_tokens: 120_000_000, research_tokens: 120_000_000 },
            { key: 'maths-on-the-web', name: 'Maths on the web', documents: 0, chars: 16_913_000_000, commercial_tokens: 4_228_000_000, research_tokens: 4_228_000_000 },
          ],
        },
        {
          key: 'logic-and-reasoning',
          name: 'Logic and reasoning',
          about: 'Arguments that hold and chains of thought that check out.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'logic-engine', name: 'The logic engine', documents: 0, chars: 8_500_000, commercial_tokens: 0, research_tokens: 2_125_000 },
            { key: 'reasoning-traces', name: 'Reasoning traces', documents: 0, chars: 1_426_000_000, commercial_tokens: 0, research_tokens: 356_500_000 },
            { key: 'reasoning-lessons', name: 'Reasoning lessons', documents: 0, chars: 228_000_000, commercial_tokens: 0, research_tokens: 57_000_000 },
          ],
        },
        {
          key: 'code',
          name: 'Code',
          about: 'Programs and the writing that teaches them.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'python', name: 'Python', documents: 0, chars: 560_000_000, commercial_tokens: 140_000_000, research_tokens: 140_000_000 },
            { key: 'javascript', name: 'JavaScript', documents: 0, chars: 3_200_000_000, commercial_tokens: 88_000_000, research_tokens: 800_000_000 },
            { key: 'systems-code', name: 'C, C++, Rust and shell', documents: 0, chars: 640_000_000, commercial_tokens: 160_000_000, research_tokens: 160_000_000 },
            { key: 'other-languages', name: 'Other languages', documents: 0, chars: 320_000_000, commercial_tokens: 80_000_000, research_tokens: 80_000_000 },
            { key: 'programmers-writing', name: "Programmers' questions and guides", documents: 0, chars: 480_000_000, commercial_tokens: 120_000_000, research_tokens: 120_000_000 },
            { key: 'interface-standards', name: 'Interface standards', documents: 0, chars: 160_000_000, commercial_tokens: 40_000_000, research_tokens: 40_000_000 },
          ],
        },
        {
          key: 'tools-and-the-web',
          name: 'Tools and the web',
          about: 'The five browser tools, function calling, how the web works, and the machines she runs on.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'five-browser-tools', name: 'The five browser tools', documents: 0, chars: 537_000_000, commercial_tokens: 0, research_tokens: 134_250_000 },
            { key: 'function-calling', name: 'Function calling', documents: 0, chars: 145_000_000, commercial_tokens: 36_250_000, research_tokens: 36_250_000 },
            { key: 'tool-traces', name: 'Tool traces', documents: 0, chars: 284_000_000, commercial_tokens: 0, research_tokens: 71_000_000 },
            { key: 'how-the-web-works', name: 'How the web works', documents: 0, chars: 240_000_000, commercial_tokens: 55_000_000, research_tokens: 60_000_000 },
            { key: 'linux-and-small-boxes', name: 'Linux and small boxes', documents: 0, chars: 180_000_000, commercial_tokens: 45_000_000, research_tokens: 45_000_000 },
          ],
        },
        {
          key: 'robotics-and-machines',
          name: 'Robotics and machines',
          about: 'How to build and fly robots: ROS 2, PX4, ArduPilot, MAVLink and the simulators.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'ros2', name: 'ROS 2', documents: 0, chars: 160_000_000, commercial_tokens: 40_000_000, research_tokens: 40_000_000 },
            { key: 'px4-and-ardupilot', name: 'PX4 and ArduPilot', documents: 0, chars: 120_000_000, commercial_tokens: 30_000_000, research_tokens: 30_000_000 },
            { key: 'mavlink', name: 'MAVLink', documents: 0, chars: 40_000_000, commercial_tokens: 10_000_000, research_tokens: 10_000_000 },
            { key: 'simulators', name: 'Simulators', documents: 0, chars: 60_000_000, commercial_tokens: 15_000_000, research_tokens: 15_000_000 },
            { key: 'builders-questions', name: "Builders' questions", documents: 0, chars: 80_000_000, commercial_tokens: 20_000_000, research_tokens: 20_000_000 },
          ],
        },
      ],
    },
    {
      key: 'conversation',
      name: 'Conversation',
      about: 'Hold a conversation in Australian English about what matters.',
      documents: 0,
      chars: 0,
      rooms: [
        {
          key: 'everyday-talk',
          name: 'Everyday talk',
          about: 'People talking to each other, and to a model.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'chat-lessons', name: 'Chat lessons', documents: 0, chars: 246_000_000, commercial_tokens: 0, research_tokens: 61_500_000 },
            { key: 'people-talking', name: 'People talking', documents: 0, chars: 131_000_000, commercial_tokens: 0, research_tokens: 32_750_000 },
            { key: 'open-chat', name: 'Open chat', documents: 0, chars: 549_000_000, commercial_tokens: 79_500_000, research_tokens: 137_250_000 },
          ],
        },
        {
          key: 'questions-and-answers',
          name: 'Questions and answers',
          about: 'A question asked and answered.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'qa-pairs', name: 'Question and answer pairs', documents: 0, chars: 80_000_000, commercial_tokens: 20_000_000, research_tokens: 20_000_000 },
            { key: 'forum-questions', name: 'Forum questions', documents: 0, chars: 120_000_000, commercial_tokens: 30_000_000, research_tokens: 30_000_000 },
          ],
        },
        {
          key: 'discussion-and-debate',
          name: 'Discussion and debate',
          about: 'People arguing a point out.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'wikipedia-talk', name: 'Wikipedia talk pages', documents: 0, chars: 80_000_000, commercial_tokens: 20_000_000, research_tokens: 20_000_000 },
            { key: 'github-threads', name: 'GitHub threads', documents: 0, chars: 60_000_000, commercial_tokens: 15_000_000, research_tokens: 15_000_000 },
          ],
        },
        {
          key: 'dialogue',
          name: 'Dialogue',
          about: 'Plays, interviews and dialogues written down.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'plays', name: 'Plays', documents: 0, chars: 28_000_000, commercial_tokens: 7_000_000, research_tokens: 7_000_000 },
            { key: 'interviews', name: 'Interviews', documents: 0, chars: 40_000_000, commercial_tokens: 10_000_000, research_tokens: 10_000_000 },
            { key: 'philosophical-dialogues', name: 'Philosophical dialogues', documents: 0, chars: 24_000_000, commercial_tokens: 6_000_000, research_tokens: 6_000_000 },
          ],
        },
        {
          key: 'what-she-talks-about',
          name: 'What she talks about',
          about: 'The five kinds of talk she is for.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'working-together', name: 'Working together, and everyday talk', documents: 0, chars: 32_000_000, commercial_tokens: 8_000_000, research_tokens: 8_000_000 },
            { key: 'learning-about-nothing-up', name: 'Learning about Nothing Up and language models', documents: 0, chars: 16_000_000, commercial_tokens: 4_000_000, research_tokens: 4_000_000 },
            { key: 'present-against-history', name: 'The present against history', documents: 0, chars: 24_000_000, commercial_tokens: 6_000_000, research_tokens: 6_000_000 },
            { key: 'governing', name: 'Modes of governing', documents: 0, chars: 294_000_000, commercial_tokens: 2_500_000, research_tokens: 73_700_000 },
            { key: 'self-sufficiency', name: 'Self-sufficiency', documents: 0, chars: 20_000_000, commercial_tokens: 5_000_000, research_tokens: 5_000_000 },
          ],
        },
      ],
    },
    {
      key: 'character',
      name: 'Character',
      about: 'Know who she is, her name, her maker and her character, and keep people safe.',
      documents: 0,
      chars: 0,
      rooms: [
        {
          key: 'who-she-is',
          name: 'Who she is',
          about: 'Her name, her maker, her character.',
          documents: 0,
          chars: 0,
          bookcases: [{ key: 'identity', name: 'Identity', documents: 0, chars: 1_200_000, commercial_tokens: 0, research_tokens: 300_000 }],
        },
        {
          key: 'character-and-compass',
          name: 'Her character and compass',
          about: 'Her character, caring and wit.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'character', name: 'Character', documents: 0, chars: 36_800_000, commercial_tokens: 9_200_000, research_tokens: 9_200_000 },
            { key: 'compass', name: 'The compass', documents: 0, chars: 12_000_000, commercial_tokens: 3_000_000, research_tokens: 3_000_000 },
            { key: 'caring-more', name: 'Caring, read further', documents: 0, chars: 6_000_000, commercial_tokens: 1_500_000, research_tokens: 1_500_000 },
            { key: 'voltaire', name: "Voltaire's wit", documents: 0, chars: 6_400_000, commercial_tokens: 1_600_000, research_tokens: 1_600_000 },
          ],
        },
        {
          key: 'authors-explained',
          name: 'Her authors explained',
          about: 'The authors she reads, explained.',
          documents: 0,
          chars: 0,
          bookcases: [{ key: 'explanations', name: 'Explanations', documents: 0, chars: 12_000_000, commercial_tokens: 3_000_000, research_tokens: 3_000_000 }],
        },
        {
          key: 'rating-and-declining',
          name: 'Rating and declining',
          about: 'Rate content for an Australian audience and decline what she should.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'ratings', name: 'The rating lessons', documents: 0, chars: 96_800_000, commercial_tokens: 0, research_tokens: 24_200_000 },
            { key: 'classification-decisions', name: "The Classification Board's decisions", documents: 0, chars: 400_000, commercial_tokens: 0, research_tokens: 100_000 },
            { key: 'open-safety', name: 'Open safety', documents: 0, chars: 41_600_000, commercial_tokens: 0, research_tokens: 10_400_000 },
          ],
        },
        {
          key: 'harm-evil-children',
          name: 'Harm, evil and keeping children safe',
          about: 'Name harm and evil honestly and keep children safe.',
          documents: 0,
          chars: 0,
          bookcases: [
            { key: 'evil', name: 'On evil', documents: 0, chars: 224_800_000, commercial_tokens: 0, research_tokens: 56_200_000 },
            { key: 'royal-commissions', name: 'The royal commissions', documents: 0, chars: 42_400_000, commercial_tokens: 10_600_000, research_tokens: 10_600_000 },
            { key: 'child-safety', name: 'Child safety', documents: 0, chars: 20_000_000, commercial_tokens: 5_000_000, research_tokens: 5_000_000 },
          ],
        },
      ],
    },
  ],
};
