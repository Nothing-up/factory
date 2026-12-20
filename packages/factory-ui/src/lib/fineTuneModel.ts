// Pure domain models, presets, and helpers extracted from components/islands/FineTuneStudio.tsx.

import methodCatalogue from '../data/finetune-methods.json';

export type BaseLane = 'nothingup' | 'huggingface';
export type PostureKey = 'commercial' | 'research';
export type MethodKey = 'lora' | 'full_sft' | 'rlvr';
export type ComputeTierKey = 'economy' | 'balanced' | 'fast';
export type Modality = 'text' | 'image' | 'audio';
export type TrainScope = 'decoder_only' | 'decoder_and_projector' | 'all_towers';

export const TRAIN_SCOPES: readonly { id: TrainScope; label: string; about: string }[] = [
  {
    id: 'decoder_and_projector',
    label: 'Decoder + Multimodal Projector (Recommended)',
    about: 'Freezes vision/audio encoders while adapting the multimodal projector and text decoder.',
  },
  {
    id: 'decoder_only',
    label: 'Text Decoder Only',
    about: 'Freezes encoders and projectors; lowest VRAM for text-focused adaptation on a multimodal checkpoint.',
  },
  {
    id: 'all_towers',
    label: 'All Towers (Encoders + Projector + Decoder)',
    about: 'Unfreezes vision/audio encoders alongside the decoder for specialized imagery or acoustic domains.',
  },
];

const VISION_MODEL_TYPES = new Set([
  'qwen3_5', 'qwen3_5_moe', 'gemma4', 'gemma3', 'mistral3', 'ministral3',
  'qwen2_vl', 'qwen2_5_vl', 'smolvlm', 'pixtral', 'llava', 'idefics3',
]);
const AUDIO_MODEL_TYPES = new Set(['qwen2_audio', 'voxtral', 'ultravox']);

export function inferVariantModalities(arch: string, repo = ''): Modality[] {
  const mods: Modality[] = ['text'];
  const a = arch || '';
  const r = repo.toLowerCase();
  if (
    a.endsWith('ForConditionalGeneration') ||
    /vision|vl|vlm|pixtral|llava/i.test(a) ||
    /smolvlm|qwen2(\.5)?-vl|pixtral/i.test(r)
  ) {
    mods.push('image');
  }
  if (/audio|voxtral|ultravox/i.test(a) || /gemma-4-e[24]b|audio|voxtral/i.test(r)) {
    mods.push('audio');
  }
  return mods;
}

export interface NothingUpBaseCard {
  id: string;
  label: string;
  size: string;
  code: string;
  about: string;
  quotes: Record<MethodKey, { economy: number; balanced: number; fast: number }>;
}

export const NOTHINGUP_BASES: readonly NothingUpBaseCard[] = [
  {
    id: 'ned-7m-c10',
    label: 'Ned Kelly Base B',
    size: '7M',
    code: '7m@c10',
    about: 'Compact 4:1 GDN + NoPE local/edge testbed. Ideal for rapid $0 local MLX or sub-dollar cloud verification.',
    quotes: {
      lora: { economy: 0.4, balanced: 0.65, fast: 1.2 },
      full_sft: { economy: 0.55, balanced: 0.9, fast: 1.8 },
      rlvr: { economy: 0.75, balanced: 1.25, fast: 2.4 },
    },
  },
  {
    id: 'ned-100m-c6',
    label: 'Ned Kelly 100M',
    size: '100M',
    code: '100m@c6',
    about: 'Commercial-clean flagship edge model (4:1 GDN+NoPE, Unified 32k Byte-BPE, 4k/8k NoPE). Full SPDX pretraining passport.',
    quotes: {
      lora: { economy: 0.95, balanced: 1.45, fast: 2.9 },
      full_sft: { economy: 1.35, balanced: 2.1, fast: 4.5 },
      rlvr: { economy: 1.9, balanced: 3.1, fast: 6.4 },
    },
  },
  {
    id: 'emery-500m-b',
    label: 'Fred Emery Base B',
    size: '500M',
    code: '500m@b',
    about: 'The first public flagship class (500M, 8k context) with full verified corpus provenance.',
    quotes: {
      lora: { economy: 2.4, balanced: 3.9, fast: 7.8 },
      full_sft: { economy: 4.2, balanced: 6.8, fast: 14.5 },
      rlvr: { economy: 5.5, balanced: 9.2, fast: 19.0 },
    },
  },
];

// Every fine-tuning method the kernel supports (8 December 2026, Justin: "also add all our supporting fine tuning
// methods"): frontend/src/data/finetune-methods.json. A method's `quote` picks the price basis below (lora, full_sft or
// rlvr) and its `repair` is the word the register endpoint checks; `lanes` says where it runs today.
export type LaneStatus = 'built' | 'planned' | 'no';
export interface FineTuneMethod {
  id: string;
  group: string;
  label: string;
  badge: string;
  line: string;
  about: string;
  status: 'built' | 'planned';
  lanes: Record<BaseLane, LaneStatus>;
  lane_note?: string;
  quote: MethodKey;
  repair: string;
  rl_mode?: 'rft_then_grpo' | 'grpo' | 'rft' | 'simpo';
  code: string;
}
export interface FineTuneAddon { id: string; label: string; about: string; status: 'built' | 'planned'; lanes: Record<BaseLane, LaneStatus>; code: string }
export const METHOD_GROUPS = (methodCatalogue as { groups: { id: string; label: string; about: string }[] }).groups;
export const METHODS = (methodCatalogue as { methods: FineTuneMethod[] }).methods;
export const ADDONS = (methodCatalogue as { addons: FineTuneAddon[] }).addons;
export const METHOD_BY_ID = new Map(METHODS.map((m) => [m.id, m]));
export const laneReason = (st: LaneStatus | undefined, lane: BaseLane): string | null =>
  st === 'built' ? null : st === 'planned' ? 'Planned' : lane === 'huggingface' ? 'Nothing Up bases only' : 'Hugging Face only';

export const REPAIR_TARGETS = [
  { id: 'tool-calling', label: 'Tool-calling', about: 'Fix missing calls, wrong schemas, or bad JSON arguments.' },
  { id: 'knowledge', label: 'Domain Knowledge', about: 'Adapt to robotics, health, mining, agriculture, or private docs.' },
  { id: 'reasoning', label: 'Reasoning & Code', about: 'Sharpen step-by-step traces, maths, and systems code.' },
  { id: 'format', label: 'Structured Format', about: 'Enforce strict JSON, tables, and inline citations.' },
  { id: 'character', label: 'Abstention & Tone', about: 'Calibrate when to answer vs. decline cleanly.' },
  { id: 'safety', label: 'Safety & Ratings', about: 'Calibrate `<rate>` ordinal boundaries and leak gates.' },
];

export interface HfQuoteTier {
  id: ComputeTierKey;
  label: string;
  badge: string;
  gpu: string;
  hours: number;
  total_usd: number;
  /** The tokens this quote was priced for (hf_preflight._estimate_quotes); older APIs leave it out. */
  tokens?: number;
}

// The token budgets the quotes are priced for (8 December 2026, Justin: "the price quote for fine tuning doesn't update
// based upon the content selected from the library. Surely the price changes, no?"). A supervised quote scales with
// the tokens actually trained over this budget; an RL quote scales with steps x group size over 400 x 8. The budgets
// mirror backend hf_preflight._estimate_quotes (models under 2B, and 2B and up); the Nothing Up bases' quotes are
// read as priced for the small budget.
export const BASELINE_TOKENS: Record<'small' | 'large', Record<MethodKey, number>> = {
  small: { lora: 25e6, full_sft: 80e6, rlvr: 15e6 },
  large: { lora: 60e6, full_sft: 200e6, rlvr: 36e6 },
};
export const TRAIN_CAPS: { id: string; label: string; cap: number | null }[] = [
  { id: 'all', label: 'Everything selected, one pass', cap: null },
  { id: '1b', label: 'A 1B-token sample', cap: 1e9 },
  { id: '250m', label: 'A 250M-token sample', cap: 250e6 },
  { id: '50m', label: 'A 50M-token sample', cap: 50e6 },
];
export const MIN_QUOTE_USD = 0.4;
export const fmtTok = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(0)}M` : `${Math.round(n / 1e3)}k`);

export interface HfPreflightData {
  ok?: boolean;
  repo_id: string;
  status: 'supported' | 'gated_blocked' | 'unsupported_arch' | 'not_found' | 'invalid_repo';
  gated?: boolean;
  architectures?: string[];
  model_type?: string;
  modalities?: Modality[];
  multimodal?: boolean;
  default_train_scope?: TrainScope;
  params_label?: string;
  context_length?: number;
  vocab_size?: number;
  license_tag?: string;
  commercial_tier?: 'green' | 'amber' | 'red';
  commercial_badge?: string;
  commercial_allowed?: boolean;
  commercial_guidance?: string;
  github_issue_url?: string | null;
  summary?: string;
  error?: string;
  quotes?: {
    lora: HfQuoteTier[];
    full_sft: HfQuoteTier[];
    rlvr: HfQuoteTier[];
    local_mlx_lora_gb?: number;
  };
}

export const SUPPORTED_CLIENT_TYPES = new Set([
  'llama', 'qwen2', 'qwen3', 'mistral', 'gemma', 'gemma2', 'phi', 'phi3', 'gpt2', 'gpt_neox', 'starcoder2', 'smollm', 'olmo', 'olmo2',
  // 8 Dec 2026: proven on mlx_lm 0.32.2 by a 10-step LoRA smoke test (mirrors backend hf_preflight)
  'qwen3_5', 'qwen3_5_moe', 'gemma4', 'mistral3', 'ministral3', 'smollm3', 'granite', 'granitemoehybrid', 'nemotron_h',
  'lfm2', 'olmo3', 'glm4_moe_lite', 'gpt_oss',
  // Multimodal vision-language & audio-language model types
  'gemma3', 'qwen2_vl', 'qwen2_5_vl', 'smolvlm', 'pixtral', 'llava', 'idefics3', 'qwen2_audio', 'voxtral',
]);
export const PERMISSIVE_CLIENT_LICENSES = new Set([
  'apache-2.0', 'mit', 'bsd-2-clause', 'bsd-3-clause', 'cc0-1.0', 'odc-by', 'cc-by-4.0', 'unlicense', 'isc',
]);
// Hugging Face tags these `other`; the name is in cardData.license_name (mirrors backend hf_preflight, 8 Dec 2026).
export const COMMERCIAL_TERMS_CLIENT_LICENSES = new Set(['nvidia-open-model-license', 'nvidia-nemotron-open-model-license']);
export const REVENUE_CAPPED_CLIENT_LICENSES: Record<string, string> = { 'lfm1.0': 'US$10M annual revenue' };

export async function fallbackBrowserHfPreflight(repoId: string): Promise<HfPreflightData> {
  const cleaned = repoId.trim().replace(/^\/+|\/+$/g, '');
  if (!/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(cleaned)) {
    return { ok: false, repo_id: cleaned, status: 'invalid_repo', error: 'Use `org/model` format (e.g. Qwen/Qwen2.5-0.5B).' };
  }
  const metaRes = await fetch(`https://huggingface.co/api/models/${cleaned}`);
  if (metaRes.status === 401 || metaRes.status === 403) {
    return {
      ok: true, repo_id: cleaned, status: 'gated_blocked', gated: true, commercial_tier: 'red',
      commercial_badge: 'Gated Repository (Blocked)', commercial_allowed: false,
      commercial_guidance: 'Gated Hugging Face repositories are disabled for now. Pick an open-access repo or a Nothing Up base.',
      summary: `${cleaned} requires gated access on Hugging Face.`,
    };
  }
  if (!metaRes.ok) {
    return {
      ok: true, repo_id: cleaned, status: 'not_found', commercial_tier: 'red',
      commercial_badge: 'Repository Not Found / Private', commercial_allowed: false,
      commercial_guidance: 'Only public, non-gated Hugging Face repositories are supported.',
      summary: `${cleaned} returned HTTP ${metaRes.status}.`,
    };
  }
  const meta = (await metaRes.json()) as Record<string, unknown>;
  const isGated = Boolean(meta.gated);
  const cfg = (meta.config as Record<string, unknown>) || {};
  const archs = Array.isArray(cfg.architectures) ? cfg.architectures.map(String) : [];
  const modelType = String(cfg.model_type || 'unknown').toLowerCase();
  const st = (meta.safetensors as Record<string, unknown>) || {};
  const totalParams = typeof st.total === 'number' ? st.total : undefined;
  const paramsLabel = totalParams
    ? totalParams >= 1e9 ? `${(totalParams / 1e9).toFixed(2)}B` : `${(totalParams / 1e6).toFixed(1)}M`
    : 'Unknown';
  const card = (meta.cardData as Record<string, unknown>) || {};
  const tags = Array.isArray(meta.tags) ? meta.tags.map(String) : [];
  let licTag = (
    typeof card.license === 'string'
      ? card.license
      : (tags.find((t) => t.startsWith('license:'))?.slice(8) || 'unknown')
  ).toLowerCase().trim();
  if (licTag === 'other' && typeof card.license_name === 'string' && card.license_name.trim()) {
    licTag = card.license_name.trim().toLowerCase();
  }

  if (isGated) {
    return {
      ok: true, repo_id: cleaned, status: 'gated_blocked', gated: true, architectures: archs, model_type: modelType,
      params_label: paramsLabel, license_tag: licTag, commercial_tier: 'red',
      commercial_badge: 'Gated Repository (Blocked)', commercial_allowed: false,
      commercial_guidance: 'Gated Hugging Face repositories are disabled for now. Pick an open-access model or a Nothing Up base.',
      summary: `${cleaned} is gated on Hugging Face.`,
    };
  }

  const revenueCap = REVENUE_CAPPED_CLIENT_LICENSES[licTag];
  const permissive = PERMISSIVE_CLIENT_LICENSES.has(licTag) || COMMERCIAL_TERMS_CLIENT_LICENSES.has(licTag) || Boolean(revenueCap);
  const supported = SUPPORTED_CLIENT_TYPES.has(modelType);
  const pipelineTag = String(meta.pipeline_tag || '').toLowerCase();
  const modalities: Modality[] = ['text'];
  const hasVision =
    Boolean(cfg.vision_config) ||
    VISION_MODEL_TYPES.has(modelType) ||
    pipelineTag === 'image-text-to-text' ||
    pipelineTag === 'any-to-any' ||
    archs.some((a) => /Vision|VL|VLM/.test(a));
  const hasAudio =
    Boolean(cfg.audio_config) ||
    AUDIO_MODEL_TYPES.has(modelType) ||
    pipelineTag === 'audio-text-to-text' ||
    pipelineTag === 'any-to-any';
  if (hasVision) modalities.push('image');
  if (hasAudio) modalities.push('audio');
  const isMultimodal = modalities.length > 1;
  const defaultTrainScope: TrainScope = isMultimodal ? 'decoder_and_projector' : 'decoder_only';
  const archDisplay = archs.length ? archs.join(', ') : modelType;
  const issueQs = new URLSearchParams({
    title: `Support HF architecture: ${archDisplay} (${cleaned})`,
    body: `### Hugging Face Architecture Support Request\n\n- **Repository:** https://huggingface.co/${cleaned}\n- **Detected model_type:** \`${modelType}\`\n- **Architectures:** \`${archDisplay}\`\n- **Parameters:** ${paramsLabel}\n- **Licence tag:** \`${licTag}\`\n`,
    labels: 'hf-model-request',
  });

  return {
    ok: true,
    repo_id: cleaned,
    status: supported ? 'supported' : 'unsupported_arch',
    gated: false,
    architectures: archs,
    model_type: modelType,
    modalities,
    multimodal: isMultimodal,
    default_train_scope: defaultTrainScope,
    params_label: paramsLabel,
    license_tag: licTag,
    commercial_tier: permissive ? 'amber' : 'red',
    commercial_badge: revenueCap
      ? `Commercial Only Under ${revenueCap} (${licTag})`
      : permissive
      ? `Permissive Weights (${licTag}) · Unaudited Pretraining Corpus`
      : `Restricted / Non-Commercial Upstream Licence (${licTag})`,
    commercial_allowed: permissive,
    commercial_guidance: revenueCap
      ? `Upstream licence \`${licTag}\` allows commercial use only for organisations under ${revenueCap}. Pretraining corpus provenance is unaudited.`
      : permissive
      ? `Upstream permits commercial use of the weights under \`${licTag}\`, and Nothing Up certifies your fine-tuning data and eval delta. Upstream pretraining corpus provenance is unaudited.`
      : `Upstream licence is \`${licTag}\`. Fine-tuning on clean data does NOT cure a restricted/non-commercial base. Switch run posture to Research / Non-Commercial to proceed.`,
    github_issue_url: supported ? null : `https://github.com/Nothing-up/factory/issues/new?${issueQs.toString()}`,
    summary: supported
      ? `${cleaned} (${paramsLabel}, ${modelType}) is ready for Cloud GPU & Local Apple Silicon MLX fine-tuning.`
      : `Architecture ${archDisplay} is not supported by the Thorp kernel yet.`,
  };
}
