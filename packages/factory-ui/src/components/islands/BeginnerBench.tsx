// The Bench (/ends-of-invention/factory/begin) and Intermediate Bench (/ends-of-invention/factory/intermediate).
//
// Guided flow (6 December):
//   1. Deployment class (Edge 70M, Mobile Device 500M, On-premise 1B, Cloud > 1B)
//   2. Licence group (Commercial vs Research, backed by Postgres library.licences & library.licence_groups)
//   3. Focus verticals (multiselect: Robotics, Agriculture, Mining, Health, Other — diet balanced automatically)
//   4. Starting point: fine-tune a Nothing Up base model vs create from scratch (Edith Phase B 3-stage 2k -> 4k -> 8k)
//   5. [Intermediate only] Tokeniser selection & live performance difference stats (compression, weights, context,
//      tok/s, KB/s text throughput, decode speed & training quote delta vs class default)
//   5/6. Speed vs. cost quote (Teaching leg with per-vertical "Train" button + Economy / Balanced / Express tiers),
//        Name & Pay with Credits (or Buy Credits)

import { useCallback, useEffect, useMemo, useState } from 'react';
import { useApi } from '../../lib/useApi';
import { recommendedBase, useShipClasses, type ShipClassView } from '../../lib/useShipClasses';
import type { ContentPipelineRecord, PipelineTemplate } from './PipelinesStudio';
import '../../styles/bench.css';
import { Select } from '../ui/select';
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from '@ui-sdk/react/collapsible';

export type BenchMode = 'beginner' | 'intermediate';
type ModelClassKey = 'edge' | 'mobile' | 'on-premise' | 'cloud';
type LicenceKey = 'commercial' | 'research';
type VerticalKey = 'robotics' | 'agriculture' | 'mining' | 'health' | 'other';
type ComputeTierKey = 'economy' | 'balanced' | 'fast';
export type TokeniserPresetKey =
  | 'spm-bpe-4k'
  | 'spm-bpe-8k'
  | 'spm-bpe-16k'
  | 'spm-bpe-32k'
  | 'byte-bpe-32k'
  | 'byte-bpe-49k'
  | 'byte-bpe-65k';

interface ModelClassCard {
  id: ModelClassKey;
  label: string;
  sizeBadge: string;
  approxParams: number;
  range: string;
  shipClassSlug: string;
  about: string;
}

interface VerticalCard {
  id: VerticalKey;
  number: number;
  label: string;
  badge: string;
  about: string;
}

const MODEL_CLASS_CARDS: readonly ModelClassCard[] = [
  {
    id: 'edge',
    label: 'Edge',
    sizeBadge: '70M',
    approxParams: 70_000_000,
    range: '≤ 80M params',
    shipClassSlug: 'edith-cowan',
    about: 'Embedded boards, drones, edge controllers and local appliances running in tight memory and power envelopes.',
  },
  {
    id: 'mobile',
    label: 'Mobile Device',
    sizeBadge: '500M',
    approxParams: 500_000_000,
    range: '80M – 500M params',
    shipClassSlug: 'fred-emery',
    about: 'Phones, tablets and laptops running privately on-device with no network dependency.',
  },
  {
    id: 'on-premise',
    label: 'On-premise',
    sizeBadge: '1B',
    approxParams: 1_000_000_000,
    range: '500M – 1.2B params',
    shipClassSlug: 'on-premise-1b',
    about: 'A workstation or private office server kept wholly inside your own walls.',
  },
  {
    id: 'cloud',
    label: 'Cloud',
    sizeBadge: '> 1B',
    approxParams: 3_000_000_000,
    range: '> 1.2B params',
    shipClassSlug: 'cloud-3b',
    about: 'Dedicated cloud GPUs above a billion parameters for deeper multi-step reasoning and tool chains.',
  },
];

const VERTICAL_CARDS: readonly VerticalCard[] = [
  {
    id: 'robotics',
    number: 1,
    label: 'Robotics',
    badge: 'ROS 2 · PX4 · MAVLink',
    about: 'ROS 2 docs & interfaces, PX4 Autopilot, MAVLink schemas, ArduPilot Wiki, Gazebo/MuJoCo, Zephyr RTOS & cs.RO papers.',
  },
  {
    id: 'agriculture',
    number: 2,
    label: 'Agriculture',
    badge: 'USDA · ABARES · FAO',
    about: 'USDA/NRCS soil & irrigation manuals, ABARES, Business Qld, FAO, APVMA PubCRIS & open-access agronomy/livestock papers.',
  },
  {
    id: 'mining',
    number: 3,
    label: 'Mining',
    badge: 'USGS · USBM · GA · OMF',
    about: 'USGS ore deposit models, USBM metallurgy, comminution, flotation & ventilation, Geoscience Australia & OpenMiningFormat.',
  },
  {
    id: 'health',
    number: 4,
    label: 'Health',
    badge: 'openFDA · FHIR · PMC',
    about: 'openFDA drug monographs, NLM MedlinePlus, HL7 FHIR R4 schemas, Medical Sciences SE & PMC clinical medicine (zero ND).',
  },
  {
    id: 'other',
    number: 5,
    label: 'Other',
    badge: 'General / Custom',
    about: 'General-purpose English prose, plain STEM textbooks, Stack-Edu systems code & inline tool calls — or name a custom vertical.',
  },
];

// Exact client-side mirror of `thorp.viable.bench_quotes` so Step 5 quotes render in 0ms and update instantly on click.
const CLASS_TOKENS: Record<string, [number, number]> = {
  'edith-cowan': [1_200_000_000, 80_000_000_000],
  'fred-emery': [6_000_000_000, 300_000_000_000],
  'on-premise-1b': [15_000_000_000, 1_000_000_000_000],
  'cloud-3b': [40_000_000_000, 3_000_000_000_000],
};

const TEACH_BY_CLASS: Record<string, [number, number]> = {
  'edith-cowan': [20_000_000, 1.8],
  'fred-emery': [50_000_000, 4.2],
  'on-premise-1b': [100_000_000, 8.0],
  'cloud-3b': [250_000_000, 16.0],
};

const TEACH_H100_DPH = 2.55;

type TierProfileTuple = readonly [gpu: string, cards: number, offerType: string, dph: number, tokPerSec: number];

const TIER_PROFILES: Record<string, TierProfileTuple> = {
  'edith-cowan:ft:economy': ['RTX 4090', 1, 'bid', 0.3, 110_000],
  'edith-cowan:ft:balanced': ['RTX 5090', 2, 'bid', 1.12, 265_000],
  'edith-cowan:ft:fast': ['H100 SXM', 2, 'ondemand', 5.1, 680_000],
  'edith-cowan:sc:economy': ['RTX 5090', 1, 'bid', 0.5, 148_900],
  'edith-cowan:sc:balanced': ['RTX 5090', 4, 'bid', 2.04, 495_000],
  'edith-cowan:sc:fast': ['H100 SXM', 8, 'ondemand', 19.6, 1_850_000],
  'fred-emery:ft:economy': ['RTX 5090', 1, 'bid', 0.52, 42_000],
  'fred-emery:ft:balanced': ['RTX 5090', 4, 'bid', 2.08, 145_000],
  'fred-emery:ft:fast': ['H100 SXM', 8, 'ondemand', 19.6, 880_000],
  'fred-emery:sc:economy': ['RTX 5090', 4, 'bid', 1.96, 145_000],
  'fred-emery:sc:balanced': ['H100 SXM', 4, 'bid', 7.6, 460_000],
  'fred-emery:sc:fast': ['B200', 8, 'ondemand', 34.0, 1_950_000],
  'on-premise-1b:ft:economy': ['RTX 5090', 2, 'bid', 1.04, 28_000],
  'on-premise-1b:ft:balanced': ['H100 SXM', 4, 'bid', 7.6, 165_000],
  'on-premise-1b:ft:fast': ['B200', 8, 'ondemand', 34.0, 720_000],
  'on-premise-1b:sc:economy': ['H100 PCIe', 4, 'bid', 6.2, 140_000],
  'on-premise-1b:sc:balanced': ['H100 SXM', 8, 'bid', 15.2, 340_000],
  'on-premise-1b:sc:fast': ['B200', 8, 'ondemand', 34.0, 680_000],
  'cloud-3b:ft:economy': ['H100 PCIe', 4, 'bid', 6.2, 56_000],
  'cloud-3b:ft:balanced': ['H100 SXM', 8, 'bid', 15.2, 135_000],
  'cloud-3b:ft:fast': ['B200', 8, 'ondemand', 34.0, 290_000],
  'cloud-3b:sc:economy': ['H100 PCIe', 8, 'bid', 12.4, 118_000],
  'cloud-3b:sc:balanced': ['H200 SXM', 8, 'bid', 19.8, 175_000],
  'cloud-3b:sc:fast': ['B200', 16, 'ondemand', 68.0, 540_000],
};

const TIER_META: Record<ComputeTierKey, { id: ComputeTierKey; label: string; badge: string; tagline: string }> = {
  economy: {
    id: 'economy',
    label: 'Economy',
    badge: 'Lowest cost · Longest',
    tagline: 'Spot/bid single or compact GPU node — stretches wall-clock time to keep compute spend minimal.',
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced',
    badge: 'Recommended',
    tagline: 'Healthy middle ground — multi-GPU sweet spot balancing turnaround speed against $/token.',
  },
  fast: {
    id: 'fast',
    label: 'Express',
    badge: 'Quickest · Premium',
    tagline: 'On-demand high-bandwidth NVLink cluster — finishes in a fraction of the time at peak $/hr.',
  },
};

interface TokeniserPresetCard {
  id: TokeniserPresetKey;
  label: string;
  shortLabel: string;
  badge: string;
  kind: 'spm-bpe' | 'byte-bpe';
  vocab: number;
  proseBpt: number;
  codeBpt: number;
  byteFallbackPct: number;
  about: string;
}

const DEFAULT_TOKENISER_BY_CLASS: Record<string, TokeniserPresetKey> = {
  'edith-cowan': 'spm-bpe-16k',
  'fred-emery': 'spm-bpe-32k',
  'on-premise-1b': 'byte-bpe-49k',
  'cloud-3b': 'byte-bpe-65k',
};

const CLASS_HULL_GEOM: Record<string, readonly [nonEmbed: number, width: number, mtp: number]> = {
  'edith-cowan': [61_774_978, 576, 1],
  'fred-emery': [317_226_240, 1024, 1],
  'on-premise-1b': [1_045_752_624, 1792, 0],
  'cloud-3b': [2_653_816_768, 2560, 0],
};

const VERTICAL_CODE_SHARE: Record<VerticalKey, number> = {
  robotics: 0.42,
  mining: 0.28,
  health: 0.28,
  agriculture: 0.24,
  other: 0.22,
};

export const TOKENISER_PRESETS: readonly TokeniserPresetCard[] = [
  {
    id: 'spm-bpe-4k',
    label: 'Compact 4k BPE',
    shortLabel: '4k SPM-BPE',
    badge: '4,096 · SentencePiece',
    kind: 'spm-bpe',
    vocab: 4096,
    proseBpt: 3.21,
    codeBpt: 1.87,
    byteFallbackPct: 0.21,
    about:
      'Smallest embedding matrix for tight MCU/edge memory envelopes; fastest per-token step, but encodes ~24% more tokens for the same text.',
  },
  {
    id: 'spm-bpe-8k',
    label: 'Lean 8k BPE',
    shortLabel: '8k SPM-BPE',
    badge: '8,192 · SentencePiece',
    kind: 'spm-bpe',
    vocab: 8192,
    proseBpt: 3.85,
    codeBpt: 2.22,
    byteFallbackPct: 0.17,
    about:
      'Halves the 16k embedding table (−4.7M weights on Edge 70M) with single-digit arithmetic pieces and fast LM-head projections.',
  },
  {
    id: 'spm-bpe-16k',
    label: 'Balanced 16k BPE',
    shortLabel: '16k SPM-BPE',
    badge: '16,384 · SentencePiece',
    kind: 'spm-bpe',
    vocab: 16384,
    proseBpt: 4.23,
    codeBpt: 2.37,
    byteFallbackPct: 0.18,
    about:
      'Official Edith Cowan (70M) tokeniser — pre-sharded across the Library with balanced prose density and a compact 13.3% embedding share.',
  },
  {
    id: 'spm-bpe-32k',
    label: 'Wide 32k BPE',
    shortLabel: '32k SPM-BPE',
    badge: '32,768 · SentencePiece',
    kind: 'spm-bpe',
    vocab: 32768,
    proseBpt: 4.38,
    codeBpt: 2.48,
    byteFallbackPct: 0.02,
    about:
      'Former Fred Emery (300M) vocabulary — captures domain terms across robotics, agronomy, metallurgy and clinical medicine as whole tokens.',
  },
  {
    id: 'byte-bpe-32k',
    label: 'Unified 32k Byte-BPE',
    shortLabel: '32k Byte-BPE',
    badge: '32,768 · Regex Byte-BPE',
    kind: 'byte-bpe',
    vocab: 32768,
    proseBpt: 4.22,
    codeBpt: 3.54,
    byteFallbackPct: 0.0,
    about:
      'Unified Qwen/GPT-4 regex byte-level BPE trained across AU English, STEM, Code/JSON, and all 4 verticals (Robotics, Agriculture, Mining, Health) with native HuggingFace/GGUF parity.',
  },
  {
    id: 'byte-bpe-49k',
    label: 'Technical 49k Byte-BPE',
    shortLabel: '49k Byte-BPE',
    badge: '49,152 · Regex Byte-BPE',
    kind: 'byte-bpe',
    vocab: 49152,
    proseBpt: 4.54,
    codeBpt: 3.28,
    byteFallbackPct: 0.0,
    about:
      'On-premise 1B default (384 × 128 Tensor-Core aligned) — high compression on technical manuals, codebases and structured tool payloads.',
  },
  {
    id: 'byte-bpe-65k',
    label: 'Frontier 65k Byte-BPE',
    shortLabel: '65k Byte-BPE',
    badge: '65,536 · Regex Byte-BPE',
    kind: 'byte-bpe',
    vocab: 65536,
    proseBpt: 4.66,
    codeBpt: 3.45,
    byteFallbackPct: 0.0,
    about:
      'Cloud >1B default — packs the widest text span into every 8k window and maximises net KB/s throughput on large multi-GPU clusters.',
  },
];

const TOKENISER_PRESET_MAP: Record<TokeniserPresetKey, TokeniserPresetCard> = Object.fromEntries(
  TOKENISER_PRESETS.map((p) => [p.id, p]),
) as Record<TokeniserPresetKey, TokeniserPresetCard>;

const VERTICAL_SAMPLES: Record<VerticalKey, { label: string; text: string }> = {
  robotics: {
    label: 'ROS 2 / MAVLink Telemetry',
    text: '{"cmd":"mavlink.set_attitude","roll_rad":0.042,"pitch_rad":-0.018,"thrust":0.74,"frame":"BODY_NED"}',
  },
  agriculture: {
    label: 'Agronomy & Irrigation Advisory',
    text: 'Soil moisture at 30cm fell to 18.5% VWC; schedule 14mm drip irrigation before evapotranspiration peaks.',
  },
  mining: {
    label: 'Comminution & Flotation Log',
    text: 'SAG mill P80 grind 106um at 14.2 kWh/t; rougher chalcopyrite recovery reached 91.4% at pH 10.5.',
  },
  health: {
    label: 'HL7 FHIR Clinical Observation',
    text: '{"resourceType":"Observation","code":"8480-6","valueQuantity":{"value":118,"unit":"mmHg"},"status":"final"}',
  },
  other: {
    label: 'Structured Tool Call',
    text: 'lookup({"query":"Commonwealth statutory warranty period","jurisdiction":"AU","max_results":3})',
  },
};

interface MemberLicence {
  id: string;
  spdx: string | null;
  name: string;
  short_label: string;
  posture: string;
  commercial_allowed: boolean;
  requires_attribution: boolean;
  share_alike: boolean;
  no_derivatives: boolean;
  nuances: string;
  document_count?: number;
}

interface VerticalPackEligibility {
  id: VerticalKey;
  label: string;
  badge: string;
  about: string;
  eligible_count: number;
  excluded_count: number;
  eligible_documents: number;
  eligible_tokens: number;
}

interface LicenceInfoPayload {
  id: LicenceKey;
  label: string;
  badge: string;
  summary: string;
  detail: string;
  member_count?: number;
  member_licences?: MemberLicence[];
  excluded_licences?: MemberLicence[];
  base_policy?: {
    can_finetune_nothing_up_base: boolean;
    requires_approval: boolean;
    licence: string;
    note: string;
  };
}

interface EligibilityReply {
  error?: string;
  licence?: LicenceInfoPayload;
  vertical_packs?: VerticalPackEligibility[];
  summary?: {
    total_collections: number;
    eligible_collections: number;
    excluded_collections: number;
    eligible_documents: number;
    total_documents: number;
    eligible_tokens: number;
    total_tokens: number;
    eligible_pct: number;
  };
}

interface CurriculumStageDesc {
  stage: number;
  name: string;
  context: number;
  tokens: number;
  share_pct: number;
}

interface TeachingItemQuote {
  vertical: string;
  label: string;
  cached: boolean;
  queued?: boolean;
  job_id?: string | null;
  job_status?: string | null;
  tokens: number;
  hours: number;
  cost_usd: number;
  unit_cost_usd?: number;
  note: string;
}

interface TeachingLegQuote {
  writer_model: string;
  grader_model: string;
  gpu: string;
  items: TeachingItemQuote[];
  cached_count: number;
  queued_count?: number;
  uncached_count: number;
  all_cached_free: boolean;
  hours: number;
  cost_usd: number;
}

interface ComputeTierQuote {
  id: ComputeTierKey;
  label: string;
  badge: string;
  tagline: string;
  selected: boolean;
  gpu: string;
  cards: number;
  hardware_label: string;
  offer_type: string;
  dph_usd: number;
  tok_per_sec: number;
  train_tokens: number;
  train_hours: number;
  train_usd: number;
  teaching_hours: number;
  teaching_usd: number;
  total_hours: number;
  total_usd: number;
  /** What a customer pays (backend pricing.py, 7 December): only on the server's quote, not the instant one. */
  price?: { au: CustomerPrice; elsewhere: CustomerPrice };
}

interface CustomerPrice {
  compute: number;
  margin: number;
  card_fee: number;
  gst: number;
  price: number;
  gst_charged: boolean;
}

interface QuotesPayload {
  mode: 'from_scratch' | 'fine_tune';
  selected_tier: ComputeTierKey;
  selected_quote: ComputeTierQuote;
  teaching_leg: TeachingLegQuote;
  tiers: ComputeTierQuote[];
}

interface CreditsInfo {
  logged_in: boolean;
  username?: string;
  role_label?: string;
  quota_usd?: number;
  spent_usd?: number;
  remaining_usd?: number;
  required_usd: number;
  sufficient?: boolean;
  shortfall_usd?: number;
  buy_credits_url: string;
}

interface QuotaApiReply {
  username?: string | null;
  role?: string;
  role_label?: string;
  quota_usd?: number;
  spent_usd?: number;
  remaining_usd?: number;
}

interface ComposeReply {
  valid?: boolean;
  errors?: string[];
  field?: string;
  spec?: Record<string, unknown>;
  credits?: CreditsInfo;
  sailable?: boolean;
  sailable_reason?: string | null;
  inspection?: { params?: { total?: number }; elapsed_ms?: number };
  describe?: {
    class?: { title?: string };
    base?: { label?: string };
    from_scratch?: boolean;
    verticals?: string[];
    compute_tier?: ComputeTierKey;
    quotes?: QuotesPayload;
    curriculum?: CurriculumStageDesc[] | null;
    sailable?: boolean;
    sailable_reason?: string | null;
  };
}

interface RepairsReply {
  targets: { id: string; label: string; question: string }[];
}

interface JobRow {
  job_id: string;
  position: number;
  text: string;
  lane: string;
  spec_id: string | null;
}

interface JobsReply {
  jobs?: JobRow[];
  queue?: { queued?: number; at_sea?: number };
  error?: string;
}

interface RegisterReply {
  registered?: boolean;
  error?: string;
  run_id?: string;
  tagged_documents?: number;
  shortfall_usd?: number;
  buy_credits_url?: string;
  job?: { job_id?: string; position?: number } | null;
}

interface TeachVerticalReply {
  ok?: boolean;
  error?: string;
  login?: boolean;
  already_cached?: boolean;
  already_queued?: boolean;
  vertical?: string;
  label?: string;
  quote_usd?: number;
  shortfall_usd?: number;
  buy_credits_url?: string;
  job?: { job_id: string; status?: string; max_cost_usd?: number };
  credits?: CreditsInfo;
}

function tokeniserActiveCost(classSlug: string, vocab: number): number {
  const [nonEmbed, width, mtp] = CLASS_HULL_GEOM[classSlug] ?? CLASS_HULL_GEOM['edith-cowan'];
  return nonEmbed + (1 + mtp) * (vocab * width) * 1.15;
}

export function tokeniserSpeedMultiplier(classSlug: string, presetId: TokeniserPresetKey | null | undefined): number {
  const defId = DEFAULT_TOKENISER_BY_CLASS[classSlug] ?? 'spm-bpe-16k';
  const pid = presetId && TOKENISER_PRESET_MAP[presetId] ? presetId : defId;
  if (pid === defId) return 1.0;
  const vDef = TOKENISER_PRESET_MAP[defId].vocab;
  const vSel = TOKENISER_PRESET_MAP[pid].vocab;
  if (vSel === vDef) return 1.0;
  return tokeniserActiveCost(classSlug, vDef) / tokeniserActiveCost(classSlug, vSel);
}

export interface TokeniserPresetMetrics {
  id: TokeniserPresetKey;
  label: string;
  shortLabel: string;
  badge: string;
  kind: 'spm-bpe' | 'byte-bpe';
  vocab: number;
  proseBpt: number;
  codeBpt: number;
  bytesPerToken: number;
  byteFallbackPct: number;
  embedParams: number;
  nonEmbedParams: number;
  totalParams: number;
  embedSharePct: number;
  bf16Mb: number;
  q4Mb: number;
  tokPerSec: number;
  textKbPerSec: number;
  context8kKb: number;
  context8kWords: number;
  trainHours: number;
  trainUsd: number;
}

export interface TokeniserComparisonStats {
  defaultId: TokeniserPresetKey;
  selectedId: TokeniserPresetKey;
  isDefault: boolean;
  codeSharePct: number;
  baseline: TokeniserPresetMetrics;
  selected: TokeniserPresetMetrics;
  delta: {
    vocabDiff: number;
    bytesPerTokenDiff: number;
    bytesPerTokenPct: number;
    paramsDiff: number;
    paramsPct: number;
    embedShareDiffPp: number;
    q4MbDiff: number;
    tokPerSecPct: number;
    textKbPerSecPct: number;
    context8kKbDiff: number;
    context8kWordsDiff: number;
    equivCorpusTokensPct: number;
    decodeWordsSpeedPct: number;
    trainHoursDiff: number;
    trainUsdDiff: number;
  };
}

export function computeTokeniserStats(
  classSlug: string,
  scratch: boolean,
  baseId: string,
  verticals: VerticalKey[],
  selectedTier: ComputeTierKey,
  presetId: TokeniserPresetKey | null,
  defaultPresetOverride?: TokeniserPresetKey | null,
): TokeniserComparisonStats {
  const defId =
    defaultPresetOverride && TOKENISER_PRESET_MAP[defaultPresetOverride]
      ? defaultPresetOverride
      : (DEFAULT_TOKENISER_BY_CLASS[classSlug] ?? 'spm-bpe-16k');
  const selId = presetId && TOKENISER_PRESET_MAP[presetId] ? presetId : defId;
  const codeShare =
    verticals.length > 0
      ? verticals.reduce((acc, v) => acc + (VERTICAL_CODE_SHARE[v] ?? 0.22), 0) / verticals.length
      : 0.22;

  const [ftBaseTokens, scTokens] = CLASS_TOKENS[classSlug] ?? CLASS_TOKENS['edith-cowan'];
  const isRlvrSprint = !scratch && classSlug === 'edith-cowan' && baseId.toLowerCase().includes('rlvr');
  const trainTokens = scratch ? scTokens : isRlvrSprint ? 250_000_000 : ftBaseTokens;
  const modeKey = scratch ? 'sc' : 'ft';
  const setupHrs = scratch ? 0.6 : 0.25;
  const prof = TIER_PROFILES[`${classSlug}:${modeKey}:${selectedTier}`] ?? TIER_PROFILES[`edith-cowan:${modeKey}:${selectedTier}`];
  const [, , , dph, baseTokPerSec] = prof;
  const [nonEmbed, width] = CLASS_HULL_GEOM[classSlug] ?? CLASS_HULL_GEOM['edith-cowan'];

  const buildOne = (pid: TokeniserPresetKey): TokeniserPresetMetrics => {
    const p = TOKENISER_PRESET_MAP[pid];
    const embedParams = p.vocab * width;
    const totalParams = nonEmbed + embedParams;
    const embedSharePct = Math.round((100 * embedParams) / Math.max(1, totalParams) * 10) / 10;
    const bytesPerToken = Math.round(((1 - codeShare) * p.proseBpt + codeShare * p.codeBpt) * 100) / 100;
    const mult = tokeniserSpeedMultiplier(classSlug, pid);
    const tokPerSec = Math.max(1, Math.round(baseTokPerSec * mult));
    const textKbPerSec = Math.round(((tokPerSec * bytesPerToken) / 1000) * 10) / 10;
    const context8kKb = Math.round(((8192 * bytesPerToken) / 1024) * 10) / 10;
    const context8kWords = Math.round((8192 * bytesPerToken) / 5.5 / 50) * 50;
    const bf16Mb = Math.round(((totalParams * 2) / (1024 * 1024)) * 10) / 10;
    const q4Mb = Math.round(((totalParams * 0.5625) / (1024 * 1024)) * 10) / 10;
    const trainHrs = trainTokens / tokPerSec / 3600 + setupHrs;
    const trainUsd = Math.round(trainHrs * dph * 100) / 100;
    return {
      id: pid,
      label: p.label,
      shortLabel: p.shortLabel,
      badge: p.badge,
      kind: p.kind,
      vocab: p.vocab,
      proseBpt: p.proseBpt,
      codeBpt: p.codeBpt,
      bytesPerToken,
      byteFallbackPct: p.byteFallbackPct,
      embedParams,
      nonEmbedParams: nonEmbed,
      totalParams,
      embedSharePct,
      bf16Mb,
      q4Mb,
      tokPerSec,
      textKbPerSec,
      context8kKb,
      context8kWords,
      trainHours: Math.round(trainHrs * 10) / 10,
      trainUsd,
    };
  };

  const baseline = buildOne(defId);
  const selected = buildOne(selId);
  const paramsDiff = selected.totalParams - baseline.totalParams;
  const decodeMult =
    (baseline.totalParams / Math.max(1, selected.totalParams)) *
    (selected.bytesPerToken / Math.max(0.1, baseline.bytesPerToken));

  return {
    defaultId: defId,
    selectedId: selId,
    isDefault: selId === defId,
    codeSharePct: Math.round(codeShare * 100),
    baseline,
    selected,
    delta: {
      vocabDiff: selected.vocab - baseline.vocab,
      bytesPerTokenDiff: Math.round((selected.bytesPerToken - baseline.bytesPerToken) * 100) / 100,
      bytesPerTokenPct:
        Math.round(((selected.bytesPerToken - baseline.bytesPerToken) / baseline.bytesPerToken) * 1000) / 10,
      paramsDiff,
      paramsPct: Math.round((paramsDiff / Math.max(1, baseline.totalParams)) * 1000) / 10,
      embedShareDiffPp: Math.round((selected.embedSharePct - baseline.embedSharePct) * 10) / 10,
      q4MbDiff: Math.round((selected.q4Mb - baseline.q4Mb) * 10) / 10,
      tokPerSecPct:
        Math.round(((selected.tokPerSec - baseline.tokPerSec) / Math.max(1, baseline.tokPerSec)) * 1000) / 10,
      textKbPerSecPct:
        Math.round(((selected.textKbPerSec - baseline.textKbPerSec) / Math.max(0.1, baseline.textKbPerSec)) * 1000) /
        10,
      context8kKbDiff: Math.round((selected.context8kKb - baseline.context8kKb) * 10) / 10,
      context8kWordsDiff: selected.context8kWords - baseline.context8kWords,
      equivCorpusTokensPct:
        Math.round((baseline.bytesPerToken / Math.max(0.1, selected.bytesPerToken) - 1) * 1000) / 10,
      decodeWordsSpeedPct: Math.round((decodeMult - 1) * 1000) / 10,
      trainHoursDiff: Math.round((selected.trainHours - baseline.trainHours) * 10) / 10,
      trainUsdDiff: Math.round((selected.trainUsd - baseline.trainUsd) * 100) / 100,
    },
  };
}

/** Deterministic illustration of how a tokeniser cuts a vertical snippet into pieces at its target density. */
function segmentSampleForPreset(text: string, preset: TokeniserPresetCard): string[] {
  const atoms: string[] =
    preset.kind === 'byte-bpe'
      ? (text.match(/\s?[A-Za-z]+|\d|[^\sA-Za-z\d]|\s+/g) ?? [text])
      : (text.match(/\s?[A-Za-z]+|\d|[^\sA-Za-z\d]+|\s+/g) ?? [text]);

  const isCodeLike = /[{}":[\]_]/.test(text);
  const targetBpt = isCodeLike ? preset.codeBpt : preset.proseBpt;
  const byteLen = new TextEncoder().encode(text).length;
  const targetCount = Math.max(4, Math.round(byteLen / Math.max(1, targetBpt)));

  const pieces: string[] = [];
  for (const atom of atoms) {
    if (/^\s?[A-Za-z]+$/.test(atom) && atom.length > Math.max(3, Math.round(preset.proseBpt * 1.45))) {
      const step = Math.max(2, Math.round(preset.proseBpt * 1.05));
      for (let i = 0; i < atom.length; i += step) {
        pieces.push(atom.slice(i, i + step));
      }
    } else if (preset.kind === 'spm-bpe' && atom.length > 1 && /^[^\sA-Za-z\d]+$/.test(atom)) {
      for (const ch of atom) pieces.push(ch);
    } else {
      pieces.push(atom);
    }
  }

  // Merge adjacent short pieces for high-vocab Byte-BPE or split longer pieces for 4k/8k so piece count tracks B/tok.
  while (pieces.length > targetCount && pieces.length > 4) {
    let bestIdx = -1;
    let bestLen = Infinity;
    for (let i = 0; i < pieces.length - 1; i++) {
      if (/^\d$/.test(pieces[i]) || /^\d$/.test(pieces[i + 1])) continue;
      const combined = pieces[i].length + pieces[i + 1].length;
      if (combined < bestLen) {
        bestLen = combined;
        bestIdx = i;
      }
    }
    if (bestIdx < 0 || bestLen > 12) break;
    pieces.splice(bestIdx, 2, pieces[bestIdx] + pieces[bestIdx + 1]);
  }
  while (pieces.length < targetCount) {
    let longestIdx = -1;
    let longestLen = 2;
    for (let i = 0; i < pieces.length; i++) {
      if (pieces[i].length > longestLen) {
        longestLen = pieces[i].length;
        longestIdx = i;
      }
    }
    if (longestIdx < 0) break;
    const mid = Math.ceil(pieces[longestIdx].length / 2);
    const w = pieces[longestIdx];
    pieces.splice(longestIdx, 1, w.slice(0, mid), w.slice(mid));
  }
  return pieces;
}

function computeInstantQuotes(
  classSlug: string,
  scratch: boolean,
  baseId: string,
  verticals: VerticalKey[],
  otherNote: string,
  selectedTier: ComputeTierKey,
  serverTeachingMap: Record<string, Partial<TeachingItemQuote>>,
  tokeniserPreset?: TokeniserPresetKey | null,
): QuotesPayload {
  const [ftBaseTokens, scTokens] = CLASS_TOKENS[classSlug] ?? CLASS_TOKENS['edith-cowan'];
  const isRlvrSprint = !scratch && classSlug === 'edith-cowan' && baseId.toLowerCase().includes('rlvr');
  const trainTokens = scratch ? scTokens : isRlvrSprint ? 250_000_000 : ftBaseTokens;
  const [tokPerVert, hrsPerVert] = TEACH_BY_CLASS[classSlug] ?? TEACH_BY_CLASS['edith-cowan'];
  const unitTeachUsd = Math.round(hrsPerVert * TEACH_H100_DPH * 100) / 100;

  const items: TeachingItemQuote[] = [];
  let teachHours = 0;
  let teachUsd = 0;
  let cachedCount = 0;
  let queuedCount = 0;
  let uncachedCount = 0;

  for (const v of verticals) {
    if (v === 'other') {
      const custom = otherNote.trim();
      if (!custom) {
        cachedCount += 1;
        items.push({
          vertical: 'other',
          label: 'General Core',
          cached: true,
          queued: false,
          tokens: 0,
          hours: 0,
          cost_usd: 0,
          unit_cost_usd: 0,
          note: 'Core taught lessons already in Library — included free',
        });
        continue;
      }
      const srv = serverTeachingMap['other'];
      if (srv?.queued) {
        queuedCount += 1;
        items.push({
          vertical: 'other',
          label: `Custom (${custom.slice(0, 36)})`,
          cached: false,
          queued: true,
          job_id: srv.job_id ?? null,
          job_status: srv.job_status ?? 'queued',
          tokens: tokPerVert,
          hours: hrsPerVert,
          cost_usd: 0,
          unit_cost_usd: unitTeachUsd,
          note: srv.note ?? `Teaching leg queued (Job ${(srv.job_id ?? '').slice(0, 8)})`,
        });
      } else {
        uncachedCount += 1;
        teachHours += hrsPerVert;
        teachUsd += unitTeachUsd;
        items.push({
          vertical: 'other',
          label: `Custom (${custom.slice(0, 36)})`,
          cached: false,
          queued: false,
          tokens: tokPerVert,
          hours: hrsPerVert,
          cost_usd: unitTeachUsd,
          unit_cost_usd: unitTeachUsd,
          note: 'Bespoke domain synthesis (Inkling 2 Mini + Olmo 3.1 32B on 1× H100)',
        });
      }
      continue;
    }

    const label = VERTICAL_CARDS.find((c) => c.id === v)?.label ?? v;
    const srv = serverTeachingMap[v];
    if (srv?.cached) {
      cachedCount += 1;
      items.push({
        vertical: v,
        label,
        cached: true,
        queued: false,
        tokens: srv.tokens ?? tokPerVert,
        hours: 0,
        cost_usd: 0,
        unit_cost_usd: unitTeachUsd,
        note: srv.note ?? 'Already taught & sharded in Library — free',
      });
    } else if (srv?.queued) {
      queuedCount += 1;
      items.push({
        vertical: v,
        label,
        cached: false,
        queued: true,
        job_id: srv.job_id ?? null,
        job_status: srv.job_status ?? 'queued',
        tokens: tokPerVert,
        hours: hrsPerVert,
        cost_usd: 0,
        unit_cost_usd: unitTeachUsd,
        note: srv.note ?? `Teaching leg ${srv.job_status ?? 'queued'} (Job ${(srv.job_id ?? '').slice(0, 8)}) — funded`,
      });
    } else {
      uncachedCount += 1;
      teachHours += hrsPerVert;
      teachUsd += unitTeachUsd;
      items.push({
        vertical: v,
        label,
        cached: false,
        queued: false,
        tokens: tokPerVert,
        hours: hrsPerVert,
        cost_usd: unitTeachUsd,
        unit_cost_usd: unitTeachUsd,
        note: 'Not yet taught — click Train to run 1× H100 synthesis (free for everyone after first run)',
      });
    }
  }

  const modeKey = scratch ? 'sc' : 'ft';
  const setupHrs = scratch ? 0.6 : 0.25;
  const tokMult = tokeniserSpeedMultiplier(classSlug, tokeniserPreset);
  const tiers: ComputeTierQuote[] = (['economy', 'balanced', 'fast'] as const).map((tId) => {
    const prof = TIER_PROFILES[`${classSlug}:${modeKey}:${tId}`] ?? TIER_PROFILES[`edith-cowan:${modeKey}:${tId}`];
    const [gpu, cards, offerType, dph, baseTokPerSec] = prof;
    const tokPerSec = Math.max(1, Math.round(baseTokPerSec * tokMult));
    const trainHrs = trainTokens / tokPerSec / 3600 + setupHrs;
    const trainUsd = Math.round(trainHrs * dph * 100) / 100;
    const roundedTeachUsd = Math.round(teachUsd * 100) / 100;
    const totalHrs = Math.round((teachHours + trainHrs) * 10) / 10;
    const totalUsd = Math.round((roundedTeachUsd + trainUsd) * 100) / 100;
    return {
      ...TIER_META[tId],
      selected: tId === selectedTier,
      gpu,
      cards,
      hardware_label: cards > 1 ? `${cards}× ${gpu}` : `1× ${gpu}`,
      offer_type: offerType,
      dph_usd: dph,
      tok_per_sec: tokPerSec,
      train_tokens: trainTokens,
      train_hours: Math.round(trainHrs * 10) / 10,
      train_usd: trainUsd,
      teaching_hours: Math.round(teachHours * 10) / 10,
      teaching_usd: roundedTeachUsd,
      total_hours: totalHrs,
      total_usd: totalUsd,
    };
  });

  const selectedQuote = tiers.find((t) => t.id === selectedTier) ?? tiers[1];
  return {
    mode: scratch ? 'from_scratch' : 'fine_tune',
    selected_tier: selectedTier,
    selected_quote: selectedQuote,
    teaching_leg: {
      writer_model: 'Inkling 2 Mini (Apache-2.0)',
      grader_model: 'Olmo 3.1 32B Instruct (Apache-2.0)',
      gpu: '1× H100 SXM',
      items,
      cached_count: cachedCount,
      queued_count: queuedCount,
      uncached_count: uncachedCount,
      all_cached_free: uncachedCount === 0,
      hours: Math.round(teachHours * 10) / 10,
      cost_usd: Math.round(teachUsd * 100) / 100,
    },
    tiers,
  };
}

function formatWeightCount(total: number | undefined): string {
  if (!total || total <= 0) return '—';
  if (total >= 950_000_000) return `${(total / 1e9).toFixed(2)}B`;
  return `${(total / 1e6).toFixed(1)}M`;
}

function formatTokenCount(tokens: number | undefined): string {
  if (!tokens || tokens <= 0) return '0';
  if (tokens >= 1_000_000_000_000) return `${(tokens / 1e12).toFixed(1)}T`;
  if (tokens >= 1_000_000_000) return `${(tokens / 1e9).toFixed(1)}B`;
  if (tokens >= 1_000_000) return `${(tokens / 1e6).toFixed(0)}M`;
  return tokens.toLocaleString();
}

function formatUsd(amount: number | undefined): string {
  if (amount === undefined || Number.isNaN(amount)) return '—';
  if (amount >= 1000) return `$${amount.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 0 })}`;
  return `$${amount.toFixed(2)}`;
}

function formatDuration(hours: number | undefined): string {
  if (hours === undefined || hours <= 0) return '0h';
  if (hours < 1.0) return `~${Math.max(10, Math.round(hours * 60))} min`;
  if (hours >= 48) return `~${(hours / 24).toFixed(1)} days`;
  return `~${hours.toFixed(1)} hrs`;
}

function formatSignedPct(pct: number, suffix = ''): string {
  if (Math.abs(pct) < 0.05) return `0.0%${suffix}`;
  return `${pct > 0 ? '+' : '−'}${Math.abs(pct).toFixed(1)}%${suffix}`;
}

function formatSignedWeights(diff: number): string {
  if (diff === 0) return '0 weights';
  const sign = diff > 0 ? '+' : '−';
  const abs = Math.abs(diff);
  if (abs >= 950_000_000) return `${sign}${(abs / 1e9).toFixed(2)}B`;
  return `${sign}${(abs / 1e6).toFixed(1)}M`;
}

function postureBadge(lic: MemberLicence): string {
  if (!lic.commercial_allowed) return lic.no_derivatives ? 'Non-commercial · ND' : 'Non-commercial';
  if (lic.share_alike) return 'Commercial · ShareAlike';
  if (lic.requires_attribution) return 'Commercial · Attribution';
  return 'Unrestricted';
}

export interface BeginnerBenchProps {
  mode?: BenchMode;
  scratchOnly?: boolean;
}

export default function BeginnerBench({ mode = 'beginner', scratchOnly = false }: BeginnerBenchProps = {}) {
  const isIntermediate = mode === 'intermediate' || scratchOnly;
  const { classes: allClasses, available, reason } = useShipClasses();
  const [modelClass, setModelClass] = useState<ModelClassKey>('edge');
  const [licence, setLicence] = useState<LicenceKey>('commercial');
  const [verticals, setVerticals] = useState<VerticalKey[]>(['robotics']);
  const [otherVerticalNote, setOtherVerticalNote] = useState('');
  const [selectedUserPacks, setSelectedUserPacks] = useState<string[]>([]);
  const [availableUserPacks, setAvailableUserPacks] = useState<ContentPipelineRecord[]>([]);
  const [pipelineTemplates, setPipelineTemplates] = useState<PipelineTemplate[]>([]);
  const [pipelinesNeedLogin, setPipelinesNeedLogin] = useState(false);
  const [showQuickPipeline, setShowQuickPipeline] = useState(false);
  const [quickTemplateId, setQuickTemplateId] = useState('us-healthcare');
  const [quickPackName, setQuickPackName] = useState('US Healthcare & Clinical Pack');
  const [quickUploadFile, setQuickUploadFile] = useState<File | null>(null);
  const [quickBusy, setQuickBusy] = useState(false);
  const [quickNotice, setQuickNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [computeTier, setComputeTier] = useState<ComputeTierKey>('balanced');
  const [tokeniserChoice, setTokeniserChoice] = useState<TokeniserPresetKey | null>(null);
  const [tokeniserAutoScratchNote, setTokeniserAutoScratchNote] = useState(false);
  const [showLicences, setShowLicences] = useState(false);
  const [fromScratch, setFromScratch] = useState(scratchOnly);
  const [selectedBaseId, setSelectedBaseId] = useState<string>('');
  const [name, setName] = useState('');
  const [repair, setRepair] = useState<string>('');
  const [eligibility, setEligibility] = useState<EligibilityReply | null>(null);
  const [loadingEligibility, setLoadingEligibility] = useState(false);
  const [compose, setCompose] = useState<ComposeReply | null>(null);
  const [composing, setComposing] = useState(false);
  const [liveQuota, setLiveQuota] = useState<QuotaApiReply | null>(null);
  const [localTeachState, setLocalTeachState] = useState<Record<string, Partial<TeachingItemQuote>>>({});
  const [trainingVertical, setTrainingVertical] = useState<string | null>(null);
  const [teachNotice, setTeachNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [sailing, setSailing] = useState(false);
  const [sailed, setSailed] = useState<RegisterReply | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [jobs, setJobs] = useState<JobRow[] | null>(null);
  const [queued, setQueued] = useState<{ queued?: number; at_sea?: number } | null>(null);

  const repairs = useApi<RepairsReply>('/api/factory/repairs', 0);

  const loadQuota = useCallback(async () => {
    try {
      const res = await fetch('/api/settings/training_quota');
      if (!res.ok) return;
      const data = (await res.json()) as QuotaApiReply;
      if (data && data.username) setLiveQuota(data);
    } catch {
      // visitor / offline
    }
  }, []);

  const loadJobs = useCallback(async () => {
    try {
      const res = await fetch('/api/factory/jobs');
      if (!res.ok) {
        setJobs(null);
        return;
      }
      const data = (await res.json()) as JobsReply;
      setJobs(data.jobs ?? []);
      setQueued(data.queue ?? null);
    } catch {
      setJobs(null);
    }
  }, []);

  const loadPipelines = useCallback(async () => {
    try {
      const [catRes, listRes] = await Promise.all([
        fetch('/api/factory/pipelines/catalogue'),
        fetch('/api/factory/pipelines'),
      ]);
      let sharedList: ContentPipelineRecord[] = [];
      if (catRes.ok) {
        const cat = (await catRes.json()) as {
          templates?: PipelineTemplate[];
          shared_packs?: ContentPipelineRecord[];
        };
        setPipelineTemplates(cat.templates ?? []);
        sharedList = cat.shared_packs ?? [];
      }
      if (listRes.ok) {
        const lp = (await listRes.json()) as {
          mine?: ContentPipelineRecord[];
          shared?: ContentPipelineRecord[];
          login?: boolean;
        };
        setPipelinesNeedLogin(Boolean(lp.login));
        const byId = new Map<string, ContentPipelineRecord>();
        for (const p of lp.mine ?? []) byId.set(p.pipeline_id, p);
        for (const p of lp.shared ?? sharedList) {
          if (!byId.has(p.pipeline_id)) byId.set(p.pipeline_id, p);
        }
        setAvailableUserPacks(Array.from(byId.values()));
      } else {
        setPipelinesNeedLogin(true);
        setAvailableUserPacks(sharedList);
      }
    } catch {
      // visitor / offline
    }
  }, []);

  useEffect(() => {
    void loadQuota();
    void loadJobs();
    void loadPipelines();
  }, [loadQuota, loadJobs, loadPipelines]);

  // Poll while an inline-created user pipeline is actively running (`fetching` / `sharding` / `pushing_hf`).
  const hasRunningUserPack = useMemo(
    () => availableUserPacks.some((p) => p.status === 'running'),
    [availableUserPacks],
  );
  useEffect(() => {
    if (!hasRunningUserPack) return;
    const t = window.setInterval(() => {
      void loadPipelines();
    }, 2500);
    return () => window.clearInterval(t);
  }, [hasRunningUserPack, loadPipelines]);

  const cancelJob = useCallback(
    async (jobId: string) => {
      await fetch('/api/factory/jobs/cancel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job_id: jobId }),
      });
      void loadJobs();
    },
    [loadJobs],
  );

  // Support deep links: `?class=edge|robotics|mobile|on-premise|cloud&licence=commercial|research&verticals=robotics,mining&tier=economy|balanced|fast&from=scratch`
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const clsParam = q.get('class');
    if (clsParam === 'robotics' || clsParam === 'edge') {
      setModelClass('edge');
    } else if (clsParam === 'mobile' || clsParam === 'on-premise' || clsParam === 'cloud') {
      setModelClass(clsParam);
      if (clsParam === 'on-premise' || clsParam === 'cloud') setFromScratch(true);
    }
    const licParam = q.get('licence');
    if (licParam === 'commercial' || licParam === 'research') {
      setLicence(licParam);
    }
    const vertParam = q.get('verticals');
    if (vertParam) {
      const valid = vertParam
        .split(',')
        .map((s) => s.trim().toLowerCase())
        .filter((s): s is VerticalKey =>
          s === 'robotics' || s === 'agriculture' || s === 'mining' || s === 'health' || s === 'other',
        );
      if (valid.length > 0) setVerticals(valid);
    }
    const tierParam = q.get('tier');
    if (tierParam === 'economy' || tierParam === 'balanced' || tierParam === 'fast') {
      setComputeTier(tierParam);
    }
    if (q.get('from') === 'scratch') {
      setFromScratch(true);
    }
    const packParam = q.get('pack');
    if (packParam) {
      const ids = packParam
        .split(',')
        .map((x) => x.trim())
        .filter(Boolean);
      if (ids.length > 0) setSelectedUserPacks(ids);
    }
    if (isIntermediate) {
      const tokParam = q.get('tokeniser')?.trim().toLowerCase() as TokeniserPresetKey | undefined;
      if (tokParam && TOKENISER_PRESET_MAP[tokParam]) {
        setTokeniserChoice(tokParam);
        setFromScratch(true);
      }
    }
  }, [isIntermediate]);

  const toggleVertical = useCallback((v: VerticalKey) => {
    setVerticals((prev) => (prev.includes(v) ? prev.filter((item) => item !== v) : [...prev, v]));
  }, []);

  const toggleUserPack = useCallback((pid: string) => {
    setSelectedUserPacks((prev) => (prev.includes(pid) ? prev.filter((x) => x !== pid) : [...prev, pid]));
  }, []);

  const quickCreateAndPushPack = useCallback(async () => {
    setQuickBusy(true);
    setQuickNotice(null);
    try {
      const tpl = pipelineTemplates.find((t) => t.id === quickTemplateId);
      const saveRes = await fetch('/api/factory/pipelines/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          template_id: quickTemplateId !== 'custom-domain' ? quickTemplateId : undefined,
          name: quickPackName.trim() || (tpl?.name ?? 'Custom Domain Pack'),
          licence_id: licence === 'commercial' ? 'cc-by-4.0' : 'cc-by-nc-4.0',
          target_sizes: isIntermediate ? ['70m', '32k-byte-bpe'] : ['70m'],
        }),
      });
      if (saveRes.status === 401) {
        window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
        return;
      }
      const saved = (await saveRes.json()) as { ok?: boolean; error?: string; login?: boolean; pipeline?: ContentPipelineRecord };
      if (!saved.ok || !saved.pipeline) {
        if (saved.login) {
          window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
          return;
        }
        setQuickNotice({ ok: false, text: saved.error ?? 'Could not create pipeline' });
        return;
      }
      const pid = saved.pipeline.pipeline_id;
      if (quickUploadFile) {
        const content = await quickUploadFile.text();
        const upRes = await fetch('/api/factory/pipelines/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            pipeline_id: pid,
            filename: quickUploadFile.name,
            content,
            rights: 'own',
          }),
        });
        const upData = (await upRes.json()) as { ok?: boolean; error?: string };
        if (!upData.ok) {
          setQuickNotice({ ok: false, text: upData.error ?? 'Could not attach uploaded file' });
          return;
        }
      }
      const runRes = await fetch('/api/factory/pipelines/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pipeline_id: pid }),
      });
      const runData = (await runRes.json()) as { ok?: boolean; error?: string; pipeline?: ContentPipelineRecord };
      if (!runData.ok) {
        setQuickNotice({ ok: false, text: runData.error ?? 'Pipeline launch failed' });
        return;
      }
      setQuickUploadFile(null);
      setSelectedUserPacks((prev) => (prev.includes(pid) ? prev : [...prev, pid]));
      setQuickNotice({
        ok: true,
        text: `Launched "${saved.pipeline.name}" — fetching, decontaminating, tokenising, and pushing chunks into HF shards…`,
      });
      await loadPipelines();
    } catch (err: unknown) {
      setQuickNotice({ ok: false, text: String(err) });
    } finally {
      setQuickBusy(false);
    }
  }, [isIntermediate, licence, loadPipelines, pipelineTemplates, quickPackName, quickTemplateId, quickUploadFile]);

  const currentClassCard = useMemo(
    () => MODEL_CLASS_CARDS.find((c) => c.id === modelClass) ?? MODEL_CLASS_CARDS[0],
    [modelClass],
  );

  const matchedShipClass: ShipClassView | undefined = useMemo(
    () => allClasses.find((c) => c.slug === currentClassCard.shipClassSlug || c.id === currentClassCard.shipClassSlug),
    [allClasses, currentClassCard.shipClassSlug],
  );

  const registryBacked = matchedShipClass?.source === 'registry';
  const allClassBases = matchedShipClass?.bases ?? [];
  const bases = useMemo(
    () =>
      allClassBases.filter((b) => {
        if (b.status === 'retired') return false;
        if (licence === 'commercial') return b.licence_track === 'commercial';
        return true;
      }),
    [allClassBases, licence],
  );
  const hasNothingUpBase = bases.length > 0;
  const recommendedBaseId = useMemo(() => {
    if (!matchedShipClass) return '';
    return recommendedBase({ ...matchedShipClass, bases }, licence)?.id ?? bases[0]?.id ?? '';
  }, [bases, licence, matchedShipClass]);
  const activeBaseId = bases.some((b) => b.id === selectedBaseId) ? selectedBaseId : recommendedBaseId;
  const activeBase = bases.find((b) => b.id === activeBaseId) ?? null;

  const classDefaultTokeniserId = DEFAULT_TOKENISER_BY_CLASS[currentClassCard.shipClassSlug] ?? 'spm-bpe-16k';
  const baseNativeTokeniserId: TokeniserPresetKey | null =
    registryBacked &&
    !fromScratch &&
    activeBase?.tokeniser_preset &&
    TOKENISER_PRESET_MAP[activeBase.tokeniser_preset as TokeniserPresetKey]
      ? (activeBase.tokeniser_preset as TokeniserPresetKey)
      : null;
  const defaultTokeniserId: TokeniserPresetKey = baseNativeTokeniserId ?? classDefaultTokeniserId;
  const activeTokeniserId: TokeniserPresetKey = isIntermediate
    ? (tokeniserChoice ?? defaultTokeniserId)
    : defaultTokeniserId;
  const hasCustomTokeniser = isIntermediate && activeTokeniserId !== defaultTokeniserId;

  const effectiveFromScratch = !hasNothingUpBase || fromScratch || hasCustomTokeniser;

  const selectTokeniser = useCallback(
    (presetId: TokeniserPresetKey) => {
      if (presetId === defaultTokeniserId) {
        setTokeniserChoice(null);
        setTokeniserAutoScratchNote(false);
        return;
      }
      setTokeniserChoice(presetId);
      if (!fromScratch && hasNothingUpBase) {
        setFromScratch(true);
        setTokeniserAutoScratchNote(true);
      }
    },
    [defaultTokeniserId, fromScratch, hasNothingUpBase],
  );

  // Fetch Postgres licence-group & vertical pack eligibility whenever `(modelClass, licence, verticals)` changes.
  const verticalsParam = verticals.join(',');
  useEffect(() => {
    let live = true;
    setLoadingEligibility(true);
    const params = new URLSearchParams({ model_class: modelClass, licence });
    if (verticalsParam) params.set('verticals', verticalsParam);
    fetch(`/api/factory/library-eligibility?${params.toString()}`)
      .then((r) => r.json() as Promise<EligibilityReply>)
      .then((data) => {
        if (live) setEligibility(data);
      })
      .catch((err: unknown) => {
        if (live) setEligibility({ error: String(err) });
      })
      .finally(() => {
        if (live) setLoadingEligibility(false);
      });
    return () => {
      live = false;
    };
  }, [modelClass, licence, verticalsParam]);

  const shardedSelectedUserPacks = useMemo(
    () =>
      selectedUserPacks.filter((pid) => {
        const found = availableUserPacks.find((p) => p.pipeline_id === pid);
        if (!found) return true; // allow deep-linked pack ID before list resolves
        if (found.status !== 'sharded') return false;
        if (licence === 'commercial' && !found.commercial_allowed) return false;
        return true;
      }),
    [availableUserPacks, licence, selectedUserPacks],
  );

  const choices = useMemo(
    () => ({
      model_class: modelClass,
      licence,
      verticals,
      compute_tier: computeTier,
      ...(verticals.includes('other') && otherVerticalNote.trim()
        ? { other_vertical: otherVerticalNote.trim() }
        : {}),
      ...(shardedSelectedUserPacks.length > 0 ? { user_packs: shardedSelectedUserPacks } : {}),
      ...(matchedShipClass ? { class_id: matchedShipClass.id } : {}),
      ...(effectiveFromScratch ? { from_scratch: true } : {}),
      ...(!effectiveFromScratch && registryBacked && activeBaseId ? { base_id: activeBaseId } : {}),
      ...(isIntermediate ? { tokeniser: activeTokeniserId } : {}),
      name: name.trim() || 'untitled',
      tools: ['lookup'],
      ...(!effectiveFromScratch && repair ? { repair: { target: repair } } : {}),
    }),
    [
      modelClass,
      licence,
      verticals,
      computeTier,
      otherVerticalNote,
      shardedSelectedUserPacks,
      matchedShipClass,
      effectiveFromScratch,
      registryBacked,
      activeBaseId,
      isIntermediate,
      activeTokeniserId,
      name,
      repair,
    ],
  );

  // Debounced server-side composition, inspection & credit balance sync.
  useEffect(() => {
    let live = true;
    const timer = window.setTimeout(() => {
      setComposing(true);
      fetch('/api/factory/compose', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...choices, mode }),
      })
        .then(async (r) => {
          const txt = await r.text();
          if (!r.ok || !txt) {
            return { valid: false, errors: ['Live preflight API is offline — showing instant local compute quotes.'] } as ComposeReply;
          }
          try {
            return JSON.parse(txt) as ComposeReply;
          } catch {
            return { valid: false, errors: [`Preflight API returned HTTP ${r.status} (non-JSON).`] } as ComposeReply;
          }
        })
        .then((data) => {
          if (live) setCompose(data);
        })
        .catch(() => {
          if (live) setCompose({ valid: false, errors: ['Live preflight API unreachable — using local quote estimates.'] });
        })
        .finally(() => {
          if (live) setComposing(false);
        });
    }, 150);
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [choices]);

  // Merge server-side cached/queued teaching leg status onto our instant 0ms client-side quote engine.
  const mergedTeachingMap = useMemo(() => {
    const out: Record<string, Partial<TeachingItemQuote>> = {};
    for (const item of compose?.describe?.quotes?.teaching_leg?.items ?? []) {
      out[item.vertical] = item;
    }
    for (const [k, v] of Object.entries(localTeachState)) {
      out[k] = { ...out[k], ...v };
    }
    return out;
  }, [compose?.describe?.quotes?.teaching_leg?.items, localTeachState]);

  const tokeniserStats = useMemo(
    () =>
      computeTokeniserStats(
        currentClassCard.shipClassSlug,
        effectiveFromScratch,
        effectiveFromScratch ? '' : activeBaseId,
        verticals,
        computeTier,
        isIntermediate ? activeTokeniserId : null,
        effectiveFromScratch ? null : baseNativeTokeniserId,
      ),
    [
      currentClassCard.shipClassSlug,
      effectiveFromScratch,
      activeBaseId,
      verticals,
      computeTier,
      isIntermediate,
      activeTokeniserId,
      baseNativeTokeniserId,
    ],
  );

  const quotes = useMemo(
    () =>
      computeInstantQuotes(
        currentClassCard.shipClassSlug,
        effectiveFromScratch,
        effectiveFromScratch ? '' : activeBaseId,
        verticals,
        otherVerticalNote,
        computeTier,
        mergedTeachingMap,
        isIntermediate ? activeTokeniserId : null,
      ),
    [
      currentClassCard.shipClassSlug,
      effectiveFromScratch,
      activeBaseId,
      verticals,
      otherVerticalNote,
      computeTier,
      mergedTeachingMap,
      isIntermediate,
      activeTokeniserId,
    ],
  );

  const selectedQuote = quotes.selected_quote;
  // the customer's price comes from the server's quote for the same tier (pricing.py is the one copy of the rule)
  const customerPrice = compose?.describe?.quotes?.tiers?.find((t) => t.id === selectedQuote.id)?.price;
  const teachingLeg = quotes.teaching_leg;

  // Resolve live account credits immediately from `/api/settings/training_quota` OR `compose.credits`.
  const credits: CreditsInfo = useMemo(() => {
    const reqUsd = selectedQuote.total_usd;
    if (compose?.credits?.logged_in) {
      const rem = compose.credits.remaining_usd ?? 0;
      const quotaCap = compose.credits.quota_usd ?? 0;
      const sufficient = quotaCap <= 0 || rem >= reqUsd;
      return {
        ...compose.credits,
        required_usd: reqUsd,
        sufficient,
        shortfall_usd: sufficient ? 0 : Math.round((reqUsd - rem) * 100) / 100,
      };
    }
    if (liveQuota?.username) {
      const rem = Number(liveQuota.remaining_usd ?? 0);
      const quotaCap = Number(liveQuota.quota_usd ?? 0);
      const sufficient = quotaCap <= 0 || rem >= reqUsd;
      return {
        logged_in: true,
        username: liveQuota.username,
        role_label: liveQuota.role_label ?? 'Founder',
        quota_usd: quotaCap,
        spent_usd: Number(liveQuota.spent_usd ?? 0),
        remaining_usd: Math.round(rem * 100) / 100,
        required_usd: reqUsd,
        sufficient,
        shortfall_usd: sufficient ? 0 : Math.round((reqUsd - rem) * 100) / 100,
        buy_credits_url: '/settings/billing',
      };
    }
    return {
      logged_in: false,
      required_usd: reqUsd,
      buy_credits_url: '/settings/billing',
    };
  }, [compose?.credits, liveQuota, selectedQuote.total_usd]);

  const params = compose?.inspection?.params?.total ?? tokeniserStats.selected.totalParams;
  const bad = compose?.valid === false ? (compose.errors?.[0] ?? 'that combination will not sail') : null;
  const sailable =
    modelClass === 'edge' ? (compose?.sailable ?? compose?.describe?.sailable ?? true) : false;
  const sailableReason =
    compose?.sailable_reason ??
    compose?.describe?.sailable_reason ??
    (modelClass !== 'edge'
      ? `${currentClassCard.label} (${currentClassCard.sizeBadge}) can be configured and quoted now; GPU training lanes above 70M unlock once Edith Cowan (70M) clears Gate B.`
      : null);

  const verticalPackByKey = useMemo(() => {
    const map: Partial<Record<VerticalKey, VerticalPackEligibility>> = {};
    for (const p of eligibility?.vertical_packs ?? []) {
      map[p.id] = p;
    }
    return map;
  }, [eligibility]);

  const memberLicences = eligibility?.licence?.member_licences ?? [];
  const excludedLicences = eligibility?.licence?.excluded_licences ?? [];
  const basePolicy = eligibility?.licence?.base_policy;
  const curriculumStages = compose?.describe?.curriculum ?? null;

  const verticalsSummaryLabel = useMemo(() => {
    if (verticals.length === 0) return 'Core English';
    return verticals.map((v) => VERTICAL_CARDS.find((c) => c.id === v)?.label ?? v).join(' + ');
  }, [verticals]);

  const needsMoreCredits = Boolean(credits.logged_in && credits.sufficient === false);
  const topupAmount = Math.ceil(credits.shortfall_usd || selectedQuote.total_usd || 25);
  const buyCreditsHref = `${credits.buy_credits_url}?topup=${topupAmount}`;

  const trainTeachingLeg = useCallback(
    async (vertKey: string) => {
      setTrainingVertical(vertKey);
      setTeachNotice(null);
      setError(null);
      try {
        const res = await fetch('/api/factory/teaching/vertical', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            vertical: vertKey,
            other_vertical: vertKey === 'other' ? otherVerticalNote.trim() : undefined,
            model_class: modelClass,
            licence,
          }),
        });
        const data = (await res.json()) as TeachVerticalReply;
        if (!data.ok) {
          if (data.login) {
            window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
            return;
          }
          setTeachNotice({ ok: false, text: data.error ?? 'Could not queue teaching leg' });
          return;
        }
        const jobId = data.job?.job_id ?? null;
        if (data.already_cached) {
          setLocalTeachState((prev) => ({
            ...prev,
            [vertKey]: { cached: true, queued: false, cost_usd: 0, note: 'Already taught in Library — free' },
          }));
          setTeachNotice({ ok: true, text: `${data.label ?? vertKey} is already cached in the Library — $0.00!` });
        } else {
          setLocalTeachState((prev) => ({
            ...prev,
            [vertKey]: {
              cached: false,
              queued: true,
              job_id: jobId,
              job_status: 'queued',
              cost_usd: 0,
              note: `Teaching leg queued${jobId ? ` (Job ${jobId.slice(0, 8)})` : ''} — funded from your credits`,
            },
          }));
          const availTxt =
            data.credits?.remaining_usd !== undefined ? ` (${formatUsd(data.credits.remaining_usd)} credits verified)` : '';
          setTeachNotice({
            ok: true,
            text: `${data.label ?? vertKey} teaching leg queued${jobId ? ` · Job ${jobId.slice(0, 8)}` : ''} — ${formatUsd(data.quote_usd)} checked against your account${availTxt}.`,
          });
        }
        void loadQuota();
      } catch (err: unknown) {
        setTeachNotice({ ok: false, text: String(err) });
      } finally {
        setTrainingVertical(null);
      }
    },
    [licence, loadQuota, modelClass, otherVerticalNote],
  );

  const cancelTeachingLeg = useCallback(
    async (vertKey: string, jobId: string) => {
      setTrainingVertical(vertKey);
      try {
        await fetch('/api/factory/teaching/jobs/cancel', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: jobId }),
        });
        setLocalTeachState((prev) => ({
          ...prev,
          [vertKey]: { cached: false, queued: false, job_id: null, job_status: null },
        }));
        setTeachNotice({ ok: true, text: `Cancelled queued ${vertKey} teaching job.` });
        void loadQuota();
      } finally {
        setTrainingVertical(null);
      }
    },
    [loadQuota],
  );

  const sail = useCallback(async () => {
    setSailing(true);
    setError(null);
    try {
      const res = await fetch('/api/factory/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...choices, sail: true, mode }),
      });
      const data = (await res.json()) as RegisterReply;
      if (!data.registered) {
        if ((data as { login?: boolean }).login) {
          window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
          return;
        }
        setError(data.error ?? 'the factory would not take her');
      } else {
        setSailed(data);
        void loadJobs();
        void loadQuota();
      }
    } catch (err: unknown) {
      setError(String(err));
    } finally {
      setSailing(false);
    }
  }, [choices, loadJobs, loadQuota]);

  const sampleVerticalKey: VerticalKey = verticals[0] ?? 'other';
  const sampleFixture = VERTICAL_SAMPLES[sampleVerticalKey] ?? VERTICAL_SAMPLES.other;
  const selectedSamplePieces = useMemo(
    () => segmentSampleForPreset(sampleFixture.text, TOKENISER_PRESET_MAP[tokeniserStats.selectedId]),
    [sampleFixture.text, tokeniserStats.selectedId],
  );
  const baselineSamplePieces = useMemo(
    () => segmentSampleForPreset(sampleFixture.text, TOKENISER_PRESET_MAP[tokeniserStats.defaultId]),
    [sampleFixture.text, tokeniserStats.defaultId],
  );
  const samplePieceDiff = selectedSamplePieces.length - baselineSamplePieces.length;
  const quoteStepNumber = scratchOnly ? 5 : isIntermediate ? 6 : 5;
  const loginNextHref = isIntermediate
    ? '/login?next=/factory/scratch?mode=simple'
    : '/login?next=/factory/scratch?mode=simple';

  return (
    <div className="bench">
      <header className="bench-head">
        <div className="bench-kicker">
          The Factory · {scratchOnly ? 'Train From Scratch (Simple)' : isIntermediate ? 'the Intermediate Bench' : 'the Bench'}
        </div>
        <h1>{scratchOnly ? 'Train a model from scratch' : 'Build your own model'}</h1>
        <p>
          {scratchOnly
            ? 'Pick your target deployment class, licence posture, domain verticals or custom pipelines, and tokeniser — then train a brand-new sovereign model from random weights across three progressive context stages (2k → 4k → 8k).'
            : `Pick the deployment class, licence, and verticals you want to focus on, choose whether to fine-tune a Nothing Up base or raise a model from scratch across three context stages,${
                isIntermediate
                  ? ' select the tokeniser you want to use and inspect its performance difference, then train your vertical teaching leg or sail your chosen speed vs. cost tier using training credits.'
                  : ' then train your vertical teaching leg or sail your chosen speed vs. cost tier using training credits.'
              }`}
        </p>
        {!available && (
          <p className="bench-note">
            The ship registry is not answering{reason ? ` (${reason})` : ''}; the built-in classes are shown instead.
          </p>
        )}
      </header>

      {/* STEP 1: DEPLOYMENT CLASS */}
      <section className="bench-step">
        <h2>1 · Choose the class of model you want to build</h2>
        <p className="said">
          Every model on the Nothing Up leaderboard is ranked in one of these four deployment classes. Pick the hardware
          envelope you are targeting — her parameter budget and locked hull architecture follow from this choice.
        </p>
        <div className="bench-classes bench-classes-4">
          {MODEL_CLASS_CARDS.map((card) => {
            const active = card.id === modelClass;
            return (
              <button
                key={card.id}
                type="button"
                className="bench-class"
                aria-pressed={active}
                onClick={() => {
                  setModelClass(card.id);
                  if (card.id === 'on-premise' || card.id === 'cloud') {
                    setFromScratch(true);
                  }
                }}
              >
                <div className="bench-class-top">
                  <strong>{card.label}</strong>
                  <b className="bench-badge">{card.sizeBadge}</b>
                </div>
                <span>{card.range}</span>
                <em>{card.about}</em>
              </button>
            );
          })}
        </div>
      </section>

      {/* STEP 2: LICENCE GROUP */}
      <section className="bench-step">
        <h2>2 · Choose which licence you are building under</h2>
        <p className="said">
          Are you building a commercial product or non-commercial research? Each option maps to a licence group in
          Postgres (<code>library.licence_groups</code>) aggregating individual document licences and their nuances.
        </p>
        <div className="bench-classes bench-classes-2">
          <button
            type="button"
            className="bench-class"
            aria-pressed={licence === 'commercial'}
            onClick={() => setLicence('commercial')}
          >
            <div className="bench-class-top">
              <strong>Commercial</strong>
              <b className="bench-badge">Commercial-permissive</b>
            </div>
            <span>Products, customer-facing apps &amp; internal commercial deployments</span>
            <em>
              Includes Public Domain, CC0, MIT, Apache-2.0, BSD, CC BY, CC BY-SA and ODC-By documents. Holds back all
              Non-Commercial (NC) and copyleft shelves.
            </em>
          </button>

          <button
            type="button"
            className="bench-class"
            aria-pressed={licence === 'research'}
            onClick={() => setLicence('research')}
          >
            <div className="bench-class-top">
              <strong>Research</strong>
              <b className="bench-badge">CC BY-NC 4.0 · Research</b>
            </div>
            <span>Academic study, open benchmarks, classroom learning &amp; exploration</span>
            <em>
              Unlocks the full provenanced Library — every commercial-permissive licence plus CC BY-NC corpora,
              Commonwealth Hansard and Nothing Up’s synthetic lessons.
            </em>
          </button>
        </div>

        {memberLicences.length > 0 && (
          <Collapsible render={<div className="bench-licence-drawer" />} open={showLicences} onOpenChange={setShowLicences}>
            <div className="bench-licence-bar">
              <span>
                <b>{memberLicences.length}</b> distinct licences admitted in the{' '}
                <b>{licence === 'commercial' ? 'Commercial' : 'Research'}</b> group
                {excludedLicences.length > 0 ? ` · ${excludedLicences.length} non-commercial licences held back` : ''}
              </span>
              <CollapsibleTrigger className="bench-link-btn">
                {showLicences ? 'Hide licence nuances' : `Inspect all ${memberLicences.length} licences & nuances`}
              </CollapsibleTrigger>
            </div>

            <CollapsiblePanel className="bench-licence-table">
                {memberLicences.map((lic) => (
                  <div key={lic.id} className="bench-licence-row">
                    <div className="bench-licence-id">
                      <strong>{lic.short_label}</strong>
                      <span>{postureBadge(lic)}</span>
                    </div>
                    <p>{lic.nuances}</p>
                  </div>
                ))}
                {excludedLicences.length > 0 && (
                  <div className="bench-licence-held">
                    <div className="bench-kicker" style={{ marginBottom: 8 }}>
                      Held back from Commercial ({excludedLicences.length})
                    </div>
                    {excludedLicences.map((lic) => (
                      <div key={lic.id} className="bench-licence-row is-excluded">
                        <div className="bench-licence-id">
                          <strong>{lic.short_label}</strong>
                          <span>Held back</span>
                        </div>
                        <p>{lic.nuances}</p>
                      </div>
                    ))}
                  </div>
                )}
              </CollapsiblePanel>
          </Collapsible>
        )}
      </section>

      {/* STEP 3: VERTICAL FOCUS MULTISELECT */}
      <section className="bench-step">
        <h2>3 · Choose which verticals you want to focus on</h2>
        <p className="said">
          Select one or more verticals. Her reading diet is balanced automatically across foundational English, plain
          STEM knowledge, systems code, and your chosen vertical packs — plus a vertical teaching leg that is{' '}
          <b>free whenever that vertical has already been taught</b> in the Library.
        </p>
        <div className="bench-verticals" role="group" aria-label="Industry verticals (multiselect)">
          {VERTICAL_CARDS.map((vcard) => {
            const active = verticals.includes(vcard.id);
            const packInfo = verticalPackByKey[vcard.id];
            return (
              <button
                key={vcard.id}
                type="button"
                className="bench-class"
                aria-pressed={active}
                onClick={() => toggleVertical(vcard.id)}
              >
                <div className="bench-class-top">
                  <strong>
                    {vcard.number}. {vcard.label}
                  </strong>
                  <span className="bench-vertical-check" aria-hidden="true">
                    {active ? '✓' : ''}
                  </span>
                </div>
                <span>
                  {vcard.badge}
                  {packInfo ? ` · ${packInfo.eligible_count} shelves` : ''}
                </span>
                <em>{vcard.about}</em>
              </button>
            );
          })}
        </div>

        {verticals.includes('other') && (
          <div className="bench-field" style={{ marginTop: 16 }}>
            <label htmlFor="bench-other-vertical">
              Custom vertical name (leave blank for pure General Core at $0 teaching cost, or name a domain to quote a
              bespoke teaching leg):
            </label>
            <input
              id="bench-other-vertical"
              type="text"
              maxLength={120}
              value={otherVerticalNote}
              placeholder="e.g. Maritime logistics, Energy grid, Legal compliance…"
              onChange={(e) => setOtherVerticalNote(e.target.value)}
            />
          </div>
        )}

        {/* REGIONAL & USER-AUTHORED HF SHARD PACKS */}
        <Collapsible open={showQuickPipeline} onOpenChange={setShowQuickPipeline} render={<div className="bench-user-packs" data-testid="bench-user-packs" />}>
          <div className="bench-teach-head" style={{ marginBottom: 6 }}>
            <span>
              <b>Regional &amp; Custom HF Shard Packs</b> — swap or extend Australian-centric shelves (e.g.{' '}
              <b>US Healthcare</b>, USDA, or your own uploaded corpus) pushed straight into Hugging Face shards.
            </span>
            <div className="bench-teach-actions">
              <CollapsibleTrigger className="bench-link-btn">
                {showQuickPipeline ? 'Close quick builder' : '+ New regional / custom pack'}
              </CollapsibleTrigger>
              <a className="bench-link-btn" href="/factory/pipelines">
                Open Pipelines Studio →
              </a>
            </div>
          </div>

          {availableUserPacks.length > 0 ? (
            <div className="bench-verticals" style={{ marginTop: 10 }}>
              {availableUserPacks.map((pack) => {
                const isSharded = pack.status === 'sharded';
                const licBlocked = licence === 'commercial' && !pack.commercial_allowed;
                const active = selectedUserPacks.includes(pack.pipeline_id) && isSharded && !licBlocked;
                return (
                  <button
                    key={pack.pipeline_id}
                    type="button"
                    className="bench-class"
                    disabled={!isSharded || licBlocked}
                    aria-pressed={active}
                    onClick={() => toggleUserPack(pack.pipeline_id)}
                  >
                    <div className="bench-class-top">
                      <strong>{pack.name}</strong>
                      <span className="bench-vertical-check" aria-hidden="true">
                        {active ? '✓' : ''}
                      </span>
                    </div>
                    <span>
                      {pack.region} · {pack.effective_licence} ·{' '}
                      {isSharded
                        ? `${formatTokenCount(pack.stats?.primary_tokens)} tok in HF shards`
                        : pack.status === 'running'
                          ? `Sharding (${pack.stats?.stage ?? 'running'})…`
                          : pack.status}
                    </span>
                    {licBlocked && (
                      <em className="bench-why">Non-commercial pack — switch Step 2 to Research to include</em>
                    )}
                  </button>
                );
              })}
            </div>
          ) : (
            <p className="bench-note" style={{ marginTop: 4 }}>
              No custom shard packs attached yet — click <b>+ New regional / custom pack</b> to build e.g. a{' '}
              <b>US Healthcare</b> pack and push it to Hugging Face shards, or open the{' '}
              <a href="/factory/pipelines" style={{ color: 'var(--bench-brass)' }}>
                Pipelines Studio
              </a>
              .
            </p>
          )}

          <CollapsiblePanel className="bench-quick-pipe">
              <div className="bench-grid2">
                <div className="bench-field" style={{ marginBottom: 0 }}>
                  <label htmlFor="bench-quick-tpl">Starter pipeline template</label>
                  <Select
                    id="bench-quick-tpl"
                    value={quickTemplateId}
                    onChange={(e) => {
                      const nextId = e.target.value;
                      setQuickTemplateId(nextId);
                      const found = pipelineTemplates.find((t) => t.id === nextId);
                      if (found) setQuickPackName(found.name);
                    }}
                  >
                    {(pipelineTemplates.length > 0
                      ? pipelineTemplates
                      : [
                          { id: 'us-healthcare', name: 'US Healthcare & Clinical Pack', region: 'US' },
                          { id: 'uk-nhs-nice', name: 'UK Healthcare · NHS & NICE Open Clinical Pack', region: 'UK' },
                          { id: 'us-agriculture', name: 'US Agriculture · USDA & Land-Grant Agronomy Pack', region: 'US' },
                          { id: 'us-mining-energy', name: 'US Mining, USGS & CDC/NIOSH Safety Pack', region: 'US' },
                          { id: 'custom-domain', name: 'Blank Custom Pipeline (Upload File)', region: 'Custom' },
                        ]
                    ).map((t) => (
                      <option key={t.id} value={t.id}>
                        {t.name} ({t.region})
                      </option>
                    ))}
                  </Select>
                </div>

                <div className="bench-field" style={{ marginBottom: 0 }}>
                  <label htmlFor="bench-quick-name">Pack name</label>
                  <input
                    id="bench-quick-name"
                    type="text"
                    value={quickPackName}
                    onChange={(e) => setQuickPackName(e.target.value)}
                  />
                </div>
              </div>

              <div className="bench-grid2" style={{ marginTop: 10, alignItems: 'end' }}>
                <div className="bench-field" style={{ marginBottom: 0 }}>
                  <label htmlFor="bench-quick-file">
                    Optional file upload (<code>.txt</code>, <code>.md</code>, <code>.jsonl</code>, <code>.csv</code>,
                    OpenAPI)
                  </label>
                  <input
                    id="bench-quick-file"
                    type="file"
                    accept=".txt,.md,.markdown,.jsonl,.csv,.json,.yaml,.yml"
                    onChange={(e) => setQuickUploadFile(e.target.files?.[0] ?? null)}
                  />
                </div>

                <div className="bench-actions">
                  {pipelinesNeedLogin && !credits.logged_in ? (
                    <a className="bench-buy-btn" href={loginNextHref}>
                      Sign in to push HF shards →
                    </a>
                  ) : (
                    <button
                      type="button"
                      className="bench-train-btn"
                      disabled={quickBusy}
                      onClick={() => void quickCreateAndPushPack()}
                    >
                      {quickBusy ? 'Building & pushing…' : 'Build & Push to HF Shards'}
                    </button>
                  )}
                </div>
              </div>

              {quickNotice && (
                <p className={quickNotice.ok ? 'bench-ok' : 'bench-error'} style={{ marginTop: 8 }}>
                  {quickNotice.text}
                </p>
              )}
            </CollapsiblePanel>
        </Collapsible>

        {eligibility?.summary && (
          <div className="bench-summary-strip" style={{ marginTop: 16, marginBottom: 0 }}>
            <div>
              <b>
                {eligibility.summary.eligible_collections} / {eligibility.summary.total_collections}
              </b>
              <span>qualifying shelves</span>
            </div>
            <div>
              <b>{formatTokenCount(eligibility.summary.eligible_tokens)}</b>
              <span>{licence}-eligible tokens</span>
            </div>
            <div>
              <b>Auto-balanced</b>
              <span>4-pass ceiling enforced</span>
            </div>
            {loadingEligibility && <span className="bench-muted">updating…</span>}
          </div>
        )}
      </section>

      {/* STEP 4: BASE MODEL VS FROM SCRATCH */}
      {!scratchOnly && (
      <section className="bench-step">
        <h2>4 · Start from a Nothing Up base model, or create from scratch</h2>
        <p className="said">
          Fine-tuning an existing checkpoint is fastest and cheapest; raising a brand-new {currentClassCard.label} (
          {currentClassCard.sizeBadge}) model from random weights across three progressive context stages (
          <code>2k → 4k → 8k</code>) gives full architectural, tokeniser, and licence independence.
        </p>

        <div className="bench-classes bench-classes-2">
          <button
            type="button"
            className="bench-class"
            disabled={!hasNothingUpBase}
            aria-pressed={!effectiveFromScratch}
            onClick={() => {
              if (hasNothingUpBase) {
                setFromScratch(false);
                if (hasCustomTokeniser) {
                  setTokeniserChoice(null);
                  setTokeniserAutoScratchNote(false);
                }
              }
            }}
          >
            <div className="bench-class-top">
              <strong>Fine-tune a Nothing Up base</strong>
              <b className="bench-badge">{hasNothingUpBase ? `${bases.length} available` : 'Not released yet'}</b>
            </div>
            <span>
              {hasNothingUpBase
                ? `${matchedShipClass?.title} · ${matchedShipClass?.size.toUpperCase()} · ~1.2B domain tokens`
                : `No Nothing Up checkpoint at ${currentClassCard.sizeBadge} yet`}
            </span>
            <em>
              {hasNothingUpBase
                ? 'Start from weights Nothing Up has already raised, then fit her out on your chosen verticals in ~35 min – 3.5 hrs for ~$1–$3.'
                : `Nothing Up has not yet published a base checkpoint for ${currentClassCard.label} (${currentClassCard.sizeBadge}) — choose From scratch to build in this class.`}
            </em>
          </button>

          <button
            type="button"
            className="bench-class bench-scratch"
            aria-pressed={effectiveFromScratch}
            onClick={() => setFromScratch(true)}
          >
            <div className="bench-class-top">
              <strong>Create completely from scratch</strong>
              <b className="bench-badge">3 stages · 2k → 4k → 8k</b>
            </div>
            <span>
              {currentClassCard.label} · {currentClassCard.sizeBadge} locked hull · Random weights
            </span>
            <em>
              Zero checkpoint inheritance: trains from random weights across all three progressive context stages solely
              on {licence}-eligible documents and your vertical packs.
            </em>
          </button>
        </div>

        {!effectiveFromScratch && hasNothingUpBase && (
          <div className="bench-shape">
            <p className="said" style={{ margin: '14px 0 8px' }}>
              Choose which Nothing Up base checkpoint in <b>{matchedShipClass?.title}</b> to fine-tune:
            </p>
            <div className="bench-tools">
              {bases.map((base) => (
                <button
                  key={base.id}
                  type="button"
                  className="bench-tool"
                  aria-pressed={base.id === activeBaseId}
                  onClick={() => setSelectedBaseId(base.id)}
                >
                  {base.label}
                  {' · '}
                  {String(base.model.layers ?? '?')}L × {String(base.model.width ?? '?')}w
                  {base.status === 'active'
                    ? ' · active'
                    : base.status === 'control'
                      ? ' · control'
                      : base.status === 'draft'
                        ? ' · draft'
                        : ''}
                  {` · ${base.licence_track}`}
                </button>
              ))}
            </div>
            {basePolicy?.requires_approval && (
              <p className="bench-callout">
                <b>Commercial licence note:</b> {basePolicy.note}{' '}
                <a href="/licensing">Read commercial licensing terms →</a>
              </p>
            )}
          </div>
        )}

        {effectiveFromScratch && (
          <div className="bench-shape">
            <p className="said" style={{ margin: '12px 0 6px' }}>
              <b>{currentClassCard.label} ({currentClassCard.sizeBadge}) 3-stage context curriculum</b> (composed automatically onto <code>spec.phases</code>):
            </p>
            <div className="bench-stages-grid">
              <div className="bench-stage-card">
                <strong>Stage 1 · Foundation</strong>
                <span>
                  2,048 context · {curriculumStages?.[0] ? formatTokenCount(curriculumStages[0].tokens) : '80%'} tokens
                </span>
                <p>
                  Atomic span packing (≤ 2k) on core English prose, plain STEM knowledge &amp; foundational skills
                  (<code>wsd-slope</code>, LR 1.0 → 0.85×).
                </p>
              </div>
              <div className="bench-stage-card">
                <strong>Stage 2 · Mid-Context</strong>
                <span>
                  4,096 context · {curriculumStages?.[1] ? formatTokenCount(curriculumStages[1].tokens) : '10%'} tokens
                </span>
                <p>
                  Longer technical manuals, systems code &amp; selected {verticalsSummaryLabel} packs (spans ≥ 2k + 30%
                  short replay, LR 0.85 → 0.45×).
                </p>
              </div>
              <div className="bench-stage-card">
                <strong>Stage 3 · Long Anneal</strong>
                <span>
                  8,192 context · {curriculumStages?.[2] ? formatTokenCount(curriculumStages[2].tokens) : '10%'} tokens
                </span>
                <p>
                  8k long-document synthesis, vertical teacher lessons &amp; calibrated restraint cooldown (spans ≥ 4k +
                  30% replay, LR 0.45 → 0.10×).
                </p>
              </div>
            </div>
          </div>
        )}
      </section>
      )}

      {isIntermediate && (
        <section className="bench-step" data-testid="intermediate-tokeniser-step">
          <h2>{scratchOnly ? '4' : '5'} · Choose your tokeniser &amp; inspect the performance difference</h2>
          <p className="said">
            Select how text, code, numbers, and tool schemas are cut into token pieces. A compact vocabulary shrinks the
            embedding matrix and speeds up raw GPU <code>tok/s</code>; a wider or Regex Byte-BPE vocabulary packs more
            bytes into every token, expanding your effective 8k context window and cutting token count per document.
          </p>

          <div className="bench-tok-grid" role="radiogroup" aria-label="Tokeniser preset">
            {TOKENISER_PRESETS.map((preset) => {
              const active = preset.id === tokeniserStats.selectedId;
              const isClassDef = preset.id === tokeniserStats.defaultId;
              return (
                <button
                  key={preset.id}
                  type="button"
                  className="bench-class bench-tok-card"
                  aria-pressed={active}
                  onClick={() => selectTokeniser(preset.id)}
                >
                  <div className="bench-class-top">
                    <strong>{preset.label}</strong>
                    <b className="bench-badge">{isClassDef ? 'Class default' : preset.shortLabel}</b>
                  </div>
                  <span>
                    {preset.badge} · {preset.proseBpt.toFixed(2)} B/tok prose · {preset.codeBpt.toFixed(2)} B/tok code
                  </span>
                  <em>{preset.about}</em>
                </button>
              );
            })}
          </div>

          {hasCustomTokeniser && tokeniserAutoScratchNote && (
            <p className="bench-callout">
              <b>Switched Step 4 to Create from scratch:</b> released Nothing Up checkpoints bind their embedding rows
              to their native tokeniser (<b>{tokeniserStats.baseline.shortLabel}</b>). Select{' '}
              <b>{tokeniserStats.baseline.label}</b> above if you want to fine-tune an existing checkpoint instead.
            </p>
          )}

          {/* LIVE PERFORMANCE DIFFERENCE STATS PANEL */}
          <div className="bench-tok-stats" aria-live="polite">
            <div className="bench-tok-stats-head">
              <div>
                <div className="bench-kicker">Performance difference vs. {currentClassCard.label} default</div>
                <h3>
                  {tokeniserStats.selected.label}{' '}
                  {tokeniserStats.isDefault ? (
                    <span className="bench-delta-neutral">Baseline ({tokeniserStats.baseline.shortLabel})</span>
                  ) : (
                    <span className="bench-muted">compared against {tokeniserStats.baseline.label}</span>
                  )}
                </h3>
              </div>
              <span className="bench-muted">
                Blended for {verticalsSummaryLabel} (~{tokeniserStats.codeSharePct}% code/JSON/schemas) ·{' '}
                {selectedQuote.label} tier
              </span>
            </div>

            <div className="bench-tok-metrics">
              {/* 1. Compression */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Text compression</span>
                  <b
                    className={
                      tokeniserStats.delta.bytesPerTokenPct > 0.05
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.bytesPerTokenPct < -0.05
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {tokeniserStats.isDefault
                      ? 'Baseline'
                      : `${formatSignedPct(tokeniserStats.delta.bytesPerTokenPct)} B/tok`}
                  </b>
                </div>
                <strong>{tokeniserStats.selected.bytesPerToken.toFixed(2)} bytes/tok</strong>
                <small>
                  Prose {tokeniserStats.selected.proseBpt.toFixed(2)} · Code/JSON{' '}
                  {tokeniserStats.selected.codeBpt.toFixed(2)} (default {tokeniserStats.baseline.bytesPerToken.toFixed(2)}{' '}
                  B/tok)
                </small>
              </div>

              {/* 2. Weights & Embedding Share */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Total weights &amp; embed share</span>
                  <b
                    className={
                      tokeniserStats.delta.paramsDiff < 0
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.paramsDiff > 0
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {tokeniserStats.delta.paramsDiff === 0
                      ? '0 weights'
                      : `${formatSignedWeights(tokeniserStats.delta.paramsDiff)} (${formatSignedPct(tokeniserStats.delta.paramsPct)})`}
                  </b>
                </div>
                <strong>
                  {formatWeightCount(tokeniserStats.selected.totalParams)} · {tokeniserStats.selected.embedSharePct}%
                  embed
                </strong>
                <small>
                  Q4 footprint ~{tokeniserStats.selected.q4Mb} MB · BF16 ~{tokeniserStats.selected.bf16Mb} MB (default{' '}
                  {tokeniserStats.baseline.embedSharePct}% embed)
                </small>
              </div>

              {/* 3. Effective 8k Context Window */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Effective 8k context span</span>
                  <b
                    className={
                      tokeniserStats.delta.context8kWordsDiff > 0
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.context8kWordsDiff < 0
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {tokeniserStats.delta.context8kWordsDiff === 0
                      ? 'Baseline'
                      : `${tokeniserStats.delta.context8kWordsDiff > 0 ? '+' : '−'}${Math.abs(tokeniserStats.delta.context8kWordsDiff).toLocaleString()} words`}
                  </b>
                </div>
                <strong>
                  ~{tokeniserStats.selected.context8kKb} KB (~
                  {tokeniserStats.selected.context8kWords.toLocaleString()} words)
                </strong>
                <small>
                  Real text held inside an 8,192-token window (default ~{tokeniserStats.baseline.context8kKb} KB)
                </small>
              </div>

              {/* 4. Raw GPU Step Speed */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>GPU step speed ({selectedQuote.label})</span>
                  <b
                    className={
                      tokeniserStats.delta.tokPerSecPct > 0.05
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.tokPerSecPct < -0.05
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {Math.abs(tokeniserStats.delta.tokPerSecPct) < 0.05
                      ? '0.0% tok/s'
                      : formatSignedPct(tokeniserStats.delta.tokPerSecPct, ' tok/s')}
                  </b>
                </div>
                <strong>{tokeniserStats.selected.tokPerSec.toLocaleString()} tok/s</strong>
                <small>
                  {selectedQuote.hardware_label} · LM-head over {tokeniserStats.selected.vocab.toLocaleString()} pieces
                  (default {tokeniserStats.baseline.tokPerSec.toLocaleString()} tok/s)
                </small>
              </div>

              {/* 5. Net Text Throughput (KB/s) & Corpus Tokens */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Net text throughput</span>
                  <b
                    className={
                      tokeniserStats.delta.textKbPerSecPct > 0.05
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.textKbPerSecPct < -0.05
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {Math.abs(tokeniserStats.delta.textKbPerSecPct) < 0.05
                      ? 'Baseline'
                      : formatSignedPct(tokeniserStats.delta.textKbPerSecPct, ' KB/s')}
                  </b>
                </div>
                <strong>{tokeniserStats.selected.textKbPerSec.toLocaleString()} KB/s</strong>
                <small>
                  Same corpus needs{' '}
                  {Math.abs(tokeniserStats.delta.equivCorpusTokensPct) < 0.05
                    ? 'the same token count'
                    : `${formatSignedPct(tokeniserStats.delta.equivCorpusTokensPct)} tokens`}{' '}
                  vs default
                </small>
              </div>

              {/* 6. On-Device Decode & Training Cost Impact */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Decode speed &amp; quote delta</span>
                  <b
                    className={
                      tokeniserStats.delta.trainUsdDiff < -0.005
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.trainUsdDiff > 0.005
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {Math.abs(tokeniserStats.delta.trainUsdDiff) < 0.01
                      ? '$0.00 quote Δ'
                      : `${tokeniserStats.delta.trainUsdDiff > 0 ? '+' : '−'}${formatUsd(Math.abs(tokeniserStats.delta.trainUsdDiff))} (${tokeniserStats.delta.trainHoursDiff > 0 ? '+' : '−'}${Math.abs(tokeniserStats.delta.trainHoursDiff).toFixed(1)}h)`}
                  </b>
                </div>
                <strong>
                  {Math.abs(tokeniserStats.delta.decodeWordsSpeedPct) < 0.05
                    ? '1.00× decode words/s'
                    : `${formatSignedPct(tokeniserStats.delta.decodeWordsSpeedPct)} words/s`}
                </strong>
                <small>
                  Inference words/sec on {currentClassCard.label} · {selectedQuote.label} train:{' '}
                  {formatUsd(tokeniserStats.selected.trainUsd)} vs {formatUsd(tokeniserStats.baseline.trainUsd)}
                </small>
              </div>
            </div>

            {/* Live Vertical Snippet Tokenisation Preview */}
            <div className="bench-tok-preview">
              <div className="bench-tok-preview-head">
                <span>
                  <b>Sample cut ({sampleFixture.label}):</b> <code>{selectedSamplePieces.length} pieces</code> with{' '}
                  <b>{tokeniserStats.selected.shortLabel}</b>
                  {!tokeniserStats.isDefault && (
                    <>
                      {' '}
                      vs <code>{baselineSamplePieces.length} pieces</code> with{' '}
                      <b>{tokeniserStats.baseline.shortLabel}</b> (
                      {samplePieceDiff === 0
                        ? 'same piece count'
                        : `${samplePieceDiff > 0 ? '+' : '−'}${Math.abs(samplePieceDiff)} pieces`}
                      )
                    </>
                  )}
                </span>
                <span className="bench-muted">
                  {tokeniserStats.selected.kind === 'byte-bpe'
                    ? '0% byte fallback (lossless 256-byte base)'
                    : `${tokeniserStats.selected.byteFallbackPct.toFixed(2)}% byte fallback`}
                </span>
              </div>
              <div className="bench-tok-pieces" aria-label="Segmented sample pieces">
                {selectedSamplePieces.map((piece, idx) => (
                  <span key={`${idx}-${piece}`} className="bench-tok-piece">
                    {piece.replace(/ /g, '·')}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* STEP 5 / 6: TEACHING LEG (WITH TRAIN BUTTON), 3 SPEED/COST TIER QUOTES, NAME & CREDITS */}
      <section className="bench-step">
        <h2>
          {quoteStepNumber} · Train your vertical teaching leg, pick your speed vs. cost quote &amp; pay in credits
        </h2>
        <p className="said">
          First, check whether your vertical’s teaching leg is already in the Library (<b>free · $0.00</b>) or click{' '}
          <b>Train</b> to run it from your credit balance. Then choose between our cheapest spot option, a balanced
          middle ground, or an express cluster for the {effectiveFromScratch ? '3-stage from-scratch run' : 'fine-tune'}.
        </p>

        {/* Teaching Leg Breakdown + Per-Vertical "Train" Action */}
        {teachingLeg.items.length > 0 && (
          <div className="bench-teach-box">
            <div className="bench-teach-head">
              <span>
                <b>Vertical Teaching Leg</b> · Writer: <code>{teachingLeg.writer_model}</code> → Verifiers → Grader:{' '}
                <code>{teachingLeg.grader_model}</code>
              </span>
              {teachingLeg.all_cached_free ? (
                <span className="bench-pill-free">
                  {teachingLeg.queued_count ? 'READY / QUEUED · $0.00 extra' : 'FREE · $0.00 (cached in Library)'}
                </span>
              ) : (
                <span className="bench-pill-paid">
                  {teachingLeg.uncached_count} uncached · {formatUsd(teachingLeg.cost_usd)} ({teachingLeg.gpu})
                </span>
              )}
            </div>

            <div className="bench-teach-rows">
              {teachingLeg.items.map((item) => {
                const busy = trainingVertical === item.vertical;
                return (
                  <div className="bench-teach-row" key={`${item.vertical}-${item.label}`}>
                    <span>
                      <b>{item.label}</b> — <em>{item.note}</em>
                    </span>
                    <div className="bench-teach-actions">
                      {item.cached ? (
                        <span className="bench-pill-free">Free ($0.00)</span>
                      ) : item.queued ? (
                        <>
                          <span className="bench-pill-free">
                            Queued{item.job_id ? ` · ${item.job_id.slice(0, 8)}` : ''}
                          </span>
                          {item.job_id && (
                            <button
                              type="button"
                              className="bench-link-btn"
                              disabled={busy}
                              onClick={() => void cancelTeachingLeg(item.vertical, item.job_id!)}
                            >
                              Cancel
                            </button>
                          )}
                        </>
                      ) : (
                        <>
                          <span className="bench-pill-paid">
                            {formatUsd(item.cost_usd)} · {formatDuration(item.hours)} ({formatTokenCount(item.tokens)}{' '}
                            tok)
                          </span>
                          <button
                            type="button"
                            className="bench-train-btn"
                            disabled={busy}
                            onClick={() => void trainTeachingLeg(item.vertical)}
                          >
                            {busy ? 'Checking credits…' : `Train · ${formatUsd(item.cost_usd)}`}
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {teachNotice && (
              <p className={teachNotice.ok ? 'bench-ok' : 'bench-error'} style={{ marginTop: 10 }}>
                {teachNotice.text}
              </p>
            )}
          </div>
        )}

        {/* Three Time-vs-Cost Compute Tier Cards */}
        <div className="bench-quotes-grid" role="radiogroup" aria-label="Training speed vs. cost tier">
          {quotes.tiers.map((tier) => {
            const active = computeTier === tier.id;
            return (
              <button
                key={tier.id}
                type="button"
                className="bench-quote-card"
                aria-pressed={active}
                onClick={() => setComputeTier(tier.id)}
              >
                <div className="bench-class-top">
                  <strong>{tier.label}</strong>
                  <b className="bench-badge">{tier.badge}</b>
                </div>
                <div className="bench-quote-price">
                  <strong>{formatUsd(tier.train_usd)}</strong>
                  <span>{formatDuration(tier.train_hours)}</span>
                </div>
                <div className="bench-quote-hw">
                  {tier.hardware_label} · {tier.offer_type === 'ondemand' ? 'On-demand' : 'Spot/Bid'} ($
                  {tier.dph_usd.toFixed(2)}/hr)
                </div>
                <div className="bench-quote-sub">
                  <b>{effectiveFromScratch ? '3-stage from scratch' : 'Base fine-tune'}</b> (
                  {formatTokenCount(tier.train_tokens)} tokens)
                  {tier.teaching_usd > 0 ? (
                    <>
                      {' '}
                      · Total with uncached teaching: <b>{formatUsd(tier.total_usd)}</b> (
                      {formatDuration(tier.total_hours)})
                    </>
                  ) : (
                    <>
                      {' '}
                      · Teaching leg: <b>$0.00 (free / queued)</b>
                    </>
                  )}
                </div>
                <div className="bench-quote-sub">{tier.tagline}</div>
              </button>
            );
          })}
        </div>

        {/* Account Credits Status & Top-up */}
        <div className="bench-credit-bar">
          {credits.logged_in ? (
            credits.sufficient ? (
              <>
                <span>
                  <b>Credits available:</b> {formatUsd(credits.remaining_usd)} on your <b>{credits.role_label}</b>{' '}
                  account — covers this <b>{formatUsd(selectedQuote.total_usd)}</b> {selectedQuote.label}{' '}
                  {effectiveFromScratch ? 'from-scratch' : 'fine-tune'} quote.
                </span>
                <a className="bench-link-btn" href="/settings/billing">
                  Manage credits →
                </a>
              </>
            ) : (
              <>
                <span>
                  <b>More credits needed:</b> this {selectedQuote.label} quote is{' '}
                  <b>{formatUsd(selectedQuote.total_usd)}</b>, and your account has{' '}
                  <b>{formatUsd(credits.remaining_usd)}</b> remaining ({formatUsd(credits.shortfall_usd)} short).
                </span>
                <a className="bench-buy-btn" href={buyCreditsHref}>
                  Buy {formatUsd(topupAmount)}+ credits →
                </a>
              </>
            )
          ) : (
            <>
              <span>
                <b>Selected quote:</b> {formatUsd(selectedQuote.total_usd)} ({selectedQuote.label} ·{' '}
                {formatDuration(selectedQuote.total_hours)}). Sign in to check your credit balance or buy credits.
              </span>
              <a className="bench-buy-btn" href={loginNextHref}>
                Sign in / Buy credits →
              </a>
            </>
          )}
        </div>

        <div className="bench-field" style={{ marginBottom: effectiveFromScratch ? 0 : 18 }}>
          <label htmlFor="bench-name">Her name</label>
          <input
            id="bench-name"
            type="text"
            value={name}
            placeholder="Jerilderie"
            onChange={(e) => setName(e.target.value)}
          />
        </div>

        {!effectiveFromScratch && (
          <div className="bench-field" style={{ marginTop: 18, marginBottom: 0 }}>
            <label htmlFor="bench-repair">Targeted fine-tune repair (optional)</label>
            <Select id="bench-repair" value={repair} onChange={(e) => setRepair(e.target.value)}>
              <option value="">Nothing — general fitout on your chosen verticals</option>
              {(repairs.data?.targets ?? []).map((t) => (
                <option key={t.id} value={t.id}>
                  {t.label} — {t.question}
                </option>
              ))}
            </Select>
          </div>
        )}
      </section>

      {/* STICKY PREFLIGHT & CREDIT CHECKOUT READOUT */}
      <div className="bench-readout">
        <div className="bench-facts">
          <div className="bench-fact">
            <b>{formatWeightCount(params)}</b>
            <span>{currentClassCard.label} weights</span>
          </div>
          <div className="bench-fact">
            <b>
              {verticalsSummaryLabel.slice(0, 18)}
              {shardedSelectedUserPacks.length > 0 ? ` +${shardedSelectedUserPacks.length} pack` : ''}
            </b>
            <span>{licence} · verticals</span>
          </div>
          {isIntermediate && (
            <div className="bench-fact">
              <b>{tokeniserStats.selected.shortLabel}</b>
              <span>
                {tokeniserStats.selected.bytesPerToken.toFixed(2)} B/tok
                {!tokeniserStats.isDefault
                  ? ` (${formatSignedPct(tokeniserStats.delta.textKbPerSecPct, ' KB/s')})`
                  : ' · default'}
              </span>
            </div>
          )}
          <div className="bench-fact">
            <b>{formatUsd(selectedQuote.total_usd)}</b>
            <span>
              {selectedQuote.label} compute · {formatDuration(selectedQuote.total_hours)}
            </span>
          </div>
          <div
            className="bench-fact"
            title={
              customerPrice
                ? `compute ${formatUsd(customerPrice.au.compute)} + 10% to run the non-profit ${formatUsd(customerPrice.au.margin)}; the card fee is part of the price${customerPrice.au.gst_charged ? `, and GST ${formatUsd(customerPrice.au.gst)} for Australians` : ''}`
                : undefined
            }
          >
            <b>{customerPrice ? formatUsd(customerPrice.au.price) : composing ? '…' : '—'}</b>
            <span>
              {customerPrice
                ? `you pay in Australia · ${formatUsd(customerPrice.elsewhere.price)} elsewhere · includes ${formatUsd(customerPrice.au.margin)} (10%) to run Nothing Up, a not-for-profit`
                : 'your price'}
            </span>
          </div>
          <div className="bench-fact">
            <b>{credits.logged_in ? formatUsd(credits.remaining_usd) : 'Sign in'}</b>
            <span>your credits</span>
          </div>
          <div className="bench-fact">
            <b>{composing ? '…' : bad ? 'no' : sailable ? 'ready' : 'blueprint'}</b>
            <span>preflight</span>
          </div>
        </div>
        {needsMoreCredits ? (
          <a className="bench-sail" href={buyCreditsHref} style={{ textDecoration: 'none' }}>
            Buy credits ({formatUsd(topupAmount)}+)
          </a>
        ) : (
          <button
            type="button"
            className="bench-sail"
            onClick={() => void sail()}
            disabled={Boolean(bad) || !sailable || sailing}
            title={!sailable && sailableReason ? sailableReason : undefined}
          >
            {sailing
              ? 'Sailing…'
              : sailable
                ? `Sail her · ${formatUsd(selectedQuote.total_usd)}`
                : 'Lane gated'}
          </button>
        )}
      </div>

      {!sailable && sailableReason && (
        <p className="bench-callout">
          <b>GPU lane status ({currentClassCard.label} · {currentClassCard.sizeBadge}):</b>{' '}
          {sailableReason.replace(/\.+$/, '')}. You can inspect her exact parameter count, hull, 3-tier quotes, and
          train her teaching leg here now; select <b>Edge (70M)</b> to sail a live model training run today.
        </p>
      )}
      {bad && <p className="bench-error">{bad}</p>}
      {error && (
        <p className="bench-error">
          {error}{' '}
          {error.includes('/settings/billing') && (
            <a href={buyCreditsHref} style={{ color: 'var(--bench-brass)' }}>
              Buy credits →
            </a>
          )}
        </p>
      )}

      {jobs && jobs.length > 0 && (
        <section className="bench-ships">
          <h2>Your ships</h2>
          <p className="said">
            {queued?.at_sea ? `${queued.at_sea} at sea now, ` : ''}
            {jobs.length} of yours in the queue. Only you can see this list.
          </p>
          <ul>
            {jobs.map((job) => (
              <li key={job.job_id}>
                <b>{job.text}</b>
                <span>
                  queued {job.position}
                  {queued?.queued ? ` of ${queued.queued}` : ''} · {job.lane}
                </span>
                <button type="button" onClick={() => void cancelJob(job.job_id)} aria-label={`Cancel ${job.text}`}>
                  Cancel
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {sailed?.registered && (
        <p className="bench-ok">
          She is registered as <b>{sailed.run_id?.slice(0, 12)}</b>
          {typeof sailed.tagged_documents === 'number' && sailed.tagged_documents > 0
            ? ` with ${sailed.tagged_documents.toLocaleString()} Library documents tagged`
            : ''}
          {sailed.job?.position ? ` and queued at position ${sailed.job.position}.` : '.'}
        </p>
      )}
    </div>
  );
}
