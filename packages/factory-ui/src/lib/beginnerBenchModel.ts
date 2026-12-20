// Pure domain models, tokeniser benchmarks, pricing tables, and formatters for BeginnerBench.
// Extracted from components/islands/BeginnerBench.tsx so UI and domain math stay decoupled.

export type BenchMode = 'beginner' | 'intermediate';
export type ModelClassKey = 'edge' | 'mobile' | 'on-premise' | 'cloud';
export type LicenceKey = 'commercial' | 'research';
export type VerticalKey = 'robotics' | 'agriculture' | 'mining' | 'health' | 'other';
export type ComputeTierKey = 'economy' | 'balanced' | 'fast';
export type TokeniserPresetKey =
  | 'spm-bpe-4k'
  | 'spm-bpe-8k'
  | 'spm-bpe-16k'
  | 'spm-bpe-32k'
  | 'byte-bpe-32k'
  | 'byte-bpe-49k'
  | 'byte-bpe-65k';

export interface ModelClassCard {
  id: ModelClassKey;
  label: string;
  sizeBadge: string;
  approxParams: number;
  range: string;
  shipClassSlug: string;
  about: string;
}

export interface VerticalCard {
  id: VerticalKey;
  number: number;
  label: string;
  badge: string;
  about: string;
}

export const MODEL_CLASS_CARDS: readonly ModelClassCard[] = [
  {
    id: 'edge',
    label: 'Edge',
    sizeBadge: '100M',
    approxParams: 100_000_000,
    range: '≤ 120M params',
    shipClassSlug: 'ned-kelly-100m',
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

export const VERTICAL_CARDS: readonly VerticalCard[] = [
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
export const CLASS_TOKENS: Record<string, [number, number]> = {
  'ned-kelly-100m': [1_200_000_000, 100_000_000_000],
  'fred-emery': [6_000_000_000, 500_000_000_000],
  'on-premise-1b': [15_000_000_000, 1_000_000_000_000],
  'cloud-3b': [40_000_000_000, 3_000_000_000_000],
};

export const TEACH_BY_CLASS: Record<string, [number, number]> = {
  'ned-kelly-100m': [20_000_000, 1.8],
  'fred-emery': [50_000_000, 4.2],
  'on-premise-1b': [100_000_000, 8.0],
  'cloud-3b': [250_000_000, 16.0],
};

export const TEACH_H100_DPH = 2.55;

export type TierProfileTuple = readonly [gpu: string, cards: number, offerType: string, dph: number, tokPerSec: number];

export const TIER_PROFILES: Record<string, TierProfileTuple> = {
  'ned-kelly-100m:ft:economy': ['RTX 4090', 1, 'bid', 0.3, 110_000],
  'ned-kelly-100m:ft:balanced': ['RTX 5090', 2, 'bid', 1.12, 265_000],
  'ned-kelly-100m:ft:fast': ['H100 SXM', 2, 'ondemand', 5.1, 680_000],
  'ned-kelly-100m:sc:economy': ['RTX 5090', 1, 'bid', 0.5, 148_900],
  'ned-kelly-100m:sc:balanced': ['RTX 5090', 4, 'bid', 2.04, 495_000],
  'ned-kelly-100m:sc:fast': ['H100 SXM', 8, 'ondemand', 19.6, 1_850_000],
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

export const TIER_META: Record<ComputeTierKey, { id: ComputeTierKey; label: string; badge: string; tagline: string }> = {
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

export interface TokeniserPresetCard {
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

export const DEFAULT_TOKENISER_BY_CLASS: Record<string, TokeniserPresetKey> = {
  'ned-kelly-100m': 'byte-bpe-32k',
  'fred-emery': 'byte-bpe-32k',
  'on-premise-1b': 'byte-bpe-49k',
  'cloud-3b': 'byte-bpe-65k',
};

export const CLASS_HULL_GEOM: Record<string, readonly [nonEmbed: number, width: number, mtp: number]> = {
  'ned-kelly-100m': [86_322_720, 512, 1],
  'fred-emery': [464_640_000, 1152, 1],
  'on-premise-1b': [1_045_752_624, 1792, 0],
  'cloud-3b': [2_653_816_768, 2560, 0],
};

export const VERTICAL_CODE_SHARE: Record<VerticalKey, number> = {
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
      'Legacy 16k SentencePiece tokeniser — balanced prose density and compact embedding share, superseded on Ned Kelly 100M by Unified 32k Byte-BPE.',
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

export const TOKENISER_PRESET_MAP: Record<TokeniserPresetKey, TokeniserPresetCard> = Object.fromEntries(
  TOKENISER_PRESETS.map((p) => [p.id, p]),
) as Record<TokeniserPresetKey, TokeniserPresetCard>;

export const VERTICAL_SAMPLES: Record<VerticalKey, { label: string; text: string }> = {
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

export interface MemberLicence {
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

export interface VerticalPackEligibility {
  id: VerticalKey;
  label: string;
  badge: string;
  about: string;
  eligible_count: number;
  excluded_count: number;
  eligible_documents: number;
  eligible_tokens: number;
}

export interface LicenceInfoPayload {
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

export interface EligibilityReply {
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

export interface CurriculumStageDesc {
  stage: number;
  name: string;
  context: number;
  tokens: number;
  share_pct: number;
}

export interface TeachingItemQuote {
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

export interface TeachingLegQuote {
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

export interface ComputeTierQuote {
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

export interface CustomerPrice {
  compute: number;
  margin: number;
  card_fee: number;
  gst: number;
  price: number;
  gst_charged: boolean;
}

export interface QuotesPayload {
  mode: 'from_scratch' | 'fine_tune';
  selected_tier: ComputeTierKey;
  selected_quote: ComputeTierQuote;
  teaching_leg: TeachingLegQuote;
  tiers: ComputeTierQuote[];
}

export interface CreditsInfo {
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

export interface QuotaApiReply {
  username?: string | null;
  role?: string;
  role_label?: string;
  quota_usd?: number;
  spent_usd?: number;
  remaining_usd?: number;
}

export interface ComposeReply {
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

export interface RepairsReply {
  targets: { id: string; label: string; question: string }[];
}

export interface JobRow {
  job_id: string;
  position: number;
  text: string;
  lane: string;
  spec_id: string | null;
}

export interface JobsReply {
  jobs?: JobRow[];
  queue?: { queued?: number; at_sea?: number };
  error?: string;
}

export interface RegisterReply {
  registered?: boolean;
  error?: string;
  run_id?: string;
  tagged_documents?: number;
  shortfall_usd?: number;
  buy_credits_url?: string;
  job?: { job_id?: string; position?: number } | null;
}

export interface TeachVerticalReply {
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

export function tokeniserActiveCost(classSlug: string, vocab: number): number {
  const [nonEmbed, width, mtp] = CLASS_HULL_GEOM[classSlug] ?? CLASS_HULL_GEOM['ned-kelly-100m'];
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

  const [ftBaseTokens, scTokens] = CLASS_TOKENS[classSlug] ?? CLASS_TOKENS['ned-kelly-100m'];
  const isRlvrSprint = !scratch && classSlug === 'ned-kelly-100m' && baseId.toLowerCase().includes('rlvr');
  const trainTokens = scratch ? scTokens : isRlvrSprint ? 250_000_000 : ftBaseTokens;
  const modeKey = scratch ? 'sc' : 'ft';
  const setupHrs = scratch ? 0.6 : 0.25;
  const prof = TIER_PROFILES[`${classSlug}:${modeKey}:${selectedTier}`] ?? TIER_PROFILES[`ned-kelly-100m:${modeKey}:${selectedTier}`];
  const [, , , dph, baseTokPerSec] = prof;
  const [nonEmbed, width] = CLASS_HULL_GEOM[classSlug] ?? CLASS_HULL_GEOM['ned-kelly-100m'];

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
export function segmentSampleForPreset(text: string, preset: TokeniserPresetCard): string[] {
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

export function computeInstantQuotes(
  classSlug: string,
  scratch: boolean,
  baseId: string,
  verticals: VerticalKey[],
  otherNote: string,
  selectedTier: ComputeTierKey,
  serverTeachingMap: Record<string, Partial<TeachingItemQuote>>,
  tokeniserPreset?: TokeniserPresetKey | null,
): QuotesPayload {
  const [ftBaseTokens, scTokens] = CLASS_TOKENS[classSlug] ?? CLASS_TOKENS['ned-kelly-100m'];
  const isRlvrSprint = !scratch && classSlug === 'ned-kelly-100m' && baseId.toLowerCase().includes('rlvr');
  const trainTokens = scratch ? scTokens : isRlvrSprint ? 250_000_000 : ftBaseTokens;
  const [tokPerVert, hrsPerVert] = TEACH_BY_CLASS[classSlug] ?? TEACH_BY_CLASS['ned-kelly-100m'];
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
    const prof = TIER_PROFILES[`${classSlug}:${modeKey}:${tId}`] ?? TIER_PROFILES[`ned-kelly-100m:${modeKey}:${tId}`];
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

export function formatWeightCount(total: number | undefined): string {
  if (!total || total <= 0) return '—';
  if (total >= 950_000_000) return `${(total / 1e9).toFixed(2)}B`;
  return `${(total / 1e6).toFixed(1)}M`;
}

export function formatTokenCount(tokens: number | undefined): string {
  if (!tokens || tokens <= 0) return '0';
  if (tokens >= 1_000_000_000_000) return `${(tokens / 1e12).toFixed(1)}T`;
  if (tokens >= 1_000_000_000) return `${(tokens / 1e9).toFixed(1)}B`;
  if (tokens >= 1_000_000) return `${(tokens / 1e6).toFixed(0)}M`;
  return tokens.toLocaleString();
}

export function formatUsd(amount: number | undefined): string {
  if (amount === undefined || Number.isNaN(amount)) return '—';
  if (amount >= 1000) return `$${amount.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 0 })}`;
  return `$${amount.toFixed(2)}`;
}

export function formatDuration(hours: number | undefined): string {
  if (hours === undefined || hours <= 0) return '0h';
  if (hours < 1.0) return `~${Math.max(10, Math.round(hours * 60))} min`;
  if (hours >= 48) return `~${(hours / 24).toFixed(1)} days`;
  return `~${hours.toFixed(1)} hrs`;
}

export function formatSignedPct(pct: number, suffix = ''): string {
  if (Math.abs(pct) < 0.05) return `0.0%${suffix}`;
  return `${pct > 0 ? '+' : '−'}${Math.abs(pct).toFixed(1)}%${suffix}`;
}

export function formatSignedWeights(diff: number): string {
  if (diff === 0) return '0 weights';
  const sign = diff > 0 ? '+' : '−';
  const abs = Math.abs(diff);
  if (abs >= 950_000_000) return `${sign}${(abs / 1e9).toFixed(2)}B`;
  return `${sign}${(abs / 1e6).toFixed(1)}M`;
}

export function postureBadge(lic: MemberLicence): string {
  if (!lic.commercial_allowed) return lic.no_derivatives ? 'Non-commercial · ND' : 'Non-commercial';
  if (lic.share_alike) return 'Commercial · ShareAlike';
  if (lic.requires_attribution) return 'Commercial · Attribution';
  return 'Unrestricted';
}
