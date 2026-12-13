// Shared context-stage filtering & eligibility rules (2k, 4k, 8k + 1k/16k ship-ladder bins)
// shared between /library/wings, /library/wings/[key], BooksModal, and /ends-of-invention/factory
// so the Library and Factory can never disagree.

export type ContextBinKey = 'lt_1k' | '1k_2k' | '2k_4k' | '4k_8k' | '8k_16k' | 'ge_16k';
export type ContextFilterKey = 'all' | '1k' | '2k' | '4k' | '8k' | '16k';
export type ContextFilterMode = 'eligible' | 'strict';
export type PackingKind = 'atomic' | 'chunkable';

export interface ContextBinCell {
  spans: number;
  tokens: number;
  charter_read?: number;
  read?: number;
}

export type ContextBins = Partial<Record<ContextBinKey, ContextBinCell>>;

export interface WingContextRollup {
  all?: ContextBins;
  atomic?: ContextBins;
  chunkable?: ContextBins;
}

export const BIN_KEYS: readonly ContextBinKey[] = [
  'lt_1k',
  '1k_2k',
  '2k_4k',
  '4k_8k',
  '8k_16k',
  'ge_16k',
] as const;

export const CONTEXT_TOKENS: Record<Exclude<ContextFilterKey, 'all'>, number> = {
  '1k': 1024,
  '2k': 2048,
  '4k': 4096,
  '8k': 8192,
  '16k': 16384,
};

export const STAGE_LABELS: Record<ContextFilterKey, { label: string; hint: string }> = {
  all: { label: 'All', hint: 'All context lengths combined' },
  '1k': { label: '1k', hint: 'Stage 1 (7m) · Bulk Pretrain' },
  '2k': { label: '2k', hint: 'Stage 1 · Bulk Pretrain (atomic ≤2k + prose)' },
  '4k': { label: '4k', hint: 'Stage 2 · Mid-Train AIMS (atomic ≤4k + prose)' },
  '8k': { label: '8k', hint: 'Stage 3 · Long-Context NoPE (contiguous ≥4k)' },
  '16k': { label: '16k', hint: 'Stage 3 (500m) · Extended Context (contiguous ≥8k)' },
};

/** Context pills shown on /library/wings for a given ship size. Always includes All · 2k · 4k · 8k. */
export function contextOptionsForShip(ship?: string | null): ContextFilterKey[] {
  if (ship === '400k' || ship === '7m') return ['all', '1k', '2k', '4k', '8k'];
  if (ship === '500m' || ship === '300m' || ship === '0.5B') return ['all', '2k', '4k', '8k', '16k'];
  return ['all', '2k', '4k', '8k'];
}

/** Factory 3-stage wing mix aims matching `THREE_STAGE_PHASES` in `factoryGlossary.ts`. */
export const STAGE_WING_AIMS: Partial<Record<ContextFilterKey, Record<string, number>>> = {
  '2k': { english: 0.5, knowledge: 0.25, skills: 0.2, conversation: 0.03, character: 0.02 },
  '4k': { english: 0.15, knowledge: 0.05, skills: 0.4, conversation: 0.25, character: 0.15 },
  '8k': { english: 0.45, knowledge: 0.15, skills: 0.25, conversation: 0.1, character: 0.05 },
};

/** Parse `?ctx=...` from URL search params safely. */
export function parseContextParam(raw: string | null): ContextFilterKey {
  if (!raw) return 'all';
  const v = raw.trim().toLowerCase();
  if (v === '1k' || v === '1024') return '1k';
  if (v === '2k' || v === '2048') return '2k';
  if (v === '4k' || v === '4096') return '4k';
  if (v === '8k' || v === '8192') return '8k';
  if (v === '16k' || v === '16384') return '16k';
  return 'all';
}

export function parseModeParam(raw: string | null): ContextFilterMode {
  return raw?.trim().toLowerCase() === 'strict' ? 'strict' : 'eligible';
}

/** Canonical bin keys included for `(ctx, mode, packing)`. Mirrors `thorp/corpus/context_spans.py`. */
export function eligibleBinKeys(
  ctx: ContextFilterKey,
  mode: ContextFilterMode = 'eligible',
  packing: PackingKind = 'chunkable',
): readonly ContextBinKey[] {
  if (ctx === 'all') return BIN_KEYS;
  const ctxTok = CONTEXT_TOKENS[ctx];

  if (mode === 'strict') {
    if (ctxTok <= 1024) return ['lt_1k'];
    if (ctxTok <= 2048) return ['lt_1k', '1k_2k'];
    if (ctxTok <= 4096) return ['2k_4k'];
    if (ctxTok <= 8192) return ['4k_8k', '8k_16k', 'ge_16k'];
    return ['8k_16k', 'ge_16k'];
  }

  // Stage-Eligible mode
  if (ctxTok >= 8192) {
    return ctxTok >= 16384 ? ['8k_16k', 'ge_16k'] : ['4k_8k', '8k_16k', 'ge_16k'];
  }
  if (packing === 'chunkable') return BIN_KEYS;

  // Atomic episodes: only complete spans <= ctxTok
  if (ctxTok <= 1024) return ['lt_1k'];
  if (ctxTok <= 2048) return ['lt_1k', '1k_2k'];
  return ['lt_1k', '1k_2k', '2k_4k'];
}

export interface StageSelectionStats {
  read: number;
  unique: number;
  spans: number;
  deferredRead: number;
  deferredUnique: number;
  fullWindowShare: number;
  hasBins: boolean;
}

function cellRead(cell: ContextBinCell | undefined, passes: number, hasCharter: boolean): number {
  if (!cell) return 0;
  if (cell.read != null) return cell.read;
  if (hasCharter && cell.charter_read != null) return cell.charter_read;
  return Math.round((cell.tokens || 0) * passes);
}

/** Compute eligible reading, unique tokens, spans, and deferred atomic tokens for one selection. */
export function computeSelectionStageStats(
  sel: {
    passes: number;
    tokens?: number | null;
    charter_tokens?: number;
    charter_read?: number;
    by_context?: ContextBins | null;
  } | null | undefined,
  ctx: ContextFilterKey,
  mode: ContextFilterMode = 'eligible',
  packing: PackingKind = 'chunkable',
): StageSelectionStats {
  if (!sel) {
    return { read: 0, unique: 0, spans: 0, deferredRead: 0, deferredUnique: 0, fullWindowShare: 0, hasBins: false };
  }
  const hasCharter = sel.charter_read != null;
  const fallbackRead = hasCharter ? sel.charter_read! : sel.tokens ? Math.round(sel.tokens * sel.passes) : 0;
  const fallbackUnique = sel.charter_tokens != null ? sel.charter_tokens : (sel.tokens ?? 0);
  const bc = sel.by_context;

  if (!bc || Object.keys(bc).length === 0) {
    if (ctx === 'all') {
      return {
        read: fallbackRead,
        unique: fallbackUnique,
        spans: 0,
        deferredRead: 0,
        deferredUnique: 0,
        fullWindowShare: 0,
        hasBins: false,
      };
    }
    return { read: 0, unique: 0, spans: 0, deferredRead: 0, deferredUnique: 0, fullWindowShare: 0, hasBins: false };
  }

  const keep = new Set<ContextBinKey>(eligibleBinKeys(ctx, mode, packing));
  let read = 0;
  let unique = 0;
  let spans = 0;
  let deferredRead = 0;
  let deferredUnique = 0;
  let fullWinTokens = 0;

  for (const k of BIN_KEYS) {
    const c = bc[k];
    if (!c) continue;
    const r = cellRead(c, sel.passes, hasCharter);
    const u = c.tokens || 0;
    const sp = c.spans || 0;
    if (keep.has(k)) {
      read += r;
      unique += u;
      spans += sp;
      if ((ctx === '8k' && (k === '8k_16k' || k === 'ge_16k')) || (ctx === '16k' && k === 'ge_16k')) {
        fullWinTokens += u;
      }
    } else if (packing === 'atomic' && mode === 'eligible') {
      deferredRead += r;
      deferredUnique += u;
    }
  }

  return {
    read,
    unique,
    spans,
    deferredRead,
    deferredUnique,
    fullWindowShare: unique > 0 ? fullWinTokens / unique : 0,
    hasBins: true,
  };
}

/** Aggregate a wing or room `WingContextRollup` (`{all, atomic, chunkable}`) under `(ctx, mode)`. */
export function computeRollupStageStats(
  rollup: WingContextRollup | null | undefined,
  ctx: ContextFilterKey,
  mode: ContextFilterMode = 'eligible',
): { read: number; unique: number; spans: number; deferredRead: number } {
  if (!rollup) return { read: 0, unique: 0, spans: 0, deferredRead: 0 };
  if (ctx === 'all') {
    const src = rollup.all || {};
    let read = 0;
    let unique = 0;
    let spans = 0;
    for (const k of BIN_KEYS) {
      const c = src[k];
      if (!c) continue;
      read += c.read ?? c.charter_read ?? c.tokens ?? 0;
      unique += c.tokens || 0;
      spans += c.spans || 0;
    }
    return { read, unique, spans, deferredRead: 0 };
  }

  let read = 0;
  let unique = 0;
  let spans = 0;
  let deferredRead = 0;
  for (const pack of ['chunkable', 'atomic'] as const) {
    const src = rollup[pack];
    if (!src) continue;
    const keep = new Set<ContextBinKey>(eligibleBinKeys(ctx, mode, pack));
    for (const k of BIN_KEYS) {
      const c = src[k];
      if (!c) continue;
      const r = c.read ?? c.charter_read ?? c.tokens ?? 0;
      const u = c.tokens || 0;
      const sp = c.spans || 0;
      if (keep.has(k)) {
        read += r;
        unique += u;
        spans += sp;
      } else if (pack === 'atomic' && mode === 'eligible') {
        deferredRead += r;
      }
    }
  }
  return { read, unique, spans, deferredRead };
}

/** 4-band visual summary (`≤2k`, `2k–4k`, `4k–8k`, `8k+`) for compact distribution bars. */
export function fourBandShares(bc: ContextBins | null | undefined): {
  le2k: number;
  b2k4k: number;
  b4k8k: number;
  ge8k: number;
  total: number;
} {
  if (!bc) return { le2k: 0, b2k4k: 0, b4k8k: 0, ge8k: 0, total: 0 };
  const le2k = (bc.lt_1k?.tokens ?? 0) + (bc['1k_2k']?.tokens ?? 0);
  const b2k4k = bc['2k_4k']?.tokens ?? 0;
  const b4k8k = bc['4k_8k']?.tokens ?? 0;
  const ge8k = (bc['8k_16k']?.tokens ?? 0) + (bc.ge_16k?.tokens ?? 0);
  const total = le2k + b2k4k + b4k8k + ge8k;
  if (!total) return { le2k: 0, b2k4k: 0, b4k8k: 0, ge8k: 0, total: 0 };
  return { le2k: le2k / total, b2k4k: b2k4k / total, b4k8k: b4k8k / total, ge8k: ge8k / total, total };
}

/** Build a URL query suffix preserving `?ship=...&ctx=...&mode=...`. */
export function buildWingQuery(ship?: string | null, ctx?: ContextFilterKey, mode?: ContextFilterMode): string {
  const sp = new URLSearchParams();
  if (ship) sp.set('ship', ship);
  if (ctx && ctx !== 'all') sp.set('ctx', ctx);
  if (ctx && ctx !== 'all' && mode === 'strict') sp.set('mode', 'strict');
  const qs = sp.toString();
  return qs ? `?${qs}` : '';
}
