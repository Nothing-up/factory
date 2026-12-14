// Pure Factory shipbuilder types, constants, StageTimer, and viewport-clamped Tip popover.
// Extracted from components/islands/Factory.tsx.

import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { useShortcut } from '@ui-sdk/react/shortcuts';
import type { JsonSchema } from '../../lib/runSchema';
import type { HintKind } from '../../lib/specYaml';
import type { BaseId, CanonicalWingKey, ConceptTip, FitoutId, ShipClassId } from '../../lib/factoryGlossary';
import { fmtDur, type LibraryWingReading } from '../../lib/factoryMath';

export interface Example {
  file: string;
  flat: Record<string, unknown>;
  skipped: string[];
}

export interface Props {
  schema: JsonSchema;
  schemaVersion: number;
  hints: { specs: number; values: Record<string, string[]>; kinds: Record<string, HintKind> };
  examples: Example[];
  scratchOnly?: boolean;
}

export interface PreflightResult {
  valid: boolean;
  errors: string[];
  run_id?: string;
  params?: {
    total: number;
    non_embed: number;
    fp8_coverage: number;
    unaligned_linears: string[];
  };
  elapsed_ms?: number;
}

export interface HullScreenScorecard {
  language_au: number | null;
  task_code: number | null;
  recall_extrap: number | null;
  speed_state: number | null;
  total: number | null;
  speed_state_raw?: number | null;
  rlvr_kv_ok?: boolean | null;
}

export interface HullScreenArmLive {
  hull_id: string;
  label: string;
  dropped?: boolean;
  note?: string;
  params_label?: string;
  est_hours?: number;
  quote_usd?: number;
  run_id: string;
  pid?: number;
  alive: boolean;
  phase: string;
  stage?: string;
  stage_label?: string;
  stage_detail?: string;
  stage_index?: number;
  stage_total?: number;
  instance_id?: number | string | null;
  gpu: string;
  dph?: number | null;
  spent_usd: number;
  search?: HullScreenSearch;
  cargo?: { chunks?: number; files?: number; bytes_gb?: number };
  pull?: {
    pct?: number | null;
    label?: string;
    chunk?: number | null;
    chunks?: number | null;
    chunk_mb?: number | null;
    mbps?: number | null;
    shards?: string[];
    done?: boolean;
    gb?: number | null;
    files?: number | null;
    seconds?: number | null;
  };
  fitout?: { elapsed_s?: number | null; synced_s?: number | null; avg_s?: number | null; n?: number | null };
  stages?: Record<string, { start?: number | null; elapsed_s?: number | null }>;
  error?: {
    status?: string;
    reason?: string;
    instance?: number | string | null;
    cost?: number | null;
    at?: number | null;
    attempt?: number;
    retrying?: boolean;
  } | null;
  eta_minutes?: number | null;
  finish_at?: string | null;
  projected_cost_usd?: number | null;
  lane_open?: boolean;
  step: number;
  tokens_seen: number;
  target_tokens: number;
  progress_pct: number;
  bpb: number | null;
  bpb_unseen?: number | null;
  bpb_au?: number | null;
  task_bpb?: number | null;
  arc_acc?: number | null;
  niah_gain?: number | null;
  niah_extrap_gain?: number | null;
  niah_extrap_4k_gain?: number | null;
  niah_extrap_8k_gain?: number | null;
  copy_gain_bpb?: number | null;
  kv_state_8k_mb?: number | null;
  kv_state_8k_fp8_mb?: number | null;
  rlvr_kv_ok?: boolean | null;
  bpb_separated?: boolean;
  scorecard?: HullScreenScorecard | null;
  tokens_per_s: number | null;
  proj_80b_usd?: number | null;
  norm_tok_s?: number | null;
  bench_tok_s_2k?: number | null;
  bench_tok_s_8k?: number | null;
  bench_decode_tok_s?: number | null;
  mfu: number | null;
  last_line: string;
}

export interface HullScreenLangSep {
  leader?: string;
  runner_up?: string;
  separated?: boolean;
  verdict?: string;
  diff?: number;
  lo?: number;
  hi?: number;
  min_sep?: number;
  n?: number;
}

export interface HullScreenSearch {
  gpu: string;
  cards: number;
  ceiling_dph?: number | null;
  verified?: boolean;
  min_reliability?: number | null;
  min_inet_down_mbps?: number | null;
  min_inet_up_mbps?: number | null;
  min_cuda?: number | null;
  disk_gb?: number | null;
  offers?: number;
  offer_dph_min?: number | null;
  offer_dph_max?: number | null;
  excluded?: number;
  offer_tok_s?: number | null;
  pull?: { pct?: number | null; label?: string };
}

export interface HullScreenStatus {
  has_screen: boolean;
  screen_id?: string;
  ship?: string;
  launched_at?: string;
  quote_usd?: number;
  hard_cap_usd?: number;
  total_spent_usd?: number;
  active_machines?: number;
  lane?: { open: boolean; note?: string };
  leader_hull_id?: string | null;
  leader_provisional?: boolean;
  lang_sep?: HullScreenLangSep | null;
  arms: HullScreenArmLive[];
}

export interface LibraryWingRoom {
  key: string;
  name: string;
  about?: string;
}

export interface LibraryWingDef {
  key: string;
  name: string;
  aim: string;
  rooms?: LibraryWingRoom[];
}

export interface LibraryPlanData {
  sizes?: Record<string, { charter?: { version: number; name: string; status?: string }; note?: string }>;
  targets?: Record<string, { shares: Record<string, number> }>;
  wings: LibraryWingDef[];
  reading: Record<
    string,
    {
      tokens_read: number;
      anchor?: string;
      rooms?: Record<string, Record<string, number>>;
      by_wing: Record<string, LibraryWingReading>;
    }
  >;
}

export const SHIP_TO_LIB_SIZE: Record<ShipClassId, string> = {
  'edith-70m': '70m',
  'ned-7m': '7m',
  'emery-500m': '0.5B', // Fred Emery is the 500m (decision 605); the Library's size for it is `0.5B`
};

// The launch's steps, shown in place of the scorecard until training starts (1 December): the local preparation,
// the Vast offer wait, the box's library fit-out, its HF content pull, then training — when the scorecard takes over.
export const FITOUT_PHASES = [
  { key: 'preparing', label: 'Preparing' },
  { key: 'quoting', label: 'Vast offer' },
  { key: 'library_fitout', label: 'Library fitout' },
  { key: 'hf_content', label: 'HF content upload' },
  { key: 'training', label: 'Training' },
] as const;
export const PRETRAIN_STAGES = new Set(['queued', 'preparing', 'quoting', 'library_fitout', 'hf_content', 'stopped']);

/** A stage's elapsed time: ticking while it runs (`start`), fixed once it has ended (`fixed`). */
export function StageTimer({ start, fixed }: { start?: number | null; fixed?: number | null }) {
  const [, setTick] = useState(0);
  useEffect(() => {
    if (start == null) return;
    const id = window.setInterval(() => setTick((t) => t + 1), 1000);
    return () => window.clearInterval(id);
  }, [start]);
  const secs = start != null ? Math.max(0, Date.now() / 1000 - start) : (fixed ?? null);
  return <span className="ff-race-fitout-time">{fmtDur(secs)}</span>;
}

export const SHIP_DEFAULT_TOKENS: Record<ShipClassId, Record<BaseId, number>> = {
  'edith-70m': { 'base-a': 67.71e9, 'base-b': 48e9 },
  'ned-7m': { 'base-a': 2.0e9, 'base-b': 2.5e9 },
  'emery-500m': { 'base-a': 500e9, 'base-b': 500e9 }, // 1,000 tokens a weight (decision 562)
};

export const FALLBACK_TARGETS: Record<string, Record<CanonicalWingKey, number>> = {
  '70m': { english: 0.45, knowledge: 0.05, skills: 0.25, conversation: 0.15, character: 0.1 },
  '7m': { english: 0.45, knowledge: 0.05, skills: 0.25, conversation: 0.15, character: 0.1 },
  '0.5B': { english: 0.25, knowledge: 0.25, skills: 0.28, conversation: 0.12, character: 0.1 },
};

// Pure formatting, hull metrics, layer expansion, and RunSpec hashing live in `../../lib/factoryMath`.

/** Instant hover & keyboard-focus popover rendered in a fixed viewport-clamped portal (never clipped by navbar or scroll containers). */
export function renderInlineCode(text: string): ReactNode {
  const parts = text.split(/(`[^`]+`)/g);
  if (parts.length === 1) return text;
  return parts.map((part, idx) =>
    part.startsWith('`') && part.endsWith('`') && part.length > 2 ? (
      <code key={idx}>{part.slice(1, -1)}</code>
    ) : (
      part
    ),
  );
}

export function Tip({ tip, children }: { tip: ConceptTip; children: ReactNode; align?: 'left' | 'right' }) {
  const triggerRef = useRef<HTMLSpanElement | null>(null);
  const [coords, setCoords] = useState<{ top: number; left: number; placeBelow: boolean } | null>(null);

  const show = useCallback(() => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const tipWidth = Math.min(320, window.innerWidth - 24);
    const estHeight = 160;
    const headerClearance = 104; // clear sticky top navbar + breadcrumb bar
    const placeBelow = rect.top < estHeight + headerClearance;
    const top = placeBelow ? Math.min(window.innerHeight - 24, rect.bottom + 8) : Math.max(headerClearance, rect.top - 8);
    const left = Math.max(12, Math.min(rect.left, window.innerWidth - tipWidth - 12));
    setCoords({ top, left, placeBelow });
  }, []);

  const hide = useCallback(() => setCoords(null), []);

  useShortcut(coords ? 'escape' : null, () => setCoords(null), { allowInInput: true, description: 'Hide the tip' });

  return (
    <span
      ref={triggerRef}
      className="ff-tip"
      tabIndex={0}
      onMouseEnter={show}
      onMouseLeave={hide}
      onBlur={hide}
      onClick={hide}
    >
      {children}
      {coords && typeof document !== 'undefined'
        ? createPortal(
            <span
              className={`ff-tipbox ff-tipbox-fixed${coords.placeBelow ? ' below' : ' above'}`}
              role="tooltip"
              style={{ top: `${coords.top}px`, left: `${coords.left}px`, pointerEvents: 'none' }}
            >
              <strong className="ff-tiptitle">{renderInlineCode(tip.title)}</strong>
              <span className="ff-tipsum">{renderInlineCode(tip.summary)}</span>
              {tip.why ? <span className="ff-tipwhy">{renderInlineCode(tip.why)}</span> : null}
            </span>,
            document.body,
          )
        : null}
    </span>
  );
}
