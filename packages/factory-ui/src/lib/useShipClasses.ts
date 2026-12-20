// The ship registry, read from the API (2 December).
//
// Before this, the Factory's three classes lived in `factoryGlossary.ts` — a union type, three parallel arrays and a
// ternary cascade in `composeShipSpec` — so a fourth class meant editing TypeScript. The registry puts them in
// `s1.ship_classes` / `s1.ship_bases`, where a class is a row.
//
// The literals stay for one release as the fallback (the plan's migration rule: never delete the fallback in the
// release that introduces the API). `source` says which one a row came from, so the page can label a class the
// registry does not know yet — Ned Kelly has no Factory template, so today it is builtin.

import { SHIP_CLASSES, type ShipClassConfig, type ShipBaseConfig, type ShipShape } from './factoryGlossary';
import { useApi } from './useApi';

/** The registry's spelling of a class, against the literal's older one (`ned-100m` → `ned-kelly-100m`). */
export const SLUG_OF_CLASS_ID: Record<string, string> = {
  'ned-100m': 'ned-kelly-100m',
  'ned-7m': 'ned-kelly-7m',
  'emery-300m': 'fred-emery', // retired 10 December (decision 605)
  'emery-500m': 'fred-emery',
};

export type LicenceTrack = 'research' | 'commercial';
export type ShipBaseStatus = 'draft' | 'active' | 'control' | 'retired';

export interface ShipBaseRow {
  id: string;
  class_id: string;
  code: string;
  label: string;
  licence_track: LicenceTrack;
  status: ShipBaseStatus;
  tokeniser_id: string;
  tokeniser_preset?: string | null;
  run_spec_id: string | null;
  run_id: string | null;
  variant: Record<string, unknown>;
  model: Record<string, unknown>;
  checkpoint: Record<string, unknown>;
  measured: Record<string, unknown>;
  supersedes: string | null;
}

export interface ShipClassRow {
  id: string;
  model_key?: string | null;
  title: string;
  size: string;
  slug: string;
  defaults: Record<string, unknown>;
  basis: Record<string, unknown>;
  visibility: 'public' | 'unlisted';
  bases: ShipBaseRow[];
}

export interface ShipClassesPayload {
  classes: ShipClassRow[];
  available: boolean;
  reason?: string;
}

/** One class as the page needs it, whichever source it came from. */
export interface ShipClassView {
  id: string;
  slug: string;
  title: string;
  size: string;
  bases: ShipBaseRow[];
  source: 'registry' | 'builtin';
  /** Whether this class is offered on the Bench. The 7M is a record attempt, not a teaching ship. */
  bench: boolean;
  /** The per-class numbers the composer reads (stage contexts, eval cadence, cards, lr, execution). */
  shape?: ShipShape;
}

export const SHIP_CLASSES_URL = '/api/factory/ship-classes';

function baseFromLiteral(cls: ShipClassConfig, base: ShipBaseConfig): ShipBaseRow {
  const isCommercial = base.id === 'base-b';
  return {
    id: `${cls.id}:${base.id}`,
    class_id: SLUG_OF_CLASS_ID[cls.id] ?? cls.id,
    code: base.code,
    label: base.label,
    licence_track: isCommercial ? 'commercial' : 'research',
    status: base.status === 'Control' || base.status === 'control' ? 'control' : 'active',
    tokeniser_id: '',
    tokeniser_preset: null,
    run_spec_id: null,
    run_id: null,
    variant: { mixer: String((base.model as Record<string, unknown>)?.mixer ?? 'parallel') },
    model: base.model,
    checkpoint: {},
    measured: {},
    supersedes: null,
  };
}

/** The literals, as views, for the classes the registry does not carry yet. */
export function builtinClasses(): ShipClassView[] {
  return SHIP_CLASSES.map((cls) => ({
    id: cls.id,
    slug: SLUG_OF_CLASS_ID[cls.id] ?? cls.id,
    title: cls.label,
    size: cls.sizeLabel.toLowerCase(),
    bases: cls.bases.map((b) => baseFromLiteral(cls, b)),
    source: 'builtin' as const,
    // the one judgement the literals carry that the registry has no row for yet
    bench: cls.id !== 'ned-7m',
    shape: cls.shape,
  }));
}

/** Registry classes first, then any literal class the registry has no row for (by slug). */
export function mergeClasses(remote: ShipClassRow[]): ShipClassView[] {
  const seen = new Set<string>();
  for (const r of remote) {
    seen.add(r.slug);
    seen.add(r.id);
    if (r.slug === 'ned-kelly-7m' || r.id === 'ned-kelly-7m') seen.add('ned-kelly');
    if (r.slug === 'ned-kelly' || r.id === 'ned-kelly') seen.add('ned-kelly-7m');
  }
  const built = builtinClasses().filter((c) => !seen.has(c.slug) && !seen.has(c.id));
  return [
    ...remote.map((r) => ({
      id: r.id,
      slug: r.slug,
      title: r.title,
      size: r.size,
      bases: r.bases,
      source: 'registry' as const,
      bench: (r.defaults as Record<string, unknown> | undefined)?.bench !== false,
      shape: ((r.defaults as Record<string, unknown> | undefined)?.shape as ShipShape | undefined) ?? undefined,
    })),
    ...built,
  ];
}

export interface ShipClassesState {
  classes: ShipClassView[];
  /** True when every class came from the API. */
  available: boolean;
  loading: boolean;
  error: string | null;
  reason: string | null;
}

/**
 * The classes the Factory offers, from the registry, with the literals as the floor.
 *
 * `askedEveryMs` is 0: the registry changes when someone runs a migration, not while a page is open.
 */
export function useShipClasses(enabled = true): ShipClassesState {
  const state = useApi<ShipClassesPayload>(SHIP_CLASSES_URL, 0, enabled);
  const payload = state.data;
  if (!payload || !payload.available) {
    return {
      classes: builtinClasses(),
      available: false,
      loading: state.loading,
      error: state.error,
      reason: payload?.reason ?? null,
    };
  }
  return {
    classes: mergeClasses(payload.classes),
    available: true,
    loading: state.loading,
    error: state.error,
    reason: null,
  };
}

/** The base a class should open on: its active base on the requested licence track, or the first eligible base. */
export function recommendedBase(cls: ShipClassView, licenceTrack?: LicenceTrack): ShipBaseRow | null {
  const pool = cls.bases.filter((b) => {
    if (b.status === 'retired') return false;
    if (licenceTrack === 'commercial') return b.licence_track === 'commercial';
    return true;
  });
  if (licenceTrack) {
    const exactActive = pool.find((b) => b.status === 'active' && b.licence_track === licenceTrack);
    if (exactActive) return exactActive;
  }
  return (
    pool.find((b) => b.status === 'active') ??
    pool.find((b) => b.status === 'control') ??
    pool[0] ??
    null
  );
}
