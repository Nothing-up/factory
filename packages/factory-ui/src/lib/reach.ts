// The Reach's data, fetched from Postgres (17 November, Justin: "move away from all the json and onto postgres").
// One request each for the groupings, the forum trade, the country facets and notes, the registry, the leanings,
// the Hub's categories, the continents and the overlays; loaded once, cached for the session, shared by every
// island that needs them. The JSON files stay as the migrations' seed and nothing else.

import { useEffect, useState } from 'react';
import { publicUrl } from './api';

export interface Lean { openness: string; state: string; market: string; provenance: string; note: string }
export interface Grouping { key: string; name: string; full: string; members: string[]; about: string; kind?: GroupingKind }
/** what a grouping is (21 November): a forum, a union or regional bloc, a trade agreement or an alliance */
export type GroupingKind = 'forum' | 'union' | 'trade' | 'alliance';
export interface RegistryHouse {
  key: string; name: string; short: string; site: string; hq: string; founded: string; blurb: string;
  open: boolean; focus: string; category: string; kind: string; flagship: string[];
}
export interface RegistryEntry { country: string; name: string; house: RegistryHouse }
export interface Overlay { key: string; label: string; kind: string; members: string[]; about: string }
export interface Continent { key: string; label: string; countries: string[] }
export interface HubCategory { key: string; label: string; about: string; houses: string[] }
export interface ForumTrade {
  overview: string;
  dominant?: Record<string, string>;
  chips: { cc: string; note: string }[];
  models: { cc: string; note: string }[];
  datacentres: { cc: string; note: string }[];
  energy: { cc: string; note: string }[];
  rules?: string[];
  tariffs?: string[];
}
export interface CountryFacet { chips: string; models: string; dc_gw: number; energy: Record<string, number> }
export interface CountryNote { paragraphs: string[]; sources?: string[]; contact?: { name: string; admired: string; concern: string } }
export interface MarketHouse {
  key: string; name: string; short: string; site: string; country: string; hq: string; founded: string;
  blurb: string; open: boolean; focus: string; category: string; kind: string; flagship: string[];
  funding?: { government?: number; private?: number; kind?: string; rounds?: { date?: string; round?: string; amount?: string }[] };
}

export interface Reach {
  groupings: { alliances: Grouping[]; unaligned: { name: string; full?: string; about: string } };
  forum_trade: { forums: Record<string, ForumTrade> };
  country_ai: { chips_subs: string[]; models_subs: string[]; countries: Record<string, CountryFacet> };
  country_notes: Record<string, CountryNote | undefined>;
  faction_registry: { factions: RegistryEntry[] };
  faction_leanings: Record<string, Lean | string>;
  hub_categories: { categories: HubCategory[] };
  continents: { continents: Continent[] };
  overlays: { overlays: Overlay[] };
  faction_market: { funding: Record<string, MarketHouse['funding']>; houses: MarketHouse[] };
}

const PATHS: { [K in keyof Reach]: string } = {
  groupings: '/api/groupings',
  forum_trade: '/api/forum-trade',
  country_ai: '/api/country-ai',
  country_notes: '/api/country-notes',
  faction_registry: '/api/faction-registry',
  faction_leanings: '/api/faction-leanings',
  hub_categories: '/api/hub-categories',
  continents: '/api/continents',
  overlays: '/api/overlays',
  faction_market: '/api/faction-market',
};

const perKey = new Map<keyof Reach, Promise<unknown>>();
let pending: Promise<Reach> | null = null;

/** Load a single Reach dataset, cached for the session and shared across callers. */
export function loadReachKey<K extends keyof Reach>(k: K): Promise<Reach[K]> {
  const existing = perKey.get(k);
  if (existing) return existing as Promise<Reach[K]>;
  const p = fetch(publicUrl(PATHS[k]), { headers: { accept: 'application/json' } }).then((r) => {
    if (!r.ok) throw new Error(`${PATHS[k]} ${r.status}`);
    return r.json() as Promise<Reach[K]>;
  });
  p.catch(() => { perKey.delete(k); });
  perKey.set(k, p);
  return p;
}

/** Load only the requested Reach datasets, sharing cached promises with `loadReach()`. */
export function loadReachSubset<K extends keyof Reach>(keys: readonly K[]): Promise<Pick<Reach, K>> {
  return Promise.all(keys.map((k) => loadReachKey(k))).then(
    (rows) => Object.fromEntries(keys.map((k, i) => [k, rows[i]])) as unknown as Pick<Reach, K>,
  );
}

/** Every dataset at once; a page load shares one set of requests (reusing any subset already loaded). */
export function loadReach(): Promise<Reach> {
  if (pending) return pending;
  const keys = Object.keys(PATHS) as (keyof Reach)[];
  pending = Promise.all(keys.map((k) => loadReachKey(k)))
    .then((rows) => Object.fromEntries(keys.map((k, i) => [k, rows[i]])) as unknown as Reach);
  pending.catch(() => { pending = null; });
  return pending;
}

/** The page documents (benchmarks, makeup, the software matrix, the Sankeys, the legal pyramid, the
 *  Information Network's desks, the museum, the tricks, the book): one request for all of them, cached. */
export type DocKey =
  | 'benchmarks' | 'makeup' | 'software_matrix' | 'market-flow' | 'regulated-market' | 'faction-legal'
  | 'museum' | 'labs' | 'tricks' | 'book' | 'information-network' | 'media-desk' | 'writings' | 'press-launch'
  | 'foreign' | 'ship-models';

let docsPending: Promise<Record<string, unknown>> | null = null;

export function loadDocs(): Promise<Record<string, unknown>> {
  if (docsPending) return docsPending;
  docsPending = fetch(publicUrl('/api/docs'), { headers: { accept: 'application/json' } })
    .then((r) => { if (!r.ok) throw new Error(`/api/docs ${r.status}`); return r.json() as Promise<Record<string, unknown>>; });
  docsPending.catch(() => { docsPending = null; });
  return docsPending;
}

/** One document in a component, typed by the caller: null until it lands. */
export function useDoc<T>(key: DocKey): { data: T | null; error: string | null } {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    loadDocs()
      .then((all) => { if (live && all[key] !== undefined) setData(all[key] as T); })
      .catch((e: unknown) => { if (live) setError(e instanceof Error ? e.message : String(e)); });
    return () => { live = false; };
  }, [key]);
  return { data, error };
}

/** The datasets in a component: null until they land, then every render sees them. */
export function useReach(): { data: Reach | null; error: string | null } {
  const [data, setData] = useState<Reach | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    loadReach().then((r) => { if (live) setData(r); }).catch((e: unknown) => { if (live) setError(e instanceof Error ? e.message : String(e)); });
    return () => { live = false; };
  }, []);
  return { data, error };
}
