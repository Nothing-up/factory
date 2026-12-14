// The React islands' shared data hook (9 November, the island work): one typed poll, one request in
// flight at a time (a slow endpoint never piles up). The islands
// replace the dashboard.ts monolith panel by panel; this is the piece every one of them needs.

import { useEffect, useState } from 'react';
import { api, fromSnapshot, parseJson, publicUrl, type CacheNote } from './api';
import { PUBLIC_EDITION } from './edition';
import { snapshotRead } from './snapshot';

/** The public site polls no faster than this (27 November, the public-launch audit's fix 2). Its readings change when
 *  a voyage docks, not every 15 seconds, and each open tab was another reader of a one-core API: the Reach's model
 *  pages and the forum asked for the ladder every 15 s, the market for the chamber. The dashboard keeps its own pace. */
export const PUBLIC_POLL_FLOOR_MS = 300_000;

/** The interval a poll actually uses: 0 (fetch once) stays 0; the public edition never goes under the floor. */
export const pollEvery = (everyMs: number, isPublic: boolean = PUBLIC_EDITION): number =>
  everyMs > 0 && isPublic ? Math.max(everyMs, PUBLIC_POLL_FLOOR_MS) : everyMs;

export { publicUrl } from './api';

/** The route the page is on. A path is the address; only an old hash route (`#/discoveries/stars`) is
 *  read as one, the way the old router did. A plain fragment (`#mastercharter`, `#param-ship-layers`)
 *  is an anchor on the page, not an address: reading it as the route hid the page under a bare island
 *  (12 November, the charter's goal links). */
export const routePath = (): string => (location.hash && location.hash.startsWith('#/') ? location.hash.slice(1) : location.pathname);

/** The route, read after mount: the islands are server-rendered too, where `location` does not
 *  exist. The first render on both sides is the loading state, so hydration never mismatches. */
export function useRoute(): string {
  const [route, setRoute] = useState('/');
  useEffect(() => {
    setRoute(routePath());
  }, []);
  return route;
}

export interface ApiState<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  /** What the API's caches said about the last answer: how old it is, that a refresh behind it failed, or that it is
   *  a fallback (ApiNote draws it). Null when no cache was behind it. */
  cache: CacheNote | null;
  /** True while `data` is a remembered answer or the build's copy, shown before the live answer has come back. */
  stale: boolean;
}

// The last answer each address gave (2 December, the UI audit's fix 2). The public API scales to zero, so a first
// read after a quiet spell waited ten seconds or more on an empty page. An island now opens with the last answer this
// browser saw, in memory for the page and (public site only) in localStorage across visits, and the live answer
// replaces it when it lands. The login state is never remembered: it must be the server's word, not an old one.
const memo = new Map<string, { text: string; at: number }>();
const KEEP_KEY = 'nu.api:';
const KEEP_MAX = 400_000;
const NEVER_KEEP = /^\/api\/(login|logout|auth|passkey|me)\b/;

function recall(url: string): { text: string; at: number } | null {
  if (NEVER_KEEP.test(url)) return null;
  const hit = memo.get(url);
  if (hit) return hit;
  if (!PUBLIC_EDITION) return null;
  try {
    const raw = localStorage.getItem(KEEP_KEY + url);
    if (!raw) return null;
    const kept = JSON.parse(raw) as { text?: unknown; at?: unknown };
    if (typeof kept.text !== 'string' || typeof kept.at !== 'number') return null;
    const got = { text: kept.text, at: kept.at };
    memo.set(url, got);
    return got;
  } catch {
    return null;
  }
}

function keep(url: string, text: string): void {
  if (NEVER_KEEP.test(url) || text.length > 2_000_000) return;
  const got = { text, at: Date.now() };
  memo.set(url, got);
  if (!PUBLIC_EDITION || text.length > KEEP_MAX) return;
  try { localStorage.setItem(KEEP_KEY + url, JSON.stringify(got)); } catch { /* full, private window or blocked: memory only */ }
}

/** How long a live read may take before an island with nothing to show draws the build's dated copy instead. */
const HEAD_START_MS = 900;

/** Parse a response as JSON, refusing an empty body (lib/api.ts holds the one parser). */
export async function readJson<T>(res: Response): Promise<T> {
  return parseJson<T>(await res.text(), res.status);
}

const sameNote = (a: CacheNote | null, b: CacheNote | null): boolean =>
  a === b || (!!a && !!b && a.error === b.error && a.computing === b.computing && a.asOf?.getTime() === b.asOf?.getTime());

const inflight = new Map<string, Promise<{ text: string; status: number; cache: CacheNote | null }>>();

function fetchTextDeduped(url: string, signal: AbortSignal): Promise<{ text: string; status: number; cache: CacheNote | null }> {
  let shared = inflight.get(url);
  if (!shared) {
    shared = api.text(url).finally(() => { inflight.delete(url); });
    inflight.set(url, shared);
  }
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(new DOMException('Aborted', 'AbortError')); return; }
    const onAbort = () => reject(new DOMException('Aborted', 'AbortError'));
    signal.addEventListener('abort', onAbort, { once: true });
    shared!.then(
      (res) => { signal.removeEventListener('abort', onAbort); resolve(res); },
      (err) => { signal.removeEventListener('abort', onAbort); reject(err); },
    );
  });
}

/** Fetch `url` now, then again every `everyMs`; the next request starts only after the last one
 *  settles, so a 30 s endpoint is not hammered by a 5 s refresh. Pass null to skip the fetch, or
 *  `enabled = false` when this island is not the page on screen (the shells mount several islands).
 *  Simultaneous mounts of the same URL share one in-flight request; switching `url` resets stale data.
 *  A hidden tab does not poll (18 November): the timer fires, sees the tab is hidden and waits for
 *  `visibilitychange`, then refetches at once, so a tab left in the background costs the server nothing
 *  and shows fresh data the moment it is looked at. */
export function useApi<T>(url: string | null, askedEveryMs = 5000, enabled = true): ApiState<T> {
  const everyMs = pollEvery(askedEveryMs);
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [cache, setCache] = useState<CacheNote | null>(null);
  const [stale, setStale] = useState(false);

  useEffect(() => {
    if (!enabled || !url) {
      setLoading(false);
      setStale(false);
      return;
    }
    setError(null);
    let live = true;
    let gotLive = false;
    let timer: number | undefined;
    let headStart: number | undefined;
    let paused = false;
    const ctl = new AbortController();
    // The last response text: a poll that brings back the same text does not set state, so a 15 s poll no
    // longer re-renders the whole page (and re-runs the imperative drawers that hang off it) for nothing
    // (18 November). Skip retaining huge payloads (>2 MB) or non-polling endpoints so we don't pin tens of MB in RAM.
    let lastText: string | null = null;
    // open with the last answer this browser saw, if there is one; the live read below replaces it
    const kept = recall(url);
    let shown: T | null = null;
    if (kept) {
      try { shown = parseJson<T>(kept.text, 200); } catch { shown = null; }
    }
    if (shown !== null) {
      lastText = everyMs > 0 ? kept!.text : null;
      setData(shown);
      setCache({ asOf: new Date(kept!.at), error: null, computing: false });
      setStale(true);
      setLoading(false);
    } else {
      setData(null);
      setCache(null);
      setStale(false);
      setLoading(true);
      // nothing remembered: if the live read is slow (a cold API), draw the build's dated copy meanwhile
      if (snapshotRead(url)) {
        headStart = window.setTimeout(() => {
          void fromSnapshot(url, null, ctl.signal).then((copy) => {
            if (!live || gotLive || !copy) return;
            try {
              setData(parseJson<T>(copy.text, copy.status));
              setCache(copy.cache);
              setStale(true);
              setLoading(false);
            } catch { /* a bad copy: keep waiting for the live answer */ }
          });
        }, HEAD_START_MS);
      }
    }
    const next = () => {
      if (!live) return;
      if (document.hidden) { paused = true; return; }
      void load();
    };
    const load = async () => {
      try {
        const { text, status, cache: note } = await fetchTextDeduped(url, ctl.signal);
        const unchanged = lastText !== null && text === lastText;
        const json = unchanged ? null : parseJson<T>(text, status);
        if (!live) return;
        gotLive = true;
        if (headStart) { window.clearTimeout(headStart); headStart = undefined; }
        if (!unchanged) {
          lastText = everyMs > 0 && text.length <= 2_000_000 ? text : null;
          setData(json as T);
        }
        // a live answer is remembered; the build's copy standing in for a failed read is not
        if (!note?.error && !note?.computing) keep(url, text);
        setError(null);
        setStale(false);
        setCache((prev) => (sameNote(prev, note) ? prev : note));
      } catch (e) {
        if (live && (e as Error)?.name !== 'AbortError') setError(String((e as Error)?.message ?? e));
      } finally {
        if (live) {
          setLoading(false);
          if (everyMs > 0) timer = window.setTimeout(next, everyMs);
        }
      }
    };
    const onVisible = () => {
      if (!live || document.hidden || !paused) return;
      paused = false;
      void load();
    };
    document.addEventListener('visibilitychange', onVisible);
    load();
    return () => {
      live = false;
      ctl.abort();
      document.removeEventListener('visibilitychange', onVisible);
      if (timer) window.clearTimeout(timer);
      if (headStart) window.clearTimeout(headStart);
    };
  }, [url, everyMs, enabled]);

  return { data, error, loading, cache, stale };
}

/** A section wrapper: the page's one section is active by itself, since the old router is not here
 *  to toggle `.section.active` any more. */
export const sectionProps = (id: string) => ({ className: 'section active', id });
