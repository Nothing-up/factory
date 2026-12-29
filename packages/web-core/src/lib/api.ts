// The one API client (18 November, audit 5.10: 79 raw `fetch(` calls and six local `post` helpers, each
// with its own idea of what an error is). `api.get` and `api.post` do four things every caller wants:
//
//   - a POST body is sent as `content-type: application/json` (the server now REQUIRES it, so a cross-site
//     "simple" form post cannot reach a writing route);
//   - a non-2xx answer throws an ApiError carrying the status and the parsed body, with the body's `error`
//     as the message when there is one;
//   - an empty or non-JSON 2xx body throws a message that says what is wrong (when the dev proxy's target is
//     down it answers 200 with nothing, and "Unexpected end of JSON input" told a reader nothing);
//   - a 200 body that carries `error` (the fitouts, the cleaning audit: still computing) is left to the caller.
//
// Streaming fetches (the chat stream) stay raw `fetch`: they read a body, not JSON.

import { PUBLIC_EDITION } from './edition';
import { snapshotFile, snapshotRead, type SnapshotCopy } from './snapshot';

// The endpoints whose content is git-authoritative (25 November): Masaq' Reach, Sleeper Service, the Library and the
// docs are committed under `public/data`, edited by PR so anyone can review and suggest a change, and served static on
// both deployments. Everything else (the leaderboard, the ladder, Smoking Qwen, the record book, the class scores, the
// member routes) is read live from `thorp dash` and its Postgres store (27 November, Justin: the bundled readings were
// a temporary measure for the early adopters and are gone).
//
// 28 November, Justin: "static content needs to be retired or moved to github" and nothingup.org "should only talk to
// the api": Masaq' Reach, the Hub, Sleeper Service, the museum, the docs and their siblings are read from the API again
// (thorp dash on Azure, its store copied by backend/scripts/azure_sync.py). The Library's browse is the one exception
// left: /api/library_browse answers 140 MB, so it stays a committed file until it is read a shelf at a time.
const CONTENT = new Set<string>([
  'library',
]);

/** Optional Tauri v2 Desktop loopback bridge injected via initialization_script. */
export interface DesktopBridge {
  apiBase?: string;
  token?: string;
  platform?: string;
}

export function desktopBridge(): DesktopBridge | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    __NOTHINGUP_DESKTOP__?: DesktopBridge;
    __THORP_DESKTOP__?: DesktopBridge;
  };
  return w.__NOTHINGUP_DESKTOP__ ?? w.__THORP_DESKTOP__ ?? null;
}

/** Returns the desktop loopback auth header ONLY for requests targeting `/api/` or `bridge.apiBase`. */
export function desktopAuthHeaders(url?: string): Record<string, string> {
  const bridge = desktopBridge();
  const token = bridge?.token;
  if (!token) return {};
  if (url !== undefined) {
    const base = bridge?.apiBase?.replace(/\/+$/, '') ?? '';
    const isRelativeApi = url.startsWith('/api/');
    const isBridgeApi = Boolean(base && (url === base || url.startsWith(`${base}/api/`)));
    if (!isRelativeApi && !isBridgeApi) return {};
  }
  return { 'X-NothingUp-Token': token };
}

/** A git-authoritative endpoint reads its committed file; every other one goes to the API (or local Tauri daemon). */
export const publicUrl = (url: string): string => {
  const name = url.startsWith('/api/') ? url.slice(5) : '';
  if (CONTENT.has(name)) return `/data/${name}.json`;
  const bridge = desktopBridge();
  if (bridge?.apiBase && url.startsWith('/api/')) {
    return `${bridge.apiBase.replace(/\/+$/, '')}${url}`;
  }
  return url;
};

export class ApiError extends Error {
  status: number;
  data: unknown;
  constructor(message: string, status: number, data: unknown = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

/** What an empty answer means: on the public site a visitor is told only that the live readings did not answer;
 *  in local/desktop mode, point to the local Nothing Up engine without stale operator commands. */
const NO_ANSWER = PUBLIC_EDITION
  ? 'the live readings did not answer; try again in a minute'
  : 'no answer from the local Nothing Up engine — check that the engine is running';

/** Parse a response body as JSON, refusing an empty one. */
export function parseJson<T>(text: string, status: number): T {
  if (!text) throw new ApiError(NO_ANSWER, status);
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError(`the API answered ${status} with something that is not JSON`, status);
  }
}

/** What the API's caches said about an answer (thorp/dash/cache.py, phase 4a of the server.py refactor): when the oldest
 *  answer behind it was computed, the error of a refresh that failed behind it, and whether it is a fallback for a
 *  computation still under way. Read from three response headers in this one place; the body is never changed. */
export interface CacheNote {
  asOf: Date | null;
  error: string | null;
  computing: boolean;
}

export function cacheNote(res: Response): CacheNote | null {
  const asOf = res.headers.get('x-thorp-as-of');
  const error = res.headers.get('x-thorp-cache-error');
  const computing = res.headers.get('x-thorp-computing') === '1';
  if (!asOf && !error && !computing) return null;
  const when = asOf ? new Date(asOf) : null;
  return { asOf: when && !Number.isNaN(when.getTime()) ? when : null, error, computing };
}

interface Options {
  signal?: AbortSignal;
  credentials?: RequestCredentials;
  cache?: RequestCache;
  /** A 2xx with an empty body returns null instead of throwing (the few routes that answer with nothing). */
  allowEmpty?: boolean;
  headers?: Record<string, string>;
}

/** The live API could not be reached (27 November, the launch audit's fix 1): a fetch that threw, a proxy's 502 or 504,
 *  an empty answer, or a 404 or 5xx that is not the API's own JSON (the host's error page). A cold cache's 503 is the API
 *  answering, so it is not this. The page's one banner (components/islands/ApiStatus) listens for API_DOWN_EVENT, and
 *  the last report waits on `window` for a banner that mounts later. */
export const API_DOWN_EVENT = 'thorp:api-down';
export interface ApiDown { url: string; asOf: string | null; at: number }

const reportDown = (url: string, asOf: string | null): void => {
  if (typeof window === 'undefined') return;
  const detail: ApiDown = { url, asOf, at: Date.now() };
  (window as unknown as { __thorpApiDown?: ApiDown }).__thorpApiDown = detail;
  window.dispatchEvent(new CustomEvent<ApiDown>(API_DOWN_EVENT, { detail }));
};

const isJson = (text: string): boolean => {
  try { JSON.parse(text); return true; } catch { return false; }
};

/** The build's copy of a live read (lib/snapshot.ts), as a 2xx answer whose cache note gives the copy's date and says
 *  the live read failed, so ApiNote prints "as of …: the refresh failed". Null when there is no copy. */
export async function fromSnapshot(url: string, why: string | null, signal?: AbortSignal): Promise<{ text: string; status: number; cache: CacheNote | null } | null> {
  if (!PUBLIC_EDITION || desktopBridge()) return null;
  const name = snapshotRead(url);
  if (!name) return null;
  try {
    const r = await fetch(`/snapshot/${snapshotFile(name)}`, { signal });
    if (!r.ok) return null;
    const copy = (await r.json()) as SnapshotCopy;
    if (!copy || copy.body === undefined) return null;
    const when = copy.as_of ? new Date(copy.as_of) : null;
    return {
      text: JSON.stringify(copy.body),
      status: 200,
      cache: { asOf: when && !Number.isNaN(when.getTime()) ? when : null, error: why, computing: false },
    };
  } catch {
    return null;
  }
}

async function executeRequest(
  method: 'GET' | 'POST',
  url: string,
  init: RequestInit,
  opt: Options,
): Promise<{ text: string; status: number; cache: CacheNote | null }> {
  const live = publicUrl(url);
  const isApi = live.startsWith('/api/') || /^https?:\/\/[^/]+\/api\//.test(live);
  let res: Response;
  try {
    res = await fetch(live, init);
  } catch (e) {
    if ((e as Error)?.name === 'AbortError' || !isApi) throw e;
    const copy = method === 'GET' ? await fromSnapshot(url, 'the live readings could not be reached', opt.signal) : null;
    reportDown(url, copy?.cache?.asOf?.toISOString() ?? null);
    if (copy) return copy;
    throw e;
  }
  const text = await res.text();
  // the API's own answers are JSON, its 404s included; a 404 or 5xx page that is not JSON is the host answering for it
  const unreachable = isApi && (res.status === 502 || res.status === 504 || (res.ok && !text) || ((res.status >= 500 || res.status === 404) && !isJson(text)));
  if (isApi && method === 'GET' && (unreachable || res.status >= 500)) {
    const copy = await fromSnapshot(url, unreachable ? 'the live readings could not be reached' : `the live reading failed (${res.status})`, opt.signal);
    if (unreachable) reportDown(url, copy?.cache?.asOf?.toISOString() ?? null);
    if (copy) return copy;
  } else if (unreachable) {
    reportDown(url, null);
  }
  if (!res.ok) {
    let data: unknown = null;
    try { data = text ? JSON.parse(text) : null; } catch { /* not JSON: the status line will do */ }
    const errMsg = data && typeof data === 'object' && 'error' in data && typeof (data as { error?: unknown }).error === 'string'
      ? (data as { error: string }).error
      : '';
    throw new ApiError(errMsg || `${res.status} ${res.statusText}`, res.status, data);
  }
  return { text, status: res.status, cache: cacheNote(res) };
}

/** The raw text of a 2xx answer, for the caller that wants to compare it before it parses (useApi). A GET of a read in
 *  lib/snapshot.ts that fails falls back to the build's dated copy, when there is one. */
async function requestText(method: 'GET' | 'POST', url: string, body: unknown, opt: Options): Promise<{ text: string; status: number; cache: CacheNote | null }> {
  const resolvedUrl = publicUrl(url);
  const headers: Record<string, string> = { ...desktopAuthHeaders(resolvedUrl), ...opt.headers };
  const init: RequestInit = { method, headers, signal: opt.signal, credentials: opt.credentials, cache: opt.cache };
  if (method === 'POST') {
    headers['content-type'] = 'application/json';
    init.body = JSON.stringify(body === undefined ? {} : body);
  }
  return executeRequest(method, url, init, opt);
}

/** POST a FormData payload (uploads) without forcing `content-type: application/json`, letting the browser set
 *  the multipart boundary. Applies `publicUrl()` and `desktopAuthHeaders()` and normalizes errors into `ApiError`. */
export async function multipartPost<T = unknown>(
  url: string,
  formData: FormData,
  opt: Omit<Options, 'headers'> & { headers?: Record<string, string> } = {},
): Promise<T> {
  const resolvedUrl = publicUrl(url);
  const headers: Record<string, string> = { ...desktopAuthHeaders(resolvedUrl) };
  if (opt.headers) {
    for (const [k, v] of Object.entries(opt.headers)) {
      if (k.toLowerCase() !== 'content-type') headers[k] = v;
    }
  }
  const init: RequestInit = {
    method: 'POST',
    headers,
    body: formData,
    signal: opt.signal,
    credentials: opt.credentials,
    cache: opt.cache,
  };
  const { text, status } = await executeRequest('POST', url, init, opt);
  if (!text && opt.allowEmpty) return null as T;
  return parseJson<T>(text, status);
}

async function request<T>(method: 'GET' | 'POST', url: string, body: unknown, opt: Options): Promise<T> {
  const { text, status } = await requestText(method, url, body, opt);
  if (!text && opt.allowEmpty) return null as T;
  return parseJson<T>(text, status);
}

export const api = {
  get: <T = unknown>(url: string, opt: Options = {}): Promise<T> => request<T>('GET', url, undefined, opt),
  post: <T = unknown>(url: string, body?: unknown, opt: Options = {}): Promise<T> => request<T>('POST', url, body, opt),
  postForm: <T = unknown>(url: string, formData: FormData, opt: Options = {}): Promise<T> => multipartPost<T>(url, formData, opt),
  /** GET, returning the raw text of a 2xx (a non-2xx still throws an ApiError). */
  text: (url: string, opt: Options = {}): Promise<{ text: string; status: number; cache: CacheNote | null }> => requestText('GET', url, undefined, opt),
};
