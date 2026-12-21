// small formatters shared by every panel
import { api } from './api';
export const fmt = (v: number | null | undefined, d = 3): string =>
  v == null || Number.isNaN(v) ? '–' : Number(v).toFixed(d);
export const big = (v: number | null | undefined): string =>
  v == null ? '–' : v >= 1e9 ? (v / 1e9).toFixed(2) + 'B' : v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : v >= 1e3 ? (v / 1e3).toFixed(1) + 'k' : String(Math.round(v));
export const fmtBytes = (v: number | null | undefined): string =>
  !v ? '–' : v >= 1e9 ? (v / 1e9).toFixed(2) + ' GB' : v >= 1e6 ? (v / 1e6).toFixed(1) + ' MB' : (v / 1e3).toFixed(0) + ' KB';
// `esc` is for text AND for quoted attribute values (`title="${esc(x)}"`, `href="${esc(u)}"`): it escaped only
// `& < >` until 18 November, so a quote in a name could close the attribute and add one (audit 2.4). `"` and `'`
// are now escaped too. Every caller puts the result in HTML text or a quoted attribute, never in a <script> or
// a URL, so the extra entities decode back to the same characters in the browser.
const ESC: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
export const esc = (s: unknown): string => String(s).replace(/[&<>"']/g, (c) => ESC[c]);
/** An href built from API or model data (a tool result's link, a registry's source URL): kept only when it is
 *  an http(s) URL or a site-relative path, otherwise `#`. `javascript:` and `data:` links never reach the page
 *  (18 November, audit 2.4). It does not escape: wrap the result in `esc()` when building an HTML string. */
export const safeHref = (url: unknown): string => {
  const u = typeof url === 'string' ? url.trim() : '';
  return /^https?:\/\//i.test(u) || /^\/(?![/\\])/.test(u) || u.startsWith('#') ? u : '#';
};
// `get` and `postJSON` are the long-standing names for lib/api.ts's client (18 November): a failed request
// throws instead of returning the error JSON as the panel's data, otherwise a 500 reads as "no voyage of
// this size", no data, and the viewer is told something false (10 November). A 200 body that carries `error`
// (the fitouts, the cleaning audit: still computing) is left to the panel by `get`; `postJSON` throws on it.
export const get = <T = any>(u: string): Promise<T> => api.get<T>(u);
export const postJSON = async <T = any>(url: string, body: unknown): Promise<T> => {
  const d = await api.post<any>(url, body);
  if (d && d.error) throw new Error(d.error);
  return d as T;
};
export const log10 = (v: number): number | null => (v > 0 ? Math.log10(v) : null);
export const mean = (a: number[]): number | null => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
// a signed value with its sign always shown: "+0.42", "−0.10" (as the leaderboard and the chains read it)
export const signed = (v: number | null | undefined, d = 2): string => (v == null ? '–' : `${v >= 0 ? '+' : ''}${fmt(v, d)}`);
// A size by the name it is shown by (21 November, Justin: "rename the 9m the 6m", then "so we'll need to rename the 6m
// to 7m"): its key stays "9m" in the store, the run ids and the files (backend/thorp/models/sizes.py), and everything a
// reader sees says "7m"; "6m" still opens it. A preset variant keeps its tail ("9m-h4" -> "7m-h4"). The 1m and the 21m
// are retired the same day: their history still reads.
// The 300k is shown as the 400k and the new top rung, key '500m', as the 0.5B (21 November, the same afternoon).
// 26 November: the 50m is shown as the 70m (its 8 x 640 hull measured 66.6M); the key stays "50m"
export const SIZE_SHOWN: Record<string, string> = { '300k': '400k', '9m': '7m', '500m': '0.5B', '50m': '70m' };
export const SIZE_KEY: Record<string, string> = { '6m': '9m', '7m': '9m', '400k': '300k', '0.5B': '500m', '70m': '50m' };
export const sizeName = (preset: string | null | undefined): string => {
  const p = String(preset || '');
  const i = p.indexOf('-');
  const head = i < 0 ? p : p.slice(0, i);
  return (SIZE_SHOWN[head] || head) + (i < 0 ? '' : p.slice(i));
};
// a model size in parameters: "7m", "1.2B", "350M", "0.6B"
export const fmtParams = (n: number | null | undefined): string =>
  n == null ? '–' : n >= 1e12 ? `${(n / 1e12).toFixed(n >= 1e13 ? 0 : 1)}T`
    : n >= 1e9 ? `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)}B`
    : n >= 1e6 ? `${Math.round(n / 1e6)}M`
    : `${Math.round(n / 1e3)}k`;
// a model's short name from its Hugging Face path: "Qwen/Qwen3-0.6B" -> "Qwen3 0.6B"
export const shortModel = (m: string | null | undefined): string =>
  (m || '').split('/').pop()!.replace(/-(\d+)bit$/, ' $1-bit').replace('Qwen3-', 'Qwen3 ');
// a book's year as a fifty-year period label: 1891 -> "1850–1899", before 1500 -> "before 1500"
export const periodOf = (y: number | null | undefined): string =>
  y == null ? 'undated' : y < 1500 ? 'before 1500' : `${Math.floor(y / 50) * 50}–${Math.floor(y / 50) * 50 + 49}`;
// currency & GPU hour formatters shared across settings/billing panels
export const fmtAud = (n: number): string => `A$${n.toFixed(2)}`;
export const fmtUsd = (n: number): string => `US$${n.toFixed(2)}`;
export const fmtHours = (h: number): string => (h < 0.1 && h > 0 ? '<0.1h' : `${h.toFixed(1)}h`);
