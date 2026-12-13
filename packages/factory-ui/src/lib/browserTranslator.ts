// The UI's own translator, run in the visitor's browser (17 November, Justin: "actually let's use PLaMo 3 Translate
// 0.8B ... a settings page for the browser models ... a tab for the UI's internal models").
//
// PLaMo 3 Translate is Preferred Networks' translation-specialised model: 0.8B parameters, 53 languages, a glossary
// and context, and a GGUF build for llama.cpp. Here it runs through wllama (llama.cpp in WebAssembly, with WebGPU
// offload when the browser has it), ~547 MB at Q4_K_M, downloaded once and cached.
//
// PLaMo speaks PFML3, its own prompt format: a fixed frame, the source text, and the target language code, with an
// optional glossary. The prompt is built here rather than through a chat template, so the site's names and {0}
// placeholders are held: the other names as glossary terms that must come back unchanged, and the site's own name
// as a glossary pair whose item is the language's signed name (thorp/translate.py site_name, signed 17 November in
// docs/research/plamo-localised-names.md). The shared tidying and faithfulness check (lib/translatorText.ts) still decides
// whether an answer is kept.
//
// Since 10 December PLaMo is the fallback: the site's own text is shipped translated (lib/siteLanguage.ts), and PLaMo
// translates only what those files do not hold, when the reader asks. PLAMO_LANGS is the set the site asks it for
// (12 of the site's 14: not Greek or Traditional Chinese), kept here to guard what is asked of it. A failure is said in
// the pill; the server has no translator.
//
// The wasm is the site's own one-byte patch of wllama 3.13.0's (public/models/wllama-3.13.0.wasm, and
// WLLAMA-WASM.md beside it says why): wllama's glue dumps every reply as strict UTF-8 JSON, so a translation that
// ends mid multi-byte character (PLaMo spells Burmese and friends with byte-fallback tokens) throws inside the wasm,
// and every reader saw wllama's own "GLUE" magic as "Invalid typed array length: 1163217991". The patch dumps with
// nlohmann's replacement handler instead of throwing; tidy() strips the U+FFFD that replaces a cut byte.

import { budget, faithful, placeholders, tidy, type TargetLanguage } from './translatorText';
import { requestPersistentStorage } from './translationMemory';

export const BROWSER_MODEL = 'pfnet/plamo-3-translate-0.8b-GGUF';
export const BROWSER_MODEL_URL = `https://huggingface.co/${BROWSER_MODEL}`;
export const PREFERRED_NETWORKS_URL = 'https://www.preferred.jp/en/';
export const BROWSER_MODEL_LABEL = 'PLaMo 3 Translate 0.8B';
export const BROWSER_MODEL_SIZE = '547 MB'; // the Q4_K_M default; browserModelSize() is the chosen quant's
export const BROWSER_MODEL_NOTE =
  'Preferred Networks’ translation-specialised model: 0.8B parameters, 53 languages, a glossary and context, under '
  + 'the PLaMo Community Licence. The site’s own text is translated ahead of time; PLaMo translates the rest, if you '
  + 'ask, in this browser, so the text never leaves the page.';
export const BROWSER_EVENT = 'thorp:browser-translator';

// The GGUF quantisation the browser runs. PLaMo ships four builds; the site defaults to Q4_K_M and the browser-models
// settings page can pick a lighter one. Decode on a phone is CPU-bound, so a lighter quant is a smaller download and a
// little faster at the cost of care, worst in the byte-fallback scripts (Burmese and friends). Each quant is its own
// download and cache; choosing one deletes the other builds from this browser (25 November).
export interface PlamoQuant {
  key: string; // the persisted choice
  file: string; // the GGUF file on the Hub
  tag: string; // the name llama.cpp gives it
  size: string; // the download, in the site's MB (MiB) convention
  note: string; // what it trades
}

export const PLAMO_QUANTS: ReadonlyArray<PlamoQuant> = [
  { key: 'q4_k_m', file: 'plamo-3-translate-0.8b-Q4_K_M.gguf', tag: 'Q4_K_M', size: '547 MB', note: 'the default: the maker’s 4-bit build' },
  { key: 'q3_k_m', file: 'plamo-3-translate-0.8b-Q3_K_M.gguf', tag: 'Q3_K_M', size: '464 MB', note: 'smaller and a little faster, a little less careful' },
  { key: 'q2_k',   file: 'plamo-3-translate-0.8b-Q2_K.gguf',   tag: 'Q2_K',   size: '391 MB', note: 'smallest and fastest, roughest — rare scripts worst' },
];

const QUANT_KEY = 'thorp.translate.quant';
const PHONE_GPU_KEY = 'thorp.translate.phonegpu';
const BENCH_KEY = 'thorp.translate.bench';

/** The quant the browser runs now: the settings page's choice, or the default Q4_K_M. */
export function translationQuant(): PlamoQuant {
  let key = 'q4_k_m';
  try { key = localStorage.getItem(QUANT_KEY) || key; } catch { /* blocked */ }
  return PLAMO_QUANTS.find((q) => q.key === key) ?? PLAMO_QUANTS[0];
}

/** The GGUF file for the chosen quant. */
export function browserModelFile(): string { return translationQuant().file; }

/** The download size for the chosen quant. */
export function browserModelSize(): string { return translationQuant().size; }

/** Choose a quant. The old weights are deleted from this browser's cache once any load in flight has settled, so
 *  trying all three builds does not leave 1.4 GB of GGUFs behind (25 November). */
export function chooseTranslationQuant(key: string): PlamoQuant {
  const q = PLAMO_QUANTS.find((x) => x.key === key);
  if (!q) throw new Error(`${key} is not one of the PLaMo quants`);
  try { localStorage.setItem(QUANT_KEY, q.key); } catch { /* blocked */ }
  const inFlight = loading;
  unloadBrowserTranslator(); // a model loaded from the old quant must not serve the new choice
  void (inFlight ? inFlight.catch(() => undefined) : Promise.resolve()).then(pruneOtherQuants);
  return q;
}

/** Delete every PLaMo build this browser is not running. The chosen file is never touched; a switch made mid-download
 *  waits for that download to settle. A failed delete only means the old copy stays cached. */
async function pruneOtherQuants(): Promise<void> {
  try {
    const { CacheManager } = await import('@wllama/wllama');
    const cache = new CacheManager();
    const keep = browserModelFile();
    for (const q of PLAMO_QUANTS) {
      if (q.file === keep) continue;
      try {
        await cache.delete(`https://huggingface.co/${BROWSER_MODEL}/resolve/main/${q.file}`);
      } catch { /* this build was never downloaded */ }
    }
  } catch { /* the cache API is unavailable: the old build stays */ }
}

/** Whether a phone tries WebGPU instead of the CPU threads. On by default — the showcase is a small model on the
 *  phone's own GPU — and the settings page can force the CPU path for comparison. */
export function phoneGpu(): boolean {
  try { return localStorage.getItem(PHONE_GPU_KEY) !== 'off'; } catch { return true; }
}
export function choosePhoneGpu(on: boolean): void {
  try { localStorage.setItem(PHONE_GPU_KEY, on ? 'on' : 'off'); } catch { /* blocked */ }
  forceCpu = !on; // turning the GPU back on clears a runtime fallback the phone's GPU earned earlier
  unloadBrowserTranslator();
}

/** Whether each completion logs its decode timing to the console, for benchmarking CPU against WebGPU. */
export function benchTranslator(): boolean {
  try { return localStorage.getItem(BENCH_KEY) === 'on'; } catch { return false; }
}
export function chooseBenchTranslator(on: boolean): void {
  try { localStorage.setItem(BENCH_KEY, on ? 'on' : 'off'); } catch { /* blocked */ }
}

/** The site's own name in English, the record every page is written in. A language's signed name for it comes from
 *  the site's server (thorp/translate.py `site_name`), and the pair is the one glossary entry with a translation:
 *  the English in, the signed name out. */
export const SITE_NAME = 'Nothing Up';

/** The model's languages the site offers: exactly s5.languages (migration j2p5f8c1b4e7 cleaned the store to these
 *  43). `translateInBrowser` refuses any other code. */
export const PLAMO_LANGS: ReadonlySet<string> = new Set([
  'ar', 'de', 'en', 'es', 'fr', 'hi', 'it', 'ja', 'ne', 'pa', 'tl', 'vi', 'zh',
]);

export class BrowserLanguageUnsupported extends Error {
  constructor(code: string) {
    super(`PLaMo 3 Translate does not name ${code}; the page stays in English.`);
    this.name = 'BrowserLanguageUnsupported';
  }
}

/** The engine gave no answer at all, as opposed to a translation that was refused. wllama reports every exception
 *  thrown inside llama.cpp as `RangeError: Invalid typed array length: <n>`, because the word where it expects the
 *  reply's length still holds the request's "GLUE" magic (0x45554C47, which is 1163217991) when the engine throws
 *  instead of replying. That number is the frame, not a size or a fault of the text, so it is replaced here with
 *  something a reader can act on; llama.cpp's own reason is printed to the browser's console by wllama. */
export class BrowserEngineFailed extends Error {
  constructor(detail: string) {
    super(`the engine failed to answer and left no translation (${detail}). The reason it gave is in this browser’s console; try again restarts it.`);
    this.name = 'BrowserEngineFailed';
  }
}

/** Whether a thrown error is the engine failing rather than the text being refused. The last two are what the other
 *  sequences see when one of them has already replaced the model: they are waiting for the same restart, not blocked. */
export function isEngineFailure(e: unknown): boolean {
  const message = String((e as Error)?.message ?? e);
  return /Invalid typed array length|wllama has crashed|reload the module|loadModel\(\) is not yet called/i.test(message);
}

/** The one context every sequence draws on. PLaMo's own attention window is 2048 tokens, and wllama shares one KV
 *  cache between all sequences (kv_unified), so the context must hold the whole pool at once or the engine refuses a
 *  string that would have fitted on its own. 2048 a sequence, 8192 for the four a fast browser runs. */
export const CONTEXT_PER_SEQUENCE = 2048;
export const CONTEXT_MAX = 8192;

/** The tokens to load the model with: one window per sequence, capped. */
export function contextTokens(sequences = translationWorkers()): number {
  return Math.min(CONTEXT_MAX, Math.max(CONTEXT_PER_SEQUENCE, sequences * CONTEXT_PER_SEQUENCE));
}

export interface BrowserProgress {
  state: 'idle' | 'loading' | 'ready' | 'error';
  loaded: number; // bytes downloaded (0 when the event carries no size)
  total: number; // bytes in all
  why?: string;
}

export interface BrowserStatus {
  supported: boolean;
  loaded: boolean;
  loading: boolean;
  why: string | null;
}

type WllamaRuntime = InstanceType<typeof import('@wllama/wllama').Wllama>;

interface NavigatorWithHints extends Navigator {
  userAgentData?: { mobile?: boolean };
  deviceMemory?: number;
}

let runtime: WllamaRuntime | null = null;
let loading: Promise<WllamaRuntime> | null = null;
let lastError: string | null = null;
let runningOnGpu = false; // whether the loaded model offloaded to WebGPU (for the benchmark line)
let forceCpu = false; // a phone whose WebGPU generation failed stays on CPU for the session
let lastSpeed: { tps: number; gpu: boolean } | null = null; // the last decode's speed, for the progress pill

/** The last decode's tokens-per-second and whether it ran on the GPU, or null before any string is translated. */
export function translatorSpeed(): { tps: number; gpu: boolean } | null {
  return lastSpeed;
}

/** Whether this browser can run the model at all. WebGPU is the requirement: 0.8B on WASM alone would make a page
 *  wait far too long, so a browser without it is offered the server or a box model instead. */
export function browserSupported(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator;
}

export function browserTranslatorLoaded(): boolean {
  return runtime !== null;
}

export function browserTranslatorStatus(): BrowserStatus {
  return { supported: browserSupported(), loaded: runtime !== null, loading: loading !== null, why: lastError };
}

/** Whether the weights are already in this browser's cache, even if this page has not loaded them. wllama keeps
 *  them in the origin's OPFS under a SHA-1 of the resolved file URL (cache-manager.ts's urlToFileName), and writes
 *  the `__metadata__` file only once a download has finished. */
export async function browserTranslatorCached(): Promise<boolean> {
  try {
    if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory || !crypto?.subtle) return false;
    const file = browserModelFile();
    const url = `https://huggingface.co/${BROWSER_MODEL}/resolve/main/${file}`;
    const digest = await crypto.subtle.digest('SHA-1', new TextEncoder().encode(url));
    const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
    const key = `${hex}_${file}`;
    const root = await navigator.storage.getDirectory();
    const cache = await root.getDirectoryHandle('cache');
    try {
      const meta = await (await cache.getFileHandle(`__metadata__${key}`)).getFile();
      const info = JSON.parse(await meta.text()) as { originalSize?: number };
      if (Number(info?.originalSize) > 0) return true;
    } catch { /* no metadata: an older cache may still hold the file */ }
    try {
      return (await (await cache.getFileHandle(key)).getFile()).size > 0;
    } catch {
      return false;
    }
  } catch {
    return false;
  }
}

function emit(p: BrowserProgress): void {
  if (typeof window !== 'undefined') window.dispatchEvent(new CustomEvent<BrowserProgress>(BROWSER_EVENT, { detail: p }));
}

function report(onProgress: ((p: BrowserProgress) => void) | undefined, p: BrowserProgress): void {
  emit(p);
  onProgress?.(p);
}

/** Load the model now (the language picker does this), reporting the download as it goes. A loaded model is reused;
 *  a load already in flight is shared rather than started twice. */
export async function warmBrowserTranslator(onProgress?: (p: BrowserProgress) => void): Promise<void> {
  await ensure(onProgress);
}

/** Whether this is a phone (20 November, Justin: translation "basically freezes the site on my nothing phone 2a").
 *  A phone's GPU also draws the screen, so four sequences of PLaMo on WebGPU starve it and the page stops answering.
 *  A phone now runs one sequence on its GPU when it has one (the showcase), else four CPU threads; it is loaded only
 *  when a string is not already in the browser's cache, and the settings page can force the CPU path (phoneGpu). */
export function isPhone(): boolean {
  if (typeof navigator === 'undefined') return false;
  const hint = (navigator as NavigatorWithHints).userAgentData?.mobile;
  if (typeof hint === 'boolean') return hint;
  const coarse = typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches;
  return coarse && /Android|iPhone|iPod|Mobile/i.test(navigator.userAgent);
}

/** How many translation sequences this browser can usefully keep in flight: more on a GPU and a many-core
 *  machine, fewer where memory is small, one on a phone. PLaMo's context is shared by these sequences (kv_unified). */
export function translationWorkers(): number {
  if (typeof navigator === 'undefined') return 1;
  if (isPhone()) return 1;
  const cores = Number(navigator.hardwareConcurrency || 4);
  const memory = Number((navigator as NavigatorWithHints).deviceMemory || 8);
  const gpu = 'gpu' in navigator;
  let n = gpu ? Math.min(4, Math.max(2, Math.floor(cores / 2))) : (cores >= 8 ? 2 : 1);
  if (memory <= 4) n = Math.min(n, 2);
  if (memory <= 2) n = 1;
  return Math.max(1, n);
}

async function ensure(onProgress?: (p: BrowserProgress) => void): Promise<WllamaRuntime> {
  if (runtime) return runtime;
  if (loading) return loading;
  if (!browserSupported()) {
    throw new Error('This browser does not have WebGPU, so PLaMo cannot run here. Try a browser that has it.');
  }
  report(onProgress, { state: 'loading', loaded: 0, total: 0 });
  loading = (async () => {
    // wllama and its wasm are imported only now: the page's first load never carries them. The wasm URL is the
    // site's own patched copy (see the header); the config keeps the CDN's shape with the default pointed at it.
    const { Wllama } = await import('@wllama/wllama');
    const { default: WasmFromCDN } = await import('@wllama/wllama/esm/wasm-from-cdn.js');
    const w = new Wllama({ ...WasmFromCDN, default: '/models/wllama-3.13.0.wasm' }, { parallelDownloads: 3 });
    const progressCallback = (e: { loaded?: number; total?: number }) => {
      const loaded = Number(e?.loaded ?? 0);
      const total = Number(e?.total ?? 0);
      if (Number.isFinite(loaded) && Number.isFinite(total) && total > 0) {
        report(onProgress, { state: 'loading', loaded, total });
      }
    };
    const workers = translationWorkers();
    const onPhone = isPhone();
    // a phone runs one sequence at a time, so its GPU can draw the screen and translate without starving it; the
    // settings page can force the CPU path instead. A phone whose WebGPU generation failed stays on CPU (forceCpu).
    const gpuOnPhone = onPhone && phoneGpu() && !forceCpu && w.isSupportWebGPU?.();
    const load = {
      progressCallback,
      // the pool shares this context, so it is sized for every sequence at once rather than for one of them
      n_ctx: contextTokens(workers),
      useCache: true,
      n_parallel: workers,
      // on a phone give the decode four CPU threads (it is the showcase); on WebGPU two is enough for the rest
      n_threads: onPhone ? (gpuOnPhone ? 2 : 4) : Math.max(1, Math.min(8, Math.floor(Number(navigator.hardwareConcurrency || 4) / 2))),
      n_gpu_layers: gpuOnPhone || (!onPhone && w.isSupportWebGPU?.()) ? 99 : 0,
    };
    void requestPersistentStorage(); // the weights and the page's translation memory are worth keeping
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const file = browserModelFile();
      try {
        await w.loadModelFromHF({ repo: BROWSER_MODEL, file }, load);
        runningOnGpu = load.n_gpu_layers > 0;
      } catch (e) {
        // a GPU that cannot take all the layers still has the CPU path; try it once before giving up
        try { await w.exit(); } catch { /* not loaded */ }
        if (!load.n_gpu_layers) throw e;
        await w.loadModelFromHF({ repo: BROWSER_MODEL, file }, { ...load, n_gpu_layers: 0 });
        runningOnGpu = false;
      }
      // a quant chosen while the weights were downloading must not be the one that runs
      if (browserModelFile() === file) break;
      try { await w.exit(); } catch { /* not loaded */ }
      if (attempt === 2) throw new Error('the quantisation kept changing while the model loaded; choose it again');
    }
    runtime = w;
    lastError = null;
    report(onProgress, { state: 'ready', loaded: 0, total: 0 });
    return w;
  })().catch((e: unknown) => {
    lastError = String(e instanceof Error ? e.message : e);
    report(onProgress, { state: 'error', loaded: 0, total: 0, why: lastError });
    throw e;
  }).finally(() => {
    loading = null;
  });
  return loading;
}

/** Free the weights and the GPU memory (choosing English, or letting the browser translator go). */
export function unloadBrowserTranslator(): void {
  const had = runtime;
  runtime = null;
  lastError = null;
  try { void had?.exit?.(); } catch { /* the worker may already be gone */ }
  emit({ state: 'idle', loaded: 0, total: 0 });
}

/** Free the model so the next call loads it again from the browser's cache. Used when the engine failed: a
 *  llama.cpp exception can leave the wasm and its sequences unusable, and a page that has been blocked deserves a
 *  real start rather than the same dead model. */
export function restartBrowserTranslator(): void {
  unloadBrowserTranslator();
}

let recovering: Promise<WllamaRuntime> | null = null;

/** A fresh model after the engine failed. One restart is shared, so four sequences failing together do not each
 *  unload the model; a sequence that failed on an already-replaced model gets the new one as it is. */
async function engineAfterFailure(dead: WllamaRuntime): Promise<WllamaRuntime> {
  if (runtime && runtime !== dead) return runtime;
  if (!recovering) {
    recovering = (async () => {
      unloadBrowserTranslator();
      return ensure();
    })().finally(() => { recovering = null; });
  }
  return recovering;
}

/** Translate English strings in this browser, each asked alone, with the same retry as a box's model.
 *  `siteName` is this language's signed name for the site itself: where the English name appears, the answer is
 *  refused unless the signed name came back. `stopped` is read between strings and between attempts: a language
 *  chosen mid-pass ends the old work there. `onTranslated` fires for each accepted string, so the page can change
 *  as the work arrives rather than after a chunk. */
export async function translateInBrowser(
  lang: TargetLanguage,
  sources: string[],
  glossary: string[],
  siteName = '',
  onOne?: (done: number, total: number) => void,
  stopped?: () => boolean,
  onTranslated?: (source: string, translation: string) => void,
): Promise<{ translations: Record<string, string>; missed: string[] }> {
  if (!PLAMO_LANGS.has(lang.code)) throw new BrowserLanguageUnsupported(lang.code);
  let w = await ensure();
  // the pool the model was loaded for: it decides how much of the shared context one string may use
  const sequences = translationWorkers();
  const translations: Record<string, string> = {};
  const missed: string[] = [];
  let done = 0;
  let next = 0;
  // Several sequences share the model's context, so the page translates as many strings as the browser can take.
  // Each worker takes the next source: the page's priority order is preserved and the first completions still land first.
  const worker = async (): Promise<void> => {
    for (;;) {
      if (stopped?.()) return;
      const index = next++;
      if (index >= sources.length) return;
      const source = sources[index];
      let got: string | null = null;
      const names = glossary.filter((g) => source.includes(g));
      const terms = [...new Set([...names, ...placeholders(source)])];
      // the site's own name is the one term that carries a translation: this language's signed name
      const named = source.includes(SITE_NAME) && siteName !== '' && siteName !== SITE_NAME;
      const pairs: Array<[string, string]> = terms.map((t) => [t, t]);
      if (named) pairs.push([SITE_NAME, siteName]);
      const prompt = plamoPrompt(lang, source, pairs);
      for (let attempt = 0; attempt < 2; attempt += 1) {
        if (stopped?.()) return;
        let raw: string;
        try {
          raw = await complete(w, prompt, outputBudget(source, prompt, sequences));
        } catch (e) {
          // the engine answered nothing: one fresh model and one more ask, then the page blocks with the reason. A
          // phone that failed while on WebGPU is reloaded on the CPU path (forceCpu), so the showcase never dies.
          if (attempt === 0 && isEngineFailure(e) && !stopped?.()) {
            if (runningOnGpu) forceCpu = true;
            w = await engineAfterFailure(w);
            continue;
          }
          throw e;
        }
        if (stopped?.()) return;
        const t = tidy(source, raw);
        if (t && faithful(source, t, glossary) && (!named || t.includes(siteName))) { got = t; break; }
      }
      if (stopped?.()) return;
      if (got) {
        translations[source] = got;
        onTranslated?.(source, got);
      } else missed.push(source);
      onOne?.(++done, sources.length);
    }
  };
  const workers = Math.max(1, Math.min(sequences, sources.length));
  await Promise.all(Array.from({ length: workers }, () => worker()));
  return { translations, missed };
}

/** How many tokens one string may generate: its share of the shared context, less the prompt that carries it. The
 *  prompt is English prose and the frame's own markers, so three characters to a token, and the ceiling is the same
 *  budget a single sequence was always given. A string whose prompt is huge keeps the 48-token floor rather than a
 *  negative ask; if even that does not fit, the engine says so and the pass reports it. */
function outputBudget(source: string, prompt: string, sequences: number): number {
  const share = Math.floor(contextTokens(sequences) / sequences);
  const promptTokens = Math.ceil(prompt.length / 3) + 8;
  return Math.max(48, Math.min(budget(source), share - promptTokens));
}

/** PFML3, PLaMo's prompt format: dataset → (glossary) → input → output with the target language. Each pair is the
 *  index (the term as it appears) and the item (what it must come back as): equal for a name kept as written, the
 *  English name and its signed translation for the site's own. */
function plamoPrompt(lang: TargetLanguage, source: string, pairs: Array<[string, string]>): string {
  const gloss = pairs.length
    ? `<|plamo:tag|>glossary${pairs.map(([index, item]) => `<|plamo:index|>${index}<|plamo:item|>${item}`).join('')}`
    : '';
  return '<|plamo:tag|>dataset<|plamo:msg|>translation'
    + gloss
    + `<|plamo:tag|>input<|plamo:msg|>${source}`
    + `<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>${lang.code}<|plamo:msg|>`;
}

/** One string, greedily, alone. The model emits <|plamo:tag|> (or <|plamo:bos|>) when it is done. A failure is
 *  unmasked here, so no caller ever mistakes wllama's frame for a fault in the page's text. */
async function complete(w: WllamaRuntime, prompt: string, maxTokens: number): Promise<string> {
  try {
    const res = await w.createCompletion({
      prompt,
      max_tokens: maxTokens,
      temperature: 0,
      top_k: 1,
      stop: ['<|plamo:tag|>', '<|plamo:bos|>'],
    });
    const t = res?.timings;
    const tps = t?.predicted_per_second
      ?? (t?.predicted_n && t?.predicted_ms ? (1000 * t.predicted_n) / t.predicted_ms : undefined);
    if (tps !== undefined) lastSpeed = { tps, gpu: runningOnGpu };
    if (benchTranslator()) {
      console.info(`[plamo] ${tps !== undefined ? `${tps.toFixed(1)} tok/s` : 'no timing'} on ${runningOnGpu ? 'webgpu' : 'cpu'}`, t ?? '');
    }
    return String(res?.choices?.[0]?.text ?? '');
  } catch (e) {
    throw unmask(e);
  }
}

/** The engine's own words when it failed, with the request frame taken out of them. Anything else (a real refusal,
 *  an error from our own code) is passed through untouched. */
function unmask(e: unknown): unknown {
  if (!(e instanceof Error) || e instanceof BrowserEngineFailed || !isEngineFailure(e)) return e;
  return new BrowserEngineFailed(e.message);
}
