// The site's language (13 November, Justin: a language option in the chat terminal that translates the whole site).
//
// Shipped first (10 December, Justin: "Yes, build it"): the site's own text is translated ahead of time and shipped
// as public/i18n/<code>.json, a key (lib/translationKeys.ts) to its translation, made from the build by
// scripts/i18n-extract.ts (i18n/README.md says how). A page in another language reads that file and is written at
// once, with nothing downloaded but the file. What the file does not hold (text an island fetches, a leaderboard row,
// a chart label, anything new since the last run) stays in English, and the pill offers PLaMo 3 Translate, run in
// this browser, for the rest: the reader's choice ('thorp.translate.model'), never a download started by a menu pick.
// PLaMo names 12 of the 14 languages; Greek and Traditional Chinese have the shipped text only.
//
// What follows from 13 to 25 November is the PLaMo path, now the opt-in fallback.
//
// The English on the page is the record. This puts a view of it into the language the Liberty Machine holds (S5,
// s5.site_language): every text node and the placeholder, title, aria-label and alt attributes are translated here, a
// few at a time, and the answer is written over the page. The English is remembered beside each node, so choosing
// English puts every word back. Nothing here writes a translation anywhere but the screen and this browser's own
// storage, and nothing is sent to the site's server: it holds the choice and the list of languages, not the text.
//
// The first screen is translated first; the rest waits for a scroll or for the page to have been idle for a while
// (25 November), so a long page is readable in seconds instead of after every sentence on it. A page's translations
// are kept in IndexedDB (lib/translationMemory.ts), shared by every page in this origin; localStorage is only the
// synchronous seed that lets a returning reader see the language before the database has answered.
//
// The store's languages are the 14 picked for the site's readers (10 December, migration k8t3r4n5s6l7), each with a
// shipped file; a PLaMo failure is said in the pill and what it was asked for stays in English.
//
// Left alone: code, the chat transcript (what was said stays what was said), the language picker (each language in its
// own), numbers, identifiers and anything marked translate="no" or data-no-translate.

import {
  BROWSER_MODEL_LABEL, PLAMO_LANGS, SITE_NAME, browserModelSize, browserTranslatorCached, browserTranslatorLoaded,
  isEngineFailure, isPhone, restartBrowserTranslator, translateInBrowser, translatorSpeed,
  translationWorkers, unloadBrowserTranslator, warmBrowserTranslator, type BrowserProgress,
} from './browserTranslator';
import { PUBLIC_EDITION } from './edition';
import { flushMemory, loadMemory, remember, requestPersistentStorage, type MemoryScope } from './translationMemory';
import PUBLIC_LANGUAGES from '../data/languages.json';
import { ATTRS, NO_ATTRS, SKIP, norm, templatise, worthTranslating } from './translationKeys';

export { templatise, worthTranslating } from './translationKeys';

// One model at a time: the page pass and a chart's labels queue behind each other, because wllama answers one
// completion at a time. The queue never rejects (a failed caller sees its own error).
let modelQueue: Promise<unknown> = Promise.resolve();
function queuedTranslate(...args: Parameters<typeof translateInBrowser>): ReturnType<typeof translateInBrowser> {
  const run = modelQueue.then(() => translateInBrowser(...args));
  modelQueue = run.catch(() => undefined);
  return run;
}

let active: SiteTranslator | null = null;

export interface Language {
  code: string;
  name: string;
  native_name: string;
  rtl: boolean;
  is_source: boolean;
  site_name?: string; // this language's signed name for the site (s5.languages.site_name)
}

export interface LanguageState {
  language: Language & { chosen_by?: string; chosen_at?: string | null };
  languages: Language[];
  translator: { model: string; glossary?: string[]; site_name?: string };
}

export interface Progress {
  code: string;
  state: 'idle' | 'loading' | 'working' | 'blocked';
  done: number;
  total: number;
  loaded?: number; // bytes downloaded while state is 'loading'
  size?: number; // bytes in all
  why?: string;
  speed?: number; // the model's last decode, tokens a second (once the first string lands)
  device?: 'gpu' | 'cpu'; // where that decode ran
  waiting?: boolean; // the first screen is done; the rest waits for a scroll or an idle page
  left?: number; // strings on the page the shipped file does not hold, left in English (the model is not on)
  offer?: boolean; // PLaMo could translate them and the reader has not said yes or no
}

// The reader's answer to PLaMo for what the shipped file does not hold: 'on', 'off', or not asked yet.
const MODEL_KEY = 'thorp.translate.model';
export const MODEL_EVENT = 'thorp:translate-model';

export function modelChoice(): 'on' | 'off' | null {
  try {
    const v = localStorage.getItem(MODEL_KEY);
    return v === 'on' || v === 'off' ? v : null;
  } catch { return null; }
}

/** Whether PLaMo is to translate what the shipped file does not hold, in this language. */
function modelOn(code: string): boolean {
  return code !== 'en' && PLAMO_LANGS.has(code) && modelChoice() === 'on';
}

/** The reader said yes: ask before the first download, then let the page's translator use PLaMo for the rest. */
export async function takeModelOffer(): Promise<boolean> {
  if (!(await browserTranslatorCached())) {
    void requestPersistentStorage();
    const phone = isPhone();
    const { ask } = await import('./ask');
    const go = await ask({
      title: `Download ${BROWSER_MODEL_LABEL} (${browserModelSize()})?`,
      body: phone
        ? 'It is downloaded once and runs on this phone, for the text the site has not translated ahead of time. New text is translated slowly.'
        : 'It is downloaded once into this browser and runs on this computer, for the text the site has not translated ahead of time, so nothing you read is sent anywhere.',
      ok: 'Download it',
    });
    if (!go) return false;
  }
  try { localStorage.setItem(MODEL_KEY, 'on'); } catch { /* blocked: this page only */ }
  window.dispatchEvent(new CustomEvent(MODEL_EVENT, { detail: { on: true } }));
  translator()?.retry();
  return true;
}

/** The reader said no: the rest stays in English and the pill stops offering. Undone from the browser-models page. */
export function declineModel(): void {
  try { localStorage.setItem(MODEL_KEY, 'off'); } catch { /* blocked */ }
  window.dispatchEvent(new CustomEvent(MODEL_EVENT, { detail: { on: false } }));
  translator()?.refresh();
}

/** Forget the answer, so the pill offers PLaMo again (the browser-models page). */
export function resetModelChoice(): void {
  try { localStorage.removeItem(MODEL_KEY); } catch { /* blocked */ }
  translator()?.refresh();
}

// The shipped translations, one file a language, fetched once a page and shared by every island through `window`.
type ShipBridge = Map<string, Promise<Map<string, string>>>;
function shipBridge(): ShipBridge {
  if (typeof window === 'undefined') return new Map();
  const w = window as unknown as { __thorpShipped?: ShipBridge };
  return (w.__thorpShipped ??= new Map());
}

/** This language's shipped translations (public/i18n/<code>.json): empty when there is no file or it cannot be read. */
export function shippedTranslations(code: string): Promise<Map<string, string>> {
  const cache = shipBridge();
  let p = cache.get(code);
  if (!p) {
    p = fetch(`/i18n/${code}.json`)
      .then((r) => (r.ok ? r.json() : {}))
      .then((o) => new Map(Object.entries(o as Record<string, string>)))
      .catch(() => new Map<string, string>());
    cache.set(code, p);
  }
  return p;
}

// What a page met that the shipped file does not hold, for the next run of the extractor: `window.__thorpMissing()`
// in the console lists it (the language's keys, sorted), so text an island draws after load can join i18n/extra.json.
const missingKeys = new Map<string, Set<string>>();
if (typeof window !== 'undefined') {
  (window as unknown as { __thorpMissing?: () => string[] }).__thorpMissing = () => {
    const all = new Set<string>();
    for (const s of missingKeys.values()) for (const k of s) all.add(k);
    return [...all].sort();
  };
}

function translator(): SiteTranslator | null {
  return active ?? (typeof window !== 'undefined' ? (window as Window & { __thorpTranslator?: SiteTranslator | null }).__thorpTranslator ?? null : null);
}

export const LANGUAGE_EVENT = 'thorp:language';
export const LANGUAGE_SET_EVENT = 'thorp:language-set';
export const PROGRESS_EVENT = 'thorp:translate-progress';

const KEEP_LANG = 'thorp.language';
// One request carries two strings per sequence the browser can run: the queue sees the modal's priority copy first.
const CHUNK = Math.max(4, Math.min(16, translationWorkers() * 2));
// A visitor's own language (19 November: a visitor who picked a language from the cog was told "log in to see this",
// because since the 18 November audit only the owner may POST /api/language, and that choice is the whole site's).
// A pick the server refuses with a 401 is kept here instead, in this browser only, and laid over the site's language
// on every page; the site's language for everyone else is untouched. The owner's own pick, which the server takes,
// clears it, so the owner sees the language they set.
const VISITOR_LANG = 'thorp.language.visitor';

function visitorLanguage(): string | null {
  try { return localStorage.getItem(VISITOR_LANG); } catch { return null; }
}

/** The site's state with this browser's own language laid over it, when it has one the site offers. The site's name
 *  goes with it (20 November): the translator's `site_name` is the site's language's, so a visitor's own language
 *  brings its own row's signed name, or none, never the English one to be translated freely ("Nada" in Spanish). */
function withVisitorLanguage(state: LanguageState, code = visitorLanguage()): LanguageState {
  const own = code ? state.languages.find((l) => l.code === code) : undefined;
  if (!own) return state;
  const siteName = own.code === state.language.code ? state.translator.site_name : own.site_name ?? '';
  return {
    ...state,
    language: { ...own, chosen_by: 'this browser', chosen_at: null },
    translator: { ...state.translator, site_name: siteName },
  };
}

// The public edition (20 November, Justin: "Yes, show it"): the site has no API behind it, so the languages are the
// store's list as built (data/languages.json, written from GET /api/language with English as the site's language) and
// every choice is the visitor's own, in this browser.
const PUBLIC_STATE = PUBLIC_EDITION ? (PUBLIC_LANGUAGES as LanguageState) : null;

// The database's rows for each language, once read: switching back to a language applies them synchronously, and
// every island shares this module-level cache.
const dbMemory = new Map<string, { page: Map<string, string>; chart: Map<string, string> }>();
const hydrating = new Set<string>();

// A first screen with a little of the next one, measured from the viewport: enough that a normal scroll does not
// meet English, without translating a page the reader never goes down.
const FIRST_SCREEN = 0.6;
// How long a quiet page waits before it translates the rest on its own; a scroll, a wheel or a touch starts it at
// once. A phone waits longer: its decode is the slowest, and the reader has usually decided by then whether to stay.
const idleBeforeRest = (): number => (isPhone() ? 30_000 : 15_000);

const WAKE_EVENTS: ReadonlyArray<[string, AddEventListenerOptions]> = [
  ['scroll', { passive: true, capture: true }],
  ['wheel', { passive: true }],
  ['touchmove', { passive: true }],
];

// Every island is bundled with its own copy of this module, so a module-level cache is not shared between
// them (five `/api/language` GETs on one page load). The page's copy lives on `window`, and each island's
// import reaches the same cache and the same in-flight promise.
type LangBridge = { cache?: LanguageState; inflight?: Promise<LanguageState> };
const langBridge = (): LangBridge => {
  if (typeof window === 'undefined') return {};
  const w = window as unknown as { __thorpLang?: LangBridge };
  return (w.__thorpLang ??= {});
};

export async function fetchLanguage(): Promise<LanguageState> {
  if (PUBLIC_STATE) return withVisitorLanguage(PUBLIC_STATE);
  const bridge = langBridge();
  if (bridge.cache) return withVisitorLanguage(bridge.cache);
  if (!bridge.inflight) {
    bridge.inflight = fetch('/api/language')
      .then(async (r) => {
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
        const data = (await r.json()) as LanguageState;
        bridge.cache = data;
        return data;
      })
      .finally(() => { bridge.inflight = undefined; });
  }
  return withVisitorLanguage(await bridge.inflight);
}

/** Put the site into a language and tell every listener. The owner's pick is the site's (the Liberty Machine records
 *  it); a visitor's, which the server refuses with a 401, is this browser's alone. */
export async function chooseLanguage(code: string): Promise<LanguageState> {
  // a pick downloads nothing but the language's shipped file (10 December): PLaMo is asked for, and its download
  // announced, only when the reader takes the pill's offer for what that file does not hold (takeModelOffer)
  const r = PUBLIC_STATE ? null : await fetch('/api/language', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ code, by: 'Justin' }) });
  let state: LanguageState;
  if (!r || r.status === 401) {
    state = withVisitorLanguage(await fetchLanguage(), code);
    if (state.language.code !== code) throw new Error(`${code} is not one of the site's languages`);
    try { localStorage.setItem(VISITOR_LANG, code); } catch { /* blocked: the page changes now and forgets on the next */ }
  } else {
    const body = await r.json();
    if (!r.ok) throw new Error(body?.error || `${r.status}`);
    try { localStorage.removeItem(VISITOR_LANG); } catch { /* blocked */ }
    langBridge().cache = body as LanguageState;
    state = body as LanguageState;
  }
  try { localStorage.setItem(KEEP_LANG, code); } catch { /* blocked */ }
  window.dispatchEvent(new CustomEvent(LANGUAGE_EVENT, { detail: state }));
  return state;
}

/** The languages to offer: the store's list, the 14 picked for the site's readers, each with a shipped file
 *  (10 December, migration k8t3r4n5s6l7). */
export function offeredLanguages(state: LanguageState | null): Language[] {
  return state ? state.languages : [];
}

type Applied = { src: string; tr: string };

export class SiteTranslator {
  private code = 'en';
  private rtl = false;
  private lang: Language | null = null; // its names, for a box's prompt
  private glossary: string[] = []; // the names a translation keeps as written (thorp/translate.py GLOSSARY)
  private siteName = ''; // this language's signed name for the site itself (thorp/translate.py site_name)
  private memo = new Map<string, string>();
  private chartMemo = new Map<string, string>();
  private shipped = new Map<string, string>(); // this language's shipped file: read before PLaMo's memory
  private shippedCode = ''; // the language `shipped` is for, once its file has answered
  private dirty = new Map<MemoryScope, Map<string, string>>([['page', new Map()], ['chart', new Map()]]);
  private text = new Map<Text, Applied>();
  private attr = new Map<Element, Map<string, Applied>>();
  private failed = new Set<string>();
  private observer: MutationObserver | null = null;
  private timer = 0;
  private saveTimer = 0;
  private running = false;
  private again = false;
  private warming = false;
  private blocked: string | null = null;
  private done = 0; // strings finished in this language's session, for a count that does not restart at a resume
  private waiting = false; // the first screen is done; the rest waits for a scroll or an idle page
  private restAllowed = false; // a scroll or the idle timer has let the rest go
  private wakeArmed = false;
  private wakeTimer = 0;
  private progress: Progress = { code: 'en', state: 'idle', done: 0, total: 0 };

  constructor() {
    active = this;
    // the chart island can be a separate module instance in dev; the page's translator is the one that knows
    if (typeof window !== 'undefined') {
      (window as Window & { __thorpTranslator?: SiteTranslator | null }).__thorpTranslator = this;
      window.addEventListener('pagehide', this.onPageHide);
    }
  }

  private observe(): void {
    if (this.observer || typeof document === 'undefined' || !document.body) return;
    this.observer = new MutationObserver(() => this.soon());
    this.observer.observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: [...ATTRS] });
  }

  private unobserve(): void {
    this.observer?.disconnect();
    this.observer = null;
    window.clearTimeout(this.timer);
    this.disarmRest();
  }

  /** The rest of the page is not translated yet: begin it on a scroll, a wheel or a touch, or once the page has been
   *  idle for IDLE_BEFORE_REST. The pass that calls this has already asked for the first screen. */
  private armRest(): void {
    this.waiting = true;
    if (this.wakeArmed || typeof window === 'undefined') return;
    this.wakeArmed = true;
    for (const [event, options] of WAKE_EVENTS) window.addEventListener(event, this.continueRest, options);
    document.addEventListener('visibilitychange', this.onVisibility);
    this.wakeTimer = window.setTimeout(this.continueRest, idleBeforeRest());
  }

  private disarmRest(): void {
    this.waiting = false;
    if (!this.wakeArmed) return;
    this.wakeArmed = false;
    if (typeof window === 'undefined') return;
    window.clearTimeout(this.wakeTimer);
    for (const [event, options] of WAKE_EVENTS) window.removeEventListener(event, this.continueRest, options);
    document.removeEventListener('visibilitychange', this.onVisibility);
  }

  private readonly continueRest = (): void => {
    // an idle background tab does not spend the phone's battery on text nobody is reading; it starts when the reader
    // comes back (visibilitychange)
    if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
    if (!this.wakeArmed) return;
    this.disarmRest();
    this.restAllowed = true;
    this.soon();
  };

  private readonly onVisibility = (): void => {
    if (document.visibilityState === 'visible' && this.waiting && this.wakeArmed) this.continueRest();
  };

  start(): void {
    if (this.code !== 'en') this.observe();
  }

  stop(): void {
    this.unobserve();
    this.saveNow();
    if (typeof window !== 'undefined') window.removeEventListener('pagehide', this.onPageHide);
  }

  /** A page that is going away writes its last chunk now: the 800 ms localStorage timer and the 400 ms IndexedDB
   *  batch would not get their turn. */
  private readonly onPageHide = (): void => {
    this.saveNow();
    flushMemory();
  };

  /** The names a translation keeps as written, from the site's server. */
  setGlossary(names: string[] | undefined): void { if (names?.length) this.glossary = names; }

  /** The signed name this language gives the site itself: the browser asks PLaMo for it as a glossary pair, the
   *  English in and the signed name out. A name that arrives or changes takes back what was written without it, so
   *  the name on the page is always the signed one (20 November). */
  setSiteName(name: string | undefined): void {
    const next = name || '';
    if (next === this.siteName) return;
    this.siteName = next;
    for (const [node, a] of this.text) {
      if (!a.src.includes(SITE_NAME)) continue;
      if (node.isConnected && node.data === a.tr) node.data = a.src;
      this.text.delete(node);
    }
    for (const [el, m] of this.attr) {
      for (const [attr, a] of m) {
        if (!a.src.includes(SITE_NAME)) continue;
        if (el.isConnected && el.getAttribute(attr) === a.tr) el.setAttribute(attr, a.src);
        m.delete(attr);
      }
    }
  }

  /** Whether a remembered translation of a string naming the site carries this language's signed name: one made
   *  before the name was known (a free translation, "Nada") is asked for again. */
  private namesTheSite(k: string, tr: string): boolean {
    return !k.includes(SITE_NAME) || this.siteName === SITE_NAME || tr.includes(this.siteName);
  }

  /** The language to show now. English restores the page; another starts translating it. A change of language
   *  restores the English record first, so the new pass translates from the source rather than skipping nodes that
   *  still hold the old language's text. */
  set(code: string, rtl = false, lang?: Language): void {
    if (lang) this.lang = lang;
    const changed = code !== this.code;
    if (!changed && !this.blocked) { this.soon(); return; }
    if (changed) {
      // the old language's last chunk belongs under its own code
      this.saveNow();
      this.saveChart();
    }
    this.code = code;
    this.rtl = rtl;
    // a change of language starts the first screen again, and the old page's deferred work is not the new page's
    this.disarmRest();
    this.restAllowed = false;
    this.done = 0;
    // the browser translator is loaded at the choice, not on the first string: the download and the load overlap
    // the page's own scan, and the pill can say what is happening before anything is asked to be translated
    // on a phone the model is loaded only when the pass finds a string the cache does not hold (isPhone)
    if (code !== 'en') {
      this.observe();
      if (modelOn(code) && !isPhone()) void this.warm(); // only when the reader has said yes to PLaMo
    } else {
      this.unobserve();
      this.cool();
    }
    this.blocked = null;
    this.failed.clear();
    this.memo = this.load(code);
    this.chartMemo = this.loadChart(code);
    this.shipped = new Map();
    this.shippedCode = '';
    // what the database kept beyond localStorage's 3,000 strings arrives a moment later and is written in then
    if (code !== 'en') { this.hydrate(code); void this.ship(code); }
    document.documentElement.lang = code;
    document.documentElement.dir = rtl && code !== 'en' ? 'rtl' : 'ltr';
    if (changed) this.restore();
    this.say({ code, state: 'idle', done: 0, total: 0 });
    window.dispatchEvent(new CustomEvent(LANGUAGE_SET_EVENT, { detail: { code } }));
    if (code !== 'en') this.soon();
  }

  /** Read this language's shipped file, then write the page from it. Until it has answered a pass waits rather than
   *  asking PLaMo for text the file may hold. */
  private async ship(code: string): Promise<void> {
    const m = await shippedTranslations(code);
    if (this.code !== code) return;
    this.shipped = m;
    this.shippedCode = code;
    this.soon();
  }

  /** The reader's answer to PLaMo changed: say what the page now holds, and translate on if the answer was yes. */
  refresh(): void {
    if (this.code !== 'en') this.soon();
  }

  /** A translation this language already has: the shipped file first, then what PLaMo made in this browser. */
  private known(k: string): string | undefined {
    const shipped = this.shipped.get(k);
    if (shipped !== undefined) return shipped;
    const have = this.memo.get(k);
    return have !== undefined && this.namesTheSite(k, have) ? have : undefined;
  }

  retry(): void {
    // an engine that failed is replaced rather than asked again: a llama.cpp exception can leave the wasm and its
    // sequences unusable, so `try again` gives the page a model that has not already failed
    if (this.blocked && isEngineFailure(this.blocked)) restartBrowserTranslator();
    this.blocked = null;
    this.failed.clear();
    this.disarmRest();
    this.restAllowed = false;
    this.done = 0;
    if (modelOn(this.code)) void this.warm();
    else this.cool();
    this.soon();
  }

  /** Load the browser model in the background, reporting the download; a failure is said in the pill (the next page
   *  does not wait on it) and `try again` asks once more. */
  private async warm(): Promise<void> {
    if (this.warming) return;
    this.warming = true;
    const code = this.code;
    try {
      await warmBrowserTranslator((p: BrowserProgress) => {
        if (this.code !== code || p.state !== 'loading') return;
        this.say({ code, state: 'loading', done: 0, total: 0, loaded: p.loaded, size: p.total, why: p.why });
      });
    } catch (e) {
      // not fatal: the pass below meets the same failure and blocks with its reason
      if (this.code === code) console.warn('the browser translator could not load', e);
    } finally {
      this.warming = false;
    }
  }

  /** Free the browser model when the site goes back to English. */
  private cool(): void {
    if (browserTranslatorLoaded()) unloadBrowserTranslator();
  }

  private say(p: Progress): void {
    const s = translatorSpeed();
    this.progress = {
      ...p,
      ...(this.waiting ? { waiting: true } : {}),
      ...(s ? { speed: s.tps, device: s.gpu ? 'gpu' : 'cpu' } : {}),
    };
    window.dispatchEvent(new CustomEvent(PROGRESS_EVENT, { detail: this.progress }));
  }

  private load(code: string): Map<string, string> {
    return this.seed(`thorp.tr.v2.${code}`, dbMemory.get(code)?.page);
  }

  private loadChart(code: string): Map<string, string> {
    return this.seed(`thorp.chart.v2.${code}`, dbMemory.get(code)?.chart);
  }

  /** The synchronous store, then the database's rows already read for this language. localStorage keeps the last
   *  3,000 strings a language so the language is on the page before IndexedDB has answered. */
  private seed(keyName: string, stored?: Map<string, string>): Map<string, string> {
    const memo = new Map<string, string>();
    try {
      // v2: a translation now puts the language's signed name in for the site's own (17 November); the older cache
      // still holds the English name and is left where it is
      const raw = localStorage.getItem(keyName);
      if (raw) for (const [source, tr] of Object.entries(JSON.parse(raw) as Record<string, string>)) memo.set(source, tr);
    } catch { /* blocked or broken */ }
    if (stored) for (const [source, tr] of stored) if (!memo.has(source)) memo.set(source, tr);
    return memo;
  }

  /** Read this language's translations from IndexedDB (25 November). They are laid over the seed and written to the
   *  page without asking PLaMo again; anything the old localStorage seed has that the database does not is migrated
   *  into it. A blocked database leaves the seed in charge. */
  private hydrate(code: string): void {
    if (dbMemory.has(code) || hydrating.has(code)) return;
    hydrating.add(code);
    void Promise.all([loadMemory(code, 'page'), loadMemory(code, 'chart')])
      .then(([page, chart]) => {
        hydrating.delete(code);
        const cur = dbMemory.get(code) ?? { page: new Map<string, string>(), chart: new Map<string, string>() };
        for (const [source, tr] of page) if (!cur.page.has(source)) cur.page.set(source, tr);
        for (const [source, tr] of chart) if (!cur.chart.has(source)) cur.chart.set(source, tr);
        dbMemory.set(code, cur);
        if (this.code !== code) return;
        let gained = false;
        for (const [source, tr] of cur.page) if (!this.memo.has(source)) { this.memo.set(source, tr); gained = true; }
        for (const [source, tr] of cur.chart) if (!this.chartMemo.has(source)) { this.chartMemo.set(source, tr); gained = true; }
        const missingPage: Array<[string, string]> = [];
        for (const [source, tr] of this.memo) if (!cur.page.has(source)) missingPage.push([source, tr]);
        if (missingPage.length) remember(code, 'page', missingPage);
        const missingChart: Array<[string, string]> = [];
        for (const [source, tr] of this.chartMemo) if (!cur.chart.has(source)) missingChart.push([source, tr]);
        if (missingChart.length) remember(code, 'chart', missingChart);
        if (gained) this.soon();
      })
      .catch(() => hydrating.delete(code));
  }

  /** One accepted translation: in this page's map, and in IndexedDB for every page after it. localStorage is
   *  written later and only as the seed (save), so a chunk does not serialise 3,000 entries on the main thread. */
  private note(scope: MemoryScope, source: string, tr: string): void {
    const memo = scope === 'page' ? this.memo : this.chartMemo;
    memo.set(source, tr);
    this.dirty.get(scope)!.set(source, tr);
    remember(this.code, scope, [[source, tr]]);
  }

  private save(): void {
    if (typeof window === 'undefined' || this.saveTimer) return;
    this.saveTimer = window.setTimeout(() => { this.saveTimer = 0; this.saveNow(); }, 800);
  }

  private saveNow(): void {
    if (typeof window === 'undefined') return;
    window.clearTimeout(this.saveTimer);
    this.saveTimer = 0;
    const dirty = this.dirty.get('page')!;
    if (!dirty.size) return;
    try {
      const entries = [...this.memo.entries()].slice(-3000);
      localStorage.setItem(`thorp.tr.v2.${this.code}`, JSON.stringify(Object.fromEntries(entries)));
      dirty.clear();
    } catch { /* full or blocked: IndexedDB still has them */ }
  }

  private saveChart(): void {
    if (!this.dirty.get('chart')!.size) return;
    try {
      localStorage.setItem(`thorp.chart.v2.${this.code}`, JSON.stringify(Object.fromEntries(this.chartMemo)));
      this.dirty.get('chart')!.clear();
    } catch { /* full or blocked: IndexedDB still has them */ }
  }

  /** Translate strings a chart paints into a canvas. Uses the same model and language as the page, but its own
   *  memo and cache: a chart label has no text node to write back to. Returns only translations this language has. */
  translateStrings(sources: string[], cb: (map: Record<string, string>) => void): void {
    const code = this.code;
    const out: Record<string, string> = {};
    const missing: string[] = [];
    for (const source of sources) {
      const hit = this.shipped.get(source) ?? this.shipped.get(norm(source)) ?? this.chartMemo.get(source);
      if (hit !== undefined) out[source] = hit;
      else missing.push(source);
    }
    if (missing.length && code !== 'en') {
      const seen = missingKeys.get(code) ?? missingKeys.set(code, new Set()).get(code)!;
      for (const m of missing) seen.add(m);
    }
    if (!missing.length || !modelOn(code)) { cb(out); return; }
    const lang = this.lang ?? { code, name: code, native_name: code };
    queuedTranslate(lang, missing, this.glossary, this.siteName, undefined, () => this.code !== code)
      .then((body) => {
        if (this.code !== code) return;
        for (const [source, tr] of Object.entries(body.translations || {})) {
          this.note('chart', source, tr);
          out[source] = tr;
        }
        this.saveChart();
        cb(out);
      })
      .catch(() => cb(out));
  }

  /** English back on the page: each node still showing what was written over it is given its own words again (a node
   *  React has since changed is already English and is left). */
  private restore(): void {
    for (const [node, a] of this.text) if (node.isConnected && node.data === a.tr) node.data = a.src;
    for (const [el, m] of this.attr) for (const [name, a] of m) if (el.isConnected && el.getAttribute(name) === a.tr) el.setAttribute(name, a.src);
    this.text.clear();
    this.attr.clear();
  }

  private soon(): void {
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => void this.pass(), 150);
  }

  /** Every translatable thing on the page not already in the chosen language, by its English: how to write the answer
   *  back to each place, and how far the nearest of them is from the screen (the ones in view are asked for first). */
  private scan(): Map<string, { writes: Array<(tr: string) => void>; dist: number }> {
    const found = new Map<string, { writes: Array<(tr: string) => void>; dist: number }>();
    if (this.code === 'en') return found;
    const add = (src: string, at: Element | null, put: (tr: string) => void) => {
      const [k, nums] = templatise(norm(src));
      if (!worthTranslating(k)) return;
      const write = (tr: string) => put(nums.length ? tr.replace(/\{(\d+)\}/g, (_, i) => nums[+i] ?? '') : tr);
      // the site's name is never translated freely: until this language's signed name is known it stays in English,
      // and the name alone (the wordmark) is the signed name itself, with no model asked
      if (k.includes(SITE_NAME) && !this.siteName) return;
      if (k === SITE_NAME) { write(this.siteName); return; }
      const have = this.known(k);
      if (have !== undefined) { write(have); return; }
      if (this.failed.has(k)) return;
      let top = 0;
      if (at) {
        if (at.closest('[data-translate-first]')) top = -1;
        else {
          const r = at.getBoundingClientRect();
          top = r.bottom < 0 ? -r.bottom : r.top > window.innerHeight ? r.top - window.innerHeight : 0;
        }
      }
      const got = found.get(k);
      if (got) { got.writes.push(write); got.dist = Math.min(got.dist, top); } else found.set(k, { writes: [write], dist: top });
    };
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) => (n.parentElement && !n.parentElement.closest(SKIP) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT),
    });
    for (let n = walker.nextNode() as Text | null; n; n = walker.nextNode() as Text | null) {
      const node = n;
      const had = this.text.get(node);
      if (had && node.data === had.tr) continue; // ours already
      const src = node.data;
      add(src, node.parentElement, (tr) => {
        if (!node.isConnected) return;
        const lead = src.match(/^\s*/)![0];
        const tail = src.match(/\s*$/)![0];
        const out = lead + tr + tail;
        this.text.set(node, { src, tr: out });
        if (node.data !== out) node.data = out;
      });
    }
    for (const el of document.body.querySelectorAll<HTMLElement>(ATTRS.map((a) => `[${a}]`).join(','))) {
      // an input's own placeholder is wanted; only what it sits inside can rule it out
      if (el.closest(NO_ATTRS)) continue;
      for (const name of ATTRS) {
        const v = el.getAttribute(name);
        if (!v) continue;
        const had = this.attr.get(el)?.get(name);
        if (had && v === had.tr) continue;
        add(v, el, (tr) => {
          if (!el.isConnected) return;
          (this.attr.get(el) ?? this.attr.set(el, new Map()).get(el)!).set(name, { src: v, tr });
          if (el.getAttribute(name) !== tr) el.setAttribute(name, tr);
        });
      }
    }
    return found;
  }

  /** How far below the viewport, in pixels, a string may sit and still be part of the first screen. */
  private firstScreen(): number {
    if (typeof window === 'undefined') return 0;
    return Math.max(0, (window.innerHeight || 0) * FIRST_SCREEN);
  }

  private async pass(): Promise<void> {
    if (this.code === 'en') return; // English: restore() has already put the page back
    if (this.shippedCode !== this.code) return; // the shipped file has not answered; ship() starts a pass when it does
    if (this.blocked) { this.scan(); return; } // the model failed, but text already known (cached) still goes in
    if (this.running) { this.again = true; return; }
    this.running = true;
    const code = this.code;
    try {
      do {
        this.again = false;
        const todo = this.scan(); // writes everything already known as it finds it
        if (!todo.size || this.blocked) break;
        if (!modelOn(code)) {
          // the shipped file is all this language has here: the rest stays in English, and the pill says how much
          // and offers PLaMo where it can help and the reader has not answered
          const seen = missingKeys.get(code) ?? missingKeys.set(code, new Set()).get(code)!;
          for (const k of todo.keys()) seen.add(k);
          this.say({ code, state: 'idle', done: 0, total: 0, left: todo.size, offer: PLAMO_LANGS.has(code) && modelChoice() === null });
          return;
        }
        const ordered = [...todo.keys()].sort((a, b) => todo.get(a)!.dist - todo.get(b)!.dist);
        // one count for the language's whole session: a pause and a resume do not send the reader back to zero
        const total = this.done + ordered.length;
        const margin = this.firstScreen();
        let i = 0;
        this.say({ code, state: 'working', done: this.done, total });
        for (; i < ordered.length && code === this.code; i += CHUNK) {
          // the first screen is asked for now; the rest waits for a scroll or an idle page (25 November)
          if (!this.restAllowed && todo.get(ordered[i])!.dist > margin) break;
          const chunk = ordered.slice(i, i + CHUNK);
          // PLaMo, in this browser. The site has no other translator, so a failure blocks the page in English with
          // its reason rather than trying a server or a box.
          const lang = this.lang?.code === code ? this.lang : { code, name: code, native_name: code };
          let body: { translations?: Record<string, string>; missed?: string[] };
          try {
            body = await queuedTranslate(lang, chunk, this.glossary, this.siteName, (oneDone) => {
              if (code === this.code) this.say({ code, state: 'working', done: this.done + oneDone, total });
            }, () => code !== this.code, (source, tr) => {
              if (code !== this.code) return;
              this.note('page', source, tr);
              for (const write of todo.get(source)?.writes || []) write(tr);
            });
          } catch (e) {
            if (code !== this.code) return;
            this.blocked = String((e as Error)?.message ?? e);
            this.say({ code, state: 'blocked', done: this.done, total, why: this.blocked });
            return;
          }
          if (code !== this.code) return;
          for (const [src, tr] of Object.entries(body.translations || {})) {
            if (!this.memo.has(src)) this.note('page', src, tr); // onTranslated above already keeps most of them
          }
          for (const m of body.missed || []) this.failed.add(m);
          this.done += chunk.length;
          this.scan(); // writes the new ones, and anything React has put on the page since
          this.save();
          this.say({ code, state: 'working', done: this.done, total });
        }
        if (code !== this.code) return;
        if (i < ordered.length && !this.restAllowed) {
          // the page is readable; the rest follows when the reader moves or the page has been quiet a while
          this.armRest();
          this.say({ code, state: 'working', done: this.done, total });
          return;
        }
      } while (this.again && code === this.code);
    } catch (e) {
      if (code !== this.code) return;
      this.blocked = String((e as Error)?.message ?? e);
      this.say({ code, state: 'blocked', done: this.done, total: 0, why: this.blocked });
      return;
    } finally {
      this.running = false;
      // a pass asked for while this one ran (a language chosen mid-flight) must not be lost when it exits
      if (this.again || code !== this.code) {
        this.again = false;
        this.soon();
      }
    }
    if (code === this.code && !this.blocked) this.say({ code, state: 'idle', done: this.done, total: this.done });
  }
}

/** A chart's labels, from the page's translator (its language, glossary and cache). No translator yet is no labels. */
export function translateChartStrings(
  sources: string[], cb: (map: Record<string, string>) => void,
): void {
  const t = active ?? (typeof window !== 'undefined' ? (window as Window & { __thorpTranslator?: SiteTranslator | null }).__thorpTranslator ?? null : null);
  if (!t) { cb({}); return; }
  t.translateStrings(sources, cb);
}
