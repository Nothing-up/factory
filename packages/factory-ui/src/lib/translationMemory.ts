// The page's translation memory, kept in IndexedDB (25 November, Justin: "do 2 and 3": a sentence is translated
// once, and every page in this origin can use the answer).
//
// localStorage already held the last 3,000 strings a language, and it is still the synchronous seed: a page applies
// what it knows before this database has answered, so a returning reader does not watch the English come back and
// then change. IndexedDB holds everything, across pages, without the 5 MB quota that made save() fail silently on a
// long page. A row is one (scope, language, source) → translation.
//
// Every failure is silent. Storage blocked (private mode, an old browser) only means the sentence is asked for
// again next time; it is never a reason for a page to fail.

export type MemoryScope = 'page' | 'chart';

interface Row {
  k: string; // "scope|code|source", the primary key
  code: string; // the language the translation is into
  scope: MemoryScope; // the page's text, or a chart's labels
  source: string; // the English that was asked
  tr: string; // what came back
  at: number; // when it was last written
}

const DB_NAME = 'thorp.translations';
const STORE = 'strings';
const INDEX = 'byCode';
const DB_VERSION = 1;

let opening: Promise<IDBDatabase | null> | null = null;

function open(): Promise<IDBDatabase | null> {
  if (opening) return opening;
  opening = new Promise((resolve) => {
    if (typeof indexedDB === 'undefined') { resolve(null); return; }
    let req: IDBOpenDBRequest;
    try { req = indexedDB.open(DB_NAME, DB_VERSION); } catch { resolve(null); return; }
    req.onupgradeneeded = () => {
      const db = req.result;
      const store = db.objectStoreNames.contains(STORE)
        ? req.transaction!.objectStore(STORE)
        : db.createObjectStore(STORE, { keyPath: 'k' });
      if (!store.indexNames.contains(INDEX)) store.createIndex(INDEX, ['code', 'scope'], { unique: false });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(null);
    req.onblocked = () => resolve(null);
  });
  return opening;
}

const key = (code: string, scope: MemoryScope, source: string): string => `${scope}|${code}|${source}`;

/** Every translation this language has for this scope. A blocked database is an empty memory, not an error. */
export async function loadMemory(code: string, scope: MemoryScope): Promise<Map<string, string>> {
  const db = await open();
  if (!db) return new Map();
  return new Promise((resolve) => {
    const out = new Map<string, string>();
    try {
      const tx = db.transaction(STORE, 'readonly');
      tx.onabort = () => resolve(out);
      const req = tx.objectStore(STORE).index(INDEX).openCursor(IDBKeyRange.only([code, scope]));
      req.onsuccess = () => {
        const cursor = req.result;
        if (!cursor) { resolve(out); return; }
        const row = cursor.value as Row;
        out.set(row.source, row.tr);
        cursor.continue();
      };
      req.onerror = () => resolve(out);
    } catch {
      resolve(out);
    }
  });
}

// One transaction per burst: a pass saves after every chunk, and the writes are coalesced here rather than each
// becoming its own transaction.
let pending = new Map<string, Row>();
let timer: ReturnType<typeof setTimeout> | null = null;

/** Remember translations in the background; the next page reads them without asking PLaMo again. */
export function remember(code: string, scope: MemoryScope, entries: Iterable<[string, string]>): void {
  const at = Date.now();
  let any = false;
  for (const [source, tr] of entries) {
    if (!source || !tr) continue;
    const k = key(code, scope, source);
    pending.set(k, { k, code, scope, source, tr, at });
    any = true;
  }
  if (!any || timer) return;
  timer = setTimeout(() => { timer = null; void flush(); }, 400);
}

async function flush(): Promise<void> {
  if (!pending.size) return;
  const rows = [...pending.values()];
  pending = new Map();
  const db = await open();
  if (!db) return;
  try {
    const tx = db.transaction(STORE, 'readwrite');
    const store = tx.objectStore(STORE);
    for (const row of rows) store.put(row);
    await new Promise<void>((resolve) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    });
  } catch {
    // the translation stays in this page's memory; the next visit asks again
  }
}

/** Write the batch now, for a page that is going away before the 400 ms timer would have run it. */
export function flushMemory(): void {
  if (timer) { clearTimeout(timer); timer = null; }
  void flush();
}

/** Ask the browser to keep this origin's storage — the weights (547 MB at Q4_K_M) and this memory — rather than
 *  evict it under pressure. Best called from a click, which is what choosing a language is. */
export async function requestPersistentStorage(): Promise<boolean> {
  try {
    if (typeof navigator === 'undefined' || !navigator.storage?.persist) return false;
    if (navigator.storage.persisted && await navigator.storage.persisted()) return true;
    return await navigator.storage.persist();
  } catch {
    return false;
  }
}
