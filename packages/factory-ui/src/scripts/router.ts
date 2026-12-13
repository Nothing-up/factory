// The dashboard's navigation, extracted from the view monolith (scripts/dashboard.ts) and typed.
// Pure logic only: the hash router, the canonical addresses and the tab constants (UI.md, "Navigation").
// Nothing here touches the DOM or the module state in dashboard.ts, so it can be unit-tested and reused
// by the multi-page split.
//
// 18 November: `route` answers only the three pages its callers ask about (a size 'rung', a 'ship', the
// 'runs-section'); every other address is {page: 'sizes'}. The voyages, discoveries, leaderboard,
// governance, bet, shelves, harbours and foreign branches, the bare-hash tail (#rung-x, #betting) and the
// constants only they read (STAB_EL, SECTION_NAV, GVIEWS, OLD_SHIP, ETABS, DSUBS) were dead: the pages
// are paths now, each island reads its own address, and the callers (size-page.ts, ship-page.ts,
// RunsPage.tsx) always pass a '/' path. Three voyage branches were also unreachable behind an earlier one.

import { sizeName } from '../lib/format';

export interface Rung {
  name: string;
  preset: string;
  [key: string]: unknown;
}

export const slugOf = (r: { name: string }): string =>
  r.name.toLowerCase().replace(/^the\s+/, '').replace(/[^a-z0-9]+/g, '-');

// classes renamed (old address name -> new; server.py CLASS_RENAMES): either name opens the size,
// and the address is rewritten to the size's current name
export const CLASS_RENAMES: Record<string, string> = {
  seedling: 'towing-tank', keel: 'towing-tank', pan: 'towing-tank', faces: 'towing-tank',
  proxy: 'measured-mile', pilot: 'measured-mile', augustus: 'measured-mile', bettor: 'explorer', summit: 'trader',
  speller: 'sea-trial', stylist: 'coasting-run', // 12 Nov: the 9m is the sea trial, the 21m the coasting run
  paragraph: 'bodkin', // 15 Nov: the 50m is the bodkin, the first arrow
}; // 11 Nov: the 300k is the towing tank (was Faces, and Pan before it), the 1m the measured mile (was Augustus)
export const CLASS_ALIASES: Record<string, string> = Object.fromEntries(
  Object.entries(CLASS_RENAMES).flatMap(([a, b]) => [[a, b], [b, a]]),
);

// the size page's tabs; 'sops', 'fitouts', 'goals' and 'waypoints' are retired aliases kept so their
// old addresses still resolve (sizeAddress opens them: charters for the first two, training for the
// last two, 15 November)
export const MTABS = ['overview', 'charters', 'fleet', 'goals', 'training', 'scoring', 'release', 'waypoints', 'sops', 'fitouts', 'bet'];
export const STABS = ['betting', 'books', 'languages', 'sieves', 'attention', 'traits', 'chat'];
export const WSUBS = ['expected', 'envelope', 'stars'];
export const SSUBS = ['maths', 'ask', 'language', 'shapes', 'number', 'physics', 'life', 'return', 'logic', 'versus'];
// the Overview's sub-pages: one per relation of the logic deck (2026-11-08)
export const OSUBS = ['order', 'cause', 'membership', 'proportion', 'counterfactual'].map((x) => 'logic-' + x);

export interface Route {
  page: string;
  [key: string]: unknown;
}

// A rung is addressed by its preset (its size, the canonical identifier) or by its class slug (an old
// alias the page resolves and rewrites to the preset); both live on the ships page.
const RUNG_PRESETS = new Set(['400k', '300k', '1m', '6m', '7m', '9m', '21m', '70m', '50m', '0.5B', '500m', '125m', '250m', '100m', '350m',
  'towing-tank', 'measured-mile', 'sea-trial', 'coasting-run', 'faces', 'pan', 'augustus', 'speller', 'stylist', 'paragraph', 'invention', 'trader']); // 'faces', 'pan', 'augustus', 'speller' and 'stylist' are old addresses

export function route(h: string): Route {
  if (h.startsWith('/')) {
    const [a, b, c] = h.slice(1).split('/');
    if ((a === 'sizes' || a === 'classes') && b) { const d = h.slice(1).split('/')[3]; return { page: 'rung', rung: b, mtab: MTABS.includes(c) ? c : 'overview', wsub: WSUBS.includes(d) ? d : 'expected', ssub: SSUBS.includes(d) ? d : 'maths', osub: c === 'overview' && OSUBS.includes(d) ? d : null }; }
    if (a === 'models' && b) return { page: 'rung', rung: b, mtab: MTABS.includes(c) ? c : 'overview' };
    if (a === 'ships' && b === 'all') return { page: 'runs-section' };
    if (a === 'ships' && b && RUNG_PRESETS.has(b)) {
      // a preset is a rung, and a rung lives on the ships page: one address for both
      const d = h.slice(1).split('/')[3];
      return { page: 'rung', rung: b, mtab: MTABS.includes(c) ? c : 'overview', wsub: WSUBS.includes(d) ? d : 'expected',
               ssub: SSUBS.includes(d) ? d : 'maths', osub: c === 'overview' && OSUBS.includes(d) ? d : null };
    }
    if (a === 'ships' && b) {
      const d = h.slice(1).split('/')[3];
      if (STABS.includes(c)) return { page: 'ship', ship: decodeURIComponent(b), sailing: null, stab: c };
      return { page: 'ship', ship: decodeURIComponent(b), sailing: c ? decodeURIComponent(c) : null, stab: STABS.includes(d) ? d : 'betting' };
    }
    return { page: 'sizes' };
  }
  return { page: 'sizes' };
}

// a size's address is the name it is shown by: the 9m's is /ships/7m, and /ships/9m and /ships/6m are rewritten to it (21 November)
export const modelHash = (r: { name: string; preset?: string; shown?: unknown }, mt = 'overview', sub: string | null = null): string =>
  `/ships/${(typeof r.shown === 'string' && r.shown) || sizeName(r.preset) || slugOf(r)}${mt === 'overview' && !sub ? '' : '/' + mt}${mt === 'waypoints' && sub && sub !== 'expected' ? '/' + sub : ''}${mt === 'scoring' && sub && sub !== 'maths' ? '/' + sub : ''}${mt === 'overview' && sub ? '/' + sub : ''}`;

export const shipHash = (key: string, sailing: string | null = null, st = 'betting'): string =>
  `/ships/${key}${sailing ? '/' + encodeURIComponent(sailing) : ''}${st === 'betting' ? '' : '/' + st}`;
