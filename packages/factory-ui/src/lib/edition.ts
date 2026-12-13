// The two editions (13 November, Justin: "we'll need to start preparing the UI for a public launch, so a public
// version would exclude all Ends of Invention Orbital stuff for now and the settings"). One codebase builds both:
//
//   pnpm --dir frontend build                      the private dashboard, into backend/thorp/dash/static
//   PUBLIC_EDITION=1 pnpm --dir frontend build     the public site, into frontend/dist-public
//
// The public site keeps Masaq' Reach, Sleeper Service and the leaderboard. It leaves out Ends of Invention and everything
// behind it (its views, berths, shipyard, expeditions and queue, the Liberty Machine, the discoveries,
// every ship of our fleet, the bet) and the settings. This file is the one list of what is left out: the build
// drops those pages (astro.config.mjs, the public-edition integration), and the header, the breadcrumbs, the ⌘K
// palette and the orbital cards drop their links to them. Pure: no DOM, no React.

/** The build flag, written so the exact `import.meta.env.PUBLIC_EDITION` token stays in the source (astro.config.mjs
 *  replaces it with '1' or '' at build) while plain Node — the format test imports this module — does not throw on an
 *  undefined `import.meta.env`. */
const publicFlag = (): string => {
  try {
    return import.meta.env.PUBLIC_EDITION ?? '';
  } catch {
    return '';
  }
};

/** True when this build is the public site. astro.config.mjs defines it from the PUBLIC_EDITION env var ('1' or
 *  unset), so the server render and the islands read the same value. */
export const PUBLIC_EDITION: boolean = publicFlag() === '1';

/** The deployment mode (25 November, Justin: "two modes for the UI — internet facing, local facing"). It is a build
 *  and deploy flag, not a user setting: it selects the auth path, the database, what the terminal is served, which
 *  VSM surface mounts and which settings tabs exist. For now it is derived from PUBLIC_EDITION so the two names cannot
 *  disagree — a build that is public is internet-facing by definition; the private dashboard is local. When a
 *  `THORP_MODE` env var is added, this is the one place to read it. */
export type Mode = 'internet' | 'local';
export const MODE: Mode = PUBLIC_EDITION ? 'internet' : 'local';
export const isInternet: boolean = MODE === 'internet';
export const isLocal: boolean = MODE === 'local';

/** Every address the public site leaves out: a prefix covers itself and everything below it. Old aliases are
 *  listed too, since each one forwards into Ends of Invention or the settings. */
export const PRIVATE_PREFIXES: readonly string[] = [
  // Ends of Invention, our own orbital, and its two berths (at their orbital addresses and the old harbour ones). The
  // yard itself is PRIVATE_PATTERNS' first entry, since its factory is public.
  '/demiton',
  '/orbitals/demiton',
  '/orbitals/ends-of-invention',
  '/orbitals/schimint',
  '/orbitals/vavatch-end',
  '/harbours/demiton',
  '/harbours/ends-of-invention',
  '/harbours/schimint',
  '/harbours/vavatch-end',
  '/harbours/phaleron',
  '/harbours/piraeus',
  // the Reach's old discoveries address forwards into the fleet's discoveries (lib/discoveryPaths.ts)
  '/orbitals/masaq/discoveries',
  // the fleet's discoveries moved into Sleeper Service's museum (16 November)
  '/sleeper-service/discoveries',
  // Ends of Invention's views at their own addresses: the shipyard (and the berth), the expeditions and queue. The Library
  // (/library) is public since 22 November (Justin: "only the library should go to the public site and it can be
  // actually under the Information Network"); its old /shelves address and the yard's /ends-of-invention/library stay out.
  '/shipyard',
  '/shelves',
  '/expeditions',
  '/voyages',
  // our fleet: every ship and class, and the old class addresses that forward to them
  '/ships',
  '/sizes',
  '/classes',
  '/rung',
  // the Liberty Machine's old flat addresses (astro.config.mjs redirects them into Ends of Invention)
  '/liberty-machine',
  '/vsm',
  '/governance',
  // the old Discoveries addresses, which forward into Ends of Invention's
  '/discoveries',
  // the $100 bet: our fleet's own numbers
  '/bet',
  // operator settings: the disk, the store, the server, the cost, the switches, the keys, and the local chat model.
  // Local operator infrastructure console (moved from /settings to /admin/settings).
  '/admin',
  // Legacy local operator sub-paths under /settings.
  '/settings/server',
  '/settings/storage',
  '/settings/store',
  '/settings/cost',
  '/settings/switches',
  '/settings/keys',
  '/settings/chat',
  // the carving's pattern sheet: the yard's own reference for how a page is carved (styles/carving.css)
  '/carving',
  // the dashboard's login (lib/login.ts): it opens Ends of Invention's expeditions and Liberty Machine
  '/login',
  // working pages (2 December, the UI audit's third round: both were public and in the sitemap): the charter's parts
  // catalogue, which the yard's charter pages link to, and the WebGPU parity check (public/gpu-test.html)
  '/components',
  '/gpu-test',
];

/** Addresses the public site leaves out that are not one prefix: a country's Universities & schools tab (27 November,
 *  the public-launch audit's fix 4). It is the workshop campaign's lead list, with named people's addresses and titles,
 *  so it is the dashboard's own; the public build also never ships its files (astro.config.mjs, `educationWithheld`).
 *  Written as source strings so the layout's inline link guard can rebuild them in the browser. */
export const PRIVATE_PATTERNS: readonly string[] = [
  // Ends of Invention and everything under it except the factory (7 December, Justin: "the factory should be open to
  // anyone"): the Liberty Machine, the expeditions and the shipyard stay the dashboard's.
  '^/ends-of-invention(?:/(?!factory(?:/|$)).*)?$',
  '^/(?:orbitals/masaq|masaq|labs)/[a-z]{2,3}/education$',
];
const PRIVATE_RES = PRIVATE_PATTERNS.map((s) => new RegExp(s));

const clean = (path: string): string => {
  let p = String(path || '/').split(/[?#]/)[0];
  if (!p.startsWith('/')) p = '/' + p;
  if (p.length > 1) p = p.replace(/\/+$/, '');
  return p || '/';
};

/** True for an address the public site leaves out, in either edition (the build and the dev server ask it). */
export const isPrivatePath = (path: string): boolean => {
  const p = clean(path);
  return PRIVATE_PREFIXES.some((base) => p === base || p.startsWith(base + '/')) || PRIVATE_RES.some((re) => re.test(p));
};

/** True for an address this build does not have: always false in the private dashboard. */
export const hiddenHere = (path: string): boolean => PUBLIC_EDITION && isPrivatePath(path);
