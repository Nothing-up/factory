// The live readings' fallback (27 November, the public-launch audit's fix 1). Since 27 November the public site reads
// the leaderboard, the ladder, the records and their siblings only from `thorp dash` (lib/api.ts), so an API that is
// down, cold or not deployed left the record book, the site's front door, with nothing to show. A build step
// (scripts/api-snapshot.mjs, THORP_API=<the API>) now copies these reads into `public/snapshot/<name>.json`, and
// lib/api.ts answers from that copy, marked with its date, when the live read fails. The live API stays the
// authority: the copy is shown only when it cannot be reached, and it says how old it is.
//
// Pure, no imports: plain Node (type stripping) loads it in the snapshot script, Vite in the site.

/** The public reads with no parameters that the public pages show. Each must be on the API's PUBLIC_GET
 *  (backend/thorp/dash/auth.py); the slow ones (flagships, ~20 s and 2.7 MB) are left to the live API. */
export const SNAPSHOT_READS: readonly string[] = [
  'leaderboard',
  'fleet/leaderboard',
  'ladder',
  'records',
  'smoking_qwen',
  'heldout',
  'wings',
  'model_families',
  'model-market',
  'decisions',
  'knockout',
  'suit_ratings',
  'census',
  'scorecard',
  'chat/models',
  'governance/chamber',
  // the Library's front, Sources and Wings (9 December, the Library audit: the summary took 2.7 s warm and minutes
  // cold, so the page drew nothing until it came); the copy draws in under a second and the live answer replaces it
  'library/summary',
  'library_sources',
  'wings/library',
];

/** The read a URL names, when it is one of SNAPSHOT_READS asked with no query: `/api/chat/models` is `chat/models`. */
export const snapshotRead = (url: string): string | null => {
  if (!url.startsWith('/api/') || url.includes('?') || url.includes('#')) return null;
  const name = url.slice(5).replace(/\/+$/, '');
  return SNAPSHOT_READS.includes(name) ? name : null;
};

/** Where a read's copy is served: `chat/models` is /snapshot/chat__models.json (one flat folder). */
export const snapshotFile = (name: string): string => `${name.replace(/\//g, '__')}.json`;

/** A copy as the build step writes it: when the API computed it, and its body. */
export interface SnapshotCopy {
  as_of: string;
  read: string;
  body: unknown;
}
