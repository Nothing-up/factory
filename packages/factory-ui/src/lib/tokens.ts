// The page's CSS tokens (global.css :root) as values a script can use. CSS and inline styles use var(--x)
// directly; a canvas chart (ECharts) cannot read var(), so it asks here. Call these at draw time, not at
// module load: the server renders the islands, and there is no document there.
// Read from the body, not :root (19 November, the carving): a carved page (<Layout carved>) re-points the base tokens on
// its body, and a chart on it has to draw in those. Anywhere else the body inherits :root's values, so nothing changes.

/** A token's value, as the browser holds it: `tok('accent')` is '#e3b341', `tok('fs-xs')` is '11px'. */
export const tok = (n: string): string => getComputedStyle(document.body).getPropertyValue('--' + n).trim();

/** A type step as a number of pixels, for a chart's fontSize: `fs('xs')` is 11. */
export const fs = (step: string): number => parseFloat(tok('fs-' + step));

/** A token's colour at a given opacity, as the rgba() string a canvas understands. */
export const tint = (n: string, a: number): string => {
  const h = tok(n).replace('#', '');
  const f = h.length === 3 ? h.replace(/./g, '$&$&') : h;
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(f.slice(i, i + 2), 16));
  return `rgba(${r}, ${g}, ${b}, ${a})`;
};

/** A font weight as a number, for a chart's fontWeight: `fw('semi')` is 600. */
export const fw = (step: string): number => parseInt(tok('fw-' + step), 10);
