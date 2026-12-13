// The four deployment size classifications shared across the Factory, Market Harbour and leaderboards:
// Edge (70M, ≤80M), Mobile Device (500M, 80M–500M), On-premise (1B, 500M–1.2B) and Cloud (>1B, >1.2B).
// Mobile was 80M–350M until 10 December, when it widened for Fred Emery, the 500m (decision 606).

import { cardCls } from '../../lib/ui';

export type SizeBand = 'edge' | 'mobile' | 'on-premise' | 'cloud';

export const LEGACY_BAND_SLUGS = ['robotics', 'xsmall', 'small', 'medium', 'large'] as const;
export type LegacySizeBand = (typeof LEGACY_BAND_SLUGS)[number];

export const LEGACY_BAND_MAP: Record<LegacySizeBand, SizeBand> = {
  robotics: 'edge',
  xsmall: 'edge',
  small: 'on-premise',
  medium: 'cloud',
  large: 'cloud',
};

export interface Band {
  key: SizeBand;
  name: string;
  target: string;
  range: string;
  about: string;
  art: string;
}

export const BANDS: Band[] = [
  {
    key: 'edge',
    name: 'Edge',
    target: '70M',
    range: '70M · ≤ 80M',
    about: 'embedded boards, drones, edge controllers and local appliances: up to 80M parameters, where Edith Cowan (70M) and Ned Kelly (7M) run',
    art: 'band-xsmall',
  },
  {
    key: 'mobile',
    name: 'Mobile Device',
    target: '500M',
    range: '500M · 80M – 500M',
    about: 'phones, tablets and local devices offline: 80M to 500M parameters, the class of Fred Emery (500M)',
    art: 'band-small',
  },
  {
    key: 'on-premise',
    name: 'On-premise',
    target: '1B',
    range: '1B · 500M – 1.2B',
    about: 'a private office server or workstation: 500M to 1.2B parameters, running inside your own walls without cloud calls',
    art: 'band-medium',
  },
  {
    key: 'cloud',
    name: 'Cloud',
    target: '> 1B',
    range: '> 1B · > 1.2B',
    about: 'dedicated cloud GPUs above a billion parameters: where multi-fact chaining and large open teachers sit',
    art: 'band-large',
  },
];

export const ALL_BAND_ROUTE_KEYS: string[] = [...BANDS.map((b) => b.key), ...LEGACY_BAND_SLUGS];

export const resolveBandKey = (key: string | null | undefined): SizeBand | undefined => {
  if (!key) return undefined;
  const direct = BANDS.find((b) => b.key === key);
  if (direct) return direct.key;
  if (key in LEGACY_BAND_MAP) return LEGACY_BAND_MAP[key as LegacySizeBand];
  return undefined;
};

export const BAND = (key: string | null | undefined): Band | undefined => {
  const resolved = resolveBandKey(key);
  return resolved ? BANDS.find((b) => b.key === resolved) : undefined;
};

/** A model's deployment class by its parameter count (in raw parameters). */
export const bandOf = (params: number | null | undefined): SizeBand => {
  if (params == null || !Number.isFinite(Number(params))) return 'cloud';
  const p = Number(params);
  if (p <= 80e6) return 'edge';
  if (p <= 500e6) return 'mobile';
  if (p <= 1.2e9) return 'on-premise';
  return 'cloud';
};

/** Same classification when parameters are expressed in millions (`params_m` on fleet.models). */
export const bandOfParamsM = (paramsM: number | null | undefined): SizeBand => {
  if (paramsM == null || !Number.isFinite(Number(paramsM))) return 'cloud';
  return bandOf(Number(paramsM) * 1e6);
};

export interface Sizeable {
  params?: number | string | null;
  total?: number | string | null;
  label?: string | null;
  name?: string | null;
}

/** A model's size: its published count, or the size in its name when the registry has none (Maincoder-1B,
 *  Qwen3.5-0.8B), so a model with a reading is never dropped from the bands. */
export const sizeOf = (raw: Sizeable | unknown): number | null => {
  const x = raw as Sizeable | null | undefined;
  if (x && x.params != null && Number.isFinite(Number(x.params))) return Number(x.params);
  if (x && x.total != null && Number.isFinite(Number(x.total))) return Number(x.total);
  const m = /(\d+(?:\.\d+)?)\s*([bmk])\b/i.exec(String((x && (x.label || x.name)) || ''));
  if (!m) return null;
  const n = parseFloat(m[1]);
  const unit = m[2].toLowerCase();
  return n * (unit === 'b' ? 1e9 : unit === 'm' ? 1e6 : 1e3);
};

export interface BandCardOptions {
  /** The address the card opens; omit for a card that is chosen in place (the leaderboard). */
  href?: string;
  /** Marks the band the page is showing. */
  active?: boolean;
  /** The middle of the card: what is in the band, as HTML. */
  body: string;
  /** One or two foot lines, each [left, right]. */
  feet?: [string, string][];
  /** The last foot's right-hand call to action. */
  cta?: string;
}

/** One band card, the same card on both pages: its fal image, name and range, what sits in the band, and
 *  the way in. A card with no href carries `data-band` for the page to choose it in place. */
export function bandCardHtml(b: Band, o: BandCardOptions): string {
  const tag = o.href ? 'a' : 'div';
  const attrs = o.href ? `href="${o.href}"` : 'role="button" tabindex="0"';
  const feet = (o.feet || []).map(([l, r]) => `<div class="foot"><span>${l}</span><span>${r}</span></div>`).join('');
  const cta = o.cta ? `<div class="foot"><span></span><span>${o.cta}</span></div>` : '';
  return `<${tag} class="${cardCls(!!o.href, 'card bandcard')}${o.active ? ' active' : ''}" ${attrs} data-band="${b.key}">
    <img class="cardart ship" src="/art/${b.art}.webp" alt="" loading="lazy" onerror="this.remove()">
    <div class="top"><span class="preset">${b.name}</span><span class="nm">${b.range}</span></div>
    <div class="job">${b.about}</div>
    <div class="ov">${o.body}</div>
    ${feet}${cta}
  </${tag}>`;
}
