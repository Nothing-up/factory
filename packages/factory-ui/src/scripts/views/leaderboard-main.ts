// The Leaderboard's main board (UI.md "Leaderboard"), as typed renderers: the ranked chaining
// table, the approaching board, the every-ship table, and Smoking Qwen's head/backtest/chart. The
// competitor and lab sub-views are separate pages for now.

import { esc, fmtParams, safeHref, signed } from '../../lib/format';
import { emptyCls, pillCls } from '../../lib/ui';
import { fitReachAt, polyfit, polyval } from '../../lib/analysis';
import { modelHash, shipHash } from '../router';
import { chainingCell, logicCell, testCell, makerOf, makerLink, minicards } from './leaderboard';
import { causeCell } from './helpers';
import { BANDS, bandCardHtml, bandOf, sizeOf } from './bands';

const CAUSE_NOTE = "the logic deck's chaining gain on its cause-and-effect items (when X, then Y; Y makes Z): eight items, so a strong reading counts and a small one is noise; the mark, 0.1, dotted";

type Rung = { preset: string; name: string; total: number };

interface TestSpec {
  key: string;
  name: string;
}

interface TestReading {
  name?: string;
  lift?: number | null;
  score?: number | null;
  performed?: boolean;
}

interface LogicReading {
  gain?: number | null;
  one_hop?: number | null;
  score?: number | null;
  performed?: boolean;
}

export interface LeaderboardShip {
  ship_key?: string;
  ship?: string;
  run?: string;
  name?: string;
  preset?: string;
  sailings?: number;
  chaining_lift?: number | null;
  logic?: LogicReading | null;
  passed?: number | null;
  tests?: Record<string, TestReading>;
}

export interface LeaderboardBoardEntry {
  best?: LeaderboardShip | null;
}

export interface LeaderboardReference {
  model?: string;
  tests?: Record<string, TestReading>;
}

export interface LeaderboardTableRow {
  kind?: string;
  group?: string;
  size_class?: string;
  rank?: number;
  tied?: boolean;
  name?: string;
  label?: string;
  model?: string;
  ship?: string;
  ship_key?: string;
  sailings?: number;
  params?: number | null;
  chaining_lift?: number | null;
  passed?: number | null;
  logic?: LogicReading | null;
  cause_gain?: number | null;
  cards?: Record<string, boolean> | null;
  cards_held?: number | null;
  one_hop?: number | null;
  clears_noise?: boolean;
}

export interface LeaderboardCandidate {
  label?: string;
  name?: string;
  model?: string;
  lab?: string;
  params?: number | null;
  active?: number | null;
  arc?: { score: number | string; source?: string } | null;
  logic?: { gain?: number | null; one_hop?: number | null; score?: number | null } | null;
  source?: string;
  why?: string;
  note?: string;
}

interface LeaderboardInput {
  threshold?: number;
  noise?: number;
  tests?: TestSpec[];
  table?: LeaderboardTableRow[];
  ships?: LeaderboardShip[];
  board?: LeaderboardBoardEntry[];
  reference?: LeaderboardReference[];
  candidates?: Record<string, LeaderboardCandidate[]>;
}

export interface ForecastBand {
  predicted: number;
  band: [number, number];
  p_at_or_above_target?: number | null;
  inside_band?: boolean;
}

export interface SmokingTarget {
  model?: string;
  params?: number;
  chaining_lift?: number | null;
}

export interface SmokingPoint {
  params: number;
  chaining_lift: number | null;
  name?: string;
  run?: string;
}

export interface SmokingRangeItem {
  model: string;
  label?: string;
  params?: number | null;
  scored?: boolean;
  smoke_at?: number | null;
  linear?: ForecastBand | null;
  bending?: ForecastBand | null;
}

export interface SmokingBacktestItem {
  test?: string;
  actual: number;
  linear?: ForecastBand | null;
  bending?: ForecastBand | null;
}

export interface SmokingReferenceItem {
  params?: number;
  chaining_lift?: number | null;
  competitor?: boolean;
  short?: string;
}

interface SmokingQwenInput {
  target?: SmokingTarget | null;
  thorp?: {
    points?: SmokingPoint[];
    linear?: ForecastBand | null;
    bending?: ForecastBand | null;
  } | null;
  range?: SmokingRangeItem[];
  classes_above_noise?: unknown[];
  p_range_linear?: number | null;
  p_range_bending?: number | null;
  forecastable?: boolean;
  noise?: number;
  threshold?: number;
  hardest?: string | null;
  smoke_at?: number;
  backtest?: SmokingBacktestItem[];
  reference?: SmokingReferenceItem[];
}

interface BoardThorpRow {
  kind: 'thorp';
  cls: string;
  ship: LeaderboardShip;
  params: number | null;
  lift: number | null;
  passed?: number | null;
  tests?: Record<string, TestReading>;
  logic?: LogicReading | null;
  src: LeaderboardTableRow;
  pending?: false;
}

interface BoardOutsideRow {
  kind: 'outside';
  model?: string;
  name?: string;
  maker: string;
  competitor: boolean;
  params: number | null;
  lift: number | null;
  passed?: number | null;
  tests?: Record<string, TestReading>;
  logic?: LogicReading | null;
  tenth?: SmokingRangeItem;
  src?: LeaderboardTableRow;
  pending?: boolean;
}

interface BoardForecastRow {
  kind: 'forecast';
  name?: string;
  cls?: string;
  params: number;
  lift: number;
  straight: number | null;
  bending: number | null;
  smoke?: boolean;
  pending?: false;
  passed?: undefined;
  tests?: undefined;
  logic?: undefined;
  src?: undefined;
}

type BoardRow = BoardThorpRow | BoardOutsideRow | BoardForecastRow;

export interface FaceRow {
  model?: string;
  label?: string;
  preset?: string;
  values?: Record<string, number | undefined>;
  held?: string[];
  near?: string[];
  from?: Record<string, string | undefined>;
}

export interface FacesInput {
  marks?: Record<string, number | string | undefined>;
  names?: Record<string, string | undefined>;
  reference?: FaceRow[];
  fleet?: FaceRow[];
}

export interface ReasoningPublished {
  label?: string;
  model?: string;
  score: number | string;
  source?: string;
  date?: string;
  url?: string;
}

export interface ReasoningMeasured {
  label?: string;
  model?: string;
  score: number | string;
  tasks?: number;
  format_rate?: number | null;
  cell_accuracy?: number | null;
  thinking?: string;
  thinking_unfinished?: number | string;
  source?: string;
  mode?: string;
}

export interface ReasoningThorp {
  ship?: string;
  run?: string;
  score: number | string;
  note?: string;
}

export interface ReasoningInput {
  published?: ReasoningPublished[];
  measured?: ReasoningMeasured[];
  thorp?: ReasoningThorp | null;
}

const classLink = (rungs: Rung[], preset: string): string => {
  const r = rungs.find((x) => x.preset === preset);
  return r ? `<a href="${modelHash(r)}">${esc(r.preset)} · ${esc(r.name)}</a>` : esc(preset || '–');
};
const classRankOf = (rungs: Rung[]) => (p: string): number => {
  const i = rungs.findIndex((r) => r.preset === p);
  return i < 0 ? 99 : i;
};

/** The three size bands as the same cards the Market Harbour draws (11 November, Justin: "those three
 *  cards should also be applied to the leaderboard"): the band, its range, what the board holds in it,
 *  and the way in. Each opens its size's own page (/leaderboard/medium), as a band does in the harbour. */
export function bandCardsHtml(lb: LeaderboardInput | null | undefined): string {
  const table: LeaderboardTableRow[] = (lb && lb.table) || [];
  const cands: LeaderboardCandidate[] = Object.values((lb && lb.candidates) || {}).flat();
  return BANDS.map((b) => {
    const measured = table.filter((r) => bandOf(sizeOf(r)) === b.key);
    const inBand = cands.filter((c) => bandOf(sizeOf(c)) === b.key);
    const shown: { name?: string; label?: string; model?: string }[] = measured.length ? measured : inBand;
    const preview = shown.slice(0, 3).map((x) => esc(x.name || x.label || x.model || '')).join(' · ');
    const more = shown.length > 3 ? ` and ${shown.length - 3} more` : '';
    const counts = [
      measured.length ? `<b>${measured.length}</b> measured` : '',
      inBand.length ? `<b>${inBand.length}</b> candidate${inBand.length === 1 ? '' : 's'}` : '',
    ].filter(Boolean).join(' · ') || 'nothing read yet';
    const body = `<div>${counts}</div><div class="s">${preview}${more}</div>`;
    return bandCardHtml(b, {
      href: `/leaderboard/${b.key}`,
      body,
      feet: [[`${measured.length} on the board`, `${inBand.length} candidate${inBand.length === 1 ? '' : 's'}`]],
      cta: 'open the band →',
    });
  }).join('');
}

export function runsHtml(lb: LeaderboardInput, want: string, rungs: Rung[]): { head: string; body: string; count: string } {
  const thr = lb.threshold ?? 0.1, tests = lb.tests || [];
  const rank = classRankOf(rungs);
  const rows = (lb.ships || []).filter((r) => !want || r.preset === want).sort((a, b) => (b.chaining_lift ?? -9) - (a.chaining_lift ?? -9));
  const head = `<tr><th>ship</th><th>class</th><th>voyages</th><th>chaining lift</th><th>chaining gain <span class="s">logic deck</span></th><th>passed</th>${tests.map((t) => `<th>${esc(t.name)}</th>`).join('')}</tr>`;
  const body = rows.map((r) => `<tr><td>${r.ship_key ? `<a href="${shipHash(r.ship_key)}">${esc(r.ship || r.run)}</a>` : esc(r.ship || r.run)}</td><td data-sort="${rank(r.preset || '')}">${classLink(rungs, r.preset || '')}</td>
    <td data-sort="${r.sailings ?? 1}">${r.sailings ?? 1}</td><td data-sort="${r.chaining_lift ?? -9}">${chainingCell(r.chaining_lift ?? null, thr)}</td><td data-sort="${r.logic && r.logic.gain != null ? r.logic.gain : -9}">${logicCell(r.logic ?? null, 'thorp')}</td><td data-sort="${r.passed ?? 0}">${r.passed ?? 0} of ${tests.length}</td>
    ${tests.map((t) => `<td>${testCell((r.tests || {})[t.key] ?? null)}</td>`).join('')}</tr>`).join('')
    || `<tr><td colspan="${6 + tests.length}" class="${emptyCls(true)}">no ships with chaining readings in this size</td></tr>`;
  return { head, body, count: `${rows.length} ship${rows.length === 1 ? '' : 's'}` };
}

export function smokingHtml(sq: SmokingQwenInput): { head: string; backtest: string; rule: string } {
  const T = sq.target || {}, th = sq.thorp || {}, rng = sq.range || [], scored = rng.filter((c) => c.scored);
  const need = 3, pct = (v: number | null | undefined) => (v == null ? '–' : `${Math.round(100 * v)}%`);
  const above = (sq.classes_above_noise || []).length;
  const pLin = sq.p_range_linear ?? th.linear?.p_at_or_above_target;
  const pBend = sq.p_range_bending ?? th.bending?.p_at_or_above_target;
  const head = sq.forecastable
    ? `<div class="sqp"><b class="${pLin != null && pLin >= 0.9 ? 'good' : ''}">${pct(pLin)}</b><span>on the straight line (conservative), the least over the range</span></div>
       <div class="sqp"><b class="${pBend != null && pBend >= 0.9 ? 'accent' : ''}">${pct(pBend)}</b><span>on the bending curve (probable), the least over the range</span></div>`
    : `<div class="sqp"><b class="s">not yet forecastable</b><span>${above} of ${need} classes above the noise (a chaining lift over ${sq.noise ?? 0.03}); a curve through noise extrapolates nothing, so the curves below are drawn but no probability is claimed</span></div>`;
  const claimed = !!sq.forecastable && pLin != null && pLin >= 0.9;
  const probable = !!sq.forecastable && !claimed && pBend != null && pBend >= 0.9;
  const head2 = `<div class="sqp"><b>${claimed ? `<span class="${pillCls('good')}">claimed</span>` : probable ? `<span class="${pillCls('accent')}">probable</span>` : `<span class="${pillCls('')}">not claimed</span>`}</b><span>${rng.length ? `${scored.length} of ${rng.length} competitors scored${sq.hardest ? `; the hardest, ${esc(sq.hardest)}` : ''}, each to be matched at a tenth its size` : `target: ${esc(T.model ? T.model.split('/').pop() : '')} at ${signed(T.chaining_lift)}, a Nothing Up of ${fmtParams(sq.smoke_at)}`}</span></div>`;
  const fmtBand = (f: ForecastBand | null | undefined) => (f ? `${signed(f.predicted)} <span class="s">(${signed(f.band[0])} to ${signed(f.band[1])})</span>` : '–');
  const backtest = (sq.backtest || []).map((b) => `<div class="sqbt"><div><b>${esc(b.test)}</b> · actual ${signed(b.actual)}</div>
    ${(['linear', 'bending'] as const).map((k) => {
      const fb = b[k];
      return fb ? `<div class="sqbk ${fb.inside_band ? 'good' : 'bad'}">${k === 'linear' ? 'straight' : 'bending'}: ${fmtBand(fb)} · ${fb.inside_band ? 'inside the band' : fb.predicted < b.actual ? 'missed (too low)' : 'missed (too high)'}</div>` : '';
    }).join('')}</div>`).join('') || '<div class="s">no backtest yet</div>';
  return { head: head + head2, backtest, rule: 'Claimed when forecastable (three classes above the noise) and P ≥ 0.9 on the straight line for every competitor in the range; "probable" when only the bending curve reaches 0.9.' };
}

export function boardHtml(lb: LeaderboardInput, sq: SmokingQwenInput, rungs: Rung[], showFc: boolean, showPy: boolean, sizeClass = 'small'): { head: string; body: string; approach: string; thr: string; note: string } {
  const thr = lb.threshold ?? 0.1, tests = lb.tests || [];
  const pts = ((sq.thorp || {}).points || []).filter((p): p is SmokingPoint & { chaining_lift: number } => Boolean(p.params) && p.chaining_lift != null);
  const xs = pts.map((p) => Math.log10(p.params)), ys = pts.map((p) => p.chaining_lift), top = xs.length ? Math.max(...xs) : 6;
  const fits = { straight: pts.length >= 2 ? polyfit(xs, ys, 1) : null, bending: pts.length >= 3 ? polyfit(xs, ys, 2) : null };
  const trusted = !!sq.forecastable;
  const note = !pts.length ? '' : trusted ? 'forecasts trusted: three classes above the noise'
    : `<span class="accent">forecasts not yet trusted</span>: ${(sq.classes_above_noise || []).length} of 3 classes above the noise`;
  const range: Record<string, SmokingRangeItem> = Object.fromEntries((sq.range || []).map((c) => [c.model, c]));
  const testsOf = (r: LeaderboardTableRow): Record<string, TestReading> | undefined => r.kind === 'thorp'
    ? ((lb.ships || []).find((x) => x.ship_key === r.ship_key) || (lb.board || []).map((b) => b.best).find((b) => b && b.ship_key === r.ship_key) || {}).tests
    : ((lb.reference || []).find((x) => x.model === r.model) || {}).tests;
  const asRow = (r: LeaderboardTableRow): BoardThorpRow | BoardOutsideRow => {
    if (r.kind === 'thorp') {
      const best = (lb.board || []).map((b) => b.best).find((b) => b && b.ship_key === r.ship_key) || {};
      const preset = best.preset || (r.ship_key || '').split(':')[0], rr = rungs.find((x) => x.preset === preset);
      return { kind: 'thorp', cls: preset, ship: { ...best, name: r.name, ship: r.ship || best.ship, ship_key: r.ship_key, sailings: r.sailings ?? best.sailings }, params: r.params ?? (rr ? rr.total : null),
        lift: r.chaining_lift ?? null, passed: r.passed, tests: testsOf(r), logic: r.logic, src: r };
    }
    const model = r.model || '';
    return { kind: 'outside', model: r.model, name: r.name, maker: makerOf(model), competitor: r.kind === 'competitor', params: r.params ?? range[model]?.params ?? null,
      lift: r.chaining_lift ?? null, passed: r.passed, tests: testsOf(r), logic: r.logic, tenth: range[model], src: r };
  };
  const table = (lb.table || []).filter((r) => (r.size_class || 'small') === sizeClass);
  const rows: BoardRow[] = table.filter((r) => r.group === 'chaining' && (showPy || r.kind !== 'ladder')).sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0)).map(asRow);
  const seen = new Set(table.map((r) => r.model).filter((m): m is string => Boolean(m)));
  if (sizeClass === 'small') for (const c of sq.range || []) if (!seen.has(c.model)) rows.push({ kind: 'outside', name: c.label, maker: makerOf(c.model), competitor: true, params: c.params ?? null, lift: null, pending: true });
  // the approaching board
  const approachRows = table.filter((r) => r.group === 'approaching').sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0)).map((r) => ({ ...asRow(r), src: r }));
  const approach = approachRows.map((r) => {
    const name = r.kind === 'thorp'
      ? `<a href="/leaderboard/thorp?ship=${encodeURIComponent(r.ship.ship_key || '')}"><b>${esc(r.ship.name)}</b></a><div class="s">${r.ship.ship_key ? `<a href="${shipHash(r.ship.ship_key)}">${esc(r.ship.ship || '')}</a>` : esc(r.ship.ship || '')}${r.ship.sailings ? ` · ${r.ship.sailings} sailing${r.ship.sailings === 1 ? '' : 's'}` : ''}</div>`
      : `<a href="/leaderboard/competitor/${encodeURIComponent(r.model || '')}"><b>${esc(r.name)}</b></a>${r.competitor ? ` <span class="${pillCls('blue')}">2–4B</span>` : ''}<div class="s">${makerLink(r.model || r.name || '')}</div>`;
    const held = r.src.cards_held;
    const rank = r.src.tied ? `<span title="tied within the noise: one-hop lifts within 0.05 of each other">=${r.src.rank}</span><div class="s tiehint">tied within the noise</div>` : r.src.rank;
    return `<tr class="lb-${r.kind}"><td>${rank}</td><td>${name}</td><td>${fmtParams(r.params)}</td>
      <td>${r.src.cards ? minicards(r.src.cards) : '<span class="miniset"><span class="s">unreadable</span></span>'} <span class="s">${held == null ? '' : `${held} of 4`}</span></td>
      <td>${r.src.one_hop != null ? signed(r.src.one_hop) : '–'}</td>
      <td>${logicCell(r.logic ?? null, r.kind)}</td>
      <td>${causeCell(r.src.cause_gain ?? null)}</td>
      <td>${r.passed != null ? `${r.passed} of ${tests.length}` : ''}</td>
      ${r.src.clears_noise
        ? `<td title="clears the noise, but with no chaining gain behind it: not yet shown to be chaining">${chainingCell(r.lift, thr)}<div class="s">no gain behind it</div></td>`
        : `<td class="noise" title="below +0.03 the chaining lift is noise">${r.lift != null ? signed(r.lift) : '–'}</td>`}</tr>`;
  }).join('');
  // forecasts
  let fcNoise = 0;
  if (showFc && sizeClass === 'small' && (fits.straight || fits.bending)) {
    const measured = new Set(table.filter((r) => r.kind === 'thorp').map((r) => (r.ship_key || '').split(':')[0]));
    type ForecastTarget = { cls?: string; label?: string; params: number; smoke?: boolean };
    const at: ForecastTarget[] = rungs.filter((r) => !measured.has(r.preset) && r.total).map((r) => ({ cls: r.preset, params: r.total }));
    if (sq.smoke_at && !at.some((a) => Math.abs(a.params - sq.smoke_at!) / sq.smoke_at! < 0.1)) at.push({ label: `The Factory ${fmtParams(sq.smoke_at)}`, params: sq.smoke_at, smoke: true });
    for (const a of at) {
      const x = Math.log10(a.params), st = fits.straight ? polyval(fits.straight, x) : null, be = fits.bending ? polyval(fits.bending, x) : null;
      const lift = be ?? st;
      if (lift != null && lift > (lb.noise ?? 0.03)) rows.push({ kind: 'forecast', name: a.label, cls: a.cls, params: a.params, lift, straight: st, bending: be, smoke: a.smoke });
      else fcNoise++;
    }
  }
  const note2 = note + (fcNoise ? ` · ${fcNoise} forecast${fcNoise === 1 ? '' : 's'} still in the noise, so not on this board` : '');
  rows.sort((a, b) => (b.lift ?? -9) - (a.lift ?? -9) || (b.params ?? 0) - (a.params ?? 0));
  const liftCell = (r: BoardRow) => r.pending ? '<span class="s">being scored</span>'
    : r.kind === 'forecast' ? `<span title="bending (probable) ${signed(r.bending)}; straight (conservative) ${signed(r.straight)}"><b>${signed(r.bending)}</b> <span class="s">bending</span><div class="s">${signed(r.straight)} straight</div></span>`
    : chainingCell(r.lift, thr);
  const matchCell = (r: BoardRow) => {
    if (r.kind !== 'outside' || !r.competitor) return '';
    const tenth = (r.tenth && r.tenth.smoke_at) || (r.params ? r.params / 10 : null);
    let out = `<div><b>${fmtParams(tenth)}</b> <span class="s">a tenth its size</span></div>`;
    const c = r.tenth;
    if (c && c.scored) {
      out += (['bending', 'linear'] as const).map((k) => {
        const fb = c[k];
        if (!fb) return '';
        return `<div title="5–95% ${signed(fb.band[0])} to ${signed(fb.band[1])}"><span class="s">${k === 'linear' ? 'straight' : k}</span> ${signed(fb.predicted)}${fb.p_at_or_above_target != null ? ` · <b>P ${Math.round(100 * fb.p_at_or_above_target)}%</b>` : ''}</div>`;
      }).join('');
    }
    if (r.lift != null && (fits.bending || fits.straight)) {
      const targetLift = r.lift;
      const reach = (k: 'straight' | 'bending') => (fits[k] ? fitReachAt(fits[k], targetLift, top) : undefined);
      out += `<div class="s">fits reach it at: ${(['bending', 'straight'] as const).filter((k) => fits[k]).map((k) => `${k} ${reach(k) == null ? 'never' : fmtParams(reach(k))}`).join(' · ')}</div>`;
    }
    return out;
  };
  let rank = 0;
  const head = `<tr><th>#</th><th>model</th><th>parameters</th><th>chaining lift</th><th title="the logic deck's chaining gain: the lift with both premises less the better single premise, on invented words and counterfactual premises; the proof that a pass is chaining, not knowing or one premise">chaining gain<div class="s">logic deck</div></th><th title="${CAUSE_NOTE}">cause and effect<div class="s">chaining gain</div></th><th>passed</th>${tests.map((t) => `<th class="tcol">${esc(t.name.replace(/^The /, ''))}</th>`).join('')}<th>Nothing Up must match it at</th></tr>`;
  const body = rows.map((r) => {
      const ranked = r.kind !== 'forecast' && !r.pending; if (ranked) rank++;
      const name = r.kind === 'thorp' ? `<a href="/leaderboard/thorp?ship=${encodeURIComponent(r.ship.ship_key || '')}"><b>${esc(r.ship.name || `The Factory ${r.cls}`)}</b></a><div class="s">${r.ship.ship_key ? `<a href="${shipHash(r.ship.ship_key)}">${esc(r.ship.ship)}</a>` : esc(r.ship.ship || '')} · ${r.ship.sailings ?? 1} sailing${(r.ship.sailings ?? 1) === 1 ? '' : 's'}</div>`
        : r.kind === 'forecast' ? `${r.cls ? classLink(rungs, r.cls) : `<b>${esc(r.name)}</b>`} <span class="${pillCls('accent')}">forecast</span>${r.smoke ? '<div class="s">a tenth of Qwen3 4B</div>' : ''}`
        : `${r.model && !r.pending ? `<a href="/leaderboard/competitor/${encodeURIComponent(r.model)}"><b>${esc(r.name)}</b></a>` : `<b>${esc(r.name)}</b>`}${r.competitor ? ` <span class="${pillCls('blue')}" title="a 2–4B competitor: Nothing Up must match it at a tenth its size">2–4B</span>` : ''}<div class="s">${makerLink(r.model || r.name || '')}</div>`;
      return `<tr class="lb-${r.kind}${r.kind === 'forecast' && !trusted ? ' untrusted' : ''}${r.pending ? ' pending' : ''}"><td>${ranked ? rank : ''}</td><td>${name}</td><td>${fmtParams(r.params)}</td>
        <td>${liftCell(r)}</td><td>${logicCell(r.logic ?? null, r.kind)}</td><td>${r.kind === 'forecast' ? '' : causeCell(r.src?.cause_gain ?? null)}</td><td>${r.passed != null ? `${r.passed} of ${tests.length}` : ''}</td>${tests.map((t) => `<td class="tcol">${r.tests ? testCell(r.tests[t.key] ?? null) : ''}</td>`).join('')}<td>${matchCell(r)}</td></tr>`;
    }).join('') || `<tr><td colspan="${8 + tests.length}" class="${emptyCls(true)}">no readings yet</td></tr>`;
  return { head, body, approach, thr: String(thr), note: note2 };
}


/** The candidates to approach in a size class with no chaining reading yet: five targets, most
 *  likely first, with the reason each is likely and the evidence held so far. A candidate is not
 *  ranked on a chaining lift it does not have; its logic-deck reading, where one exists, is shown
 *  beside. */
export function candidatesHtml(cands: LeaderboardCandidate[] | null | undefined, sizeClass: string): { head: string; body: string; count: string } {
  const label = sizeClass === 'medium' ? 'medium' : 'large';
  const head = '<tr><th>#</th><th>candidate</th><th>parameters</th><th>why it is likely</th><th>the evidence so far</th><th>status</th></tr>';
  const body = (cands || []).map((c, i) => {
    const params = `${fmtParams(c.params)}${c.active ? `<div class="s">${fmtParams(c.active)} active</div>` : ''}`;
    const arc = c.arc ? `ARC-AGI-2 <b>${Number(c.arc.score).toFixed(1)}</b> <span class="s">pass@2</span><div class="s">${esc(c.arc.source)}</div>` : '';
    const logic = c.logic
      ? `logic deck <b>${signed(c.logic.gain)}</b> gain, ${signed(c.logic.one_hop)} one-hop<div class="s">${Math.round(100 * (c.logic.score ?? 0))}% of items right</div>`
      : '';
    const evidence = [arc, logic].filter(Boolean).join('<div class="s">·</div>') || '<span class="s">not read yet</span>';
    const link = c.source ? ` · <a href="${esc(safeHref(c.source))}" target="_blank" rel="noopener">model card</a>` : '';
    return `<tr class="lb-candidate"><td>${i + 1}</td>
      <td><b>${esc(c.label)}</b><div class="s">${esc(c.lab)}${link}</div></td>
      <td>${params}</td><td class="candwhy">${esc(c.why)}</td><td>${evidence}</td>
      <td><span class="${pillCls('accent')}">candidate</span>${c.note ? `<div class="s">${esc(c.note)}</div>` : ''}</td></tr>`;
  }).join('') || `<tr><td colspan="6" class="${emptyCls(true)}">no ${esc(label)} candidates</td></tr>`;
  return { head, body, count: `${(cands || []).length} candidate${(cands || []).length === 1 ? '' : 's'}` };
}

/** The canonical intelligence ranking: the published ARC-AGI-2 scores (pass@2 on the 120-task
 *  evaluation set), and Nothing Up's own reading once the Kipling ARC arm has one. It is a
 *  separate panel because ARC percentages and chaining lift are different scales, not two columns of
 *  one table. */
/** One Face's own board (13 November): the reference, then the fleet's classes, ranked by that Face's value. */
export function faceBoardHtml(f: FacesInput, key: string, rungs: Rung[]): { head: string; body: string } {
  const cols: Record<string, string> = { nevermore: 'copy gain', counter: 'sentence-position R²', scales: 'order gain', mover: 'one-hop lift' };
  const mark = (f.marks || {})[key];
  const state = (v: number | undefined, held: boolean, near: boolean): string => (v == null ? '<span class="s">–</span>' : `<b class="${held ? 'good' : near ? 'accent' : ''}">${v.toFixed(3)}</b> <span class="s">${held ? '✓ held' : near ? '≈ near the mark' : 'below the mark'}</span>`);
  const head = `<tr><th>#</th><th>model</th><th>${cols[key] || key} <span class="s">mark ${mark}</span></th><th>the run</th></tr>`;
  const rows: { cls: string; name: string; v: number | undefined; held: boolean; near: boolean; from: string }[] = [
    ...(f.reference || []).map((r) => ({ cls: 'lb-outside', name: `<a href="/leaderboard/competitor/${encodeURIComponent(r.model || '')}"><b>${esc(r.label)}</b></a> <span class="${pillCls('blue')}">2–4B</span><div class="s">the reference</div>`, v: r.values?.[key], held: (r.held || []).includes(key), near: (r.near || []).includes(key), from: '' })),
    ...(f.fleet || []).map((r) => ({ cls: 'lb-thorp', name: `${classLink(rungs, r.preset || '')}<div class="s">best of its ships</div>`, v: r.values?.[key], held: (r.held || []).includes(key), near: (r.near || []).includes(key), from: r.from?.[key] || '' })),
  ].sort((a, b) => (b.v ?? -Infinity) - (a.v ?? -Infinity));
  const body = rows.map((r, i) => `<tr class="${r.cls}"><td>${r.v == null ? '–' : i + 1}</td><td>${r.name}</td><td>${state(r.v, r.held, r.near)}</td><td class="s">${esc(r.from)}</td></tr>`).join('')
    || `<tr><td colspan="4" class="${emptyCls(true)}">no reading of this Face yet</td></tr>`;
  return { head, body };
}

export function reasoningHtml(r: ReasoningInput | null | undefined): { head: string; body: string; count: string } {
  const head = '<tr><th>model</th><th>ARC-AGI-2 <span class="s">pass@2</span></th><th>the reading</th></tr>';
  const published = (r?.published || []).map((x) => `<tr class="lb-outside"><td><b>${esc(x.label)}</b><div class="s">${esc(x.model)}</div></td>
    <td><b>${Number(x.score).toFixed(1)}</b></td><td class="s">${esc(x.source)} · ${esc(x.date)}${x.url ? ` · <a href="${esc(safeHref(x.url))}" target="_blank" rel="noopener">leaderboard</a>` : ''}</td></tr>`).join('');
  // a reading that wrote no grid at all is not a wrong answer: say so rather than "0% cells"
  const cells = (x: ReasoningMeasured) => x.format_rate === 0 ? ' · no grid written' : x.cell_accuracy != null ? ` · ${Math.round(100 * x.cell_accuracy)}% cells` : '';
  const ranOut = (x: ReasoningMeasured) => x.thinking_unfinished ? ` · thinking ran out on ${x.thinking_unfinished}` : '';
  const measured = (r?.measured || []).map((x) => `<tr class="lb-candidate"><td><b>${esc(x.label)}</b>${x.thinking ? ` <span class="s">thinking ${esc(x.thinking)}</span>` : ''}<div class="s">${esc(x.model)}</div></td>
    <td><b>${Number(x.score).toFixed(1)}</b><div class="s">${x.tasks || 0} tasks${cells(x)}</div></td><td class="s">${esc(x.source)}${x.mode ? ` · ${esc(x.mode)}` : ''}${ranOut(x)}</td></tr>`).join('');
  const earlier = measured ? `<tr class="lb-group"><td colspan="3" class="s">our readings — pilots, not published scores</td></tr>${measured}` : '';
  const thorp = r?.thorp
    ? `<tr class="lb-thorp"><td><b>Nothing Up</b><div class="s">${esc(r.thorp.ship || r.thorp.run || '')}</div></td><td><b>${Number(r.thorp.score).toFixed(1)}</b></td><td class="s">${esc(r.thorp.note || 'our own reading')}</td></tr>`
    : `<tr class="lb-thorp"><td><b>Nothing Up</b><div class="s">no ARC-AGI-2 reading yet</div></td><td><span class="s">not yet run</span></td><td class="s">the Kipling ARC arm is the first attempt; <b>scripts/score_arc.py</b> scores an outside model today</td></tr>`;
  return { head, body: published + earlier + thorp, count: `${(r?.published || []).length} published` };
}

/** The Face scorecard (11 November): the four Faces' abilities, the mark each must reach, Qwen 3 4B
 *  the reference, and the fleet's best of each class. A ✓ is at or above the mark, ≈ within 10% of it;
 *  the cell's title names the run that gave a class's reading. The Mover is its one-hop ability: its
 *  look is a diffuse head in Qwen and the 300k alike, so it is not the card's read. */
export function facesHtml(f: FacesInput, rungs: Rung[]): { head: string; body: string } {
  const keys = ['nevermore', 'counter', 'scales', 'mover'];
  const cols: Record<string, string> = { nevermore: 'copy gain', counter: 'sentence-position R²', scales: 'order gain', mover: 'one-hop lift' };
  const marks = f.marks || {};
  const cell = (v: number | undefined, k: string, held: boolean, near: boolean, from?: string) => {
    if (v == null) return '<span class="s">–</span>';
    const m = marks[k];
    const title = `${from ? `the run: ${from}. ` : ''}${held ? 'at or above' : near ? 'within 10% of' : 'below'} the mark (${m})`;
    return `<span class="${held ? 'good' : near ? 'accent' : ''}" title="${esc(title)}">${v.toFixed(3)}${held ? ' ✓' : near ? ' ≈' : ''}</span>`;
  };
  const heldCell = (held: string[], near: string[]) => `${held.length} of ${keys.length}${near.length ? ` <span class="s">${near.length} near</span>` : ''}`;
  const head = `<tr><th>model</th>${keys.map((k) => `<th>${esc(f.names?.[k] || k)}<div class="s">${cols[k]} · ${marks[k]}</div></th>`).join('')}<th>Faces held</th></tr>`;
  const refRows = (f.reference || []).map((r) => `<tr class="lb-outside"><td><a href="/leaderboard/competitor/${encodeURIComponent(r.model || '')}"><b>${esc(r.label)}</b></a> <span class="${pillCls('blue')}">2–4B</span><div class="s">the reference</div></td>
    ${keys.map((k) => `<td>${cell(r.values?.[k], k, (r.held || []).includes(k), (r.near || []).includes(k))}</td>`).join('')}<td>${heldCell(r.held || [], r.near || [])}</td></tr>`).join('');
  const fleetRows = (f.fleet || []).map((r) => `<tr class="lb-thorp"><td>${classLink(rungs, r.preset || '')}<div class="s">best of its ships</div></td>
    ${keys.map((k) => `<td>${cell(r.values?.[k], k, (r.held || []).includes(k), (r.near || []).includes(k), r.from?.[k])}</td>`).join('')}<td>${heldCell(r.held || [], r.near || [])}</td></tr>`).join('');
  const body = refRows + (fleetRows ? `<tr class="lb-group"><td colspan="${keys.length + 2}" class="s">the fleet — each class's best of its ships for that Face</td></tr>${fleetRows}` : '')
    || `<tr><td colspan="${keys.length + 2}" class="${emptyCls(true)}">no Face readings yet</td></tr>`;
  return { head, body };
}

export async function drawSmokingChart(sq: SmokingQwenInput | null | undefined): Promise<void> {
  if (!sq || !document.getElementById('sqchart')) return;
  // imported here, not at module load: ECharts needs `self`, which the server render does not have
  const { plot, layout, tok, tint } = await import('../../lib/charts');
  const T = sq.target || {}, th = sq.thorp || {}, pts = th.points || [];
  const smokeAt = sq.smoke_at ?? NaN;
  const lx = Math.log10, traces: Record<string, unknown>[] = [];
  const xs = pts.map((p) => lx(p.params)), ys = pts.map((p) => p.chaining_lift as number);
  const grid = Array.from({ length: 61 }, (_, i) => 5 + i * (lx(smokeAt) - 5) / 60);
  for (const [kind, deg, col, dash] of [['linear', 1, tok('blue'), 'solid'], ['bending', 2, tok('accent'), 'dash']] as const) {
    const f = th[kind]; if (!f || pts.length < deg + 1) continue;
    const co = polyfit(xs, ys, deg);
    traces.push({ x: grid.map((g) => 10 ** g), y: grid.map((g) => polyval(co, g)), mode: 'lines', name: kind === 'linear' ? 'straight line' : 'bending curve', line: { color: col, width: 1.6, dash }, hoverinfo: 'skip' });
    traces.push({ x: [smokeAt], y: [f.predicted], mode: 'markers', name: `${kind === 'linear' ? 'straight' : 'bending'} at 400M`, showlegend: false, marker: { color: col, size: 9, symbol: 'diamond' },
      error_y: { type: 'data', symmetric: false, array: [f.band[1] - f.predicted], arrayminus: [f.predicted - f.band[0]], color: col, thickness: 1.4, width: 6 },
      hovertemplate: `${kind === 'linear' ? 'straight' : 'bending'} at 400M: %{y:.3f}<br>5-95%: ${signed(f.band[0])} to ${signed(f.band[1])}<extra></extra>` });
  }
  traces.push({ x: pts.map((p) => p.params), y: ys, mode: 'markers+text', name: 'Nothing Up (best of each size)', text: pts.map((p) => p.name), textposition: 'top center', textfont: { size: 10, color: tok('text') },
    marker: { color: tok('good'), size: 10 }, customdata: pts.map((p) => p.run || ''), hovertemplate: '%{text} · %{customdata}<br>%{x:.3s} parameters<br>chaining lift %{y:.3f}<extra></extra>' });
  const comp = (sq.reference || []).filter((r) => r.competitor && r.chaining_lift != null);
  if (comp.length) traces.push({ x: comp.map((r) => r.params), y: comp.map((r) => r.chaining_lift), mode: 'markers+text', name: 'the 2–4B competitors', text: comp.map((r) => r.short), textposition: 'middle left', textfont: { size: 9, color: tok('bad') },
    marker: { color: tok('bad'), size: 9, symbol: 'diamond-open' }, hovertemplate: '%{text}<br>%{x:.3s} parameters<br>chaining lift %{y:.3f}<extra></extra>' });
  const ref = (sq.reference || []).filter((r) => !r.competitor);
  if (ref.length) traces.push({ x: ref.map((r) => r.params), y: ref.map((r) => r.chaining_lift), mode: 'markers', name: 'reference ladder (hover for each)', text: ref.map((r) => r.short),
    marker: { color: tok('muted'), size: 7, symbol: 'circle-open' }, hovertemplate: '%{text}<br>%{x:.3s} parameters<br>chaining lift %{y:.3f}<extra></extra>' });
  const shapes: Record<string, unknown>[] = [
    { type: 'line', xref: 'x', yref: 'paper', x0: smokeAt, x1: smokeAt, y0: 0, y1: 1, line: { color: tok('muted'), width: 1, dash: 'dash' } },
    { type: 'rect', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: -(sq.noise ?? 0.03), y1: sq.noise ?? 0.03, fillcolor: tint('muted', 0.1), line: { width: 0 }, layer: 'below' },
    { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: sq.threshold ?? 0.1, y1: sq.threshold ?? 0.1, line: { color: tok('accent'), width: 1, dash: 'dot' } },
  ];
  if (T.chaining_lift != null) shapes.push({ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: T.chaining_lift, y1: T.chaining_lift, line: { color: tok('bad'), width: 1.2 } });
  const notes: Record<string, unknown>[] = [
    { xref: 'x', yref: 'paper', x: Math.log10(smokeAt), y: 1, yanchor: 'bottom', showarrow: false, text: '400M', font: { size: 10, color: tok('muted') } },
    { xref: 'paper', yref: 'y', x: 0, y: sq.threshold ?? 0.1, xanchor: 'left', yanchor: 'bottom', showarrow: false, text: 'performed (0.1)', font: { size: 9, color: tok('accent') } },
    { xref: 'paper', yref: 'y', x: 0, y: sq.noise ?? 0.03, xanchor: 'left', yanchor: 'bottom', showarrow: false, text: 'noise', font: { size: 9, color: tok('muted') } },
  ];
  if (T.chaining_lift != null) notes.push({ xref: 'paper', yref: 'y', x: 0, y: T.chaining_lift, xanchor: 'left', yanchor: 'bottom', showarrow: false, text: `${T.model ? T.model.split('/').pop() : ''} ${signed(T.chaining_lift)}`, font: { size: 10, color: tok('bad') } });
  plot('sqchart', traces, layout({ xaxis: { type: 'log', title: { text: 'parameters' }, range: [5, 10] }, yaxis: { title: { text: 'chaining lift' }, zeroline: false }, shapes, annotations: notes, height: 400, legend: { orientation: 'h', y: -0.2 }, translateLegend: true }));
}
