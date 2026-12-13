// Chart text lives in a canvas, not in the DOM, so lib/siteLanguage's text walker cannot see it. This module binds
// the text ECharts paints (axis names, annotations, graphic text, and opt-in legend labels) to the translator's
// chart cache, repaints when a translation lands, and clears the labels when the language changes.
//
// Only structural text is bound. Series names and category data stay as they are: chart formatters compare series
// names, and model names are not prose. A chart opts into legend translation with `__translateLegend: true`; the
// legend's formatter changes what is displayed without changing the series name.

import { LANGUAGE_SET_EVENT, translateChartStrings } from './siteLanguage';

interface ChartLike {
  setOption: (option: Record<string, unknown>, opts?: { notMerge?: boolean }) => void;
}

interface AxisLike { name?: unknown }
interface TitleLike { text?: unknown; subtext?: unknown }
interface GraphicLike { style?: { text?: unknown } }
interface LabelHolder { label?: { formatter?: unknown } }
interface SeriesLike {
  name?: unknown;
  markLine?: LabelHolder & { data?: unknown };
  markArea?: LabelHolder;
  markPoint?: { data?: unknown };
}
interface LegendLike {
  formatter?: unknown;
  data?: unknown;
}
interface ChartOptionLike extends Record<string, unknown> {
  xAxis?: unknown;
  yAxis?: unknown;
  radiusAxis?: unknown;
  angleAxis?: unknown;
  title?: unknown;
  graphic?: unknown;
  series?: unknown;
  legend?: LegendLike;
  __translateLegend?: unknown;
}

type Binding = { source: string; apply: (text: string) => void };
type Entry = { chart: ChartLike; option: ChartOptionLike; bindings: Binding[] };

const flatItems = <T>(v: unknown): T[] => [v].flat(Infinity).filter(Boolean) as T[];

const entries = new Map<HTMLElement, Entry>();
let current: Record<string, string> = {};
let code = 'en';
let pending = new Set<string>();
let timer: number | undefined;

const bind = (bindings: Binding[], source: unknown, apply: (text: string) => void): void => {
  if (typeof source !== 'string' || !source) return;
  bindings.push({ source, apply });
};

/** The text fields this dashboard's options put on a canvas. */
function collect(option: ChartOptionLike): Binding[] {
  const bindings: Binding[] = [];
  for (const axis of flatItems<AxisLike>([option.xAxis, option.yAxis, option.radiusAxis, option.angleAxis])) {
    bind(bindings, axis.name, (text) => { axis.name = text; });
  }
  for (const t of flatItems<TitleLike>(option.title)) {
    bind(bindings, t.text, (text) => { t.text = text; });
    bind(bindings, t.subtext, (text) => { t.subtext = text; });
  }
  for (const g of flatItems<GraphicLike>(option.graphic)) {
    if (g?.style && typeof g.style.text === 'string') bind(bindings, g.style.text, (text) => { if (g.style) g.style.text = text; });
  }
  for (const s of flatItems<SeriesLike>(option.series)) {
    bind(bindings, s?.markLine?.label?.formatter, (text) => { if (s.markLine?.label) s.markLine.label.formatter = text; });
    bind(bindings, s?.markArea?.label?.formatter, (text) => { if (s.markArea?.label) s.markArea.label.formatter = text; });
    for (const m of flatItems<LabelHolder>(s?.markLine?.data)) {
      bind(bindings, m?.label?.formatter, (text) => { if (m.label) m.label.formatter = text; });
    }
    for (const m of flatItems<LabelHolder>(s?.markPoint?.data)) {
      bind(bindings, m?.label?.formatter, (text) => { if (m.label) m.label.formatter = text; });
    }
  }
  if (option.__translateLegend) {
    const legend: LegendLike = (option.legend = option.legend || {});
    const prior = legend.formatter;
    const labels: Record<string, string> = {};
    legend.formatter = (name: string) => (typeof prior === 'function' ? (prior as (n: string) => string)(labels[name] ?? name) : (labels[name] ?? name));
    const seriesArr = Array.isArray(option.series) ? (option.series as SeriesLike[]) : [];
    const names = Array.isArray(legend.data) && legend.data.length
      ? legend.data.filter((n: unknown): n is string => typeof n === 'string')
      : seriesArr.map((s) => s?.name).filter((n: unknown): n is string => typeof n === 'string');
    for (const name of names) bind(bindings, name, (text) => { labels[name] = text; });
  }
  delete option.__translateLegend; // a hint for this module, not an ECharts option
  return bindings;
}

const apply = (entry: Entry): void => {
  for (const b of entry.bindings) b.apply(current[b.source] ?? b.source);
};

const paint = (entry: Entry): void => {
  apply(entry);
  // merge, not replace: lib/stages adds stage bands with a later setOption, and a fresh chart may hold a zoom
  try { entry.chart.setOption(entry.option, { notMerge: false }); } catch { /* the chart was disposed */ }
};

function flush(): void {
  timer = undefined;
  const sources = [...pending];
  pending.clear();
  if (!sources.length) return;
  const at = code;
  translateChartStrings(sources, (map) => {
    if (at !== code) return; // a language chosen while these were away wins
    Object.assign(current, map);
    for (const entry of entries.values()) paint(entry);
  });
}

function request(entry: Entry): void {
  const missing = entry.bindings.map((b) => b.source).filter((s) => !(s in current) && !pending.has(s));
  if (!missing.length) return;
  for (const s of missing) pending.add(s);
  if (timer) window.clearTimeout(timer);
  timer = window.setTimeout(flush, 200);
}

/** Bind an option before echartsPlot sets it; returns the same option, with its legend formatter in place. */
export function chartText<T extends ChartOptionLike>(el: HTMLElement, chart: ChartLike, option: T): T {
  const entry: Entry = { chart, option, bindings: collect(option) };
  entries.set(el, entry);
  apply(entry);
  request(entry);
  return option;
}

function refresh(): void {
  current = {};
  pending.clear();
  for (const entry of entries.values()) { apply(entry); paint(entry); request(entry); }
}

if (typeof window !== 'undefined') {
  // set() is the moment the language, its cache and its glossary are all in place, including on first load
  window.addEventListener(LANGUAGE_SET_EVENT, (e: Event) => {
    const detail = (e as CustomEvent<{ code?: string }>).detail;
    code = detail?.code || 'en';
    window.setTimeout(refresh, 0);
  });
}

