// Shared lazy ECharts loader for Nothing Up web apps (site, liberty-machine).
// Modules are imported only when a chart enters the viewport; optional option hook lets apps attach
// accessible canvas summaries (e.g. site's chartText) without duplicating the loader.

export interface EChartsOptionSnapshot {
  xAxis?: Array<{ name?: string }>;
  yAxis?: Array<{ name?: string }>;
  series?: Array<{ name?: string; data?: unknown[] }>;
}

export interface EChartsInstance {
  setOption(option: Record<string, unknown>, opts?: { notMerge?: boolean }): void;
  getOption(): EChartsOptionSnapshot;
  clear(): void;
  resize(): void;
  dispose(): void;
  on(event: string, handler: (ev: { name?: string }) => void): void;
}

export interface EChartsLib {
  init(el: HTMLElement, theme?: null, opts?: { renderer: 'canvas' }): EChartsInstance;
  getInstanceByDom(el: HTMLElement): EChartsInstance | undefined;
  use(components: unknown[]): void;
}

export type ChartOptionHook = (el: HTMLElement, chart: EChartsInstance, option: Record<string, unknown>) => void;

let optionHook: ChartOptionHook | null = null;
export function setChartOptionHook(hook: ChartOptionHook | null): void {
  optionHook = hook;
}

const charts = new WeakMap<HTMLElement, EChartsInstance>();
const observers = new WeakMap<HTMLElement, ResizeObserver>();
let ready: Promise<EChartsLib> | undefined;

export const loadEcharts = (): Promise<EChartsLib> => {
  if (!ready) {
    ready = Promise.all([
      // @ts-ignore -- optional peer dependency installed by consuming apps (site, liberty-machine)
      import('echarts/core'),
      // @ts-ignore -- optional peer dependency installed by consuming apps (site, liberty-machine)
      import('echarts/charts'),
      // @ts-ignore -- optional peer dependency installed by consuming apps (site, liberty-machine)
      import('echarts/components'),
      // @ts-ignore -- optional peer dependency installed by consuming apps (site, liberty-machine)
      import('echarts/renderers'),
    ]).then(([core, ch, co, re]) => {
      core.use([
        ch.LineChart, ch.BarChart, ch.ScatterChart, ch.HeatmapChart, ch.PieChart, ch.RadarChart,
        co.GridComponent, co.TooltipComponent, co.LegendComponent, co.MarkLineComponent, co.MarkAreaComponent,
        co.VisualMapComponent, co.GraphicComponent, co.PolarComponent, co.RadarComponent, co.DataZoomComponent,
        re.CanvasRenderer,
      ]);
      return core as unknown as EChartsLib;
    }).catch((err) => {
      ready = undefined;
      throw err;
    });
  }
  return ready;
};

/** Resolve when the element is in (or near) the viewport: charts load when they are read. */
export const inView = (el: HTMLElement): Promise<void> => new Promise((resolve) => {
  if (typeof IntersectionObserver === 'undefined') return resolve();
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); resolve(); }
  }, { rootMargin: '250px' });
  io.observe(el);
});

export const chartOf = (el: HTMLElement): EChartsInstance | undefined => charts.get(el);

export function disposeChart(el: HTMLElement): void {
  observers.get(el)?.disconnect();
  observers.delete(el);
  const c = charts.get(el);
  if (c) {
    try { c.dispose(); } catch { /* already gone */ }
    charts.delete(el);
  }
}

/** Draw (or redraw) an ECharts option in a div; the instance is reused and resized with the element. */
export async function echartsPlot(el: HTMLElement, option: Record<string, unknown>): Promise<void> {
  await inView(el);
  const echarts = await loadEcharts();
  let c = charts.get(el);
  if (c && !el.querySelector('canvas')) {
    disposeChart(el);
    c = undefined;
  }
  if (!c) {
    const inst = echarts.init(el, null, { renderer: 'canvas' });
    c = inst;
    charts.set(el, inst);
    if (typeof ResizeObserver !== 'undefined') {
      observers.get(el)?.disconnect();
      const ro = new ResizeObserver(() => inst.resize());
      ro.observe(el);
      observers.set(el, ro);
    }
  }
  optionHook?.(el, c, option);
  c.setOption(option, { notMerge: true });
}
