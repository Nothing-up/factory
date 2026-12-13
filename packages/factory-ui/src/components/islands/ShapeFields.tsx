// The Shape controls shared by the draft editor and the arm designer (15 November): the numbers and presets for the
// hull, GQA/head size/context, the stretch menu, the backend with the lane it implies, and the per-layer layout grid.
// The server's dry run is the authority on combinations; this component only offers values that make sense.

import { selectCls, fieldCls, pillCls, alertCls } from '../../lib/ui';
import HelpTip from './HelpTip';
import { Select } from '../ui/select';

export type ShapeValue = {
  layers: number; width: number; heads: number; kv_heads: number; head_dim: number | null; context: number;
  stretch: { to?: number; at?: number } | null; backend: string; layout?: unknown; ffn_layout?: unknown;
  mixer?: string; feed_forward?: string;
};

const MIXERS: [string, string][] = [
  ['attn', 'attention'], ['ssm', 'Mamba-2'], ['deltanet', 'Gated DeltaNet'], ['parallel', 'attention ∥ SSM'], ['ffn_only', 'none (feed-forward only)'],
];
const FFNS: [string, string][] = [
  ['gelu', 'GELU'], ['swiglu', 'SwiGLU'], ['relu2', 'squared ReLU'], ['geglu', 'GeGLU'], ['moe', 'mixture of experts'], ['none', 'none'],
];

const num = (v: unknown, d: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : d);

const floor = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, Math.round(v)));

export default function ShapeFields({ value, onChange, errors = [], showLayout = true }: {
  value: ShapeValue; onChange: (param: string, value: unknown) => void; errors?: string[]; showLayout?: boolean;
}) {
  const heads = floor(num(value.heads, 2), 1, 64);
  const layers = floor(num(value.layers, 3), 1, 96);
  const context = floor(num(value.context, 1024), 64, 65536);
  const kv = num(value.kv_heads, 0);
  const hd = value.head_dim ?? 0;
  const backend = value.backend === 'torch' ? 'torch' : 'mlx';
  const lane = backend === 'torch' ? 'Vast lane' : 'Mac lane';

  const gqa: { v: number; label: string }[] = [{ v: 0, label: 'MHA — one K/V per query head' }];
  if (heads > 1) gqa.push({ v: 1, label: 'MQA — all query heads share one' });
  for (let d = 2; d < heads; d += 1) if (heads % d === 0) gqa.push({ v: d, label: `GQA — ${d} key/value groups` });
  if (!gqa.some((x) => x.v === kv)) gqa.push({ v: kv, label: `custom — ${kv} groups` });

  const layoutArr: unknown[] = Array.isArray(value.layout) ? value.layout : [];
  const ffArr: unknown[] = Array.isArray(value.ffn_layout) ? value.ffn_layout : [];
  const mixerAt = (i: number): string => {
    const e = layoutArr[i];
    if (typeof e === 'string') return e;
    if (e && typeof e === 'object' && 'mixer' in e) return String((e as { mixer?: unknown }).mixer);
    return value.mixer === 'mamba2' ? 'ssm' : value.mixer === 'deltanet' ? 'deltanet' : value.mixer === 'parallel' ? 'parallel' : 'attn';
  };
  const ffnAt = (i: number): string => (typeof ffArr[i] === 'string' ? String(ffArr[i]) : value.feed_forward || 'gelu');
  const setLayer = (i: number, slot: 'mixer' | 'ffn', v: string): void => {
    const mixers = Array.from({ length: layers }, (_, j) => (j === i ? (slot === 'mixer' ? v : mixerAt(j)) : mixerAt(j)));
    const ffns = Array.from({ length: layers }, (_, j) => (j === i ? (slot === 'ffn' ? v : ffnAt(j)) : ffnAt(j)));
    onChange('model.layout', mixers.every((m) => m === 'attn') ? null : mixers);
    onChange('model.ffn_layout', ffns.every((f) => f === 'gelu') ? null : ffns);
  };

  return (
    <div className="grid gap-2">
      <div className="grid gap-2" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 220px), 1fr))' }}>
        <label className="s grid gap-1">layers
          <input className={fieldCls('w-full')} type="number" min={1} max={96} value={layers}
            onChange={(e) => onChange('model.layers', floor(Number(e.target.value), 1, 96))} />
        </label>
        <label className="s grid gap-1">width
          <input className={fieldCls('w-full')} type="number" min={8} max={4096} step={8} value={value.width}
            onChange={(e) => onChange('model.width', floor(Number(e.target.value), 8, 4096))} />
        </label>
        <label className="s grid gap-1">query heads
          <input className={fieldCls('w-full')} type="number" min={1} max={64} value={heads}
            onChange={(e) => onChange('model.heads', floor(Number(e.target.value), 1, 64))} />
        </label>
        <label className="s grid gap-1"><span>{kv === heads ? 'KV heads (MHA)' : 'GQA groups'}
          <HelpTip label="What GQA, MHA and MQA mean">
                <b>GQA: who shares the keys and values</b><br />
                Every query head normally gets its own key/value head — <b>MHA</b>. Grouped-query attention lets several query heads
                share one key/value head; <b>MQA</b> is the extreme where they all share one. Sharing saves KV-cache memory and
                inference work, but changes what each head can attend to.<br /><br />
                At <b>2 query heads</b> there are only two distinct settings: MHA (0, one K/V per head) and MQA (1, both share one).
                A middle GQA setting needs at least 4 query heads. The 300k tried MQA and it cost the mover and the bridge, so v0.1
                keeps MHA. The Liberty Machine's <b>gqa</b> policy records this constraint and refuses a K/V count that does not
                divide the query heads.
          </HelpTip>
        </span>
          <div className="grid gap-1">
            <Select className={selectCls('w-full')} value={String(kv)} onChange={(e) => onChange('model.kv_heads', Number(e.target.value))}>
              {gqa.map((x) => <option key={x.v} value={String(x.v)}>{x.label}</option>)}
            </Select>
            <input className={fieldCls('w-full')} type="number" min={0} max={heads} value={kv} onChange={(e) => onChange('model.kv_heads', floor(Number(e.target.value), 0, heads))} aria-label={kv === heads ? 'key/value heads (MHA)' : 'custom GQA groups'} title={kv === heads ? 'one key/value head per query head: full multi-head attention' : 'custom number of key/value groups'} />
          </div>
        </label>
        <label className="s grid gap-1">head size
          <div className="grid gap-1">
            <Select className={selectCls('w-full')} value={String(hd)} onChange={(e) => onChange('model.head_dim', Number(e.target.value) || null)}>
              <option value="0">default ({Math.floor(value.width / heads)} = width ÷ heads)</option>
              {[16, 32, 64].map((x) => <option key={x} value={String(x)}>{x}</option>)}
              {hd && ![16, 32, 64].includes(hd) ? <option value={String(hd)}>{hd} (custom)</option> : null}
            </Select>
            <input className={fieldCls('w-full')} type="number" min={4} max={512} value={hd || ''} placeholder="auto (width ÷ heads)" onChange={(e) => onChange('model.head_dim', e.target.value ? floor(Number(e.target.value), 4, 512) : null)} aria-label="custom head size" title="custom head dimension; empty is width ÷ heads" />
          </div>
        </label>
        <label className="s grid gap-1">context
          <div className="grid gap-1">
            <Select className={selectCls('w-full')} value={[512, 1024, 2048, 4096].includes(context) ? String(context) : 'custom'} onChange={(e) => e.target.value === 'custom' ? undefined : onChange('model.context', Number(e.target.value))}>
              {[512, 1024, 2048, 4096].map((x) => <option key={x} value={String(x)}>{x}</option>)}
              {[512, 1024, 2048, 4096].includes(context) ? null : <option value="custom">{context} (custom)</option>}
            </Select>
            <input className={fieldCls('w-full')} type="number" min={64} max={65536} step={64} value={context} onChange={(e) => onChange('model.context', floor(Number(e.target.value), 64, 65536))} aria-label="custom context" />
          </div>
        </label>
        <label className="s grid gap-1">backend
          <Select className={selectCls('w-full')} value={backend} onChange={(e) => onChange('model.backend', e.target.value === 'torch' ? 'torch' : null)}>
            <option value="mlx">MLX (the Mac)</option><option value="torch">torch (a hired GPU)</option>
          </Select>
        </label>
      </div>
      <div className="s flex flex-wrap items-center gap-2">
        <span className={pillCls(backend === 'torch' ? 'accent' : '')}>{lane}</span>
        <span className="text-muted-foreground">the backend picks the lane; the coordinator may still send a large preset abroad</span>
      </div>
      {showLayout ? (
        <details className="mt-1">
          <summary className="s cursor-pointer">layer layout <span className="note">mixer and feed-forward by layer; every layer starts from the hull's attention + GELU</span></summary>
          <div className="scroll mt-1">
            <table className="text-sm" aria-label="shape layer layout">
              <thead><tr><th className="text-left pr-3 s text-muted-foreground">layer</th><th className="text-left pr-3 s text-muted-foreground">mixer</th><th className="text-left s text-muted-foreground">feed-forward</th></tr></thead>
              <tbody>
                {Array.from({ length: layers }, (_, i) => (
                  <tr key={i}>
                    <td className="pr-3 mono">{i + 1}</td>
                    <td className="pr-3"><Select className={selectCls()} value={mixerAt(i)} onChange={(e) => setLayer(i, 'mixer', e.target.value)} aria-label={`layer ${i + 1} mixer`}>{MIXERS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</Select></td>
                    <td><Select className={selectCls()} value={ffnAt(i)} onChange={(e) => setLayer(i, 'ffn', e.target.value)} aria-label={`layer ${i + 1} feed-forward`}>{FFNS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</Select></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      ) : null}
      {errors.length ? <div className={alertCls('no')}>{errors.map((e) => <div key={e}>{e}</div>)}</div> : null}
    </div>
  );
}
