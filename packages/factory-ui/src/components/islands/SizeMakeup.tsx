// The makeup of the releases (16 November; Justin: "The makeup of the releases ... show what a release is made of,
// and why it costs what it costs"). Two panels on the Release tab, from one payload:
//
//   A. the parameter makeup of every size the page covers: total, embedding and non-embedding parameters, and the
//      share of the model that is the embedding table (width × vocab);
//   B. one training step's memory: every tensor a step holds, in bytes, each row marked measured (a run's own
//      figure) or derived (arithmetic from the spec), with the arithmetic shown.
//
// Nothing is derived here: thorp/makeup.py gathers the size's charter values and runs, calls the model's
// parameter_counts(), does the arithmetic and writes the unit. This island draws it. The live endpoint is
// /api/makeup; while the running dashboard predates it the page falls back to the generated JSON snapshot checked
// in beside the other data (python -m thorp.makeup --write), the same pattern as the Shipyard's Software tab. The
// snapshot is the same generator, not a second list, and a test holds the file to it.

import { useApi } from '../../lib/useApi';
import { cardCls, emptyCls, pillCls, tableCls } from '../../lib/ui';
import { useDoc } from '../../lib/reach';

type Run = {
  name: string; run_id: string; status: string; started: string | null; hardware: string | null;
  log_line: string | null; mem_gb: number | null;
};
type SizeRow = {
  size: string; width: number; vocab: number; total: number; embedding: number; non_embedding: number;
  embedding_share: number; embedding_share_text: string; source: 'measured' | 'preset'; run: Run | null;
  formula: string;
};
type MemRow = {
  key: string; label: string; what: string; group: 'step' | 'loss' | 'measured'; basis: 'measured' | 'derived';
  bytes: number; size: string; arithmetic: string; note?: string;
};
type Total = { bytes: number; size: string; short: string };
type Payload = {
  size: string;
  panel_a: { this_size: string; rows: SizeRow[]; formula: string; note: string };
  panel_b: {
    inputs: {
      batch_tokens: { value: number; from: string };
      vocab: { value: number; from: string };
      layers: { value: number; from: string };
      width: { value: number; from: string };
      precision: { value: string; bytes: number; from: string };
      feed_forward: { value: string; from: string };
      params: { total: number; embedding: number; source: string; from: string };
      charter: { version: number | null; status: string; label: string };
      run: Run | null;
    };
    activation: { arrays: { name: string; widths: number }[]; per_layer: number; total_arrays: number; bytes: number; size: string };
    rows: MemRow[];
    totals: {
      step: number; step_size: string; step_short: string;
      loss: number; loss_size: string; loss_short: string;
      all: number; all_size: string; all_short: string;
      measured: number | null; measured_size: string | null; measured_short: string | null;
    };
    headline: {
      weights: Total; logits_family: Total; step: Total; measured: Total | null; ratio: number; line: string;
    };
    note: string;
    size: string;
  };
  sources: string[];
};
type Snapshot = { sizes: string[]; presets: Record<string, Payload> };


const GROUPS: { key: MemRow['group']; title: string; about: string }[] = [
  { key: 'step', title: 'what the step holds', about: 'the model, its gradients, the batch’s logits and the activations, every step' },
  { key: 'loss', title: 'the loss, if it upcasts the whole batch', about: 'the two fp32 working copies a whole-batch cross-entropy adds' },
  { key: 'measured', title: 'as a run measured it', about: 'the run’s own peak, which includes the kernels’ buffers' },
];

function Basis({ basis, word }: { basis: MemRow['basis']; word?: string }) {
  return (
    <span className={pillCls(basis === 'measured' ? 'good' : '')} title={basis === 'measured'
      ? 'a figure a run or its log recorded' : 'arithmetic from the spec; the arithmetic is beside it'}>
      {word ?? basis}
    </span>
  );
}

function Stat({ k, v, s }: { k: string; v: string; s: string }) {
  return (
    <div className={cardCls(false, 'gap-0.5')}>
      <div className="note uppercase tracking-[.06em]">{k}</div>
      <div className="text-lg font-semibold tabular-nums">{v}</div>
      <div className="s text-muted-foreground">{s}</div>
    </div>
  );
}

export default function SizeMakeup({ preset, active }: { preset: string; active: boolean }) {
  const live = useApi<Payload>(`/api/makeup?preset=${encodeURIComponent(preset)}`, 60000, active);
  // 17 November: the fallback snapshot is a page document in Postgres, fetched not imported
  const { data: snap } = useDoc<Snapshot>('makeup');
  const d = (live.data && live.data.size === preset ? live.data : null) ?? snap?.presets[preset] ?? null;
  if (!active) return null;
  if (!snap) return <section className={cardCls(false, 'panel')} id="makeup"><h2>The makeup of the releases</h2><div className={emptyCls()}>reading the makeup…</div></section>;
  if (!d) {
    return (
      <section className={cardCls(false, 'panel')} id="makeup">
        <h2>The makeup of the releases</h2>
        <div className={emptyCls()}>the makeup covers {snap.sizes.join(', ')}; this size is not one of them.</div>
      </section>
    );
  }
  const a = d.panel_a;
  const b = d.panel_b;
  const i = b.inputs;
  const stale = !live.data && !!live.error;

  return (
    <section className={cardCls(false, 'panel')} id="makeup">
      <h2>
        The makeup of the releases{' '}
        <span className="note">
          what a release is made of, and why it costs what it costs: the parameters a size spends on its embedding
          table, and every tensor one training step holds. Measured rows are a run’s own figures; derived rows are
          arithmetic from the spec, with the arithmetic beside them so it can be checked. Every size is in bytes or a
          decimal multiple named beside it (MB = 1e6, GB = 1e9); no binary units, and no unit inferred from a tool.
        </span>
      </h2>

      <div className="grid gap-2" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 200px), 1fr))' }}>
        <Stat k="the weights" v={b.headline.weights.short} s={b.headline.weights.size} />
        <Stat k="the step’s logits" v={b.headline.logits_family.short}
          s={`${b.headline.ratio.toLocaleString()}× the model · ${b.headline.logits_family.size}`} />
        <Stat k="the whole step" v={b.headline.step.short}
          s={`${b.totals.all_size} · the loss’s fp32 copies included`} />
        {b.headline.measured
          ? <Stat k="a run measured" v={b.headline.measured.short}
              s={`${i.run ? i.run.name : 'the run'} · ${i.run ? i.run.status : ''}`} />
          : <Stat k="a run measured" v="–" s="no run of this size recorded a peak" />}
      </div>
      <div className="s">{b.headline.line}</div>
      {stale ? (
        <div className="s text-muted-foreground">
          {/401|log in/i.test(live.error || '') ? (
            <>read from the generated snapshot (<a className="underline" href={`/login?next=${encodeURIComponent(location.pathname)}`}>log in</a> for live figures).</>
          ) : (
            <>read from the generated snapshot: this dashboard has no /api/makeup yet, so the figures are as of
            {' '}<span className="mono">python -m thorp.makeup --write</span>. The snapshot is the same generator the
            endpoint serves, and a test holds it to it.</>
          )}
        </div>
      ) : null}

      <div className={cardCls(false, 'gap-1')}>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3>A · the parameter makeup</h3>
          <span className="note">the table is one row a piece, so a vocabulary is a parameter choice</span>
        </div>
        <div className="scroll">
          <table className={tableCls.table}>
            <thead className={tableCls.head}>
              <tr className={tableCls.row}>
                <th className={tableCls.th}>size</th>
                <th className={tableCls.th}>parameters</th>
                <th className={tableCls.th}>the table</th>
                <th className={tableCls.th}>the rest</th>
                <th className={tableCls.th}>the table is</th>
                <th className={tableCls.th}>from</th>
              </tr>
            </thead>
            <tbody className={tableCls.body}>
              {a.rows.map((r) => (
                <tr key={r.size} className={tableCls.row}>
                  <td className={tableCls.td}>
                    <b>{r.size}</b>
                    {r.size === a.this_size ? <span className={`${pillCls('accent')} ml-1`}>this page</span> : null}
                    <div className="s text-muted-foreground">{r.width.toLocaleString()} wide × {r.vocab.toLocaleString()} pieces</div>
                  </td>
                  <td className={tableCls.td}><b>{r.total.toLocaleString()}</b></td>
                  <td className={tableCls.td}>
                    {r.embedding.toLocaleString()}
                    <div className="s text-muted-foreground">{r.formula}</div>
                  </td>
                  <td className={tableCls.td}>{r.non_embedding.toLocaleString()}</td>
                  <td className={tableCls.td}><b>{r.embedding_share_text}</b></td>
                  <td className={tableCls.td}>
                    <Basis basis={r.source === 'measured' ? 'measured' : 'derived'} word={r.source} />
                    {r.run ? (
                      <div className="s mono" title={r.run.log_line || undefined}>
                        {r.run.name}
                        <span className="text-muted-foreground"> · {r.run.status}</span>
                      </div>
                    ) : <div className="s text-muted-foreground">the preset-built model</div>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="s text-muted-foreground">{a.formula}. {a.note}</div>
      </div>

      <div className={cardCls(false, 'gap-1')}>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3>B · one training step’s memory</h3>
          <span className="note">the model is not the memory: the batch’s logits are</span>
        </div>
        <div className="s text-muted-foreground">
          {i.charter.version != null ? `charter v${i.charter.version} (${i.charter.label})` : 'the preset'} ·{' '}
          {i.batch_tokens.value.toLocaleString()} tokens a step · {i.vocab.value.toLocaleString()} pieces ·{' '}
          {i.layers.value.toLocaleString()} layers × {i.width.value.toLocaleString()} wide ·{' '}
          {i.precision.value} ({i.precision.bytes} B a value) · {i.feed_forward.value}
        </div>
        <div className="scroll">
          <table className={tableCls.table}>
            <thead className={tableCls.head}>
              <tr className={tableCls.row}>
                <th className={tableCls.th}>tensor</th>
                <th className={tableCls.th}>size</th>
                <th className={tableCls.th}>basis</th>
                <th className={tableCls.th}>the arithmetic</th>
              </tr>
            </thead>
            {GROUPS.map((g) => {
              const rows = b.rows.filter((r) => r.group === g.key);
              if (!rows.length) return null;
              return (
                <tbody key={g.key} className={tableCls.body}>
                  <tr className={tableCls.row}>
                    <td className={tableCls.td} colSpan={4} title={g.about}>
                      <span className="note uppercase tracking-[.06em]">{g.title}</span>{' '}
                      <span className="s text-muted-foreground">— {g.about}</span>
                    </td>
                  </tr>
                  {rows.map((r) => (
                    <tr key={r.key} className={tableCls.row}>
                      <td className={tableCls.td}>
                        <b>{r.label}</b>
                        <div className="s text-muted-foreground">{r.what}</div>
                        {r.note ? <div className="s mt-1">{r.note}</div> : null}
                      </td>
                      <td className={tableCls.td}><b className="mono">{r.size}</b></td>
                      <td className={tableCls.td}><Basis basis={r.basis} /></td>
                      <td className={tableCls.td}><span className="s">{r.arithmetic}</span></td>
                    </tr>
                  ))}
                </tbody>
              );
            })}
            <tfoot>
              <tr className={tableCls.row}>
                <td className={tableCls.td} colSpan={2}>
                  <b>what the step holds</b>
                  <div className="s text-muted-foreground">weights, logits, dlogits, activations, gradients, AdamW’s state</div>
                </td>
                <td className={tableCls.td} colSpan={2}><b className="mono">{b.totals.step_size}</b></td>
              </tr>
              <tr className={tableCls.row}>
                <td className={tableCls.td} colSpan={2}>
                  <b>the loss’s fp32 working set</b>
                  <div className="s text-muted-foreground">the cast and the log-softmax, if neither is fused</div>
                </td>
                <td className={tableCls.td} colSpan={2}><b className="mono">{b.totals.loss_size}</b></td>
              </tr>
              <tr className={tableCls.row}>
                <td className={tableCls.td} colSpan={2}>
                  <b>the whole step, all in</b>
                  <div className="s text-muted-foreground">the derived arithmetic, before the kernels’ own buffers</div>
                </td>
                <td className={tableCls.td} colSpan={2}><b className="mono">{b.totals.all_size}</b></td>
              </tr>
            </tfoot>
          </table>
        </div>
        <div className="s text-muted-foreground">{b.note}</div>
        <details>
          <summary className="s cursor-pointer">what the activations are, and the sources</summary>
          <div className="s mt-1">
            The activations are {b.activation.total_arrays.toLocaleString()} width-sized tensors ({b.activation.per_layer} a
            layer × {i.layers.value.toLocaleString()} layers, plus the last stream):{' '}
            {b.activation.arrays.map((x, n) => <span key={x.name}>{n ? ' · ' : ''}{x.name} ({x.widths})</span>)}.
          </div>
          <ul className="s mt-1">
            {d.sources.map((x) => <li key={x}>{x}</li>)}
          </ul>
        </details>
      </div>
    </section>
  );
}
