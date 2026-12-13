// Pretraining and post-training, made explicit. The base charter is pretraining; SFT is a separate,
// signed stage. Values come from the charter's own fields; planned SFT is labelled planned.

import { useApi } from '../../lib/useApi';
import { cardCls, pillCls } from '../../lib/ui';
import type { ClassChartersData } from '../../lib/apiTypes';

type Field = { key: string; name?: string; value: unknown; group?: string };
type PipelineStage = { name?: string; passes?: number };

const val = (fields: Field[], key: string): unknown => fields.find((f) => f.key === key)?.value ?? '—';

function stages(fields: Field[]): PipelineStage[] {
  const raw = val(fields, 'data.stages');
  if (Array.isArray(raw)) return raw as PipelineStage[];
  try { const x: unknown = JSON.parse(String(raw)); return Array.isArray(x) ? (x as PipelineStage[]) : []; } catch { return []; }
}

export default function TrainingPipeline({ preset, version, fields: given, pretraining, posttraining }: { preset: string; version?: number | null; fields?: Field[]; pretraining?: React.ReactNode; posttraining?: React.ReactNode }) {
  const api = useApi<ClassChartersData>(given ? null : `/api/class_charters?preset=${encodeURIComponent(preset)}${version ? `&version=${version}` : ''}`, 60000, !given);
  const fields = given || (api.data?.base_fields || []);
  const st = stages(fields);
  const field = (k: string) => { const v = val(fields, k); return Array.isArray(v) ? v.join(', ') : String(v); };
  const stageLine = st.length
    ? st.map((s) => `${s.name} (${s.passes ?? 1} pass${(s.passes ?? 1) === 1 ? '' : 'es'})`).join(' → ')
    : field('data.recipe') !== '—' ? `${field('data.recipe')} (${field('data.passes')} passes)` : '—';
  return (
    <section id="training-pipeline" className={cardCls(false, 'panel')}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2>Pretraining and post-training <span className="note">the base is pretraining · SFT is a separate signed stage</span></h2>
        <span className={pillCls()}>{preset}{version ? ` · v${version}` : ''}</span>
      </div>
      <div className="grid gap-3 md:grid-cols-2">
        <div className="rounded-lg border border-border/60 p-3">
          <div className="flex items-baseline justify-between gap-2"><b>Pretraining</b><span className={pillCls('good')}>base</span></div>
          <div className="s text-muted-foreground">Next-token prediction on the language corpus. No instruction pairs, no tools.</div>
          <dl className="grid grid-cols-[max-content_1fr] gap-x-3 gap-y-1 text-sm mt-2">
            <dt className="text-muted-foreground">data</dt><dd className="m-0">{stageLine}</dd>
            <dt className="text-muted-foreground">context</dt><dd className="m-0">{field('model.context')}</dd>
            <dt className="text-muted-foreground">optimiser</dt><dd className="m-0">{field('optim.name')} · lr {field('optim.lr')} · {field('optim.schedule')}</dd>
            <dt className="text-muted-foreground">batch</dt><dd className="m-0">{field('optim.batch_tokens')} tokens</dd>
            <dt className="text-muted-foreground">checkpoints</dt><dd className="m-0">every {field('checkpoint.every_steps')} steps</dd>
            <dt className="text-muted-foreground">readings</dt><dd className="m-0">{field('eval.evaluators')}</dd>
          </dl>
          {pretraining ? <div className="mt-3 border-t border-line pt-3">{pretraining}</div> : null}
          <div className="note mt-2">At 21m this is data-limited: the corpus is about 67M tokens, not the ~420M a 20×-parameter diet wants.</div>
        </div>
        <div className="rounded-lg border border-border/60 p-3">
          <div className="flex items-baseline justify-between gap-2"><b>Post-training · SFT</b><span className={pillCls('accent')}>planned</span></div>
          <div className="s text-muted-foreground">Supervised fine-tuning: curated input → output pairs, next-token loss, lower learning rate. It teaches behaviour and format, not new knowledge.</div>
          <div className="mt-2 text-sm">
            <div><b>Tool SFT</b> — 50m-instruct-v2, 3 passes, 8 tools, marks turns, lr 1e-4, two seeds.</div>
            <div><b>General SFT</b> — knowledge text, 2 passes, held-out 30-question seed, two seeds.</div>
            <div><b>Instruction SFT</b> — IFEval-style set, 1–2 passes, lr 1e-4.</div>
            <div><b>Retention</b> — BLiMP, content probe, IFEval, ARC after every SFT.</div>
          </div>
          {posttraining ? <div className="mt-3 border-t border-line pt-3">{posttraining}</div> : null}
          <div className="note mt-2">SFT is not part of the base charter. It gets its own sign-off and its own two seeds; it is the tool/general layer, not the language base.</div>
        </div>
      </div>
    </section>
  );
}
