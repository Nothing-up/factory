// The Release tab of a size page (15 November; Justin: "when we start releasing our first models to hugging face
// they're going to be compared to the tests and intelligence indexes, so should this page reflect that").
//
// The release tab is the flagship's record: the model card (the figures we would publish) beside the voyage's own
// passport. The readings are scoped to the flagship run (thorp/release.py), so the card describes the ship that would
// be released, not the best number any arm ever produced at the size.

import { cardCls, emptyCls, tableCls } from '../../lib/ui';
import SizeMakeup from './SizeMakeup';
import Passport, { type PassportView } from '../Passport';
import { useApi } from '../../lib/useApi';

type Reading = { value: number; run: string; run_id: string; status?: string } | null;
type ReleaseTest = {
  key: string; name: string; group: string; metric: string; better: 'lower' | 'higher'; unit: string;
  internal: boolean; about: string; honest: Reading; rigged: Reading; read_by: number; honest_by: number;
  bar_model: string | null; bar_value: number | null; bar_basis: string;
};
type Values = { version: number; groups: { key: string; name: string; params: { param: string; words: string; written: boolean }[] }[] };
type Flagship = { name: string; run_id: string; version: number | null; tokeniser: string; recipe: string; passes: number | null; opt_in: string };
export type Release = { size: string; flagship?: Flagship | null; tests: ReleaseTest[]; charters: { key: string; name: string; metric: string; better: string }[] };
type VersionInfo = { version: number; status: string; note: string };

const short = (n: string): string => n.replace(/^.*@v[\d.]+-?/, '');
// the release's ships are Ned Kelly's and Edith Cowan's, not their preset keys (25 November, Justin: "the model is the
// ned kelly 400k"). The repo id keeps the house prefix; the card shows the name.
const MODEL_NAMES: Record<string, string> = {
  '300k': 'Ned Kelly 400k', '9m': 'Ned Kelly 7m', '6m': 'Ned Kelly 7m', '50m': 'Edith Cowan 70m', '500m': 'Edith Cowan 0.5B',
};
const modelNameOf = (preset: string): string => MODEL_NAMES[preset] || `nothing-up-my-sleeve-${preset}`;
const modelRepoOf = (preset: string): string =>
  `nothing-up-my-sleeve-${(MODEL_NAMES[preset] || preset).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')}`;

export default function SizeRelease({ preset, active, release, values, versions }: {
  preset: string; active: boolean; release: Release | null; values: Values | null; versions: VersionInfo[];
}) {
  // the release is the flagship's passport: the figures below are read from that run's passport, not from a size-wide scan
  const fl = release?.flagship || null;
  const modelName = modelNameOf(preset);
  const modelRepo = modelRepoOf(preset);
  const pass = useApi<{ passport: PassportView | null; why: string | null }>(
    fl?.run_id ? `/api/passport?run=${encodeURIComponent(fl.run_id)}` : null, 60000,
  );
  if (!active) return null;
  if (!release) return <section className={cardCls(false, 'panel')}><div className={emptyCls()}>reading the release readings…</div></section>;

  const cur = versions.find((v) => v.status === 'current') || null;
  // the release is the flagship's claim (25 November): the card describes the ship the table reads, not the current
  // charter version, which may have no voyages of its own
  const version = fl?.version ?? cur?.version ?? null;
  const get = (param: string): string => {
    for (const g of values?.groups || []) {
      const p = g.params.find((x) => x.param === param);
      if (p) return p.written ? p.words : '';
    }
    return '';
  };
  const tokeniser = fl?.tokeniser || [get('tokeniser.kind'), get('tokeniser.vocab')].filter(Boolean).join(' · ');
  const recipe = fl?.recipe || get('data.recipe');
  const passes = fl?.passes ?? get('data.passes');
  const p = pass.data?.passport || null;
  const figures: [string, string][] = p ? [
    ['parameters', p.training.params != null ? p.training.params.toLocaleString() : '–'],
    ['tokens seen', p.training.tokens_seen != null ? `${(p.training.tokens_seen / 1e9).toFixed(2)}B` : '–'],
    ['tokens per parameter', p.training.tokens_per_param != null ? p.training.tokens_per_param.toLocaleString() : '–'],
    ['passes', p.training.passes != null ? String(p.training.passes) : '–'],
    ['corpus', p.corpus.version || '–'],
    ['corpus titles', p.corpus.rows != null ? p.corpus.rows.toLocaleString() : '–'],
    ['weights', p.weights.sha256 ? p.weights.sha256.slice(0, 12) : '–'],
    ['persona', p.persona.verdict || '–'],
    ['tokeniser', tokeniser || '–'],
    ['licence', 'CC BY-NC 4.0 (ships) · Apache-2.0 (code)'],
  ] : [];

  return (
    <>
      <div className="releasepair">
        {p ? (
          <section className={cardCls(false, 'panel')} id="releasemodelcard">
            <h2>The model card <span className="note">the figures we would publish: the hull and its tokens, the corpus it read, its weights and character, the tokeniser, the licence — and the passport every one of them is read from</span></h2>
            <div className="grid gap-2" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 150px), 1fr))' }}>
              <div className={cardCls(false, 'gap-0.5')}><div className="note uppercase tracking-[.06em]">the model</div><div className="text-lg font-semibold">{modelName}</div><div className="s text-muted-foreground mono">{modelRepo} · not released yet</div></div>
              <div className={cardCls(false, 'gap-0.5')}><div className="note uppercase tracking-[.06em]">the recipe</div><div className="text-lg font-semibold">charter v{version ?? '–'}</div><div className="s text-muted-foreground">{fl ? `the flagship · ${short(fl.name)}` : cur?.status || 'no current version'}</div></div>
              <div className={cardCls(false, 'gap-0.5')}><div className="note uppercase tracking-[.06em]">the tokeniser</div><div className="text-lg font-semibold">{tokeniser || '–'}</div><div className="s text-muted-foreground">pieces, shared by every arm of the charter</div></div>
              <div className={cardCls(false, 'gap-0.5')}><div className="note uppercase tracking-[.06em]">the data</div><div className="text-lg font-semibold">{recipe ? `${recipe.split('/').pop()?.replace(/\.csv$/, '')} × ${passes || '?'}` : '–'}</div><div className="s text-muted-foreground">{fl?.opt_in || 'English books printed before 1930, authors dead by 1955'}</div></div>
              <div className={cardCls(false, 'gap-0.5')}><div className="note uppercase tracking-[.06em]">the licence</div><div className="text-lg font-semibold">CC BY-NC 4.0</div><div className="s text-muted-foreground">the ships licence; the code is Apache-2.0</div></div>
            </div>
            <div className="scroll mt-2">
              <table className={tableCls.table}>
                <tbody className={tableCls.body}>
                  {figures.map(([k, v]) => (
                    <tr key={k} className={tableCls.row}><th className={tableCls.th}>{k}</th><td className={tableCls.td}><b className="mono">{v}</b></td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="s text-muted-foreground mt-1">Read from passport {p.sha256?.slice(0, 12) || '–'}, sealed {p.created_at || '–'}.</div>
          </section>
        ) : null}

        {fl ? (
          <section className={cardCls(false, 'panel')} id="releasepassport">
            <h2>The flagship’s passport <span className="note">what this release actually carries: the corpus it read, the register it was loaded from, its weights and its character, sealed when the voyage ended</span></h2>
            {pass.error ? <div className={emptyCls()}>the passport could not be read: {pass.error}</div>
              : !pass.data ? <div className={emptyCls()}>reading the flagship’s passport…</div>
              : p ? <div className="runpassport"><Passport p={p} /></div>
              : <div className={emptyCls()}>this flagship holds no passport: {pass.data.why || 'none has been emitted'}.</div>}
          </section>
        ) : null}
      </div>

      <SizeMakeup preset={preset} active={active} />

    </>
  );
}
