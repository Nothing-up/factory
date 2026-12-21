// The passport, as one standard element (20 November, Justin: "a standardised UI element for our passport ... make it almost
// like what a document that Drake and his crew would have had to have had back in the day"). A sea-pass: vellum, ink, a
// double ruled border and a wax seal. Every page that shows a voyage's passport draws it with this component, so the
// claims always read the same way; the data is `/api/passports` (thorp/passport.py `public`).
//
// It says what the document records and no more: the cargo by stage (books, passes, sources, rights), the register the
// voyage read from, the weights' hash, the persona reading. The module's own warning stands under the seal: the passport
// is the filing cabinet, not the physics.

import { useState } from 'react';
import type React from 'react';
import '../styles/passport.css';
import { big } from '../lib/format';
import { sourceName } from '../lib/sources';
import { Tip } from './ui/tooltip';
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from '@ui-sdk/react/collapsible';

export interface PassportCorpusBuild {
  id: string; name: string; kind?: string; asset_uri?: string | null; manifest_uri?: string | null;
  sha256?: string | null; tokens?: number | null; documents?: number | null; mix_weight?: number;
}
export interface PassportCorpusSource {
  build_id: string; build_name?: string; mix_weight?: number; source_key: string; label?: string;
  share: number; effective_share: number; wing?: string | null; licence?: string | null;
  tokens?: number | null; documents?: number | null; source_url?: string | null; notes?: string | null;
}
export interface PassportStage {
  name: string; recipe: string | null; books: number | null; chars: number | null; passes: number | null;
  sources: Record<string, number> | null; nations: Record<string, number> | null; rights: Record<string, number> | null;
  /** what the stage is read for and the most passes that allows (26 November, policy `passes`) */
  purpose?: string | null; purpose_name?: string | null; cap?: number | null;
  /** per-stage Postgres corpus provenance (21 December) */
  tokens?: number | null; kind?: string | null; stage_run_id?: string | null; stage_run_name?: string | null;
  corpus_builds?: PassportCorpusBuild[] | null; corpus_sources?: PassportCorpusSource[] | null;
}
/** one purpose's share of the reading (thorp/purposes.py `summary`) */
export interface PassportPurpose {
  purpose: string; name: string; cap: number; stages: string[]; books?: number; chars?: number; chars_read?: number;
  max_passes?: number; over_cap?: boolean; share?: number | null;
}
export interface PassportView {
  run_id: string; name: string; ship: string | null; started?: string | null; finished: string | null; schema: number; sha256: string;
  created_at: string; verified_at: string | null;
  lineage: { kind: string | null; parent: { name?: string; run?: string } | null };
  corpus: { version: string | null; digest: string | null; rows: number | null; holes: number | null };
  weights: { sha256: string | null; step: number | null };
  persona: { name: string | null; verdict: string | null; split_cosine: number | null; vector_sha256: string | null };
  training: {
    params: number | null; tokens_seen: number | null; tokens_per_param: number | null; passes: number | null; unique_tokens: number | null; stages: PassportStage[];
    /** how much of what she read is Australian (21 November): characters read, by class (thorp/passport.py `australian_share`) */
    australian?: AustralianShare | null;
    /** what she was trained for, each purpose's share of the reading, against its cap on passes (26 November) */
    purposes?: PassportPurpose[] | null;
  };
  /** the heads she was taught by (21 November): every slot, its teacher's head and that head's lineage */
  circuit?: PassportCircuit | null;
  /** the ship in plain numbers (21 November): her size and shape, and how much she read before and on this leg */
  hull?: PassportHull | null;
  /** the voyage as a ship's log, from the record alone */
  log?: { step: number | null; share: number | null; when?: string | null; entry: string }[];
  /** the other ships she met and what she traded with each (21 November) */
  met?: { ship: string; ours: boolean; traded: string; what: string; share?: number | null }[];
  claim: {
    sources: string[]; nations: string[]; rights: string[]; single_source: boolean; unprovenanced: boolean;
    australian: boolean;
  };
}

/** her parameters by part (21 November, Justin: "the passport needs to reflect the breakdown of the parameters"), counted
 *  from the hull her spec builds; `matches_log` says the count agrees with the total the trainer logged at step 0 */
export interface PassportBreakdown {
  total: number;
  embedding: { params: number; shared: boolean; pieces: number; width: number | null; positions: number | null; factorised: boolean };
  body: { params: number; layers: number | null; width: number | null; mixer: string; feed_forward: string;
    parts: Partial<Record<'attention' | 'mamba' | 'feed_forward' | 'norms' | 'other', number>> };
  matches_log: boolean | null;
}

export interface PassportHull {
  size?: string | null; breakdown?: PassportBreakdown | null;
  params: number | null; layers: number | null; width: number | null; heads_per_layer: number | null; heads: number | null;
  head_width: number | null; context: number | null;
  pretraining: { tokens: number | null; per_param: number | null; from: string[] } | null;
  posttraining: { tokens: number | null; per_param: number | null } | null;
  tokens_total: number | null; per_param_total: number | null;
}

const n0 = (v: number | null | undefined): string => (v == null ? '—' : Math.round(v).toLocaleString('en-AU'));

/** The ship (21 November, Justin: "it should show what the total parameters are, the total heads, the total width and
 *  layers, and how many tokens per parameter it was trained, both in pre training and post training and it must
 *  present that in the most user friendly way possible"): four figures for her size and shape, then what she read as
 *  one bar in two parts, each part saying how many words every parameter saw. */
const MIXER: Record<string, string> = {
  parallel: 'attention and Mamba side by side', attention: 'attention', mamba: 'Mamba', hybrid: 'attention and Mamba in turn',
};
const FF: Record<string, string> = { swiglu: 'a SwiGLU feed-forward', gelu: 'a GELU feed-forward', relu2: 'a squared-ReLU feed-forward' };
const PART: [keyof PassportBreakdown['body']['parts'], string][] = [
  ['attention', 'attention'], ['mamba', 'Mamba'], ['feed_forward', 'feed-forward'], ['norms', 'norms'], ['other', 'other'],
];
const pct = (n: number, of: number): string => (of ? `${((100 * n) / of).toFixed(n / of < 0.01 ? 2 : 0)}%` : '');

/** Where her parameters are (21 November): the size she is named, beside the measured count that names it; the table
 *  that reads and writes the pieces; and the body, split by what each part does. One bar, then the same figures in words. */
function Breakdown({ b, size }: { b: PassportBreakdown; size?: string | null }) {
  const e = b.embedding;
  const parts = PART.filter(([k]) => b.body.parts[k]);
  return (
    <div className="pp-breakdown">
      <p className="pp-named">
        {size ? <><b>{size}</b> · </> : null}<b>{n0(b.total)}</b> parameters
        <span className="pp-sub"> ({b.total >= 1e6 ? `${(b.total / 1e6).toFixed(b.total < 1e7 ? 1 : 0)} million` : `${Math.round(b.total / 1e3)} thousand`})
          {b.matches_log ? ', as the trainer counted them when she sailed' : ''}</span>
      </p>
      <div className="pp-parambar" role="img" aria-label={`embedding ${n0(e.params)}; ${parts.map(([k, l]) => `${l} ${n0(b.body.parts[k])}`).join('; ')}`}>
        <span className="emb" style={{ flexGrow: e.params }} title={`embedding table ${n0(e.params)}`} />
        {parts.map(([k, l]) => <span key={k} className={`part ${k}`} style={{ flexGrow: b.body.parts[k] }} title={`${l} ${n0(b.body.parts[k])}`} />)}
      </div>
      <dl className="pp-params">
        <div><dt><i className="emb" aria-hidden="true" />The embedding table</dt><dd>{n0(e.params)}<span>{pct(e.params, b.total)}</span></dd>
          <p>{n0(e.pieces)} pieces × {n0(e.width)} wide, {e.shared ? 'one table shared by the input and the output' : 'an input table and a separate output table'}
            {e.factorised ? ', narrower than the body and projected up to it' : ''}{e.positions ? `, and ${n0(e.positions)} for the positions` : ''}</p></div>
        <div><dt>The body</dt><dd>{n0(b.body.params)}<span>{pct(b.body.params, b.total)}</span></dd>
          <p>{n0(b.body.layers)} layers × {n0(b.body.width)} wide, {MIXER[b.body.mixer] || b.body.mixer}, {FF[b.body.feed_forward] || `a ${b.body.feed_forward} feed-forward`}</p></div>
        {parts.map(([k, l]) => (
          <div key={k} className="pp-part"><dt><i className={`part ${k}`} aria-hidden="true" />{l}</dt><dd>{n0(b.body.parts[k])}<span>{pct(b.body.parts[k] || 0, b.total)}</span></dd></div>
        ))}
      </dl>
    </div>
  );
}

function Hull({ h }: { h: PassportHull }) {
  const pre = h.pretraining?.tokens || 0;
  const post = h.posttraining?.tokens || 0;
  const all = pre + post;
  const figs: [string, string, string | null][] = [
    ['parameters', n0(h.params), null],
    ['layers', n0(h.layers), null],
    ['width', n0(h.width), null],
    ['heads', n0(h.heads), h.heads_per_layer ? `${h.heads_per_layer} a layer` : null],
  ];
  return (
    <section className="pp-clause pp-hull">
      <h4>The ship</h4>
      <div className="pp-figs">
        {figs.map(([k, v, sub]) => (
          <div className="pp-fig" key={k}><b>{v}</b><span>{k}</span>{sub ? <i>{sub}</i> : null}</div>
        ))}
      </div>
      {h.breakdown ? <Breakdown b={h.breakdown} size={h.size} /> : null}
      {all ? (
        <>
          <div className="pp-readbar" role="img" aria-label={`pre-training ${big(pre)} tokens${post ? `, post-training ${big(post)} tokens` : ''}`}>
            <span className="pre" style={{ flexGrow: pre / all }} />
            {post ? <span className="post" style={{ flexGrow: post / all }} /> : null}
          </div>
          <div className="pp-reads">
            <div className="pp-read"><i className="pre" aria-hidden="true" />
              <span><b>Pre-training</b> {big(pre)} tokens{h.pretraining?.from?.length ? <span className="pp-sub"> on {h.pretraining.from.join(', then ')}</span> : null}</span>
              <span className="pp-tpp"><b>{n0(h.pretraining?.per_param)}</b> a parameter</span>
            </div>
            {h.posttraining ? (
              <div className="pp-read"><i className="post" aria-hidden="true" />
                <span><b>Post-training</b> {big(post)} tokens<span className="pp-sub"> on this voyage</span></span>
                <span className="pp-tpp"><b>{n0(h.posttraining.per_param)}</b> a parameter</span>
              </div>
            ) : null}
          </div>
          <p className="pp-plain">
            Every parameter has read about <b>{n0(h.per_param_total)}</b> tokens
            {h.posttraining ? <>: {n0(h.pretraining?.per_param)} before this voyage and {n0(h.posttraining.per_param)} on it.</> : '.'}
            {h.context ? <> She reads {n0(h.context)} tokens at a time.</> : null}
          </p>
        </>
      ) : null}
    </section>
  );
}

export interface PassportCircuit {
  slots: number | null; pinned: number; teachers: Record<string, number>; kinds: Record<string, number>;
  schedule: { weight?: number | null; hold?: number | null; fade?: number | null };
  muster: { slot: string; teacher: string | null; teacher_head: string; map: string | null; kind: string | null; role: string | null; knockout_pts: number | null }[];
  read_later?: boolean;
  /** a seeded leg pinned nothing itself: these are the heads its nearest circuit-taught ancestor was taught */
  inherited_from?: { run_id: string; name: string; legs_back: number } | null;
}

const KIND_MARK: Record<string, string> = { previous: 'P', induction: 'I', duplicate: 'D', fuzzy: 'F', suppress: 'S' };
const KIND_NAME: Record<string, string> = {
  previous: 'previous word', induction: 'induction', duplicate: 'duplicate word', fuzzy: 'fuzzy induction', suppress: 'copy suppression', unnamed: 'no named kind',
};
const teacherShort = (m: string | null): string => (m ? m.split('/').pop() || m : 'unknown');

/** The ship's log (21 November, Justin: "our passport needs to reflect more a ships log, captain's log type of thing"):
 *  the voyage's moments in order, each at its step and its share of the voyage. */
// the order the trades are told in: where she began, what she copied, what she was taught
const TRADES = ['her start', 'heads', 'answers', 'age-appropriate ratings', 'reasoning', 'conversation'];

function ShipsLog({ log, met }: { log: NonNullable<PassportView['log']>; met: NonNullable<PassportView['met']> }) {
  const ordered = [...met].sort((a, b) => (TRADES.indexOf(a.traded) + 99) % 99 - (TRADES.indexOf(b.traded) + 99) % 99);
  return (
    <section className="pp-clause pp-log">
      <h4>The ship's log</h4>
      {ordered.length ? (
        <div className="pp-met">
          <span className="pp-methead">Met at sea, and what was traded</span>
          <ul>
            {ordered.map((e, i) => (
              <li key={i}>
                <span className={`pp-trade t-${e.traded.replace(/[^a-z]+/g, '-')}`}>{e.traded}</span>
                <span className="pp-metship"><b>{e.ship}</b>{e.ours ? <i> · one of ours</i> : null}<span className="pp-metwhat"> {e.what}{e.share != null ? ` · ${e.share}% of her reading` : ''}</span></span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      <ol className="pp-logbook">
        {log.map((e, i) => (
          <li key={i}>
            <span className="pp-logat">{e.step != null ? `step ${e.step.toLocaleString()}` : '—'}{e.share != null ? <i> · {Math.round(e.share * 100)}%</i> : null}</span>
            <span className="pp-logentry">{e.entry}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

/** The muster: the heads she was taught by, layer by layer (21 November, Justin: "this amount of heads and the makeup
 *  and lineage of the heads has to be in the passport"). Each slot names the teacher head it was pulled towards, the
 *  kind of head that is, and what knocking it out cost the teacher. */
function Muster({ c, full }: { c: PassportCircuit; full: boolean }) {
  const layers = [...new Set(c.muster.map((m) => Number(m.slot.split('.')[0])))].sort((a, b) => a - b);
  const teachers = Object.keys(c.teachers);
  return (
    <section className="pp-clause pp-muster">
      <h4>{c.inherited_from ? 'The muster, inherited' : 'The muster'}</h4>
      {c.inherited_from ? (
        <div className="pp-line"><span className="pp-key">inherited from</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val">{c.inherited_from.name}{c.inherited_from.legs_back > 1 ? `, ${c.inherited_from.legs_back} legs back` : ''}<span className="pp-sub"> none pinned on this leg</span></span></div>
      ) : null}
      <div className="pp-line"><span className="pp-key">heads taught</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val">{c.pinned}{c.slots ? ` of ${c.slots}` : ''}</span></div>
      {teachers.map((t) => (
        <div className="pp-line" key={t}><span className="pp-key">from {teacherShort(t)}</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val">{c.teachers[t]} heads</span></div>
      ))}
      <div className="pp-line"><span className="pp-key">their kinds</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val pp-kinds">{Object.entries(c.kinds).map(([k, n]) => `${n} ${KIND_NAME[k] || k}`).join(' · ')}</span></div>
      {c.schedule.hold != null && c.schedule.fade != null ? (
        <div className="pp-line"><span className="pp-key">the pull</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val">full to {Math.round(c.schedule.hold * 100)}%, released by {Math.round(c.schedule.fade * 100)}%</span></div>
      ) : null}
      {full ? (
        <div className="pp-roll" role="table" aria-label="each slot, the teacher head it was pulled towards">
          {layers.map((l) => (
            <div className="pp-rollrow" role="row" key={l}>
              <span className="pp-rolll" role="rowheader">layer {l}</span>
              {c.muster.filter((m) => Number(m.slot.split('.')[0]) === l).map((m) => (
                <span key={m.slot} role="cell" className={`pp-rollcell t${Math.max(0, teachers.indexOf(m.teacher || ''))}`}
                  title={`slot ${m.slot} ← ${teacherShort(m.teacher)} head ${m.teacher_head} · ${KIND_NAME[m.kind || 'unnamed']}${m.role ? ` · ${m.role}` : ''}${m.knockout_pts != null ? ` · knockout ${m.knockout_pts} pts` : ''}`}>
                  <b>{m.teacher_head}</b><i>{KIND_MARK[m.kind || ''] || '·'}</i>
                </span>
              ))}
            </div>
          ))}
          <p className="pp-rollkey">
            {teachers.length > 1 ? teachers.map((t, i) => <span key={t}><em className={`t${i}`} aria-hidden="true" />{teacherShort(t)}</span>) : null}
            <span>P previous word · I induction · D duplicate · F fuzzy · S suppression · · no named kind; hover a slot for its lineage</span>
          </p>
        </div>
      ) : null}
    </section>
  );
}

export interface AustralianShare {
  chars_read: number; percent: number | null; percent_authored: number | null; percent_record: number | null;
  percent_au_public_domain: number | null;
  classes: { australian_authored: number; australian_record: number; au_public_domain: number; other: number };
  by_stage: { name: string; chars_read: number; australian_chars_read: number; percent: number | null }[];
  buckets?: {
    australian: { percent: number | null; chars_read: number };
    neutral: { percent: number | null; chars_read: number };
    non_australian: { percent: number | null; chars_read: number; by_source?: Record<string, number> };
  } | null;
  how: string;
}

/** The Australian share of the cargo (21 November, Justin: "a detailed passport that shows the percent of aussie
 *  specific content"): the percent, then one bar in four parts (by Australian authors, Australia's own record, public
 *  domain in Australia, the rest), then each stage's own percent. Public domain in Australia is drawn apart: it is
 *  where the books were free to read, not who wrote them. */
function AustralianClause({ a, stages }: { a: AustralianShare; stages: boolean }) {
  const pc = (v: number | null): string => (v == null ? '—' : `${v < 10 ? v.toFixed(1) : Math.round(v)}%`);
  const parts: [keyof AustralianShare['classes'], string][] = [
    ['australian_authored', 'by Australian authors'], ['australian_record', "Australia's own record"],
    ['au_public_domain', 'public domain in Australia'], ['other', 'the rest'],
  ];
  return (
    <section className="pp-clause pp-au">
      <h4>How Australian</h4>
      {a.buckets ? (
        <div className="pp-line" title="the 24 November sign-off: the source a book came from, by characters read">
          <span className="pp-key">the three buckets</span><span className="pp-dots" aria-hidden="true" />
          <span className="pp-val pp-aupc">
            {pc(a.buckets.australian.percent)} Australian · {pc(a.buckets.neutral.percent)} neutral · {pc(a.buckets.non_australian.percent)} non-Australian
            <span className="pp-sub"> of what she read (the 24 November sign-off)</span>
          </span>
        </div>
      ) : null}
      <div className="pp-line"><span className="pp-key">of that, authorship and record</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val pp-aupc">{pc(a.percent)}<span className="pp-sub"> of what she read</span></span></div>
      <div className="pp-aubar" role="img" aria-label={`by Australian authors ${pc(a.percent_authored)}, Australia's own record ${pc(a.percent_record)}, public domain in Australia ${pc(a.percent_au_public_domain)}`}>
        {parts.map(([k]) => (a.chars_read ? <span key={k} className={`pp-au-${k}`} style={{ flexGrow: a.classes[k] / a.chars_read }} /> : null))}
      </div>
      <div className="pp-aukey">
        {parts.map(([k, label]) => <span key={k}><i className={`pp-au-${k}`} aria-hidden="true" />{label} {pc(a.chars_read ? (100 * a.classes[k]) / a.chars_read : null)}</span>)}
      </div>
      {stages ? a.by_stage.map((s) => (
        <div className="pp-line" key={s.name}><span className="pp-key">{s.name}</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val">{pc(s.percent)}</span></div>
      )) : null}
      <p className="pp-auhow">{a.how}</p>
    </section>
  );
}

function PurposesClause({ ps }: { ps: PassportPurpose[] }) {
  const pc = (v: number | null | undefined): string => (v == null ? '—' : `${v < 0.1 ? (100 * v).toFixed(1) : Math.round(100 * v)}%`);
  return (
    <section className="pp-clause pp-purposes">
      <h4>What she was trained for</h4>
      {ps.map((p) => (
        <div className="pp-line" key={p.purpose} title={p.stages.join(', ')}>
          <span className="pp-key">{p.name}</span>
          <span className="pp-dots" aria-hidden="true" />
          <span className="pp-val">
            {pc(p.share)}
            <span className="pp-sub">
              {' '}of what she read · read up to {p.max_passes ?? '—'}× · cap {p.cap}×
              {p.over_cap ? <strong className="pp-overcap"> · over its cap</strong> : null}
            </span>
          </span>
        </div>
      ))}
      <p className="pp-auhow">No shelf is read more than four times unless its purpose allows it (policy passes, 26 November): past four passes a model learns the examples rather than the skill.</p>
    </section>
  );
}

const RIGHTS: Record<string, string> = {
  'public-domain-au': 'public domain in Australia',
  unprovenanced: 'no provenance recorded',
};
const rightsName = (k: string): string => RIGHTS[k] || k;
const NATIONS: Record<string, string> = {
  AU: 'Australia',
  unprovenanced: 'no nation recorded',
};
const nationName = (k: string): string => NATIONS[k] || k;
const short = (h: string | null | undefined, n = 10): string => (h ? `${h.slice(0, n)}…` : '—');
const dated = (iso: string | null): string => {
  if (!iso) return 'undated';
  const d = new Date(iso.replace(' ', 'T'));
  return Number.isNaN(+d) ? iso.slice(0, 10) : d.toLocaleDateString('en-AU', { day: 'numeric', month: 'long', year: 'numeric' });
};
const list = (xs: string[]): string => (xs.length <= 1 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);

/** The wax seal: a pressed disc with a compass star in its middle. Drawn, not read out. */
// The seal (21 November, Justin: "the stamp has to be more intricately done. Imagine what Drake's stamp would look
// like … and then use fal to make one that suits our style"). Drake's arms, granted in 1581 after the circumnavigation:
// a wavy band between two pole stars, and for a crest a ship on the globe; drawn in red wax on fal (flux/dev) and cut
// from its parchment (public/art/passport-seal.webp). His motto is set beneath in type, since a drawn one comes out
// garbled: "Sic parvis magna", thus great things from small, which is this fleet's whole claim.
const Seal = () => (
  <figure className="pp-seal">
    <img src="/art/passport-seal.webp" alt="" width={96} height={96} loading="lazy" decoding="async" />
    <figcaption className="pp-motto" title="Drake's motto: thus great things from small">Sic parvis magna</figcaption>
  </figure>
);

/** The wear of an ocean crossing (21 November, Justin: "make the passports a bit beaten up, they've been on a ship and
 *  subjected to the harshness of an ocean crossing"): a ragged edge, browned margins, a water stain and its tide line,
 *  salt foxing, a fold, a slight tilt. Each passport's wear is its own, seeded from its voyage's hash, so it never
 *  changes between visits and no two are alike. */
function wear(id: string): React.CSSProperties {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) h = Math.imul(h ^ id.charCodeAt(i), 16777619);
  const rnd = (): number => {
    h = Math.imul(h ^ (h >>> 15), 2246822507);
    h = Math.imul(h ^ (h >>> 13), 3266489909);
    return ((h ^= h >>> 16) >>> 0) / 4294967296;
  };
  // the ragged edge: points around the sheet, each bitten in a little, a few bitten deeper
  const pts: string[] = [];
  const bite = (): number => (rnd() < 0.12 ? 2 + rnd() * 5 : rnd() * 2.2);
  const n = 22;
  for (let i = 0; i <= n; i++) pts.push(`${(100 * i) / n}% ${bite()}px`);
  for (let i = 0; i <= n * 1.6; i++) pts.push(`calc(100% - ${bite()}px) ${(100 * i) / (n * 1.6)}%`);
  for (let i = n; i >= 0; i--) pts.push(`${(100 * i) / n}% calc(100% - ${bite()}px)`);
  for (let i = Math.floor(n * 1.6); i >= 0; i--) pts.push(`${bite()}px ${(100 * i) / (n * 1.6)}%`);
  const pc = (lo: number, hi: number): string => `${(lo + rnd() * (hi - lo)).toFixed(1)}%`;
  return {
    clipPath: `polygon(${pts.join(', ')})`,
    '--pp-tilt': `${((rnd() - 0.5) * 1.8).toFixed(2)}deg`,
    '--pp-stain-x': pc(15, 85), '--pp-stain-y': pc(20, 85),
    '--pp-stain-rx': `${Math.round(80 + rnd() * 110)}px`, '--pp-stain-ry': `${Math.round(55 + rnd() * 80)}px`,
    // a second, smaller wash overlapping the first, as seawater dries in more than one pool
    '--pp-stain2-x': pc(10, 90), '--pp-stain2-y': pc(15, 90),
    '--pp-stain2-rx': `${Math.round(40 + rnd() * 60)}px`, '--pp-stain2-ry': `${Math.round(50 + rnd() * 70)}px`,
    '--pp-fold': pc(38, 62),
    '--pp-fox1': `${pc(5, 95)} ${pc(5, 95)}`, '--pp-fox2': `${pc(5, 95)} ${pc(5, 95)}`,
    '--pp-fox3': `${pc(5, 95)} ${pc(5, 95)}`, '--pp-fox4': `${pc(5, 95)} ${pc(5, 95)}`,
    '--pp-corner': rnd() < 0.5 ? '0% 0%' : '100% 100%',
  } as React.CSSProperties;
}

export default function Passport({ p, compact = false }: { p: PassportView; compact?: boolean }) {
  const [open, setOpen] = useState(false);
  const t = p.training;
  // one source only is a claim worth a stamp when the source has a provenance; lessons made here carry none
  const only = p.claim.single_source && p.claim.sources.length === 1 && !p.claim.unprovenanced;
  return (
    <article className={`passport-doc weathered${compact ? ' compact' : ''}`} aria-label={`The passport of ${p.name}`} data-run={p.run_id} style={wear(p.run_id)}>
      <div className="pp-wear" aria-hidden="true" />
      <div className="pp-frame">
        <header className="pp-head">
          <div className="pp-kicker">Masaq' Reach · the register of voyages</div>
          <h3 className="pp-title">Passport</h3>
          <div className="pp-ship">{p.name}</div>
        </header>

        {/* the voyage's own mark (21 November, Justin: "just put the unique hash of the voyage there which then opens a
            detailed voyage page if people want to dig deeper") */}
        <Tip label={`voyage ${p.run_id}: open its page`}><a className="pp-voyage" href={`/voyage?run=${encodeURIComponent(p.run_id)}`}>
          <span className="pp-voyagekey smallcaps">voyage</span>
          <span className="pp-voyagehash">{p.run_id.slice(0, 12)}</span>
          {p.started ? <span className="pp-voyagewhen">sailed {dated(p.started)}</span> : null}
          <span className="pp-voyagego">open the voyage →</span>
        </a></Tip>

        {p.hull ? <Hull h={p.hull} /> : null}

        <section className="pp-clause">
          <h4>The cargo</h4>
          {t.stages.length ? t.stages.map((s) => {
            const hasCorpus = !!s.corpus_sources?.length;
            const distinctLabels = hasCorpus
              ? [...new Set((s.corpus_sources || []).map((src) => src.label || sourceName(src.source_key)))]
              : [];
            const shownLabels = distinctLabels.length > 6
              ? `${distinctLabels.slice(0, 6).join(', ')} +${distinctLabels.length - 6} more`
              : distinctLabels.join(', ');
            const distinctLicences = hasCorpus
              ? [...new Set((s.corpus_sources || []).map((src) => rightsName(src.licence || 'unprovenanced')))]
              : [];
            return (
              <div className="pp-line" key={s.name}>
                <span className="pp-key">{s.name}</span>
                <span className="pp-dots" aria-hidden="true" />
                <span className="pp-val">
                  {hasCorpus ? (
                    <>
                      <Tip label="open stage provenance in the Library"><a className="pp-books" href={`/library/passport?run=${encodeURIComponent(p.run_id)}&stage=${encodeURIComponent(s.name)}`}>{s.corpus_sources!.length.toLocaleString()} sources</a></Tip>
                      {s.tokens != null ? <> · {big(s.tokens)} tokens</> : null}
                      {s.books ? <> · {s.books.toLocaleString()} docs</> : null}
                      {s.kind ? <> · {s.kind}</> : null}
                    </>
                  ) : (
                    <>
                      {s.books != null ? (
                        <Tip label="open these books in the Library"><a className="pp-books" href={`/library/passport?run=${encodeURIComponent(p.run_id)}&stage=${encodeURIComponent(s.name)}`}>{s.books.toLocaleString()} books</a></Tip>
                      ) : null}
                    </>
                  )}
                  {s.passes != null ? <> · read {s.passes}×</> : null}
                  {s.purpose_name ? <> · {s.purpose_name}{s.cap != null && s.passes != null && s.passes > s.cap ? <strong className="pp-overcap"> (over its {s.cap}× cap)</strong> : null}</> : null}
                  <span className="pp-sub">
                    {hasCorpus
                      ? `${shownLabels || '—'} · ${distinctLicences.join(', ') || '—'}`
                      : `${Object.keys(s.sources || {}).map((k) => sourceName(k)).join(', ') || '—'} · ${Object.keys(s.rights || {}).map(rightsName).join(', ') || '—'}`}
                  </span>
                </span>
              </div>
            );
          }) : <div className="pp-line"><span className="pp-key">no stage recorded</span></div>}
        </section>

        {p.log?.length ? <ShipsLog log={p.log} met={p.met || []} /> : null}

        {p.circuit ? <Muster c={p.circuit} full={!compact} /> : null}

        {t.purposes?.length ? <PurposesClause ps={t.purposes} /> : null}

        {t.australian ? <AustralianClause a={t.australian} stages={!compact} /> : null}

        <section className="pp-clause">
          <h4>The register</h4>
          <div className="pp-line"><span className="pp-key">version</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val">{p.corpus.version || '—'}</span></div>
          <div className="pp-line"><span className="pp-key">books held</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val">{p.corpus.rows != null ? p.corpus.rows.toLocaleString() : '—'}{p.corpus.holes ? ` · ${p.corpus.holes} holes` : ''}</span></div>
          <div className="pp-line"><span className="pp-key">nations</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val">{p.claim.nations?.length ? list(p.claim.nations.map(nationName)) : 'not recorded'}</span></div>
          <div className="pp-line"><span className="pp-key">digest</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val pp-hash" title={p.corpus.digest || ''}>{short(p.corpus.digest)}</span></div>
          <div className="pp-line"><span className="pp-key">weights</span><span className="pp-dots" aria-hidden="true" /><span className="pp-val pp-hash" title={p.weights.sha256 || ''}>{short(p.weights.sha256)}{p.weights.step != null ? ` · step ${p.weights.step.toLocaleString()}` : ''}</span></div>
        </section>

        <footer className="pp-foot">
          <div className="pp-stamps">
            {only ? <span className="pp-stamp">One source only</span> : null}
            {p.claim.australian ? <span className="pp-stamp">Australian only</span> : null}
            {p.claim.unprovenanced ? <span className="pp-stamp warn">No provenance</span> : null}
          </div>
          <div className="pp-sealed">
            <div className="pp-signed">
              Sealed {dated(p.created_at)}
              <Collapsible open={open} onOpenChange={setOpen} style={{ display: 'contents' }}>
                <CollapsibleTrigger className="pp-hashbtn">
                  No. {p.sha256.slice(0, 12)}
                </CollapsibleTrigger>
                <CollapsiblePanel render={<span className="pp-full" />}>{p.sha256}</CollapsiblePanel>
              </Collapsible>
            </div>
            <Seal />
          </div>
        </footer>
        {compact ? null : (
          <p className="pp-fine">
            This passport records what the voyage says it read. Its hashes can be checked against the files with <code>thorp passport verify</code>; it
            is the filing cabinet, not the physics: the run's own claim ties these weights to that corpus.
          </p>
        )}
      </div>
    </article>
  );
}
