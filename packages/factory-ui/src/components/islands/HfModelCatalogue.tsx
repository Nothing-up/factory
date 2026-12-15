// The Hugging Face base-model catalogue on the Fine-Tune page (8 December 2026, Justin: "we should be able to
// choose much more hugging face models ... top 10 models from hugging face with variants as those are the ones we
// should use"). Families are ranked by 30-day downloads of their own LLM repos; each opens to its size variants
// with licence, context, fit for a customer-cloud LoRA, kernel status and vendor-published scores (linked).
// Data: frontend/src/data/hf-finetune-catalogue.json; the table behind it: ships/plans/hf-finetune-top10-2026-12-08.md.
// Picking a variant hands its repo to the live preflight, which still has the last word.

import { useMemo, useState } from 'react';
import catalogue from '../../data/hf-finetune-catalogue.json';
import { inferVariantModalities } from '../../lib/fineTuneModel';
import '../../styles/hfcat.css';
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from '@ui-sdk/react/collapsible';

type Commercial = 'yes' | 'limited' | 'no' | 'gated' | string;
type Kernel = 'ready' | 'new-arch' | 'gated' | string;

interface Score { bench: string; value: number; mode: string; source: string }
interface Variant {
  repo: string;
  label: string;
  params_b: number;
  licence: string;
  commercial: Commercial;
  context: number | null;
  kernel: Kernel;
  arch: string;
  fit: string;
  size_band: string;
  downloads_30d: number;
  scores: Score[];
}
interface Family { id: string; name: string; lab: string; downloads_30d: number; rank: number; variants: Variant[] }

const FAMILIES = (catalogue as { families: Family[] }).families;
const AS_OF = (catalogue as { as_of: string }).as_of;

type Band = 'all' | 'lt1' | '1to5' | '5to16' | 'gt16';
const BANDS: { id: Band; label: string; test: (b: number) => boolean }[] = [
  { id: 'all', label: 'All sizes', test: () => true },
  { id: 'lt1', label: 'Under 1B', test: (b) => b < 1 },
  { id: '1to5', label: '1B – 5B', test: (b) => b >= 1 && b < 5 },
  { id: '5to16', label: '5B – 16B', test: (b) => b >= 5 && b < 16 },
  { id: 'gt16', label: '16B and up', test: (b) => b >= 16 },
];

const fmtDownloads = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n));
const fmtCtx = (n: number | null) => (n ? `${Math.round(n / 1024)}k ctx` : 'ctx —');
const multiNode = (v: Variant) => v.size_band === 'XXL';

function commercialTag(v: Variant): { text: string; cls: string } {
  if (v.commercial === 'yes') return { text: 'Commercial OK', cls: 'ok' };
  if (v.commercial === 'limited') return { text: 'Commercial under cap', cls: 'warn' };
  if (v.commercial === 'gated') return { text: 'Gated', cls: 'bad' };
  return { text: 'Non-commercial', cls: 'bad' };
}

function kernelTag(v: Variant): { text: string; cls: string } {
  if (v.kernel === 'ready') return { text: 'Kernel ready', cls: 'ok' };
  if (v.kernel === 'gated') return { text: 'Blocked (gated repo)', cls: 'bad' };
  return { text: 'Kernel support pending', cls: 'warn' };
}

export default function HfModelCatalogue({ selectedRepo, onPick }: { selectedRepo: string; onPick: (repo: string) => void }) {
  const [band, setBand] = useState<Band>('all');
  const [commercialOnly, setCommercialOnly] = useState(false);
  const [readyOnly, setReadyOnly] = useState(false);
  const [multimodalOnly, setMultimodalOnly] = useState(false);
  const [openId, setOpenId] = useState<string>(FAMILIES[0]?.id ?? '');

  const families = useMemo(() => {
    const test = BANDS.find((b) => b.id === band)?.test ?? (() => true);
    return FAMILIES.map((f) => ({
      ...f,
      shown: f.variants.filter(
        (v) =>
          test(v.params_b) &&
          (!commercialOnly || v.commercial === 'yes' || v.commercial === 'limited') &&
          (!readyOnly || v.kernel === 'ready') &&
          (!multimodalOnly || inferVariantModalities(v.arch, v.repo).length > 1),
      ),
    }));
  }, [band, commercialOnly, readyOnly, multimodalOnly]);

  const totalShown = families.reduce((n, f) => n + f.shown.length, 0);

  return (
    <div className="hfcat">
      <p className="hfcat-note">
        The most-downloaded open model families on Hugging Face (30-day downloads, read {AS_OF}), each with its size
        variants. Scores are the vendor’s own (model card or tech report, linked) unless marked <em>ours</em>; modes
        differ (base, instruct, thinking), so compare like with like. Fit is a rough guide for a LoRA in your own cloud.
      </p>

      <div className="hfcat-filters" role="group" aria-label="Filter Hugging Face models">
        {BANDS.map((b) => (
          <button key={b.id} type="button" className="bench-tool" aria-pressed={band === b.id} onClick={() => setBand(b.id)}>
            {b.label}
          </button>
        ))}
        <button type="button" className="bench-tool" aria-pressed={commercialOnly} onClick={() => setCommercialOnly((x) => !x)}>
          Commercial use only
        </button>
        <button type="button" className="bench-tool" aria-pressed={readyOnly} onClick={() => setReadyOnly((x) => !x)}>
          Kernel ready only
        </button>
        <button type="button" className="bench-tool" aria-pressed={multimodalOnly} onClick={() => setMultimodalOnly((x) => !x)}>
          Multimodal only
        </button>
        <span className="hfcat-count">{totalShown} variants</span>
      </div>

      <ol className="hfcat-families">
        {families.map((f) => {
          if (!f.shown.length) return null;
          const open = openId === f.id;
          return (
            <Collapsible key={f.id} render={<li className="hfcat-family" />} open={open} onOpenChange={(o) => setOpenId(o ? f.id : '')}>
              <CollapsibleTrigger className="hfcat-family-head">
                <span className="hfcat-rank">{f.rank}</span>
                <strong>{f.name}</strong>
                <span className="hfcat-lab">{f.lab}</span>
                <span className="hfcat-sizes">{[...new Set(f.shown.map((v) => (v.params_b < 1 ? `${Math.round(v.params_b * 1000)}M` : `${+v.params_b.toFixed(1)}B`)))].join(' · ')}</span>
                <span className="hfcat-dl">{fmtDownloads(f.downloads_30d)} / 30 days</span>
              </CollapsibleTrigger>
                <CollapsiblePanel className="hfcat-variants">
                  {f.shown.map((v) => {
                    const c = commercialTag(v);
                    const k = kernelTag(v);
                    const mods = inferVariantModalities(v.arch, v.repo);
                    const blocked = v.kernel === 'gated';
                    const greyed = blocked || v.commercial === 'no';
                    return (
                      <div key={v.repo} className={`hfcat-variant${greyed ? ' is-greyed' : ''}`} aria-current={selectedRepo === v.repo}>
                        <button
                          type="button"
                          className="hfcat-pick"
                          disabled={blocked}
                          onClick={() => onPick(v.repo)}
                          title={blocked ? `${v.label}: ${k.text}` : `Inspect ${v.repo}`}
                        >
                          <span className="hfcat-variant-top">
                            <strong>{v.label}</strong>
                            <b>{v.params_b}B</b>
                          </span>
                          <code>{v.repo}</code>
                        </button>
                        <div className="hfcat-tags">
                          <span className={`hfcat-tag ${c.cls}`} title={v.licence}>{c.text}</span>
                          <span className={`hfcat-tag ${k.cls}`} title={v.arch}>{k.text}</span>
                          {mods.includes('image') && <span className="hfcat-tag ok" title="Vision + Text">Vision</span>}
                          {mods.includes('audio') && <span className="hfcat-tag ok" title="Audio + Text">Audio</span>}
                          <span className="hfcat-tag">{fmtCtx(v.context)}</span>
                          {multiNode(v) && <span className="hfcat-tag warn">Multi-node</span>}
                        </div>
                        <p className="hfcat-licence">{v.licence}</p>
                        <p className="hfcat-fit">Fit: {v.fit}</p>
                        {v.scores.length > 0 && (
                          <ul className="hfcat-scores">
                            {v.scores.map((s) => (
                              <li key={`${s.bench}-${s.mode}`}>
                                <a href={s.source} target={s.source.startsWith('/') ? undefined : '_blank'} rel="noreferrer">
                                  {s.bench} <b>{s.value}</b>
                                </a>{' '}
                                <span>{s.mode}</span>
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                    );
                  })}
                </CollapsiblePanel>
            </Collapsible>
          );
        })}
      </ol>
      {totalShown === 0 && <p className="hfcat-note">No variant matches these filters.</p>}
    </div>
  );
}
