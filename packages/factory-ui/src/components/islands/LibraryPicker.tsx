// The Library as a data source on the Fine-Tune page (8 December 2026, Justin: "in the fine tune page couldn't this
// section Commercial posture, goal & your data sources allow selecting data from our library, wings, sources etc").
// The five wings open onto their collections, each with its sources and their licences; the run's posture decides
// which are eligible (commercial drops NC, ND and copyleft sources, and says which source blocked a collection).
// Live: /api/factory/library-eligibility. Offline: the dated copy in frontend/src/data/library-eligibility.json.
// The selection goes to the register as wing `shares` (what the composer reads today), `verticals`, and the
// collection keys themselves.

import { useEffect, useMemo, useState } from 'react';
import snapshot from '../../data/library-eligibility.json';
import '../../styles/libpick.css';
import { Tip } from '../ui/tooltip';
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from '@ui-sdk/react/collapsible';

type Posture = 'commercial' | 'research';

interface Source { name?: string; licence?: string }
interface Collection {
  key: string;
  name: string;
  room?: string | null;
  tokens: number;
  posture?: string;
  licences: string[];
  sources: Source[];
  reason?: string;
}
interface Wing {
  key: string;
  name: string;
  aim: string;
  recommended_share: number;
  eligible_tokens: number;
  total_tokens: number;
  eligible_collections: Collection[];
  excluded_collections: Collection[];
}
interface Pack { id: string; label: string; badge: string; about: string; eligible_count: number; excluded_count: number; eligible_tokens: number }
interface Eligibility { wings: Wing[]; vertical_packs: Pack[]; error?: string }

export interface LibrarySelection {
  collections: string[];
  verticals: string[];
  /** Wing weights from the chosen collections' tokens, normalised to 1; empty when nothing is chosen. */
  shares: Record<string, number>;
  /** Tokens chosen: the collections' plus the vertical packs' eligible shelves. */
  tokens: number;
}

const SNAP = snapshot as unknown as { as_of: string; modes: Record<Posture, Eligibility> };

const fmtTokens = (n: number) =>
  n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n);

export default function LibraryPicker({
  posture,
  modelClass,
  value,
  onChange,
}: {
  posture: Posture;
  modelClass: string;
  value: LibrarySelection;
  onChange: (next: LibrarySelection) => void;
}) {
  const [live, setLive] = useState<Eligibility | null>(null);
  const [loading, setLoading] = useState(false);
  const [openWing, setOpenWing] = useState<string>('');

  useEffect(() => {
    let on = true;
    setLoading(true);
    const qs = new URLSearchParams({ model_class: modelClass, licence: posture });
    fetch(`/api/factory/library-eligibility?${qs.toString()}`)
      .then((r) => (r.ok ? (r.json() as Promise<Eligibility>) : null))
      .then((d) => {
        if (on) setLive(d && Array.isArray(d.wings) && !d.error ? d : null);
      })
      .catch(() => {
        if (on) setLive(null);
      })
      .finally(() => {
        if (on) setLoading(false);
      });
    return () => {
      on = false;
    };
  }, [modelClass, posture]);

  const data: Eligibility = live ?? SNAP.modes[posture];
  const fromSnapshot = !live;

  const byKey = useMemo(() => {
    const m = new Map<string, { wing: string; col: Collection }>();
    for (const w of data.wings) for (const c of w.eligible_collections) m.set(c.key, { wing: w.key, col: c });
    return m;
  }, [data]);

  const emit = (collections: string[], verticals: string[]) => {
    const perWing: Record<string, number> = {};
    let tokens = 0;
    for (const k of collections) {
      const hit = byKey.get(k);
      if (!hit) continue;
      perWing[hit.wing] = (perWing[hit.wing] || 0) + hit.col.tokens;
      tokens += hit.col.tokens;
    }
    const shares: Record<string, number> = {};
    if (tokens > 0) for (const [w, t] of Object.entries(perWing)) shares[w] = Number((t / tokens).toFixed(4));
    // the vertical packs add their eligible shelves' tokens to what the run reads (the composer places them in their wing)
    for (const v of verticals) tokens += data.vertical_packs.find((p) => p.id === v)?.eligible_tokens || 0;
    onChange({ collections, verticals, shares, tokens });
  };

  // a posture change can make a chosen collection ineligible: drop it, and say nothing more than the count shows
  useEffect(() => {
    const kept = value.collections.filter((k) => byKey.has(k));
    if (kept.length !== value.collections.length) emit(kept, value.verticals);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [byKey]);

  const toggle = (key: string) =>
    emit(value.collections.includes(key) ? value.collections.filter((k) => k !== key) : [...value.collections, key], value.verticals);

  const setWing = (w: Wing, all: boolean) => {
    const keys = w.eligible_collections.map((c) => c.key);
    const rest = value.collections.filter((k) => !keys.includes(k));
    emit(all ? [...rest, ...keys] : rest, value.verticals);
  };

  const togglePack = (id: string) =>
    emit(value.collections, value.verticals.includes(id) ? value.verticals.filter((v) => v !== id) : [...value.verticals, id]);

  return (
    <div className="libpick">
      <div className="libpick-head">
        <strong>From the Nothing Up Library</strong>
        <span>
          {value.collections.length
            ? `${value.collections.length} collection${value.collections.length === 1 ? '' : 's'} · ${fmtTokens(value.tokens)} tokens`
            : 'Nothing chosen yet'}
          {value.verticals.length ? ` · ${value.verticals.length} vertical pack${value.verticals.length === 1 ? '' : 's'}` : ''}
        </span>
      </div>
      <p className="libpick-note">
        Five wings, each opening onto its collections and the sources behind them.{' '}
        {posture === 'commercial'
          ? 'Commercial posture: collections with a non-commercial, no-derivatives or copyleft source are shown greyed with the source that blocks them.'
          : 'Research posture: every collection is open, non-commercial sources included.'}{' '}
        {loading ? 'Checking licences…' : fromSnapshot ? `Offline copy of the licence check, ${SNAP.as_of}.` : 'Licence check is live.'}
      </p>

      <ul className="libpick-wings">
        {data.wings.map((w) => {
          const open = openWing === w.key;
          const chosen = w.eligible_collections.filter((c) => value.collections.includes(c.key)).length;
          const allOn = chosen > 0 && chosen === w.eligible_collections.length;
          return (
            <Collapsible key={w.key} render={<li className="libpick-wing" />} open={open} onOpenChange={(o) => setOpenWing(o ? w.key : '')}>
              <div className="libpick-wing-row">
                <CollapsibleTrigger className="libpick-wing-head">
                  <strong>{w.name}</strong>
                  <span className="libpick-aim">{w.aim}</span>
                  <span className="libpick-meta">
                    {w.eligible_collections.length}/{w.eligible_collections.length + w.excluded_collections.length} eligible ·{' '}
                    {fmtTokens(w.eligible_tokens)} tok{chosen ? ` · ${chosen} chosen` : ''}
                  </span>
                </CollapsibleTrigger>
                <button
                  type="button"
                  className="bench-tool"
                  disabled={!w.eligible_collections.length}
                  aria-pressed={allOn}
                  onClick={() => setWing(w, !allOn)}
                >
                  {allOn ? 'Clear wing' : 'Whole wing'}
                </button>
              </div>
                <CollapsiblePanel className="libpick-cols">
                  {w.eligible_collections.map((c) => (
                    <label key={c.key} className="libpick-col">
                      <input type="checkbox" checked={value.collections.includes(c.key)} onChange={() => toggle(c.key)} />
                      <span className="libpick-col-body">
                        <span className="libpick-col-top">
                          <b>{c.name}</b>
                          <em>{fmtTokens(c.tokens)} tok</em>
                        </span>
                        <span className="libpick-sources">
                          {c.sources.map((s, i) => (
                            <span key={`${s.name}-${i}`}>
                              {s.name} <i>{s.licence}</i>
                            </span>
                          ))}
                        </span>
                      </span>
                    </label>
                  ))}
                  {w.excluded_collections.map((c) => (
                    <div key={c.key} className="libpick-col is-out" title={c.reason}>
                      <input type="checkbox" disabled aria-label={`${c.name} is not available under this posture`} />
                      <span className="libpick-col-body">
                        <span className="libpick-col-top">
                          <b>{c.name}</b>
                          <em>{fmtTokens(c.tokens)} tok</em>
                        </span>
                        <span className="libpick-reason">Blocked: {c.reason}</span>
                      </span>
                    </div>
                  ))}
                </CollapsiblePanel>
            </Collapsible>
          );
        })}
      </ul>

      {data.vertical_packs.length > 0 && (
        <div className="libpick-packs">
          <span className="libpick-packs-label">Industry vertical packs</span>
          <div className="bench-tools">
            {data.vertical_packs.map((p) => (
              <Tip key={p.id} label={`${p.about} (${p.eligible_count} shelves eligible, ${p.excluded_count} blocked)`}><button
                type="button"
                className="bench-tool"
                aria-pressed={value.verticals.includes(p.id)}
                onClick={() => togglePack(p.id)}
              >
                {p.label} <span style={{ opacity: 0.65 }}>· {fmtTokens(p.eligible_tokens)} tok</span>
              </button></Tip>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
