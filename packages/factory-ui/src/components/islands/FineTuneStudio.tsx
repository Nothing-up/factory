// Fine-Tune Studio (/ends-of-invention/factory/finetune):
// Supports Nothing Up Verified Bases and any public non-gated Hugging Face model (`org/model`),
// with Simple | Advanced toggle, 3-tier Commercialisation Provenance posture, unsupported-arch GitHub Issue escalation,
// and Decay & Soup / Rocket RLVR / <rate> EMD / Teacher Studio controls in Advanced mode.

import { useCallback, useEffect, useMemo, useState } from 'react';
import ScreenFirst from './ScreenFirst';
import { readFactoryDraft, writeFactoryDraft, type SurfaceMode } from '../../lib/factoryDraft';
import type { ContentPipelineRecord } from './PipelinesStudio';
import HfModelCatalogue from './HfModelCatalogue';
import LibraryPicker, { type LibrarySelection } from './LibraryPicker';
import '../../styles/bench.css';
import '../../styles/ftmethods.css';
import { Select } from '../ui/select';
import { Tip } from '../ui/tooltip';

import {
  NOTHINGUP_BASES,
  METHOD_GROUPS,
  METHODS,
  ADDONS,
  METHOD_BY_ID,
  laneReason,
  REPAIR_TARGETS,
  BASELINE_TOKENS,
  TRAIN_CAPS,
  MIN_QUOTE_USD,
  fmtTok,
  SUPPORTED_CLIENT_TYPES,
  PERMISSIVE_CLIENT_LICENSES,
  COMMERCIAL_TERMS_CLIENT_LICENSES,
  REVENUE_CAPPED_CLIENT_LICENSES,
  fallbackBrowserHfPreflight,
  TRAIN_SCOPES,
  type BaseLane,
  type PostureKey,
  type MethodKey,
  type ComputeTierKey,
  type Modality,
  type TrainScope,
  type NothingUpBaseCard,
  type LaneStatus,
  type FineTuneMethod,
  type FineTuneAddon,
  type HfQuoteTier,
  type HfPreflightData,
} from '../../lib/fineTuneModel';

export default function FineTuneStudio() {
  const [mode, setMode] = useState<SurfaceMode>('simple');
  const [baseLane, setBaseLane] = useState<BaseLane>('huggingface');
  const [nuBaseId, setNuBaseId] = useState<string>('edith-70m-c30');
  const [hfInput, setHfInput] = useState<string>('Qwen/Qwen2.5-0.5B');
  const [hfData, setHfData] = useState<HfPreflightData | null>(null);
  const [hfLoading, setHfLoading] = useState(false);
  const [ticketState, setTicketState] = useState<{ ok: boolean; text: string } | null>(null);

  const [posture, setPosture] = useState<PostureKey>('commercial');
  const [repairTarget, setRepairTarget] = useState<string>('tool-calling');
  const [methodId, setMethodId] = useState<string>('lora');
  const activeMethod = METHOD_BY_ID.get(methodId) ?? METHODS[0];
  const method: MethodKey = activeMethod.quote;
  const [tier, setTier] = useState<ComputeTierKey>('balanced');
  const [runName, setRunName] = useState('');
  const [promotedNote, setPromotedNote] = useState('');
  const [promotedCorpusText, setPromotedCorpusText] = useState('');

  // Sources / Pipelines attachment
  const [pipelines, setPipelines] = useState<ContentPipelineRecord[]>([]);
  const [attachedPipelineIds, setAttachedPipelineIds] = useState<string[]>([]);
  const [inlineFileName, setInlineFileName] = useState<string>('');

  // Advanced post-training controls (migrated from Advanced Yard Sections 4 & 5)
  const [loraRank, setLoraRank] = useState(16);
  const [loraAlpha, setLoraAlpha] = useState(32);
  const [trainScope, setTrainScope] = useState<TrainScope>('decoder_and_projector');
  const [enableDecaySoup, setEnableDecaySoup] = useState(false);
  const [lrScale, setLrScale] = useState('0.1');
  const [assistantMask, setAssistantMask] = useState(true);
  const [rlSteps, setRlSteps] = useState(400);
  const [rlGroupSize, setRlGroupSize] = useState(8);
  const [enableOrdinalEmd, setEnableOrdinalEmd] = useState(true);
  const [emdWeight, setEmdWeight] = useState('0.25');
  const [enableTeacherStudio, setEnableTeacherStudio] = useState(false);
  const [enableEma, setEnableEma] = useState(false);
  const [librarySel, setLibrarySel] = useState<LibrarySelection>({ collections: [], verticals: [], shares: {}, tokens: 0 });
  const [trainCapId, setTrainCapId] = useState<string>('all');

  const [submitting, setSubmitting] = useState(false);
  const [submitMessage, setSubmitMessage] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const qMode = params.get('mode');
    const draft = readFactoryDraft();
    setMode(qMode === 'advanced' || qMode === 'simple' ? qMode : draft.finetuneMode);
    if (draft.hfRepoId) setHfInput(draft.hfRepoId);
    if (draft.promotedCorpusNote) setPromotedNote(draft.promotedCorpusNote);
    if (draft.promotedCorpusText) setPromotedCorpusText(draft.promotedCorpusText);
    if (draft.promotedLoRARank) {
      setLoraRank(draft.promotedLoRARank);
      setLoraAlpha(draft.promotedLoRARank * 2);
    }
    if (draft.attachedPipelineIds.length) setAttachedPipelineIds(draft.attachedPipelineIds);

    fetch('/api/factory/pipelines')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: { mine?: ContentPipelineRecord[]; shared?: ContentPipelineRecord[] } | null) => {
        if (!data) return;
        const all = [...(data.mine || []), ...(data.shared || [])];
        setPipelines(all);
      })
      .catch(() => { /* offline */ });
  }, []);

  const chooseMode = (next: SurfaceMode) => {
    setMode(next);
    writeFactoryDraft({ finetuneMode: next });
    try {
      const url = new URL(window.location.href);
      url.searchParams.set('mode', next);
      window.history.replaceState({}, '', url.toString());
    } catch { /* ignore */ }
  };

  const inspectHfRepo = useCallback(async (repoToCheck: string) => {
    const cleaned = repoToCheck.trim();
    if (!cleaned) return;
    setHfLoading(true);
    setTicketState(null);
    writeFactoryDraft({ hfRepoId: cleaned });
    try {
      const res = await fetch(`/api/factory/hf/preflight?repo=${encodeURIComponent(cleaned)}`);
      if (res.ok) {
        const data = (await res.json()) as HfPreflightData;
        setHfData(data);
      } else {
        const direct = await fallbackBrowserHfPreflight(cleaned);
        setHfData(direct);
      }
    } catch {
      try {
        const direct = await fallbackBrowserHfPreflight(cleaned);
        setHfData(direct);
      } catch {
        setHfData({
          ok: false,
          repo_id: cleaned,
          status: 'not_found',
          commercial_tier: 'red',
          commercial_badge: 'Could not reach Hugging Face Hub',
          commercial_allowed: false,
          summary: 'Check your connection or start `thorp dash` on :8787.',
        });
      }
    } finally {
      setHfLoading(false);
    }
  }, []);

  useEffect(() => {
    if (baseLane === 'huggingface' && !hfData) {
      void inspectHfRepo(hfInput);
    }
  }, [baseLane, hfData, hfInput, inspectHfRepo]);

  useEffect(() => {
    if (hfData?.default_train_scope) {
      setTrainScope(hfData.default_train_scope);
    }
  }, [hfData?.repo_id, hfData?.default_train_scope]);

  const activeModalities: Modality[] = useMemo(() => {
    if (baseLane === 'huggingface' && hfData?.modalities?.length) return hfData.modalities;
    return ['text'];
  }, [baseLane, hfData]);
  const isMultimodalBase = activeModalities.length > 1;

  const activeNuBase = useMemo(
    () => NOTHINGUP_BASES.find((b) => b.id === nuBaseId) || NOTHINGUP_BASES[1],
    [nuBaseId],
  );

  // The Library's deployment class follows the base's size (edge <= 80M, mobile <= 500M, on-premise <= 1.2B, else cloud; decision 606).
  const libraryClass = useMemo(() => {
    let params = 0;
    if (baseLane === 'nothingup') params = parseFloat(activeNuBase.size) * (activeNuBase.size.endsWith('B') ? 1e9 : 1e6);
    else {
      const m = /^([\d.]+)\s*([MB])/.exec(hfData?.params_label || '');
      params = m ? parseFloat(m[1]) * (m[2] === 'B' ? 1e9 : 1e6) : 1e9;
    }
    return params <= 80e6 ? 'edge' : params <= 500e6 ? 'mobile' : params <= 1.2e9 ? 'on-premise' : 'cloud';
  }, [baseLane, activeNuBase, hfData]);

  // a method that does not run on the chosen lane falls back to LoRA, which runs on both
  useEffect(() => {
    if (activeMethod.lanes[baseLane] !== 'built') setMethodId('lora');
  }, [baseLane, activeMethod]);

  const pickMethod = (m: FineTuneMethod) => {
    setMethodId(m.id);
  };
  const addonOn = (id: string) => ADDONS.find((a) => a.id === id)?.lanes[baseLane] === 'built';

  const commercialBlocked = useMemo(() => {
    if (baseLane === 'nothingup') return false;
    if (!hfData) return false;
    if (hfData.status !== 'supported') return true;
    return posture === 'commercial' && hfData.commercial_allowed === false;
  }, [baseLane, hfData, posture]);

  // The tokens the run trains on: the Library selection, capped by the sample the builder picks. Your own files and
  // pipelines are not counted until they are sharded, so with no Library data the quote stays at its baseline budget.
  const trainTokens = useMemo(() => {
    if (!librarySel.tokens) return null;
    const cap = TRAIN_CAPS.find((c) => c.id === trainCapId)?.cap ?? null;
    return cap ? Math.min(librarySel.tokens, cap) : librarySel.tokens;
  }, [librarySel.tokens, trainCapId]);

  const quoteFor = useCallback(
    (t: ComputeTierKey): { usd: number; hours: number | null; gpu: string | null; baseline: number } => {
      const big = baseLane === 'huggingface' && /B$/.test(hfData?.params_label || '') && parseFloat(hfData?.params_label || '0') >= 2;
      const fallbackTokens = BASELINE_TOKENS[big ? 'large' : 'small'][method];
      let usd: number;
      let hours: number | null = null;
      let gpu: string | null = null;
      let baseline = fallbackTokens;
      if (baseLane === 'nothingup') {
        usd = activeNuBase.quotes[method][t];
      } else {
        const q = hfData?.quotes?.[method]?.find((x) => x.id === t);
        if (q) {
          usd = q.total_usd;
          hours = q.hours;
          gpu = q.gpu;
          baseline = q.tokens || fallbackTokens;
        } else {
          const base = method === 'lora' ? 1.8 : method === 'full_sft' ? 4.4 : 5.2;
          usd = base * (t === 'economy' ? 0.72 : t === 'balanced' ? 1.0 : 1.95);
        }
      }
      const scale = method === 'rlvr' ? (rlSteps / 400) * (rlGroupSize / 8) : trainTokens ? trainTokens / baseline : 1;
      return {
        usd: Number(Math.max(MIN_QUOTE_USD, usd * scale).toFixed(2)),
        hours: hours === null ? null : Number((hours * scale).toFixed(hours * scale < 10 ? 2 : 0)),
        gpu,
        baseline,
      };
    },
    [baseLane, activeNuBase, hfData, method, rlSteps, rlGroupSize, trainTokens],
  );

  const activePriceUsd = useMemo(() => quoteFor(tier).usd, [quoteFor, tier]);

  const submitSupportTicket = async () => {
    if (!hfData) return;
    setTicketState(null);
    try {
      const res = await fetch('/api/factory/hf/request-support', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          repo_id: hfData.repo_id,
          model_type: hfData.model_type,
          architectures: hfData.architectures,
          params_label: hfData.params_label,
          license_tag: hfData.license_tag,
        }),
      });
      if (res.ok) {
        const data = (await res.json()) as { ok?: boolean; ticket_id?: string };
        setTicketState({ ok: true, text: `Support ticket logged (${data.ticket_id || 'queued'}).` });
      } else {
        setTicketState({ ok: false, text: 'Backend offline — use the pre-filled GitHub Issue button instead.' });
      }
    } catch {
      setTicketState({ ok: false, text: 'Backend offline — use the pre-filled GitHub Issue button instead.' });
    }
  };

  const handleLaunch = async () => {
    setSubmitting(true);
    setSubmitMessage(null);
    try {
      const payload = {
        mode: mode === 'simple' ? 'beginner' : 'advanced',
        base_id: baseLane === 'nothingup' ? activeNuBase.id : undefined,
        hf_base:
          baseLane === 'huggingface' && hfData
            ? {
                repo_id: hfData.repo_id,
                model_type: hfData.model_type,
                license: hfData.license_tag,
                method,
                modalities: activeModalities,
                train_scope: isMultimodalBase ? trainScope : 'decoder_only',
                lora: method === 'lora' ? { rank: loraRank, alpha: loraAlpha } : undefined,
              }
            : undefined,
        modalities: isMultimodalBase
          ? { inputs: activeModalities, train_scope: trainScope }
          : undefined,
        licence: posture,
        repair: { target: repairTarget, method: activeMethod.repair },
        method_id: activeMethod.id,
        compute_tier: tier,
        user_pipelines: attachedPipelineIds,
        shares: librarySel.collections.length ? librarySel.shares : undefined,
        verticals: librarySel.verticals.length ? librarySel.verticals : undefined,
        library: librarySel.collections.length || librarySel.verticals.length
          ? { collections: librarySel.collections, verticals: librarySel.verticals, tokens: librarySel.tokens, train_tokens: trainTokens }
          : undefined,
        name: runName.trim() || `${baseLane === 'nothingup' ? activeNuBase.code : hfInput.split('/')[1]}-${repairTarget}`,
        advanced: mode === 'advanced'
          ? {
              decay_soup: enableDecaySoup && addonOn('decay_soup') ? { lr_scale: Number(lrScale), assistant_mask: assistantMask } : null,
              rlvr: activeMethod.rl_mode ? { mode: activeMethod.rl_mode, steps: rlSteps, group_size: rlGroupSize } : null,
              distill: activeMethod.group === 'distillation' ? { kind: activeMethod.id } : null,
              ema: enableEma && addonOn('ema'),
              ordinal_emd: enableOrdinalEmd && addonOn('ordinal_emd') ? { weight: Number(emdWeight) } : null,
              teacher_studio: enableTeacherStudio,
            }
          : undefined,
      };
      const res = await fetch('/api/factory/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const txt = await res.text();
      if (!res.ok || !txt) {
        setSubmitMessage({
          ok: false,
          text: 'Live queue API (:8787) is offline — your fine-tune configuration is valid and ready once `thorp dash` is running.',
        });
      } else {
        const data = JSON.parse(txt) as { registered?: boolean; error?: string; run_id?: string };
        if (data.registered) {
          setSubmitMessage({ ok: true, text: `Fine-tune queued (run ${data.run_id || 'registered'}).` });
        } else {
          setSubmitMessage({ ok: false, text: data.error || 'Could not queue run.' });
        }
      }
    } catch {
      setSubmitMessage({ ok: false, text: 'Queue API unreachable — start `thorp dash` on :8787 to submit.' });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
    <ScreenFirst goals={['post-train']} decides="which post-training recipe to commit to" />
    <div className="bench">
      <div className="bench-head" style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'flex-start', gap: 16 }}>
        <div>
          <span className="bench-kicker">The Factory · Fine-Tune Studio</span>
          <h1>Fine-tune a base model</h1>
          <p>
            Start from a Nothing Up verified base or bring any open, non-gated model from Hugging Face. Your attached
            sources and pipelines are automatically sharded for the base model’s exact tokeniser.
          </p>
          {promotedNote && (
            <div className="bench-ok" style={{ marginTop: 8 }}>
              <div>Carried over from Factory draft: {promotedNote}</div>
              {promotedCorpusText && (
                <pre
                  style={{
                    margin: '6px 0 0',
                    padding: '6px 9px',
                    maxHeight: 74,
                    overflow: 'auto',
                    background: 'rgba(0,0,0,0.35)',
                    border: '1px solid rgba(143,181,115,0.28)',
                    fontFamily: 'ui-monospace, Menlo, monospace',
                    fontSize: 11,
                    color: '#e8dcc4',
                    whiteSpace: 'pre-wrap',
                  }}
                >
                  {promotedCorpusText}
                </pre>
              )}
            </div>
          )}
        </div>

        <div
          role="group"
          aria-label="Fine-tune mode"
          style={{ display: 'inline-flex', border: '1px solid rgba(201, 162, 74, 0.35)', background: 'rgba(11, 10, 9, 0.85)' }}
        >
          {(['simple', 'advanced'] as const).map((m) => (
            <button
              key={m}
              type="button"
              aria-pressed={mode === m}
              onClick={() => chooseMode(m)}
              style={{
                padding: '7px 16px',
                border: 0,
                borderLeft: m === 'advanced' ? '1px solid rgba(201, 162, 74, 0.25)' : 0,
                cursor: 'pointer',
                fontSize: 11.5,
                letterSpacing: '0.1em',
                textTransform: 'uppercase',
                background: mode === m ? '#c9a24a' : 'transparent',
                color: mode === m ? '#14100a' : '#a8977a',
                fontWeight: mode === m ? 600 : 500,
              }}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      {/* STEP 1: BASE MODEL (NOTHING UP VS HUGGING FACE) */}
      <section className="bench-step">
        <h2>1 · Choose your base model</h2>
        <p className="said">
          Nothing Up bases carry end-to-end SPDX pretraining provenance; open Hugging Face models are checked live for
          kernel compatibility and commercialisation rights (gated repos are blocked for now).
        </p>

        <div className="bench-classes bench-classes-2" style={{ marginBottom: 16 }}>
          <button
            type="button"
            className="bench-class"
            aria-pressed={baseLane === 'nothingup'}
            onClick={() => setBaseLane('nothingup')}
          >
            <div className="bench-class-top">
              <strong>Nothing Up Verified Base</strong>
              <b className="bench-badge" style={{ color: '#8fb573', borderColor: 'rgba(143,181,115,0.4)' }}>
                End-to-End Audited
              </b>
            </div>
            <span>Ned Kelly 7M · Edith Cowan 70M · Fred Emery 500M</span>
            <em>100% SPDX commercial-permissive pretraining + fine-tune passport.</em>
          </button>

          <button
            type="button"
            className="bench-class"
            aria-pressed={baseLane === 'huggingface'}
            onClick={() => setBaseLane('huggingface')}
          >
            <div className="bench-class-top">
              <strong>Hugging Face Hub Model</strong>
              <b className="bench-badge">Any Public Open Repo</b>
            </div>
            <span>Qwen · Gemma · Mistral · gpt-oss · SmolLM · 14 families, or paste any org/model</span>
            <em>Live architecture check, auto-sized GPU quotes &amp; commercialisation disclosure.</em>
          </button>
        </div>

        {baseLane === 'nothingup' ? (
          <>
            <div className="bench-classes">
              {NOTHINGUP_BASES.map((b) => (
                <button
                  key={b.id}
                  type="button"
                  className="bench-class"
                  aria-pressed={nuBaseId === b.id}
                  onClick={() => setNuBaseId(b.id)}
                >
                  <div className="bench-class-top">
                    <strong>{b.label}</strong>
                    <b className="bench-badge">{b.size}</b>
                  </div>
                  <span>{b.code}</span>
                  <em>{b.about}</em>
                </button>
              ))}
            </div>
            <div
              style={{
                marginTop: 14,
                padding: '13px 16px',
                border: '1px solid rgba(143, 181, 115, 0.5)',
                background: 'rgba(143, 181, 115, 0.06)',
              }}
            >
              <strong style={{ color: '#8fb573', fontSize: 12.5, letterSpacing: '0.06em', textTransform: 'uppercase' }}>
                Commercialisation Provenance · End-to-End Commercial Verified
              </strong>
              <p className="said" style={{ margin: '6px 0 0', color: '#e8dcc4' }}>
                Both the pretraining corpus and your fine-tuning diet are SPDX-audited, zero-ND, zero-copyleft, and
                benchmark-decontaminated. Audit-ready for commercial products and enterprise compliance.
              </p>
            </div>
          </>
        ) : (
          <div style={{ display: 'grid', gap: 12 }}>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <input
                type="text"
                value={hfInput}
                onChange={(e) => setHfInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void inspectHfRepo(hfInput);
                }}
                placeholder="Paste any public Hugging Face repo (e.g. Qwen/Qwen2.5-0.5B)"
                style={{
                  flex: 1,
                  minWidth: 260,
                  background: 'rgba(0,0,0,0.4)',
                  border: '1px solid rgba(201,162,74,0.28)',
                  color: '#fff8ec',
                  padding: '10px 12px',
                  fontFamily: 'ui-monospace, Menlo, monospace',
                  fontSize: 13,
                }}
              />
              <button
                type="button"
                className="bench-sail"
                disabled={hfLoading}
                onClick={() => void inspectHfRepo(hfInput)}
              >
                {hfLoading ? 'Inspecting…' : 'Inspect HF Model'}
              </button>
            </div>

            <HfModelCatalogue
              selectedRepo={hfInput.trim()}
              onPick={(repo) => {
                setHfInput(repo);
                void inspectHfRepo(repo);
              }}
            />

            {hfData && (
              <div
                style={{
                  padding: '14px 16px',
                  border:
                    hfData.commercial_tier === 'amber'
                      ? '1px solid rgba(226, 184, 87, 0.55)'
                      : '1px solid rgba(226, 141, 121, 0.55)',
                  background:
                    hfData.commercial_tier === 'amber'
                      ? 'rgba(226, 184, 87, 0.06)'
                      : 'rgba(226, 141, 121, 0.07)',
                  display: 'grid',
                  gap: 8,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
                  <strong
                    style={{
                      color: hfData.commercial_tier === 'amber' ? '#e2b857' : '#e2a08d',
                      fontSize: 12.5,
                      letterSpacing: '0.06em',
                      textTransform: 'uppercase',
                    }}
                  >
                    {hfData.commercial_badge || hfData.error || 'Preflight Result'}
                  </strong>
                  <span style={{ fontFamily: 'ui-monospace, Menlo, monospace', fontSize: 11.5, color: '#e8dcc4' }}>
                    {hfData.params_label ? `${hfData.params_label} · ` : ''}
                    {hfData.model_type || 'unknown'}
                    {hfData.modalities?.length ? ` · ${hfData.modalities.join(' + ')}` : ''} · licence:{' '}
                    {hfData.license_tag || 'unknown'}
                  </span>
                </div>
                <p style={{ margin: 0, fontSize: 13, color: '#fff8ec' }}>{hfData.summary || hfData.error}</p>
                {hfData.commercial_guidance && (
                  <p style={{ margin: 0, fontSize: 12.5, color: '#a8977a', lineHeight: 1.5 }}>
                    {hfData.commercial_guidance}
                  </p>
                )}

                {hfData.status === 'unsupported_arch' && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 4 }}>
                    {hfData.github_issue_url && (
                      <a
                        href={hfData.github_issue_url}
                        target="_blank"
                        rel="noreferrer"
                        className="bench-sail"
                        style={{ textDecoration: 'none', display: 'inline-block' }}
                      >
                        Open GitHub Issue for {hfData.repo_id} ↗
                      </a>
                    )}
                    <button type="button" className="bench-tool" onClick={() => void submitSupportTicket()}>
                      Log Support Ticket In-App
                    </button>
                    {ticketState && (
                      <span className={ticketState.ok ? 'bench-ok' : 'bench-error'} style={{ margin: 0 }}>
                        {ticketState.text}
                      </span>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </section>

      {/* STEP 2: POSTURE, REPAIR GOAL & DATA SOURCES / PIPELINES */}
      <section className="bench-step">
        <h2>2 · Commercial posture, goal &amp; your data sources</h2>
        <p className="said">
          Draw from the Nothing Up Library, attach your own files, or add saved <code>pipeline.yaml</code> packs.
          Pipelines compile canonical cleaned <code>.jsonl</code> first, then shard automatically for your selected base
          model’s tokeniser.
        </p>

        <div className="bench-classes bench-classes-2" style={{ marginBottom: 16 }}>
          <button
            type="button"
            className="bench-class"
            aria-pressed={posture === 'commercial'}
            onClick={() => setPosture('commercial')}
          >
            <strong>Commercial Deployment</strong>
            <span>Blocks non-commercial, NC, ND, and GPL bases/sources</span>
          </button>
          <button
            type="button"
            className="bench-class"
            aria-pressed={posture === 'research'}
            onClick={() => setPosture('research')}
          >
            <strong>Research / Internal Eval</strong>
            <span>Allows CC-BY-NC &amp; research-licensed upstream checkpoints</span>
          </button>
        </div>

        <div className="bench-tools" style={{ marginBottom: 16 }}>
          {REPAIR_TARGETS.map((t) => (
            <Tip key={t.id} label={t.about}><button
              type="button"
              className="bench-tool"
              aria-pressed={repairTarget === t.id}
              onClick={() => setRepairTarget(t.id)}
            >
              {t.label}
            </button></Tip>
          ))}
        </div>

        <LibraryPicker posture={posture} modelClass={libraryClass} value={librarySel} onChange={setLibrarySel} />

        <div className="bench-grid2">
          <div className="bench-field">
            <label htmlFor="ft-upload">
              {isMultimodalBase
                ? 'Quick-attach your training file or media bundle (.jsonl, .zip, images, audio, .md, .txt, .csv)'
                : 'Quick-attach your own training file (.jsonl, .md, .txt, .csv)'}
            </label>
            <input
              id="ft-upload"
              type="file"
              accept={isMultimodalBase ? '.jsonl,.json,.zip,.png,.jpg,.jpeg,.webp,.wav,.flac,.mp3,.md,.txt,.csv' : '.jsonl,.json,.md,.txt,.csv'}
              onChange={(e) => setInlineFileName(e.target.files?.[0]?.name || '')}
            />
            {inlineFileName && (
              <span className="bench-ok" style={{ margin: 0 }}>
                Staged `{inlineFileName}` — {isMultimodalBase ? 'canonical multimodal JSONL + AutoProcessor collation.' : <>auto-sharded via <code>tokenisers: [auto]</code>.</>}
              </span>
            )}
          </div>

          <div className="bench-field">
            <label>
              Saved Data Pipelines ({pipelines.length} available) ·{' '}
              <a href="/factory/pipelines" className="bench-link-btn">
                Open Visual / YAML Pipelines →
              </a>
            </label>
            {pipelines.length > 0 ? (
              <div className="bench-list">
                {pipelines.map((p) => {
                  const checked = attachedPipelineIds.includes(p.pipeline_id);
                  return (
                    <label key={p.pipeline_id}>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => {
                          const next = checked
                            ? attachedPipelineIds.filter((id) => id !== p.pipeline_id)
                            : [...attachedPipelineIds, p.pipeline_id];
                          setAttachedPipelineIds(next);
                          writeFactoryDraft({ attachedPipelineIds: next });
                        }}
                      />
                      <span>
                        {p.name} ({p.region} · {p.vertical})
                      </span>
                    </label>
                  );
                })}
              </div>
            ) : (
              <p className="bench-note" style={{ margin: 0 }}>
                No saved pipelines loaded yet. Upload a file on the left or author a reusable{' '}
                <code>pipeline.yaml</code> in the Pipelines tab.
              </p>
            )}
          </div>
        </div>
      </section>

      {/* STEP 3: METHOD (+ ADVANCED POST-TRAINING CONTROLS) */}
      <section className="bench-step">
        <h2>3 · Fine-tuning method {mode === 'advanced' ? '& advanced post-training' : ''}</h2>
        <p className="said">
          Every method the kernel supports. Hugging Face models run LoRA and full SFT today (through mlx_lm / mlx_vlm
          and PyTorch/PEFT); the reinforcement, preference and distillation methods run on Nothing Up bases.
        </p>
        {isMultimodalBase && (
          <div className="bench-wing-card" style={{ marginBottom: 16 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
              <strong style={{ color: '#fff8ec' }}>
                Multimodal Training Scope ({activeModalities.join(' + ')})
              </strong>
              <span style={{ fontSize: 12, color: '#a8977a' }}>
                Controls which towers unfreeze and receive LoRA / gradient updates
              </span>
            </div>
            <div className="bench-classes">
              {TRAIN_SCOPES.map((sc) => (
                <button
                  key={sc.id}
                  type="button"
                  className="bench-class"
                  aria-pressed={trainScope === sc.id}
                  onClick={() => setTrainScope(sc.id)}
                >
                  <strong>{sc.label}</strong>
                  <em>{sc.about}</em>
                </button>
              ))}
            </div>
          </div>
        )}
        <div className="ftm-groups">
          {METHOD_GROUPS.map((g) => (
            <div key={g.id} className="ftm-group">
              <div className="ftm-group-head">
                <strong>{g.label}</strong>
                <span>{g.about}</span>
              </div>
              <div className="bench-classes">
                {METHODS.filter((m) => m.group === g.id).map((m) => {
                  const why = m.status === 'planned' ? 'Planned' : laneReason(m.lanes[baseLane], baseLane);
                  return (
                    <button
                      key={m.id}
                      type="button"
                      className="bench-class"
                      aria-pressed={methodId === m.id}
                      disabled={Boolean(why)}
                      title={why ? `${m.label}: ${why}` : m.code}
                      onClick={() => pickMethod(m)}
                      style={why ? { opacity: 0.5, cursor: 'not-allowed' } : undefined}
                    >
                      <div className="bench-class-top">
                        <strong>{m.label}</strong>
                        <b className="bench-badge">{why ?? m.badge}</b>
                      </div>
                      <span>{m.line}</span>
                      <em>{m.about}</em>
                      <code className="ftm-code">{m.code}</code>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
        {activeMethod.lane_note && baseLane === 'huggingface' && (
          <p className="bench-note" style={{ margin: '10px 0 0' }}>{activeMethod.lane_note}</p>
        )}

        {mode === 'advanced' && (
          <div style={{ display: 'grid', gap: 14, marginTop: 18, borderTop: '1px dashed rgba(201,162,74,0.24)', paddingTop: 18 }}>
            <div className="bench-grid2">
              <div className="bench-wing-card">
                <strong style={{ color: '#fff8ec', display: 'block', marginBottom: 8 }}>LoRA &amp; Decay / Soup</strong>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <div className="bench-field" style={{ marginBottom: 0 }}>
                    <label>LoRA Rank (r)</label>
                    <Select value={loraRank} onChange={(e) => setLoraRank(Number(e.target.value))}>
                      {[8, 16, 32, 64].map((r) => <option key={r} value={r}>r = {r}</option>)}
                    </Select>
                  </div>
                  <div className="bench-field" style={{ marginBottom: 0 }}>
                    <label>LoRA Alpha</label>
                    <Select value={loraAlpha} onChange={(e) => setLoraAlpha(Number(e.target.value))}>
                      {[16, 32, 64, 128].map((a) => <option key={a} value={a}>α = {a}</option>)}
                    </Select>
                  </div>
                </div>
                <label style={{ display: 'flex', gap: 8, alignItems: 'center', marginTop: 10, fontSize: 12.5 }}>
                  <input type="checkbox" checked={enableDecaySoup} onChange={(e) => setEnableDecaySoup(e.target.checked)} />
                  Enable Decay &amp; FP32 Model Soup (LR scale {lrScale})
                </label>
                {enableDecaySoup && (
                  <div style={{ display: 'flex', gap: 12, marginTop: 8, alignItems: 'center' }}>
                    <input
                      type="text"
                      value={lrScale}
                      onChange={(e) => setLrScale(e.target.value)}
                      style={{ width: 80, background: 'rgba(0,0,0,0.4)', border: '1px solid rgba(201,162,74,0.25)', color: '#fff8ec', padding: '4px 8px' }}
                    />
                    <label style={{ fontSize: 12, display: 'flex', gap: 6, alignItems: 'center' }}>
                      <input type="checkbox" checked={assistantMask} onChange={(e) => setAssistantMask(e.target.checked)} />
                      Assistant-only loss mask
                    </label>
                  </div>
                )}
              </div>

              <div className="bench-wing-card">
                <strong style={{ color: '#fff8ec', display: 'block', marginBottom: 8 }}>RL steps, &lt;rate&gt; EMD, EMA &amp; Teacher Studio</strong>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                  <div className="bench-field" style={{ marginBottom: 0 }}>
                    <label>Steps</label>
                    <input type="text" value={rlSteps} onChange={(e) => setRlSteps(Number(e.target.value) || 200)} />
                  </div>
                  <div className="bench-field" style={{ marginBottom: 0 }}>
                    <label>Group (G)</label>
                    <input type="text" value={rlGroupSize} onChange={(e) => setRlGroupSize(Number(e.target.value) || 8)} />
                  </div>
                </div>
                <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', marginTop: 10, fontSize: 12.5 }}>
                  <label style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                    <input type="checkbox" checked={enableOrdinalEmd} onChange={(e) => setEnableOrdinalEmd(e.target.checked)} />
                    Ordinal &lt;rate&gt; EMD ({emdWeight})
                  </label>
                  <label style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                    <input type="checkbox" checked={enableTeacherStudio} onChange={(e) => setEnableTeacherStudio(e.target.checked)} />
                    Enable Teacher Studio synthetic lessons
                  </label>
                  <label style={{ display: 'flex', gap: 6, alignItems: 'center', opacity: addonOn('ema') ? 1 : 0.5 }}>
                    <input type="checkbox" disabled={!addonOn('ema')} checked={enableEma && addonOn('ema')} onChange={(e) => setEnableEma(e.target.checked)} />
                    EMA shadow weights{addonOn('ema') ? '' : ' (Nothing Up bases only)'}
                  </label>
                </div>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* STEP 4: COMPUTE TIER & NAME */}
      <section className="bench-step">
        <h2>4 · Compute speed &amp; run name</h2>
        <div className="bench-classes" style={{ marginBottom: 16 }}>
          {(['economy', 'balanced', 'fast'] as const).map((t) => {
            const q = quoteFor(t);
            return (
              <button key={t} type="button" className="bench-class" aria-pressed={tier === t} onClick={() => setTier(t)}>
                <div className="bench-class-top">
                  <strong>{t === 'economy' ? 'Economy' : t === 'balanced' ? 'Balanced' : 'Express'}</strong>
                  <b className="bench-badge">${q.usd.toFixed(2)}</b>
                </div>
                <span>{q.gpu ? `${q.gpu} · ~${q.hours}h` : t === 'economy' ? 'Lowest cost · Spot GPU' : t === 'balanced' ? 'Recommended turnaround' : 'Fastest NVLink cluster'}</span>
              </button>
            );
          })}
        </div>

        <div className="bench-field">
          <label htmlFor="ft-train-cap">What the run trains on</label>
          {method === 'rlvr' ? (
            <p className="bench-note" style={{ margin: 0 }}>
              An RL run is priced by its steps and group size ({rlSteps} × {rlGroupSize}), not by corpus size: the Library
              data you chose supplies its prompts.
            </p>
          ) : librarySel.tokens > 0 ? (
            <>
              <Select id="ft-train-cap" value={trainCapId} onChange={(e) => setTrainCapId(e.target.value)}>
                {TRAIN_CAPS.map((c) => (
                  <option key={c.id} value={c.id} disabled={c.cap !== null && c.cap >= librarySel.tokens}>
                    {c.label}
                  </option>
                ))}
              </Select>
              <p className="bench-note" style={{ margin: '6px 0 0' }}>
                {fmtTok(trainTokens || 0)} tokens from the Library ({fmtTok(librarySel.tokens)} selected), against the{' '}
                {fmtTok(quoteFor(tier).baseline)}-token budget a base quote assumes. Your own files are added to the
                quote once they are sharded.
              </p>
            </>
          ) : (
            <p className="bench-note" style={{ margin: 0 }}>
              No Library data chosen: the quote assumes a {fmtTok(quoteFor(tier).baseline)}-token fine-tune. Choose
              collections in step 2 and it follows their size.
            </p>
          )}
        </div>

        <div className="bench-field">
          <label htmlFor="ft-name">Run name (optional)</label>
          <input
            id="ft-name"
            type="text"
            value={runName}
            onChange={(e) => setRunName(e.target.value)}
            placeholder="e.g. qwen-robotics-tools-v1"
          />
        </div>
      </section>

      {/* COMPACT SINGLE-ROW STICKY READOUT */}
      <div className="bench-readout">
        <div className="bench-facts">
          <div className="bench-fact">
            <b>{baseLane === 'nothingup' ? activeNuBase.label : hfInput}</b>
            <span>Base</span>
          </div>
          <div className="bench-fact">
            <b>
              {baseLane === 'nothingup'
                ? 'Verified Commercial'
                : hfLoading || !hfData
                  ? 'Checking…'
                  : hfData.commercial_tier === 'amber'
                    ? 'Permissive Weights'
                    : 'Restricted'}
            </b>
            <span>Provenance</span>
          </div>
          <div className="bench-fact">
            <b>{activeMethod.label}</b>
            <span>Method</span>
          </div>
          <div className="bench-fact">
            <b>{method === 'rlvr' ? `${rlSteps} × ${rlGroupSize}` : fmtTok(trainTokens ?? quoteFor(tier).baseline)}</b>
            <span>{method === 'rlvr' ? 'Steps × group' : 'Train tokens'}</span>
          </div>
          <div className="bench-fact">
            <b>${activePriceUsd.toFixed(2)}</b>
            <span>Est. Quote</span>
          </div>
        </div>
        <button
          type="button"
          className="bench-sail"
          disabled={submitting || commercialBlocked}
          onClick={() => void handleLaunch()}
        >
          {commercialBlocked ? 'Blocked by Posture / Arch' : submitting ? 'Queuing…' : `Launch Fine-Tune · $${activePriceUsd.toFixed(2)}`}
        </button>
      </div>

      {submitMessage && (
        <p className={submitMessage.ok ? 'bench-ok' : 'bench-error'}>{submitMessage.text}</p>
      )}
    </div>
    </>
  );
}
