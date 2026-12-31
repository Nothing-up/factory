import type { Dispatch, SetStateAction } from 'react';
import {
  CONTROL_TOKEN_STANDARDS,
  controlTokensFor,
  detectControlTokenStandard,
  type ControlTokenStandardKey,
} from '../../lib/scratchPlannerModel';
import {
  FIELD_TIPS,
  composeShipSpec,
  type BaseId,
  type FitoutId,
  type HullOption,
  type ShipClassConfig,
  type ShipClassId,
} from '../../lib/factoryGlossary';
import { asObj, type LayerToken } from '../../lib/factoryMath';
import { Select } from '../ui/select';
import { Tip, type HullScreenStatus } from './FactoryPrimitives';
import { HullScreenSection } from './HullScreenSection';

export interface HullSelectorSectionProps {
  experimentsOnly: boolean;
  shipClass: ShipClassConfig;
  shipClassId: ShipClassId;
  baseId: BaseId;
  baseName: string;
  activeBase: { code: string; label: string };
  fitoutId: FitoutId;
  activeHullId: string | null;
  hullLocked: boolean;
  layers: number;
  width: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  ffnHidden: number;
  ffnRatio: number;
  ffnAligned: boolean;
  vocabSize: number;
  layerTokens: LayerToken[];
  spec: Record<string, unknown>;
  setSpec: Dispatch<SetStateAction<Record<string, unknown>>>;
  setBaseId: Dispatch<SetStateAction<BaseId>>;
  setFitoutId: Dispatch<SetStateAction<FitoutId>>;
  setNote: Dispatch<SetStateAction<string>>;
  setModelField: (key: string, value: unknown) => void;
  applyHull: (h: HullOption) => void;
  founderQuotaUsd: number;
  screenConfirmOpen: boolean;
  setScreenConfirmOpen: Dispatch<SetStateAction<boolean>>;
  screenLaunching: boolean;
  screenError: string;
  setScreenError: Dispatch<SetStateAction<string>>;
  screenStatus: HullScreenStatus | null;
  confirmAndLaunchScreen: () => Promise<void>;
  refreshScreenStatus: (silent?: boolean) => Promise<void>;
}

/**
 * Card 1 of Factory.tsx: Hull & Layer Pattern, Tokeniser, Control Token Standard,
 * and the optional 3-Arm Fixed-Cost Hull Screen.
 */
export function HullSelectorSection({
  experimentsOnly,
  shipClass,
  shipClassId,
  baseId,
  baseName,
  activeBase,
  fitoutId,
  activeHullId,
  hullLocked,
  layers,
  width,
  heads,
  kvHeads,
  headDim,
  ffnHidden,
  ffnRatio,
  ffnAligned,
  vocabSize,
  layerTokens,
  spec,
  setSpec,
  setBaseId,
  setFitoutId,
  setNote,
  setModelField,
  applyHull,
  founderQuotaUsd,
  screenConfirmOpen,
  setScreenConfirmOpen,
  screenLaunching,
  screenError,
  setScreenError,
  screenStatus,
  confirmAndLaunchScreen,
  refreshScreenStatus,
}: HullSelectorSectionProps) {
  const tokObj = asObj(spec.tokeniser);
  const dataObj = asObj(spec.data);
  const curSymbols = Array.isArray(tokObj.symbols)
    ? (tokObj.symbols as string[])
    : controlTokensFor('nothingup-qwen3', { toolCalling: true, reasoning: true });
  const curStd = detectControlTokenStandard(curSymbols);
  const activeStdId: ControlTokenStandardKey = curStd === 'custom' ? 'nothingup-qwen3' : curStd;
  const curTool = dataObj.tool_calling === undefined ? true : Boolean(dataObj.tool_calling);
  const curReas = dataObj.reasoning === undefined ? true : Boolean(dataObj.reasoning);
  const applyStandard = (stdId: ControlTokenStandardKey, tc: boolean, re: boolean) => {
    const nextSymbols = controlTokensFor(stdId, { toolCalling: tc, reasoning: re });
    setSpec((prev) => ({
      ...prev,
      tokeniser: { ...asObj(prev.tokeniser), symbols: nextSymbols },
      data: { ...asObj(prev.data), tool_calling: tc, reasoning: re },
    }));
  };

  return (
    <section className={`ff-card bay${hullLocked ? ' ff-card-locked' : ''}`}>
      <div className="ff-cardhead">
        <Tip tip={FIELD_TIPS['model.pattern']}>
          <h2 className="ff-cardtitle">{experimentsOnly ? '1. Architecture Experiments' : '1. Architecture & Layer Pattern'}</h2>
        </Tip>
        <div className="ff-cardhead-right">
          {hullLocked ? (
            <Tip
              tip={{
                title: `Architecture locked to ${baseName}${experimentsOnly ? '' : ` (${activeBase.code})`}`,
                summary:
                  baseId === 'base-a'
                    ? `${activeBase.label} is already pretrained, so its layer stack and dimensions cannot be changed — only Fit-Out settings apply.`
                    : experimentsOnly
                      ? `Fit-Out (${fitoutId}) branches from a trained ${shipClass.shortName} checkpoint, so the experiment's architecture dimensions stay fixed.`
                      : `Fit-Out (${fitoutId}) branches from an existing ${activeBase.code} checkpoint, so architecture dimensions stay fixed.`,
                why: experimentsOnly
                  ? 'Choose Pretrain Base to design or edit the experiment architecture.'
                  : 'Switch to Base B + Pretrain Base to design or edit a new architecture.',
              }}
              align="right"
            >
              <span className="ff-badge locked">{experimentsOnly ? 'Locked to architecture' : `Locked to ${activeBase.code}`}</span>
            </Tip>
          ) : null}
          <span className="ff-cardsub">
            {layers}L · w={width} · hd={headDim} · FFN={ffnHidden} ({ffnAligned ? 'aligned' : 'unaligned'})
          </span>
        </div>
      </div>

      {!hullLocked ? (
        <div className="ff-segrow">
          {shipClass.hulls.map((h) => (
            <Tip key={h.id} tip={h.tip}>
              <button
                type="button"
                className={`ff-seg${activeHullId === h.id ? ' active' : ''}`}
                onClick={() => applyHull(h)}
              >
                <span>{h.label}</span>
                <span className="ff-segbadge">{h.badge}</span>
                {experimentsOnly && h.estimate ? (
                  <span className="ff-seg-est">
                    ~${h.estimate.usd} · {h.estimate.hours}
                  </span>
                ) : null}
              </button>
            </Tip>
          ))}
        </div>
      ) : (
        <div className="ff-lockbar">
          <span>
            Architecture is fixed to <strong>{baseName}</strong>
            {experimentsOnly ? '' : <> (<code>{activeBase.code}</code>)</>}. Hover any layer below to inspect it.
          </span>
          <button
            type="button"
            className="ff-btn quiet"
            onClick={() => {
              setBaseId('base-b');
              setFitoutId('pretrain');
              setSpec(composeShipSpec('base-b', 'pretrain', shipClassId));
              setNote(
                experimentsOnly
                  ? `Switched to ${shipClass.shortName} Pretrain Base to edit the experiment architecture.`
                  : `Switched to ${shipClass.shortName} Base B + Pretrain Base to edit the architecture.`,
              );
            }}
          >
            {experimentsOnly ? 'Edit Architecture →' : 'Edit on Base B →'}
          </button>
        </div>
      )}

      {/* Visual Layer Stack Ribbon */}
      <div className="ff-ribbon" aria-label="Layer stack">
        {layerTokens.map((lt) => (
          <Tip key={lt.idx} tip={lt.tip}>
            <div className={`ff-layer ff-layer-${lt.kind}`}>
              <span className="ff-layer-idx">{lt.idx}</span>
              <span className="ff-layer-lbl">{lt.label}</span>
            </div>
          </Tip>
        ))}
      </div>

      <div className="ff-numgrid">
        <label className="ff-field">
          <Tip tip={FIELD_TIPS['model.layers']}>
            <span className="ff-lbl">Layers</span>
          </Tip>
          <input
            type="number"
            min={1}
            max={64}
            disabled={hullLocked}
            value={layers}
            onChange={(e) => setModelField('layers', Math.max(1, Number(e.target.value) || 1))}
          />
        </label>
        <label className="ff-field">
          <Tip tip={FIELD_TIPS['model.width']}>
            <span className="ff-lbl">Width</span>
          </Tip>
          <input
            type="number"
            step={64}
            min={64}
            disabled={hullLocked}
            value={width}
            onChange={(e) => setModelField('width', Math.max(64, Number(e.target.value) || 64))}
          />
        </label>
        <label className="ff-field">
          <Tip tip={FIELD_TIPS['model.heads']}>
            <span className="ff-lbl">Heads</span>
          </Tip>
          <input
            type="number"
            min={1}
            disabled={hullLocked}
            value={heads}
            onChange={(e) => setModelField('heads', Math.max(1, Number(e.target.value) || 1))}
          />
        </label>
        <label className="ff-field">
          <Tip tip={FIELD_TIPS['model.kv_heads']}>
            <span className="ff-lbl">KV Heads</span>
          </Tip>
          <input
            type="number"
            min={1}
            disabled={hullLocked}
            value={kvHeads}
            onChange={(e) => setModelField('kv_heads', Math.max(1, Number(e.target.value) || 1))}
          />
        </label>
        <label className="ff-field">
          <Tip tip={FIELD_TIPS['model.head_dim']}>
            <span className="ff-lbl">Head Dim</span>
          </Tip>
          <input
            type="number"
            step={16}
            min={16}
            disabled={hullLocked}
            value={headDim}
            onChange={(e) => setModelField('head_dim', Math.max(16, Number(e.target.value) || 64))}
          />
        </label>
        <label className="ff-field">
          <Tip tip={FIELD_TIPS['model.ffn_ratio']}>
            <span className="ff-lbl">FFN Ratio</span>
          </Tip>
          <input
            type="number"
            step={0.125}
            min={1}
            disabled={hullLocked}
            value={ffnRatio}
            onChange={(e) => setModelField('ffn_ratio', Math.max(1, Number(e.target.value) || 2.7))}
          />
        </label>
      </div>

      {/* Tokeniser selector + Experiments link */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'flex-end',
          justifyContent: 'space-between',
          gap: 12,
          marginTop: 14,
          paddingTop: 12,
          borderTop: '1px dashed rgba(201, 162, 74, 0.2)',
        }}
      >
        <label className="ff-field" style={{ minWidth: 260, flex: '1 1 260px' }}>
          <span className="ff-lbl">Tokeniser (Vocab &amp; Encoding)</span>
          <Select
            value={`${String(asObj(spec.tokeniser).kind ?? 'byte-bpe')}:${vocabSize}`}
            onChange={(e) => {
              const [kind, vStr] = e.target.value.split(':');
              const vocab = Number(vStr) || 32768;
              setSpec((prev) => ({
                ...prev,
                tokeniser: { ...asObj(prev.tokeniser), kind, vocab },
              }));
            }}
          >
            <option value="spm-bpe:8192">Lean 8k SPM-BPE (8,192 · Ned Kelly 7M)</option>
            <option value="spm-bpe:16384">Balanced 16k SPM-BPE (16,384 · Legacy 16k)</option>
            <option value="byte-bpe:32768">Unified 32k Byte-BPE (32,768 · Recommended 100M &amp; 500M · HF/GGUF parity)</option>
            <option value="spm-bpe:32768">Wide 32k SPM-BPE (32,768 · SentencePiece)</option>
            <option value="byte-bpe:49152">Technical 49k Byte-BPE (49,152 · On-Premise 1B)</option>
            <option value="byte-bpe:65536">Frontier 65k Byte-BPE (65,536 · Cloud &gt;1B)</option>
          </Select>
        </label>

        <label className="ff-field" style={{ minWidth: 260, flex: '1 1 260px' }} data-testid="advanced-control-token-standard">
          <span className="ff-lbl">Control Token Standard</span>
          <Select
            value={curStd}
            onChange={(e) => {
              const val = e.target.value;
              if (val !== 'custom') {
                applyStandard(val as ControlTokenStandardKey, curTool, curReas);
              }
            }}
          >
            {CONTROL_TOKEN_STANDARDS.map((std) => (
              <option key={std.id} value={std.id}>
                {std.label}
              </option>
            ))}
            {curStd === 'custom' && <option value="custom">Custom symbols ({curSymbols.length} pieces)</option>}
          </Select>
        </label>

        <a
          href="/factory/scratch#screen"
          className="ff-btn"
          style={{ textDecoration: 'none', whiteSpace: 'nowrap' }}
        >
          Compare architectures or tokenisers: screen first →
        </a>
      </div>

      <div
        style={{
          marginTop: 10,
          padding: '10px 12px',
          border: '1px solid rgba(201, 162, 74, 0.18)',
          background: 'color-mix(in srgb, var(--bg, #090d11) 45%, transparent)',
          display: 'grid',
          gap: 8,
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
          <span style={{ fontSize: 11.5, color: 'var(--muted, #90a4ad)' }}>
            Active special control tokens ({curSymbols.length}):
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="ff-btn"
              aria-pressed={curTool}
              style={{
                padding: '3px 9px',
                fontSize: 11,
                borderColor: curTool ? '#c9a24a' : undefined,
                color: curTool ? '#fff8ec' : undefined,
              }}
              onClick={() => applyStandard(activeStdId, !curTool, curReas)}
            >
              {curTool ? '✓ ' : ''}Tool Calling
            </button>
            <button
              type="button"
              className="ff-btn"
              aria-pressed={curReas}
              style={{
                padding: '3px 9px',
                fontSize: 11,
                borderColor: curReas ? '#c9a24a' : undefined,
                color: curReas ? '#fff8ec' : undefined,
              }}
              onClick={() => applyStandard(activeStdId, curTool, !curReas)}
            >
              {curReas ? '✓ ' : ''}Reasoning
            </button>
          </div>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
          {curSymbols.map((tok) => (
            <code
              key={tok}
              style={{
                fontSize: 11,
                padding: '2px 6px',
                border: '1px solid rgba(201, 162, 74, 0.25)',
                background: 'rgba(201, 162, 74, 0.06)',
                color: '#e8dcc4',
              }}
            >
              {tok}
            </code>
          ))}
        </div>
      </div>

      {/* 3-Arm Fixed-Cost Hull Screen (Ned Kelly 100M Base B only — Base A is control) */}
      {shipClass.hullScreen && baseId !== 'base-a' ? (
        <HullScreenSection
          shipClass={shipClass}
          shipClassId={shipClassId}
          activeHullId={activeHullId}
          hullLocked={hullLocked}
          founderQuotaUsd={founderQuotaUsd}
          screenConfirmOpen={screenConfirmOpen}
          setScreenConfirmOpen={setScreenConfirmOpen}
          screenLaunching={screenLaunching}
          screenError={screenError}
          setScreenError={setScreenError}
          screenStatus={screenStatus}
          confirmAndLaunchScreen={confirmAndLaunchScreen}
          refreshScreenStatus={refreshScreenStatus}
          applyHull={applyHull}
          setBaseId={setBaseId}
          setFitoutId={setFitoutId}
          setSpec={setSpec}
          setNote={setNote}
        />
      ) : null}
    </section>
  );
}
