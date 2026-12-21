import { Tabs, TabsList, TabsTab } from '@ui-sdk/react/tabs';
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from '@ui-sdk/react/collapsible';
import {
  CANONICAL_WING_KEYS,
  LIBRARY_WING_LINKS,
  type BaseId,
  type CanonicalWingKey,
  type ShipClassId,
} from '../../lib/factoryGlossary';
import {
  computePhaseWingShares,
  fmtPct,
  fmtTok,
  wingStanding,
} from '../../lib/factoryMath';
import {
  buildWingQuery,
  computeRollupStageStats,
  parseContextParam,
  type ContextFilterKey,
} from '../../lib/contextStages';
import {
  FALLBACK_TARGETS,
  SHIP_DEFAULT_TOKENS,
  SHIP_TO_LIB_SIZE,
  type LibraryPlanData,
  type LibraryWingDef,
} from './FactoryPrimitives';
import { formatTokenCount } from '../../lib/beginnerBenchModel';
import {
  type BookcaseAllocation,
  type WingAllocation,
  type WingKey,
} from '../../lib/scratchPlannerModel';

export type WingViewMode = 'drawn' | 'weighted' | 'stage-0' | 'stage-1' | 'stage-2';

export interface FactoryWingMakeupProps {
  shipClassId: ShipClassId;
  baseId: BaseId;
  libData: LibraryPlanData | null | undefined;
  phases: Record<string, unknown>[] | null;
  wingView: WingViewMode;
  setWingView: (v: WingViewMode) => void;
  openWings: Set<string>;
  toggleOpenWing: (key: string) => void;
  ariaSubject: string;
}

/**
 * Library wing content makeup & room breakdown panel for Factory.tsx.
 */
export function FactoryWingMakeup({
  shipClassId,
  baseId,
  libData,
  phases,
  wingView,
  setWingView,
  openWings,
  toggleOpenWing,
  ariaSubject,
}: FactoryWingMakeupProps) {
  const libSize = SHIP_TO_LIB_SIZE[shipClassId];
  const libReading = libData?.reading?.[libSize];
  const hasDrawn = Boolean(libReading && libReading.tokens_read > 0);
  const hasStages = Boolean(baseId === 'base-b' && phases && phases.length > 1);
  const effectiveView: WingViewMode = hasStages
    ? wingView === 'drawn' && !hasDrawn
      ? 'weighted'
      : wingView
    : 'drawn';
  const targetShares = libData?.targets?.[libSize]?.shares ?? FALLBACK_TARGETS[libSize];
  const wingDefs: LibraryWingDef[] = libData?.wings?.length
    ? libData.wings
    : CANONICAL_WING_KEYS.map((k) => ({
        key: k,
        name: LIBRARY_WING_LINKS[k].label,
        aim: LIBRARY_WING_LINKS[k].tip.summary,
      }));

  const stageIdx =
    effectiveView === 'stage-0'
      ? 0
      : effectiveView === 'stage-1'
        ? 1
        : effectiveView === 'stage-2'
          ? 2
          : null;
  const phaseShares =
    hasStages && phases && effectiveView !== 'drawn'
      ? computePhaseWingShares(phases, stageIdx)
      : null;
  const voyageTokens = SHIP_DEFAULT_TOKENS[shipClassId][baseId];
  const stageSpan =
    stageIdx !== null && phases?.[stageIdx]
      ? Number(phases[stageIdx].until_frac ?? 1) -
        (stageIdx > 0 ? Number(phases[stageIdx - 1].until_frac ?? 0) : 0)
      : 1;
  const viewTokens =
    effectiveView === 'drawn' && hasDrawn && libReading
      ? libReading.tokens_read
      : voyageTokens * stageSpan;

  return (
    <div className="ff-wings">
      <div className="ff-wings-head">
        <span className="ff-wings-title">
          Content Makeup ·{' '}
          {effectiveView === 'drawn'
            ? hasDrawn && libData?.sizes?.[libSize]?.charter
              ? `${libData.sizes[libSize].charter!.name} (${fmtTok(viewTokens)} drawn)`
              : `${libSize} aim (${fmtTok(viewTokens)})`
            : effectiveView === 'weighted'
              ? `3-stage weighted mix (${fmtTok(viewTokens)})`
              : `Stage ${(stageIdx ?? 0) + 1} mix (${fmtTok(viewTokens)})`}
        </span>
        {hasStages ? (
          <Tabs value={effectiveView} onValueChange={(v) => { if (v) setWingView(v as WingViewMode); }}>
            <TabsList className="ff-wings-tabs" aria-label="Content makeup view">
              {(
                [
                  ['weighted', 'All Stages'],
                  ['stage-0', 'S1'],
                  ['stage-1', 'S2'],
                  ['stage-2', 'S3'],
                  ...(hasDrawn ? ([['drawn', 'Library Drawn']] as const) : []),
                ] as const
              ).map(([key, label]) => (
                <TabsTab
                  key={key}
                  value={key}
                  className={`ff-cadence-pill${effectiveView === key ? ' active' : ''}`}
                >
                  {label}
                </TabsTab>
              ))}
            </TabsList>
          </Tabs>
        ) : null}
      </div>

      <ul className="lp-bars ff-wing-bars" aria-label={`Content makeup by Library wing for ${ariaSubject}`}>
        {wingDefs.map((w) => {
          const wk = w.key as CanonicalWingKey;
          const drawnRow = libReading?.by_wing?.[w.key];
          const aim = drawnRow?.target ?? targetShares?.[wk] ?? 0;
          const share =
            phaseShares !== null
              ? (phaseShares[wk] ?? 0)
              : hasDrawn && drawnRow?.share != null
                ? drawnRow.share
                : aim;
          const tokens =
            phaseShares !== null
              ? share * viewTokens
              : hasDrawn && drawnRow
                ? drawnRow.tokens_read
                : share * viewTokens;
          const activeStageCtx: ContextFilterKey =
            stageIdx !== null && phases?.[stageIdx]
              ? parseContextParam(String(phases[stageIdx].context ?? 2048))
              : 'all';
          const stageSupply =
            activeStageCtx !== 'all' && drawnRow?.by_context
              ? computeRollupStageStats(drawnRow.by_context, activeStageCtx, 'eligible')
              : null;
          const stageMaxAtCap = stageSupply ? stageSupply.unique * 4 : null;
          const stageShort =
            stageMaxAtCap !== null && tokens > stageMaxAtCap
              ? Math.ceil((tokens - stageMaxAtCap) / 4)
              : 0;
          const st =
            effectiveView === 'drawn' && hasDrawn && drawnRow
              ? wingStanding(drawnRow, w.key === libReading?.anchor)
              : stageShort > 0
                ? { text: `short ${fmtTok(stageShort)} of ${activeStageCtx} text`, kind: 'owes' as const }
                : aim > 0
                  ? Math.abs(share - aim) < 0.025
                    ? { text: 'on aim', kind: 'met' as const }
                    : share > aim
                      ? { text: `+${((share - aim) * 100).toFixed(1)}% vs aim`, kind: 'over' as const }
                      : { text: `${((share - aim) * 100).toFixed(1)}% vs aim`, kind: 'owes' as const }
                  : null;
          const wingHref = `/library/wings/${w.key}${buildWingQuery(libSize, activeStageCtx)}`;

          const byRoom = libReading?.rooms?.[w.key] || {};
          const rooms = [
            ...(w.rooms || []),
            ...(byRoom.unsorted ? [{ key: 'unsorted', name: 'The holding shelf, to sort' }] : []),
          ];
          const isOpen = openWings.has(w.key);
          const wingDrawnTokens = drawnRow?.tokens_read || 0;

          return (
            <Collapsible key={w.key} render={<li className="lp-barwrap" />} open={isOpen && rooms.length > 0} onOpenChange={() => toggleOpenWing(w.key)}>
              <div className="lp-barrow ff-wing-row">
                <span className="lp-barhead">
                  {rooms.length > 0 ? (
                    <CollapsibleTrigger
                      className="lp-open"
                      aria-label={`${isOpen ? 'Close' : 'Open'} ${w.name}'s rooms`}
                    >
                      <span aria-hidden="true">{isOpen ? '▾' : '▸'}</span>
                    </CollapsibleTrigger>
                  ) : null}
                  <a className="lp-barname" href={wingHref}>
                    {w.name}
                  </a>
                </span>
                <span className="lp-bar" aria-hidden="true">
                  <span className="lp-barfill" style={{ width: `${Math.min(100, 100 * share)}%` }} />
                  {aim > 0 ? (
                    <i className="lp-baraim" style={{ left: `${Math.min(100, 100 * aim)}%` }} />
                  ) : null}
                </span>
                <span className="lp-barpct">
                  {fmtPct(share)} <span className="lp-sub">{fmtTok(tokens)}</span>
                </span>
                <span className="lp-barstand">
                  {aim > 0 ? <span className="lp-sub">aim {fmtPct(aim)}</span> : null}
                  {st ? <span className={`lp-chip lp-${st.kind}`}>{st.text}</span> : null}
                </span>
              </div>
              <CollapsiblePanel render={<ul className="lp-rooms" id={`ff-rooms-${w.key}`} aria-label={`${w.name}'s rooms`} />}>
                {rooms.map((rm) => {
                  const got = byRoom[rm.key] || 0;
                  const denom = libReading?.tokens_read || 1;
                  return (
                    <li key={rm.key} className="lp-barrow lp-roomrow ff-wing-row">
                      <a className="lp-barname lp-roomname" href={`/library/wings/${w.key}#room-${rm.key}`}>
                        {rm.name}
                      </a>
                      <span className="lp-bar" aria-hidden="true">
                        <span
                          className="lp-barfill"
                          style={{ width: `${Math.min(100, (100 * got) / denom)}%` }}
                        />
                      </span>
                      <span className="lp-barpct">
                        {got ? fmtPct(got / denom) : '—'}{' '}
                        <span className="lp-sub">{got ? fmtTok(got) : 'none read'}</span>
                      </span>
                      <span className="lp-barstand">
                        <span className="lp-sub">
                          {wingDrawnTokens && got ? `${fmtPct(got / wingDrawnTokens)} of ${w.name}` : ''}
                        </span>
                      </span>
                    </li>
                  );
                })}
              </CollapsiblePanel>
            </Collapsible>
          );
        })}
      </ul>
    </div>
  );
}

function bookcaseStateBadge(bc: BookcaseAllocation): { text: string; cls: string } {
  if (bc.isExcluded) return { text: 'Excluded', cls: 'ss-pill-muted' };
  if (bc.state === 'empty') return { text: 'Populating', cls: 'ss-pill-muted' };
  if (bc.state === 'included') return { text: `1.0× · ${formatTokenCount(bc.allocatedTokens)}`, cls: 'ss-pill-ok' };
  if (bc.state === 'sampled') {
    const pct = Math.max(1, Math.round(bc.sampleFrac * 100));
    return {
      text: `Sampled ${formatTokenCount(bc.allocatedTokens)} (${pct}%)`,
      cls: 'ss-pill-trim',
    };
  }
  if (bc.state === 'repeated') {
    return { text: `${bc.passes.toFixed(1)}× pass · ${formatTokenCount(bc.allocatedTokens)}`, cls: 'ss-pill-ok' };
  }
  if (bc.state === 'capped_4x') {
    return { text: `4.0× cap · ${formatTokenCount(bc.allocatedTokens)}`, cls: 'ss-pill-warn' };
  }
  return { text: 'Held in reserve', cls: 'ss-pill-muted' };
}

function wingStatusBadge(w: WingAllocation): { text: string; cls: string } {
  if (!w.selected) return { text: 'Off', cls: 'ss-pill-muted' };
  if (w.status === 'trimmed') return { text: 'Auto-trimmed to fit', cls: 'ss-pill-trim' };
  if (w.status === 'balanced') {
    return {
      text: w.effectivePasses > 1.02 ? `Balanced · ${w.effectivePasses.toFixed(1)}× pass` : 'Balanced · 1.0×',
      cls: 'ss-pill-ok',
    };
  }
  return { text: `4× cap · ${formatTokenCount(w.gapTokens)} gap`, cls: 'ss-pill-warn' };
}

export interface ScratchWingAllocatorProps {
  wings: WingAllocation[];
  openWing: WingKey | '';
  setOpenWing: (key: WingKey | '') => void;
  toggleWing: (key: WingKey) => void;
  togglePinBookcase: (key: string) => void;
  toggleExcludeBookcase: (key: string) => void;
}

/**
 * Interactive 5 Wings → 5 Rooms → Bookcases allocator for SimpleScratchBench.tsx.
 */
export function ScratchWingAllocator({
  wings,
  openWing,
  setOpenWing,
  toggleWing,
  togglePinBookcase,
  toggleExcludeBookcase,
}: ScratchWingAllocatorProps) {
  return (
    <div className="ss-wings-list" data-testid="scratch-library-wings">
      {wings.map((w) => {
        const isOpen = openWing === w.key;
        const badge = wingStatusBadge(w);
        const activeBcCount = w.rooms.reduce(
          (acc, r) => acc + r.bookcases.filter((b) => b.allocatedTokens > 0).length,
          0,
        );
        const totalBcCount = w.rooms.reduce((acc, r) => acc + r.bookcases.length, 0);
        return (
          <Collapsible
            key={w.key}
            open={isOpen}
            onOpenChange={(o) => setOpenWing(o ? w.key : '')}
            render={<div className={`ss-wing-card${w.selected ? '' : ' is-off'}`} />}
          >
            <div className="ss-wing-head">
              <label className="ss-wing-check">
                <input type="checkbox" checked={w.selected} onChange={() => toggleWing(w.key)} />
                <span className="ss-wing-title">
                  <strong>{w.name}</strong>
                  <em>{w.about}</em>
                </span>
              </label>

              <div className="ss-wing-stats">
                <span className="ss-wing-numbers">
                  {w.selected ? (
                    <>
                      <b>{Math.round(w.targetShare * 100)}%</b> · using <b>{formatTokenCount(w.allocatedTokens)}</b> of{' '}
                      {formatTokenCount(w.availableTokens)} unique ({activeBcCount}/{totalBcCount} bookcases)
                    </>
                  ) : (
                    <>{formatTokenCount(w.availableTokens)} unique available</>
                  )}
                </span>
                <span className={`ss-pill ${badge.cls}`}>{badge.text}</span>
                <CollapsibleTrigger className="bench-link-btn">
                  {isOpen ? 'Hide rooms' : `Inspect ${w.rooms.length} rooms`}
                </CollapsibleTrigger>
              </div>
            </div>

            <CollapsiblePanel className="ss-rooms-panel">
              {w.rooms.map((room) => (
                <div key={room.roomKey} className="ss-room-block">
                  <div className="ss-room-head">
                    <div>
                      <strong>{room.name}</strong>
                      <span>{room.about}</span>
                    </div>
                    <span className="ss-room-tok">
                      {formatTokenCount(room.allocatedTokens)} / {formatTokenCount(room.availableTokens)} unique
                    </span>
                  </div>

                  <div className="ss-bookcases-grid">
                    {room.bookcases.map((bc) => {
                      const st = bookcaseStateBadge(bc);
                      return (
                        <div
                          key={bc.bookcaseKey}
                          className={`ss-bc-row${bc.allocatedTokens > 0 ? ' is-active' : ''}${bc.isExcluded ? ' is-excluded' : ''}`}
                        >
                          <div className="ss-bc-info">
                            <b>
                              {bc.name}
                              {bc.isDomainMatch && <i className="ss-domain-dot">domain</i>}
                              {bc.isPinned && <i className="ss-pin-dot">pinned</i>}
                            </b>
                            <small>{formatTokenCount(bc.availableTokens)} unique</small>
                          </div>
                          <div className="ss-bc-actions">
                            <span className={`ss-pill ${st.cls}`}>{st.text}</span>
                            <button
                              type="button"
                              className="ss-mini-btn"
                              aria-pressed={bc.isPinned}
                              onClick={() => togglePinBookcase(bc.bookcaseKey)}
                              title="Prioritise this bookcase first inside its wing"
                            >
                              {bc.isPinned ? 'Unpin' : 'Pin'}
                            </button>
                            <button
                              type="button"
                              className="ss-mini-btn"
                              aria-pressed={bc.isExcluded}
                              onClick={() => toggleExcludeBookcase(bc.bookcaseKey)}
                              title="Exclude this bookcase from the mix"
                            >
                              {bc.isExcluded ? 'Restore' : 'Skip'}
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </CollapsiblePanel>
          </Collapsible>
        );
      })}
    </div>
  );
}
