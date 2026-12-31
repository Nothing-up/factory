// Train From Scratch (/ends-of-invention/factory/scratch):
// One unified intent surface with a Simple | Advanced segmented toggle backed by shared FactoryDraft state, and
// (18 December 2026) the four pre-training screens above it under Screen first, which replaced the Experiments tab.
import { lazy, Suspense, useEffect, useState } from 'react';
import ScreenFirst from './ScreenFirst';
import { readFactoryDraft, writeFactoryDraft, type SurfaceMode } from '../../lib/factoryDraft';
import type { JsonSchema } from '../../lib/runSchema';
import type { HintKind } from '../../lib/specYaml';

const SimpleScratchBench = lazy(() => import('./SimpleScratchBench'));
const Factory = lazy(() => import('./Factory'));

interface Example {
  file: string;
  flat: Record<string, unknown>;
  skipped: string[];
}

interface Props {
  schema: JsonSchema;
  schemaVersion: number;
  hints: { specs: number; values: Record<string, string[]>; kinds: Record<string, HintKind> };
  examples: Example[];
}

export default function TrainFromScratch({ schema, schemaVersion, hints, examples }: Props) {
  const [mode, setMode] = useState<SurfaceMode>('simple');
  const [promotedNote, setPromotedNote] = useState<string>('');

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const qMode = params.get('mode');
    const draft = readFactoryDraft();
    const initial: SurfaceMode = qMode === 'advanced' || qMode === 'simple' ? qMode : draft.scratchMode;
    setMode(initial);
    setPromotedNote(draft.promotedCorpusNote || '');
  }, []);

  const chooseMode = (next: SurfaceMode) => {
    setMode(next);
    writeFactoryDraft({ scratchMode: next });
    try {
      const url = new URL(window.location.href);
      url.searchParams.set('mode', next);
      window.history.replaceState({}, '', url.toString());
    } catch {
      /* ignore */
    }
  };

  return (
    <div>
      <div
        style={{
          maxWidth: mode === 'simple' ? 1040 : 1440,
          width: '100%',
          boxSizing: 'border-box',
          margin: '0 auto',
          padding: '18px 24px 0',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
        }}
      >
        <div>
          <span
            style={{
              fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
              fontSize: 11,
              letterSpacing: '0.22em',
              textTransform: 'uppercase',
              color: '#c9a24a',
              display: 'block',
            }}
          >
            Train From Scratch · 3-Stage Pretraining
          </span>
          {promotedNote && (
            <span style={{ fontSize: 12, color: '#8fb573' }}>
              Carried over from Factory draft: {promotedNote}
            </span>
          )}
        </div>

        <div
          role="group"
          aria-label="Train from scratch mode"
          style={{
            display: 'inline-flex',
            border: '1px solid rgba(201, 162, 74, 0.35)',
            background: 'color-mix(in srgb, var(--bg, #090d11) 85%, transparent)',
          }}
        >
          <button
            type="button"
            aria-pressed={mode === 'simple'}
            onClick={() => chooseMode('simple')}
            style={{
              padding: '7px 16px',
              border: 0,
              cursor: 'pointer',
              fontSize: 11.5,
              letterSpacing: '0.1em',
              textTransform: 'uppercase',
              background: mode === 'simple' ? '#c9a24a' : 'transparent',
              color: mode === 'simple' ? '#090d11' : 'var(--muted, #90a4ad)',
              fontWeight: mode === 'simple' ? 600 : 500,
            }}
          >
            Simple
          </button>
          <button
            type="button"
            aria-pressed={mode === 'advanced'}
            onClick={() => chooseMode('advanced')}
            style={{
              padding: '7px 16px',
              border: 0,
              borderLeft: '1px solid rgba(201, 162, 74, 0.25)',
              cursor: 'pointer',
              fontSize: 11.5,
              letterSpacing: '0.1em',
              textTransform: 'uppercase',
              background: mode === 'advanced' ? '#c9a24a' : 'transparent',
              color: mode === 'advanced' ? '#090d11' : 'var(--muted, #90a4ad)',
              fontWeight: mode === 'advanced' ? 600 : 500,
            }}
          >
            Advanced
          </button>
        </div>
      </div>

      <ScreenFirst
        goals={['hull', 'data-mix', 'tokeniser', 'lr-sweep']}
        decides="which architecture, data mix, tokeniser or learning rate to commit to"
        maxWidth={mode === 'simple' ? 1040 : 1440}
      />

      <Suspense fallback={<p style={{ padding: 24, color: 'var(--muted)', margin: 0 }}>Loading trainer…</p>}>
        {mode === 'simple' ? (
          <SimpleScratchBench onSwitchToAdvanced={() => chooseMode('advanced')} />
        ) : (
          <Factory schema={schema} schemaVersion={schemaVersion} hints={hints} examples={examples} scratchOnly />
        )}
      </Suspense>
    </div>
  );
}
