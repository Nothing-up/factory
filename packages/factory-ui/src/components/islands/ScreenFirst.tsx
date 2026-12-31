// Screen first (18 December 2026): the Factory's experiments, folded into the run they decide. Train from scratch
// offers the four pre-training screens (hull, data mix, tokeniser, learning rate) and Fine-tune the post-training
// bake-off, in a panel above the form. The screen mounts only when the panel is opened, so a page that never opens
// it never polls the job queue. #screen or ?screen in the address opens it (the old /factory/experiments
// addresses redirect to ?screen=1, since a redirect's # is not dependable).
import { lazy, Suspense, useEffect, useState } from 'react';
import type { GoalId } from '../../lib/experimentsModel';

const ExperimentsStudio = lazy(() => import('./ExperimentsStudio'));

interface Props {
  goals: readonly GoalId[];
  /** What the screens decide, in a few words, e.g. "which hull, data mix, tokeniser or learning rate". */
  decides: string;
  /** Width to match the host page's form. */
  maxWidth?: number;
}

export default function ScreenFirst({ goals, decides, maxWidth = 1040 }: Props) {
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (window.location.hash === '#screen' || new URLSearchParams(window.location.search).has('screen')) setOpen(true);
  }, []);

  const toggle = () => {
    const next = !open;
    setOpen(next);
    try {
      const url = new URL(window.location.href);
      url.searchParams.delete('screen');
      url.hash = next ? 'screen' : '';
      window.history.replaceState({}, '', url.toString());
    } catch {
      /* ignore */
    }
  };

  return (
    <section
      id="screen"
      aria-label="Pilot trial"
      style={{ maxWidth, width: '100%', boxSizing: 'border-box', margin: '0 auto', padding: '14px 24px 0' }}
    >
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
          padding: '12px 16px',
          border: '1px solid rgba(201, 162, 74, 0.28)',
          background: 'color-mix(in srgb, var(--bg, #090d11) 60%, transparent)',
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 3, minWidth: 0, flex: '1 1 320px' }}>
          <span
            style={{
              fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
              fontSize: 11,
              letterSpacing: '0.22em',
              textTransform: 'uppercase',
              color: '#c9a24a',
            }}
          >
            Pilot trial · optional
          </span>
          <span style={{ fontSize: 13.5, color: '#d9ccb2', lineHeight: 1.45 }}>
            Not sure {decides.replace(/\bhull\b/g, 'architecture')}? Test 2 to 4 options on the same data and seed
            under a hard spend cap ($4–$25), then send the winner straight into the form below.
          </span>
        </div>
        <button
          type="button"
          aria-expanded={open}
          aria-controls="screen-panel"
          onClick={toggle}
          style={{
            padding: '7px 16px',
            cursor: 'pointer',
            fontSize: 11.5,
            letterSpacing: '0.1em',
            textTransform: 'uppercase',
            border: '1px solid #c9a24a',
            background: open ? 'transparent' : '#c9a24a',
            color: open ? '#c9a24a' : '#090d11',
            fontWeight: 600,
            whiteSpace: 'nowrap',
          }}
        >
          {open ? 'Close trial' : 'Run a cheap trial first →'}
        </button>
      </div>
      {open && (
        <div id="screen-panel" style={{ borderLeft: '1px solid rgba(201, 162, 74, 0.28)', borderRight: '1px solid rgba(201, 162, 74, 0.28)', borderBottom: '1px solid rgba(201, 162, 74, 0.28)' }}>
          <Suspense fallback={<p style={{ padding: 16, color: 'var(--muted)', margin: 0 }}>Loading trial options…</p>}>
            <ExperimentsStudio goals={goals} embedded />
          </Suspense>
        </div>
      )}
    </section>
  );
}
