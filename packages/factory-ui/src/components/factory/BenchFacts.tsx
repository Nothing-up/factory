import { useEffect, useRef, useState, type ReactNode } from 'react';

/** The one-line summary beside a bench's action button. It slides sideways where it does not fit (a phone, mostly), and
 *  only then takes a tab stop, so the arrow keys can reach what is out of view; where everything shows, Tab passes it by. */
export function BenchFacts({ label, children }: { label: string; children: ReactNode }) {
  const row = useRef<HTMLDivElement>(null);
  const [slides, setSlides] = useState(false);

  useEffect(() => {
    const el = row.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const measure = (): void => setSlides(el.scrollWidth > el.clientWidth + 1);
    // the row changes width with the window, and its facts with the choices made above
    const seen = new ResizeObserver(measure);
    seen.observe(el);
    for (const fact of el.children) seen.observe(fact);
    measure();
    return () => seen.disconnect();
  }, [children]);

  return (
    <div ref={row} className="bench-facts" role="group" aria-label={label} tabIndex={slides ? 0 : undefined}>
      {children}
    </div>
  );
}
