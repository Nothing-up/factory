import { useCallback, useEffect, useState } from 'react';
import { factoryApi } from '../../lib/factoryApi';
import { computeRunIdClient } from '../../lib/factoryMath';
import type { PreflightResult } from './FactoryPrimitives';

/**
 * Computes the deterministic client-side SHA-1 run_id for a ship spec.
 * Shared across Factory.tsx and SimpleScratchBench.tsx.
 */
export function useClientRunId(spec: Record<string, unknown>): string {
  const [clientRunId, setClientRunId] = useState<string>('');
  useEffect(() => {
    let cancelled = false;
    void computeRunIdClient(spec).then((id) => {
      if (!cancelled) setClientRunId(id);
    });
    return () => {
      cancelled = true;
    };
  }, [spec]);
  return clientRunId;
}

/**
 * Debounced `/api/factory/inspect` preflight for a ship spec.
 */
export function useSpecPreflight(
  spec: Record<string, unknown>,
  delayMs = 260,
): { preflight: PreflightResult | null; setPreflight: (p: PreflightResult | null) => void } {
  const [preflight, setPreflight] = useState<PreflightResult | null>(null);

  const runPreflight = useCallback(async (payload: Record<string, unknown>) => {
    try {
      const data = await factoryApi.inspectSpec<PreflightResult>(payload);
      setPreflight(data);
    } catch {
      setPreflight(null);
    }
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void runPreflight(spec);
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [spec, delayMs, runPreflight]);

  return { preflight, setPreflight };
}

/**
 * Debounced `/api/factory/compose` preflight used by SimpleScratchBench.tsx.
 */
export function useComposeDraft<T extends { valid?: boolean }>(
  payload: Record<string, unknown>,
  delayMs = 200,
): { compose: T | null; composing: boolean; failed: boolean } {
  const [compose, setCompose] = useState<T | null>(null);
  const [composing, setComposing] = useState(false);
  // true once the server refused or could not answer the latest draft, so the page can say so instead of "ready"
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let alive = true;
    const timer = window.setTimeout(() => {
      setComposing(true);
      factoryApi
        .composeSpec<T>(payload)
        .then((data) => {
          if (alive && data && data.valid !== false) {
            setCompose(data);
            setFailed(false);
          } else if (alive) {
            setCompose(null);
            setFailed(true);
          }
        })
        .catch(() => {
          if (alive) {
            setCompose(null);
            setFailed(true);
          }
        })
        .finally(() => {
          if (alive) setComposing(false);
        });
    }, delayMs);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [payload, delayMs]);

  return { compose, composing, failed };
}

/**
 * Combined spec draft hook returning both deterministic client run_id and debounced preflight.
 */
export function useSpecDraft(spec: Record<string, unknown>, delayMs = 260) {
  const clientRunId = useClientRunId(spec);
  const { preflight, setPreflight } = useSpecPreflight(spec, delayMs);
  return { clientRunId, preflight, setPreflight };
}
