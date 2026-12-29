// Navigation context for `@nothingup/factory-ui`.
// On `nothingup-site`, the default implementation performs standard browser navigation (`window.location.href`).
// Inside Tauri Desktop (`FactoryShell`), a provider intercepts root-relative web routes (`/login`, `/factory/*`,
// `/settings/*`, `/library/*`, etc.) to switch shell tabs or display a local-mode notice instead of blanking
// the single-page WebView.

import { createContext, useContext } from 'react';

export interface FactoryNavigation {
  /** True when mounted inside a standalone shell (e.g. Tauri Desktop) without Astro routes. */
  isStandalone: boolean;
  /** Navigate to an app route (intercepted inside Desktop; falls back to `window.location.href` on web). */
  navigate: (href: string) => void;
}

const DEFAULT_NAV: FactoryNavigation = {
  isStandalone: false,
  navigate(href: string) {
    if (typeof window !== 'undefined') {
      window.location.href = href;
    }
  },
};

export const FactoryNavigationContext = createContext<FactoryNavigation>(DEFAULT_NAV);

export function useFactoryNavigation(): FactoryNavigation {
  return useContext(FactoryNavigationContext);
}

/** Validate untrusted GitHub issue URLs before rendering them as clickable links. */
export function isSafeNothingUpGithubUrl(raw: string | null | undefined): boolean {
  if (!raw) return false;
  try {
    const parsed = new URL(raw);
    return (
      parsed.protocol === 'https:' &&
      parsed.hostname.toLowerCase() === 'github.com' &&
      !parsed.username &&
      !parsed.password &&
      parsed.pathname.toLowerCase().startsWith('/nothing-up/')
    );
  } catch {
    return false;
  }
}
