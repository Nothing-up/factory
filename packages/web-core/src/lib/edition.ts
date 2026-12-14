/**
 * Runtime edition flags shared by `api.ts` and `useApi.ts`.
 * Apps can override `import.meta.env.PUBLIC_EDITION` at build time.
 */
export const PUBLIC_EDITION: boolean =
  typeof import.meta !== 'undefined' &&
  typeof (import.meta as unknown as { env?: Record<string, string> }).env !== 'undefined'
    ? (import.meta as unknown as { env: Record<string, string> }).env.PUBLIC_EDITION === '1'
    : false;

export const DEPLOYMENT_MODE: 'internet' | 'local' = PUBLIC_EDITION ? 'internet' : 'local';
export const isInternet = (): boolean => DEPLOYMENT_MODE === 'internet';
export const isLocal = (): boolean => DEPLOYMENT_MODE === 'local';
