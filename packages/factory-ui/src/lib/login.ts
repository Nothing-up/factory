// The dashboard's login (13 November, Justin: "this page http://localhost:4321/ends-of-invention should not show
// expeditions and liberty machine unless i'm logged in. Happy using a username and password for now").
//
// The server holds it (backend/thorp/dash/auth.py): a username and password set with `thorp login set`, and an
// HttpOnly cookie the page never reads. This module only asks the server who is logged in (GET /api/login) and logs in
// or out (POST /api/login, /api/logout); every island that cares listens for LOGIN_EVENT, so logging in on one card
// shows the hidden ones without a reload.

import { useEffect, useState } from 'react';
import { api, desktopAuthHeaders, publicUrl } from './api';
import { createPasskeyCredential, getPasskeyCredential } from './passkey';

import type { components } from '../types/api.gen';

/** The server's shape, generated from the OpenAPI schema (backend/thorp/dash/schemas.py): the type is
 *  not hand-written, so a field the backend adds or renames is caught by `tsc --noEmit`. */
export type LoginState = components['schemas']['LoginStatus'];
export type PasskeyInfo = components['schemas']['PasskeyInfo'];

export const LOGIN_EVENT = 'thorp:login';

// One copy of this module per island, so the page's login state lives on `window`: every island shares the
// same cache and one GET /api/login rather than each asking for itself (four on a page with four consumers).
type LoginBridge = { known?: LoginState; asking?: Promise<LoginState> };
const loginBridge = (): LoginBridge => {
  if (typeof window === 'undefined') return {};
  const w = window as unknown as { __thorpLogin?: LoginBridge };
  return (w.__thorpLogin ??= {});
};

const announce = (s: LoginState): LoginState => {
  loginBridge().known = s;
  window.dispatchEvent(new CustomEvent<LoginState>(LOGIN_EVENT, { detail: s }));
  return s;
};

const PASSKEY_TIMEOUT_MS = 45_000;

async function postJson(url: string, body: Record<string, unknown>, failLabel: string): Promise<Record<string, unknown>> {
  let res: Response;
  try {
    res = await fetch(url, {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: typeof AbortSignal !== 'undefined' && 'timeout' in AbortSignal ? AbortSignal.timeout(PASSKEY_TIMEOUT_MS) : undefined,
    });
  } catch (e) {
    const name = (e as { name?: string })?.name;
    if (name === 'TimeoutError' || name === 'AbortError') {
      throw new Error('The server took too long to respond (it may be waking from sleep). Please try again.');
    }
    throw e;
  }
  const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
  if (!res.ok) {
    throw new Error(String(data.error || `${failLabel} (${res.status})`));
  }
  return data;
}

/** Who is logged in, asked once a page and shared by every island. A server that cannot answer is "logged out". */
export function fetchLogin(): Promise<LoginState> {
  const bridge = loginBridge();
  if (bridge.known) return Promise.resolve(bridge.known);
  if (!bridge.asking) {
    bridge.asking = fetch(publicUrl('/api/login'), {
      credentials: 'same-origin',
      cache: 'no-store',
      headers: desktopAuthHeaders(),
    })
      .then((r) => (r.ok ? r.json() : { logged_in: false, username: null, configured: true, has_passkey: false, monthly_credit_usd: 0 }))
      .catch(() => ({ logged_in: false, username: null, configured: true, has_passkey: false, monthly_credit_usd: 0 }))
      .then((s: LoginState) => announce(s))
      .finally(() => { bridge.asking = undefined; });
  }
  return bridge.asking;
}

export async function logInWithPasskey(): Promise<LoginState> {
  const opts = await postJson('/api/login/passkey/options', {}, 'could not start passkey login');
  const credential = await getPasskeyCredential(opts as Parameters<typeof getPasskeyCredential>[0]);
  const j = await postJson('/api/login/passkey/verify', { credential }, 'passkey login failed');
  return announce({
    logged_in: true,
    username: (j.username as string | null) ?? null,
    configured: true,
    has_passkey: true,
    role: (j.role as string | null) ?? null,
    role_label: (j.role_label as string | null) ?? null,
    monthly_credit_usd: Number(j.monthly_credit_usd ?? 0),
  });
}

export async function setupFirstPasskey(label = '', username = 'justin'): Promise<LoginState> {
  const got = await postJson('/api/login/passkey/setup/options', { username }, 'could not start passkey setup');
  const credential = await createPasskeyCredential(got.options as Parameters<typeof createPasskeyCredential>[0]);
  const j = await postJson(
    '/api/login/passkey/setup/verify',
    { username: (got.username as string | undefined) ?? username, credential, label },
    'passkey setup failed',
  );
  return announce({
    logged_in: true,
    username: (j.username as string | null) ?? (got.username as string | null) ?? username,
    configured: true,
    has_passkey: true,
    role: (j.role as string | null) ?? null,
    role_label: (j.role_label as string | null) ?? null,
    monthly_credit_usd: Number(j.monthly_credit_usd ?? 0),
  });
}

export async function signUpWithPasskey(username: string, label = ''): Promise<LoginState> {
  const got = await postJson('/api/login/passkey/signup/options', { username }, 'could not start passkey registration');
  const credential = await createPasskeyCredential(got.options as Parameters<typeof createPasskeyCredential>[0]);
  const j = await postJson(
    '/api/login/passkey/signup/verify',
    { username: (got.username as string | undefined) ?? username, credential, label },
    'passkey registration failed',
  );
  return announce({
    logged_in: true,
    username: (j.username as string | null) ?? (got.username as string | null) ?? username,
    configured: true,
    has_passkey: true,
    role: (j.role as string | null) ?? 'learner',
    role_label: (j.role_label as string | null) ?? 'Learner',
    monthly_credit_usd: Number(j.monthly_credit_usd ?? 0),
  });
}

export async function enrollPasskey(token: string, label = ''): Promise<LoginState> {
  const got = await postJson('/api/login/passkey/enroll/options', { token }, 'enrollment link is invalid or expired');
  const credential = await createPasskeyCredential(got.options as Parameters<typeof createPasskeyCredential>[0]);
  const j = await postJson('/api/login/passkey/enroll/verify', { token, credential, label }, 'passkey setup failed');
  return announce({
    logged_in: true,
    username: (j.username as string | null) ?? (got.username as string | null) ?? null,
    configured: true,
    has_passkey: true,
    role: (j.role as string | null) ?? null,
    role_label: (j.role_label as string | null) ?? null,
    monthly_credit_usd: Number(j.monthly_credit_usd ?? 0),
  });
}

export async function listPasskeys(): Promise<PasskeyInfo[]> {
  const r = await fetch('/api/login/passkeys', { credentials: 'same-origin', cache: 'no-store' });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `could not load passkeys (${r.status})`);
  return Array.isArray(j.passkeys) ? j.passkeys : [];
}

export async function registerPasskey(label = ''): Promise<PasskeyInfo> {
  const opts = await postJson('/api/login/passkey/register/options', {}, 'could not start passkey setup');
  const credential = await createPasskeyCredential(opts as Parameters<typeof createPasskeyCredential>[0]);
  const j = await postJson('/api/login/passkey/register/verify', { credential, label }, 'passkey setup failed');
  const prev = loginBridge().known;
  if (prev) announce({ ...prev, has_passkey: true });
  return j.passkey as PasskeyInfo;
}

export async function deletePasskey(id: string): Promise<void> {
  await postJson('/api/login/passkey/delete', { id }, 'could not remove passkey');
}

export const LOGOUT_EVENT = 'thorp:logged-out';

export async function logOut(): Promise<LoginState> {
  await api.post('/api/logout', {}, { credentials: 'same-origin', allowEmpty: true }).catch(() => {});  // JSON content type now: the server requires it on every POST (18 November)
  const prev = loginBridge().known;
  const next = announce({ logged_in: false, username: null, configured: true, has_passkey: prev?.has_passkey ?? false, monthly_credit_usd: 0 });
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent(LOGOUT_EVENT, { detail: { username: prev?.username ?? null } }));
  }
  return next;
}

/** The login state, null until the server has answered (render nothing private until then). */
export function useLogin(): LoginState | null {
  const [s, setS] = useState<LoginState | null>(typeof window === 'undefined' ? null : loginBridge().known ?? null);
  useEffect(() => {
    let live = true;
    fetchLogin().then((v) => live && setS(v));
    const on = (e: Event) => setS((e as CustomEvent<LoginState>).detail);
    window.addEventListener(LOGIN_EVENT, on);
    return () => { live = false; window.removeEventListener(LOGIN_EVENT, on); };
  }, []);
  return s;
}
