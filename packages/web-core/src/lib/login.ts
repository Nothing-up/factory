// Unified authentication, workspace, and API key client for Nothing Up.
//
// Both builders/founders and data centre partners sign in through one session (HttpOnly cookie backed by
// /api/login):
//   - Email + 6-digit verification code (universal backbone, safe from corporate link scanners, handles recovery & org invites)
//   - Passkeys (WebAuthn, fast 1-click sign-in and optional post-email enrollment)
//   - No passwords, no Microsoft/Google/GitHub OAuth dependencies.
//
// Every island shares one cached GET /api/login on `window` and updates live via LOGIN_EVENT / WORKSPACE_EVENT.

import { useEffect, useMemo, useState } from 'react';
import { api } from './api';
import { createPasskeyCredential, getPasskeyCredential } from './passkey';

export type OrgRole = 'admin' | 'ops' | 'viewer';
export type OrgKind = 'datacentre' | 'startup' | 'university' | 'operator';

export interface OrgMembership {
  id: string;
  slug: string;
  name: string;
  kind: OrgKind;
  role: OrgRole;
  provider_id?: string | null;
}

export interface LoginStatus {
  logged_in: boolean;
  username: string | null;
  configured: boolean;
  has_passkey: boolean;
  role?: string | null;
  role_label?: string | null;
  monthly_credit_usd: number;
  passkey?: PasskeyInfo | null;
}

/** The server's shape from OpenAPI plus optional unified email/org fields supported by the auth contract. */
export type LoginState = LoginStatus & {
  email?: string | null;
  orgs?: OrgMembership[];
  active_org_id?: string | null;
  needs_passkey_prompt?: boolean;
};

export interface PasskeyInfo {
  id: string;
  label: string;
  created_at: string | null;
  last_used_at: string | null;
  backup_eligible: boolean;
  backup_state: boolean;
  transports: string[];
}

export interface EmailCodeRequestResult {
  sent: boolean;
  expires_in?: number;
  is_new?: boolean;
  invite?: {
    org_name: string;
    org_id?: string;
    role: OrgRole;
  } | null;
}

export interface InvitePreview {
  valid: boolean;
  email?: string | null;
  org_name: string;
  org_id?: string;
  role: OrgRole;
}

export interface ApiKeyInfo {
  id: string;
  label: string;
  prefix: string;
  scope: 'inference' | 'training' | 'full';
  created_at: string | null;
  last_used_at: string | null;
}

export interface BillingProfile {
  country: string;
  tax_id: string;
}

export interface PartnerNode {
  id: string;
  name: string;
  facility: string;
  gpu_model: string;
  gpus_total: number;
  gpus_active: number;
  status: 'online' | 'draining' | 'offline';
  pue?: number | null;
  active_job?: string | null;
  scheduler?: 'ssh' | 'slurm';
  integration_mode?: string | null;
  partition?: string | null;
  gpus_idle?: number | null;
  heartbeat_fresh?: boolean | null;
}

export interface PartnerOverview {
  org: OrgMembership;
  utilisation_pct: number;
  gpus_total: number;
  gpus_active: number;
  gpu_hours_month: number;
  training_jobs_active: number;
  inference_jobs_active: number;
  verified_tokens: number;
  credits_earned: number;
  credits_balance: number;
  nodes: PartnerNode[];
  updated_at?: string | null;
}

export interface OrgMemberInfo {
  id: string;
  email: string;
  username?: string | null;
  role: OrgRole;
  status: 'active' | 'invited';
  created_at?: string | null;
}

export const LOGIN_EVENT = 'thorp:login';
export const LOGOUT_EVENT = 'thorp:logged-out';
export const WORKSPACE_EVENT = 'thorp:workspace';

const WORKSPACE_STORAGE_KEY = 'nothingup.workspace.org';
const BILLING_STORAGE_KEY = 'nothingup.billing.profile';

const LOGGED_OUT_STATE: LoginState = {
  logged_in: false,
  username: null,
  email: null,
  configured: true,
  has_passkey: false,
  monthly_credit_usd: 0,
  orgs: [],
  active_org_id: null,
};

// One copy of this module per island, so the page's login state lives on `window`: every island shares the
// same cache and one GET /api/login rather than each asking for itself.
type LoginBridge = { known?: LoginState; asking?: Promise<LoginState> };
const loginBridge = (): LoginBridge => {
  if (typeof window === 'undefined') return {};
  const w = window as unknown as { __thorpLogin?: LoginBridge };
  return (w.__thorpLogin ??= {});
};

const normaliseOrgs = (raw: unknown): OrgMembership[] => {
  if (!Array.isArray(raw)) return [];
  return raw.filter((item): item is OrgMembership => Boolean(item && typeof item === 'object' && 'id' in item && 'name' in item));
};

const parseLoginState = (j: Record<string, unknown>, fallback?: Partial<LoginState>): LoginState => ({
  logged_in: Boolean(j.logged_in ?? fallback?.logged_in ?? true),
  username: (j.username as string | null | undefined) ?? fallback?.username ?? null,
  email: (j.email as string | null | undefined) ?? fallback?.email ?? null,
  configured: Boolean(j.configured ?? fallback?.configured ?? true),
  has_passkey: Boolean(j.has_passkey ?? fallback?.has_passkey ?? false),
  role: (j.role as string | null | undefined) ?? fallback?.role ?? null,
  role_label: (j.role_label as string | null | undefined) ?? fallback?.role_label ?? null,
  monthly_credit_usd: Number(j.monthly_credit_usd ?? fallback?.monthly_credit_usd ?? 0),
  orgs: normaliseOrgs(j.orgs ?? fallback?.orgs),
  active_org_id: (j.active_org_id as string | null | undefined) ?? fallback?.active_org_id ?? null,
  needs_passkey_prompt: Boolean(j.needs_passkey_prompt ?? fallback?.needs_passkey_prompt ?? false),
});

export const announceLogin = (s: LoginState): LoginState => {
  loginBridge().known = s;
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent<LoginState>(LOGIN_EVENT, { detail: s }));
  }
  return s;
};

const REQUEST_TIMEOUT_MS = 45_000;

async function postJson(url: string, body: Record<string, unknown>, failLabel: string): Promise<Record<string, unknown>> {
  let res: Response;
  try {
    res = await fetch(url, {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: typeof AbortSignal !== 'undefined' && 'timeout' in AbortSignal ? AbortSignal.timeout(REQUEST_TIMEOUT_MS) : undefined,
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
    throw new Error(String(data.error || data.detail || `${failLabel} (${res.status})`));
  }
  return data;
}

async function getJson<T>(url: string, failLabel: string): Promise<T> {
  const res = await fetch(url, { credentials: 'same-origin', cache: 'no-store' });
  const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
  if (!res.ok) {
    throw new Error(String(data.error || data.detail || `${failLabel} (${res.status})`));
  }
  return data as T;
}

/** Who is logged in, asked once a page and shared by every island. A server that cannot answer is "logged out". */
export function fetchLogin(): Promise<LoginState> {
  const bridge = loginBridge();
  if (bridge.known) return Promise.resolve(bridge.known);
  if (!bridge.asking) {
    bridge.asking = fetch('/api/login', { credentials: 'same-origin', cache: 'no-store' })
      .then(async (r) => {
        if (!r.ok) return LOGGED_OUT_STATE;
        const j = (await r.json().catch(() => ({}))) as Record<string, unknown>;
        return parseLoginState(j, { logged_in: false });
      })
      .catch(() => LOGGED_OUT_STATE)
      .then((s: LoginState) => announceLogin(s))
      .finally(() => { bridge.asking = undefined; });
  }
  return bridge.asking;
}

/** Safe same-origin redirect path helper (rejects `//`, `/\`, and non-leading-slash targets). */
export function safeNextPath(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!/^\/(?![/\\])/.test(trimmed)) return null;
  return trimmed;
}

/** Compute the default post-login destination based on explicit `?next=` or active org membership. */
export function defaultLandingPath(login: LoginState | null, next?: string | null): string {
  const safe = safeNextPath(next);
  if (safe && safe !== '/login') return safe;
  const orgs = login?.orgs ?? [];
  const dcOrgs = orgs.filter((o) => o.kind === 'datacentre');
  const saved = getActiveWorkspaceId();
  if (saved && dcOrgs.some((o) => o.id === saved)) return '/partner';
  if (dcOrgs.length > 0 && login?.role === 'partner') return '/partner';
  if (dcOrgs.length > 0 && orgs.length === dcOrgs.length) return '/partner';
  return '/factory';
}

export function isDataCentrePartner(login: LoginState | null): boolean {
  if (!login?.logged_in) return false;
  return Boolean(
    login.role === 'partner' ||
    login.role === 'provider' ||
    (login.orgs ?? []).some((o) => o.kind === 'datacentre'),
  );
}

/** Request a 6-digit email verification code (creates account on verify if new, or accepts an org invite). */
export async function requestEmailCode(
  email: string,
  opts?: { inviteToken?: string },
): Promise<EmailCodeRequestResult> {
  const payload: Record<string, unknown> = { email: email.trim().toLowerCase() };
  if (opts?.inviteToken) payload.invite_token = opts.inviteToken;
  const data = await postJson('/api/login/email/request', payload, 'could not send verification code');
  return {
    sent: Boolean(data.sent ?? true),
    expires_in: typeof data.expires_in === 'number' ? data.expires_in : 600,
    is_new: Boolean(data.is_new),
    invite: (data.invite as EmailCodeRequestResult['invite']) ?? null,
  };
}

/** Verify a 6-digit email code and establish the unified HttpOnly session cookie. */
export async function verifyEmailCode(
  email: string,
  code: string,
  opts?: { username?: string; inviteToken?: string },
): Promise<LoginState> {
  const payload: Record<string, unknown> = {
    email: email.trim().toLowerCase(),
    code: code.replace(/\s+/g, '').trim(),
  };
  if (opts?.username?.trim()) payload.username = opts.username.trim().toLowerCase();
  if (opts?.inviteToken) payload.invite_token = opts.inviteToken;
  const j = await postJson('/api/login/email/verify', payload, 'verification code is invalid or expired');
  return announceLogin(
    parseLoginState(j, {
      logged_in: true,
      email: email.trim().toLowerCase(),
      username: opts?.username?.trim() || email.trim().split('@')[0] || null,
      configured: true,
    }),
  );
}

/** Inspect an invite token (used for invite-led Data Centre Partner onboarding). */
export async function lookupInvite(token: string): Promise<InvitePreview> {
  return getJson<InvitePreview>(
    `/api/login/invite?token=${encodeURIComponent(token)}`,
    'invite link is invalid or expired',
  );
}

export async function logInWithPasskey(): Promise<LoginState> {
  const opts = await postJson('/api/login/passkey/options', {}, 'could not start passkey sign-in');
  const credential = await getPasskeyCredential(opts as Parameters<typeof getPasskeyCredential>[0]);
  const j = await postJson('/api/login/passkey/verify', { credential }, 'passkey sign-in failed');
  return announceLogin(parseLoginState(j, { logged_in: true, configured: true, has_passkey: true }));
}

export async function setupFirstPasskey(label = '', username = 'justin'): Promise<LoginState> {
  const got = await postJson('/api/login/passkey/setup/options', { username }, 'could not start passkey setup');
  const credential = await createPasskeyCredential(got.options as Parameters<typeof createPasskeyCredential>[0]);
  const j = await postJson(
    '/api/login/passkey/setup/verify',
    { username: (got.username as string | undefined) ?? username, credential, label },
    'passkey setup failed',
  );
  return announceLogin(
    parseLoginState(j, {
      logged_in: true,
      username: (got.username as string | null) ?? username,
      configured: true,
      has_passkey: true,
    }),
  );
}

export async function signUpWithPasskey(username: string, label = ''): Promise<LoginState> {
  const got = await postJson('/api/login/passkey/signup/options', { username }, 'could not start passkey registration');
  const credential = await createPasskeyCredential(got.options as Parameters<typeof createPasskeyCredential>[0]);
  const j = await postJson(
    '/api/login/passkey/signup/verify',
    { username: (got.username as string | undefined) ?? username, credential, label },
    'passkey registration failed',
  );
  return announceLogin(
    parseLoginState(j, {
      logged_in: true,
      username: (got.username as string | null) ?? username,
      configured: true,
      has_passkey: true,
      role: 'builder',
      role_label: 'Builder',
    }),
  );
}

export async function enrollPasskey(token: string, label = ''): Promise<LoginState> {
  const got = await postJson('/api/login/passkey/enroll/options', { token }, 'enrollment link is invalid or expired');
  const credential = await createPasskeyCredential(got.options as Parameters<typeof createPasskeyCredential>[0]);
  const j = await postJson('/api/login/passkey/enroll/verify', { token, credential, label }, 'passkey setup failed');
  return announceLogin(
    parseLoginState(j, {
      logged_in: true,
      username: (got.username as string | null) ?? null,
      configured: true,
      has_passkey: true,
    }),
  );
}

export async function listPasskeys(): Promise<PasskeyInfo[]> {
  const j = await getJson<{ passkeys?: PasskeyInfo[] }>('/api/login/passkeys', 'could not load passkeys');
  return Array.isArray(j.passkeys) ? j.passkeys : [];
}

export async function registerPasskey(label = ''): Promise<PasskeyInfo> {
  const opts = await postJson('/api/login/passkey/register/options', {}, 'could not start passkey setup');
  const credential = await createPasskeyCredential(opts as Parameters<typeof createPasskeyCredential>[0]);
  const j = await postJson('/api/login/passkey/register/verify', { credential, label }, 'passkey setup failed');
  const prev = loginBridge().known;
  if (prev) announceLogin({ ...prev, has_passkey: true, needs_passkey_prompt: false });
  return j.passkey as PasskeyInfo;
}

export async function deletePasskey(id: string): Promise<void> {
  await postJson('/api/login/passkey/delete', { id }, 'could not remove passkey');
}

export async function logOut(): Promise<LoginState> {
  await api.post('/api/logout', {}, { credentials: 'same-origin', allowEmpty: true }).catch(() => {});
  const prev = loginBridge().known;
  const next = announceLogin({
    ...LOGGED_OUT_STATE,
    has_passkey: prev?.has_passkey ?? false,
  });
  setActiveWorkspaceId(null);
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent(LOGOUT_EVENT, { detail: { username: prev?.username ?? null } }));
  }
  return next;
}

// ---- Scoped, revocable API keys (for inference endpoints, SDK, and `thorp login`) ----

export async function listApiKeys(): Promise<ApiKeyInfo[]> {
  const j = await getJson<{ keys?: ApiKeyInfo[] }>('/api/settings/api-keys', 'could not load API keys');
  return Array.isArray(j.keys) ? j.keys : [];
}

export async function createApiKey(
  label: string,
  scope: ApiKeyInfo['scope'] = 'full',
): Promise<{ key: string; info: ApiKeyInfo }> {
  const j = await postJson('/api/settings/api-keys', { label: label.trim(), scope }, 'could not create API key');
  return {
    key: String(j.key || ''),
    info: (j.info ?? j.api_key) as ApiKeyInfo,
  };
}

export async function revokeApiKey(id: string): Promise<void> {
  await postJson('/api/settings/api-keys/revoke', { id }, 'could not revoke API key');
}

// ---- Deferred Billing & Tax details (country + optional ABN/VAT, asked only when buying credits) ----

export function readLocalBillingProfile(): BillingProfile {
  if (typeof window === 'undefined') return { country: 'AU', tax_id: '' };
  try {
    const raw = localStorage.getItem(BILLING_STORAGE_KEY);
    if (!raw) return { country: 'AU', tax_id: '' };
    const parsed = JSON.parse(raw) as Partial<BillingProfile>;
    return { country: parsed.country || 'AU', tax_id: parsed.tax_id || '' };
  } catch {
    return { country: 'AU', tax_id: '' };
  }
}

export async function fetchBillingProfile(): Promise<BillingProfile> {
  try {
    const data = await getJson<Partial<BillingProfile>>('/api/settings/billing-profile', 'could not load billing profile');
    const profile: BillingProfile = {
      country: data.country || 'AU',
      tax_id: data.tax_id || '',
    };
    try { localStorage.setItem(BILLING_STORAGE_KEY, JSON.stringify(profile)); } catch { /* blocked */ }
    return profile;
  } catch {
    return readLocalBillingProfile();
  }
}

export async function saveBillingProfile(profile: BillingProfile): Promise<BillingProfile> {
  const clean: BillingProfile = {
    country: profile.country || 'AU',
    tax_id: profile.tax_id.trim(),
  };
  try { localStorage.setItem(BILLING_STORAGE_KEY, JSON.stringify(clean)); } catch { /* blocked */ }
  try {
    await postJson('/api/settings/billing-profile', { ...clean }, 'could not save billing profile');
  } catch {
    // Keep saved in browser if backend endpoint is not deployed yet
  }
  return clean;
}

// ---- Data Centre Partner Portal APIs ----

export async function fetchPartnerOverview(orgId?: string): Promise<PartnerOverview> {
  const qs = orgId ? `?org_id=${encodeURIComponent(orgId)}` : '';
  return getJson<PartnerOverview>(`/api/partner/overview${qs}`, 'could not load partner utilisation');
}

export async function listOrgMembers(orgId: string): Promise<OrgMemberInfo[]> {
  const j = await getJson<{ members?: OrgMemberInfo[] }>(
    `/api/partner/orgs/${encodeURIComponent(orgId)}/members`,
    'could not load organisation members',
  );
  return Array.isArray(j.members) ? j.members : [];
}

export async function inviteOrgMember(orgId: string, email: string, role: OrgRole): Promise<OrgMemberInfo> {
  const j = await postJson(
    `/api/partner/orgs/${encodeURIComponent(orgId)}/invites`,
    { email: email.trim().toLowerCase(), role },
    'could not send invite',
  );
  return (j.member ?? j.invite) as OrgMemberInfo;
}

export async function updateOrgMemberRole(orgId: string, memberId: string, role: OrgRole): Promise<void> {
  await postJson(
    `/api/partner/orgs/${encodeURIComponent(orgId)}/members/role`,
    { member_id: memberId, role },
    'could not update member role',
  );
}

export async function revokeOrgMember(orgId: string, memberId: string): Promise<void> {
  await postJson(
    `/api/partner/orgs/${encodeURIComponent(orgId)}/members/remove`,
    { member_id: memberId },
    'could not remove member',
  );
}

// ---- Active Workspace (Personal Builder vs Data Centre Org) ----

export function getActiveWorkspaceId(): string | null {
  if (typeof window === 'undefined') return null;
  try {
    return localStorage.getItem(WORKSPACE_STORAGE_KEY) || null;
  } catch {
    return null;
  }
}

export function setActiveWorkspaceId(orgId: string | null): void {
  if (typeof window === 'undefined') return;
  try {
    if (orgId) localStorage.setItem(WORKSPACE_STORAGE_KEY, orgId);
    else localStorage.removeItem(WORKSPACE_STORAGE_KEY);
  } catch { /* blocked */ }
  window.dispatchEvent(new CustomEvent<string | null>(WORKSPACE_EVENT, { detail: orgId }));
}

export function useActiveWorkspace(login: LoginState | null): {
  orgs: OrgMembership[];
  activeOrg: OrgMembership | null;
  isPartner: boolean;
  setWorkspace: (orgId: string | null) => void;
} {
  const [selectedId, setSelectedId] = useState<string | null>(() => getActiveWorkspaceId());

  useEffect(() => {
    const onChange = (e: Event) => setSelectedId((e as CustomEvent<string | null>).detail ?? null);
    window.addEventListener(WORKSPACE_EVENT, onChange);
    return () => window.removeEventListener(WORKSPACE_EVENT, onChange);
  }, []);

  const orgs = useMemo(() => login?.orgs ?? [], [login?.orgs]);
  const activeOrg = useMemo(() => {
    if (!orgs.length) return null;
    if (selectedId) {
      const found = orgs.find((o) => o.id === selectedId);
      if (found) return found;
    }
    if (login?.active_org_id) {
      const fromServer = orgs.find((o) => o.id === login.active_org_id);
      if (fromServer) return fromServer;
    }
    return null;
  }, [orgs, selectedId, login?.active_org_id]);

  return {
    orgs,
    activeOrg,
    isPartner: isDataCentrePartner(login),
    setWorkspace: (orgId: string | null) => {
      setSelectedId(orgId);
      setActiveWorkspaceId(orgId);
    },
  };
}

/** The login state, null until the server has answered (render nothing private until then). */
export function useLogin(): LoginState | null {
  const [s, setS] = useState<LoginState | null>(typeof window === 'undefined' ? null : loginBridge().known ?? null);
  useEffect(() => {
    let live = true;
    fetchLogin().then((v) => { if (live) setS(loginBridge().known ?? v); });
    const on = (e: Event) => setS((e as CustomEvent<LoginState>).detail);
    window.addEventListener(LOGIN_EVENT, on);
    return () => { live = false; window.removeEventListener(LOGIN_EVENT, on); };
  }, []);
  return s;
}
