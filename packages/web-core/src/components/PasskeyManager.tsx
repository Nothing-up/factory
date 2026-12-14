// Reusable Passkey management card (used on /login and /settings/account).

import { useEffect, useState } from 'react';
import { deletePasskey, listPasskeys, registerPasskey, type PasskeyInfo } from '../lib/login';
import { passkeySupported } from '../lib/passkey';

function formatDate(iso: string | null): string {
  if (!iso) return 'never';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
}

export default function PasskeyManager() {
  const [passkeys, setPasskeys] = useState<PasskeyInfo[] | null>(null);
  const [label, setLabel] = useState('');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const supported = passkeySupported();

  useEffect(() => {
    let live = true;
    listPasskeys()
      .then((list) => live && setPasskeys(list))
      .catch((x) => live && setErr(String((x as Error)?.message ?? x)));
    return () => { live = false; };
  }, []);

  const add = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr('');
    try {
      const created = await registerPasskey(label.trim());
      setPasskeys((prev) => [created, ...(prev ?? [])]);
      setLabel('');
    } catch (x) {
      const msg = String((x as Error)?.message ?? x);
      if (!msg.includes('NotAllowedError')) setErr(msg);
    } finally {
      setBusy(false);
    }
  };

  const remove = async (id: string) => {
    setErr('');
    try {
      await deletePasskey(id);
      setPasskeys((prev) => (prev ?? []).filter((p) => p.id !== id));
    } catch (x) {
      setErr(String((x as Error)?.message ?? x));
    }
  };

  return (
    <section
      aria-label="Passkeys"
      style={{
        display: 'grid', gap: 10, padding: 16,
        background: 'var(--panel)', border: '1px solid var(--line)', borderRadius: 8,
      }}
    >
      <b>Passkeys</b>
      <span style={{ color: 'var(--muted)', fontSize: 'var(--fs-sm)' }}>
        Sign in with Touch ID, Face ID, Windows Hello, or a security key — no passwords required.
      </span>

      {passkeys && passkeys.length > 0 ? (
        <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'grid', gap: 8 }}>
          {passkeys.map((pk) => (
            <li
              key={pk.id}
              style={{
                display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10,
                padding: '8px 10px', border: '1px solid var(--line)', borderRadius: 6, background: 'var(--bg)',
              }}
            >
              <div style={{ display: 'grid', gap: 2, minWidth: 0 }}>
                <span style={{ fontWeight: 'var(--fw-semi)' }}>{pk.label || 'Passkey'}</span>
                <span style={{ color: 'var(--muted)', fontSize: 'var(--fs-sm)' }}>
                  Added {formatDate(pk.created_at)} · Last used {formatDate(pk.last_used_at)}
                  {pk.backup_state ? ' · Synced' : ''}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void remove(pk.id)}
                style={{
                  background: 'none', color: 'var(--bad)', border: '1px solid var(--line)',
                  borderRadius: 6, padding: '4px 8px', font: 'inherit', fontSize: 'var(--fs-sm)', cursor: 'pointer',
                }}
              >
                Remove
              </button>
            </li>
          ))}
        </ul>
      ) : passkeys ? (
        <span style={{ color: 'var(--muted)', fontSize: 'var(--fs-sm)' }}>No passkeys registered yet.</span>
      ) : null}

      {supported ? (
        <form onSubmit={add} style={{ display: 'flex', gap: 8 }}>
          <input
            type="text"
            placeholder="Label (e.g. MacBook Pro)"
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            maxLength={80}
            style={{
              flex: 1, minWidth: 0, background: 'var(--bg)', color: 'inherit',
              border: '1px solid var(--line)', borderRadius: 6, padding: '7px 9px', font: 'inherit',
            }}
          />
          <button
            type="submit"
            disabled={busy}
            style={{
              background: 'var(--accent)', color: 'var(--card-ink)', border: 0, borderRadius: 6,
              padding: '7px 12px', font: 'inherit', fontWeight: 'var(--fw-semi)', cursor: 'pointer', whiteSpace: 'nowrap',
            }}
          >
            {busy ? 'Adding…' : 'Add passkey'}
          </button>
        </form>
      ) : (
        <span style={{ color: 'var(--muted)', fontSize: 'var(--fs-sm)' }}>
          Passkeys are not supported in this browser.
        </span>
      )}

      {err ? <span role="alert" style={{ color: 'var(--bad)', fontSize: 'var(--fs-sm)' }}>{err}</span> : null}
    </section>
  );
}
