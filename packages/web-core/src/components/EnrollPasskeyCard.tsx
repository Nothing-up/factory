// Shared passkey enrollment card for `?enroll=<token>` flows across site and liberty-machine.
import { useState, type FormEvent } from 'react';
import { enrollPasskey } from '../lib/login';
import { passkeySupported } from '../lib/passkey';

export interface EnrollPasskeyCardProps {
  token: string;
  onDone: () => void;
  title?: string;
  description?: string;
  className?: string;
}

export function EnrollPasskeyCard({
  token,
  onDone,
  title = 'Add a passkey on this device',
  description = 'Register a passkey to sign in with Touch ID, Face ID, Windows Hello, or a security key.',
  className = 'bay pad',
}: EnrollPasskeyCardProps) {
  const [label, setLabel] = useState('');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const supported = passkeySupported();

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr('');
    try {
      await enrollPasskey(token, label.trim());
      if (typeof window !== 'undefined') {
        const u = new URL(location.href);
        u.searchParams.delete('enroll');
        window.history.replaceState({}, '', u.pathname + u.search + u.hash);
      }
      onDone();
    } catch (x) {
      const msg = String((x as Error)?.message ?? x);
      if (!msg.includes('NotAllowedError')) setErr(msg);
    } finally {
      setBusy(false);
    }
  };

  return (
    <form
      onSubmit={submit}
      aria-label="Set up passkey"
      className={className}
      style={{
        maxWidth: 400, margin: '48px auto', display: 'grid', gap: 12, fontSize: 'var(--fs-base)',
      }}
    >
      <b style={{ fontSize: 'var(--fs-lg)' }}>{title}</b>
      <span style={{ color: 'var(--muted)' }}>{description}</span>
      {supported ? (
        <>
          <label style={{ display: 'grid', gap: 4 }}>
            <span style={{ color: 'var(--muted)', fontSize: 'var(--fs-sm)' }}>Device label (optional)</span>
            <input
              type="text"
              placeholder="e.g. MacBook Pro"
              value={label}
              onChange={(e) => setLabel(e.target.value)}
              maxLength={80}
              style={{
                width: '100%', background: 'var(--bg)', color: 'inherit',
                border: '1px solid var(--line)', borderRadius: 6, padding: '8px 10px', font: 'inherit',
              }}
            />
          </label>
          <button
            type="submit"
            disabled={busy}
            style={{
              background: 'var(--accent)', color: 'var(--card-ink)', border: 0, borderRadius: 6,
              padding: '9px 12px', font: 'inherit', fontWeight: 'var(--fw-semi)', cursor: 'pointer',
            }}
          >
            {busy ? 'Waiting for passkey…' : 'Register passkey'}
          </button>
        </>
      ) : (
        <span style={{ color: 'var(--muted)' }}>Passkeys are not supported in this browser.</span>
      )}
      {err ? <span role="alert" style={{ color: 'var(--bad)', fontSize: 'var(--fs-sm)' }}>{err}</span> : null}
    </form>
  );
}

export default EnrollPasskeyCard;
