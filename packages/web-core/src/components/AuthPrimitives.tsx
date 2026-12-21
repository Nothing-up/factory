// Shared carved auth styles and WebAuthn passkey sign-in button reused across
// nothingup-site and nothingup-liberty-machine login flows.

import { useState, type CSSProperties } from 'react';
import { logInWithPasskey, type LoginState } from '../lib/login';

export const authMutedStyle: CSSProperties = { color: 'var(--muted)' };

export const authInputStyle: CSSProperties = {
  width: '100%',
  background: 'var(--bg)',
  color: 'inherit',
  border: '1px solid var(--line)',
  borderRadius: 6,
  padding: '8px 10px',
  font: 'inherit',
};

export const authPrimaryBtnStyle: CSSProperties = {
  background: 'var(--accent)',
  color: 'var(--card-ink)',
  border: 0,
  borderRadius: 6,
  padding: '9px 14px',
  font: 'inherit',
  fontWeight: 'var(--fw-semi)',
  cursor: 'pointer',
};

export const authSecondaryBtnStyle: CSSProperties = {
  background: 'none',
  color: 'inherit',
  border: '1px solid var(--line)',
  borderRadius: 6,
  padding: '8px 12px',
  font: 'inherit',
  cursor: 'pointer',
};

export const authLinkBtnStyle: CSSProperties = {
  background: 'none',
  border: 0,
  padding: 0,
  color: 'var(--accent)',
  font: 'inherit',
  fontSize: 'var(--fs-sm)',
  cursor: 'pointer',
  textDecoration: 'underline',
};

/** Normalize WebAuthn errors into clear, consistent user-facing copy. */
export function formatPasskeyError(
  err: unknown,
  notAllowedMessage = 'No matching passkey was found on this device, or the prompt was cancelled.',
): string {
  const msg = String((err as Error)?.message ?? err);
  return msg.includes('NotAllowedError') ? notAllowedMessage : msg;
}

export interface PasskeySignInButtonProps {
  label?: string;
  busyLabel?: string;
  variant?: 'primary' | 'secondary';
  disabled?: boolean;
  notAllowedMessage?: string;
  style?: CSSProperties;
  onStart?: () => void;
  onSignedIn?: (state: LoginState) => void;
  onError?: (message: string) => void;
  onBusyChange?: (busy: boolean) => void;
}

export function PasskeySignInButton({
  label = 'Sign in with passkey',
  busyLabel = 'Waiting for passkey…',
  variant = 'secondary',
  disabled = false,
  notAllowedMessage,
  style,
  onStart,
  onSignedIn,
  onError,
  onBusyChange,
}: PasskeySignInButtonProps) {
  const [localBusy, setLocalBusy] = useState(false);

  const handleClick = async () => {
    setLocalBusy(true);
    onBusyChange?.(true);
    onStart?.();
    try {
      const state = await logInWithPasskey();
      onSignedIn?.(state);
    } catch (err) {
      onError?.(formatPasskeyError(err, notAllowedMessage));
    } finally {
      setLocalBusy(false);
      onBusyChange?.(false);
    }
  };

  const baseStyle = variant === 'primary' ? authPrimaryBtnStyle : authSecondaryBtnStyle;
  const busy = localBusy;

  return (
    <button
      type="button"
      disabled={disabled || busy}
      onClick={() => void handleClick()}
      style={style ? { ...baseStyle, ...style } : baseStyle}
    >
      {busy ? busyLabel : label}
    </button>
  );
}
