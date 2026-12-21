import type { ReactNode } from 'react';

export interface SailConfirmModalProps {
  variant?: 'blueprint' | 'inline';
  ariaLabel?: string;
  title?: ReactNode;
  description: ReactNode;
  busy?: boolean;
  confirmLabel: string;
  busyLabel?: string;
  cancelLabel?: string;
  onConfirm: () => void;
  onCancel: () => void;
}

/**
 * Shared launch / sail confirmation dialog used by BlueprintSidebar (Factory.tsx)
 * and ExperimentsStudio.tsx while preserving each studio's exact DOM classes & ARIA.
 */
export function SailConfirmModal({
  variant = 'blueprint',
  ariaLabel = 'Confirm voyage launch',
  title,
  description,
  busy = false,
  confirmLabel,
  busyLabel = 'Queueing…',
  cancelLabel = 'Cancel',
  onConfirm,
  onCancel,
}: SailConfirmModalProps) {
  if (variant === 'inline') {
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 12.5, color: '#fff8ec' }}>{description}</span>
        <button type="button" className="bench-sail" disabled={busy} onClick={onConfirm}>
          {busy ? busyLabel : confirmLabel}
        </button>
        <button type="button" className="bench-tool" onClick={onCancel}>
          {cancelLabel}
        </button>
      </div>
    );
  }

  return (
    <div className="ff-screen-confirm" role="alertdialog" aria-label={ariaLabel}>
      <div className="ff-screen-confirm-body">
        {title ? <strong>{title}</strong> : null}
        <p>{description}</p>
      </div>
      <div className="ff-screen-confirm-actions">
        <button
          type="button"
          className="ff-btn ff-btn-launch"
          disabled={busy}
          onClick={onConfirm}
        >
          {busy ? busyLabel : confirmLabel}
        </button>
        <button
          type="button"
          className="ff-btn quiet"
          disabled={busy}
          onClick={onCancel}
        >
          {cancelLabel}
        </button>
      </div>
    </div>
  );
}
