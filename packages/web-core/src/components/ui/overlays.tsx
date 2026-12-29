"use client"

// Shared top-layer overlays mounted once per app (site, liberty-machine, factory desktop):
//   1. The site-wide confirm AlertDialog (lib/ask.ts -> ask.controller), so await ask(...) / confirmDialog(...) works everywhere.
//   2. The shared ToastRegion (lib/toast.ts -> toaster) with beta.25 ToastProgress and beta.26 pauseOnHover/pauseOnWindowBlur.
import {
  AlertDialog,
  AlertDialogBackdrop,
  AlertDialogClose,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogTitle,
} from '@ui-sdk/react/alert-dialog';
import {
  Toast,
  ToastAction,
  ToastClose,
  ToastDescription,
  ToastProgress,
  ToastRegion,
  ToastTitle,
} from '@ui-sdk/react/toast';
import { buttonVariants } from './button-variants';
import { ALERT_DIALOG_CONTENT, DIALOG_OVERLAY } from './classes';
import { ask, type Ask } from '../../lib/ask';
import { toaster } from '../../lib/toast';
import { btnCls } from '../../lib/ui';
import { cn } from '../../lib/utils';

export function SharedOverlays({
  toastSide = 'bottom',
  toastAlign = 'end',
  maxVisible = 4,
}: {
  toastSide?: 'top' | 'bottom';
  toastAlign?: 'start' | 'center' | 'end';
  maxVisible?: number;
} = {}) {
  return (
    <>
      <AlertDialog controller={ask.controller}>
        <AlertDialogBackdrop className={cn(DIALOG_OVERLAY, 'uialert-backdrop')} />
        <AlertDialogContent<Ask> className={cn(ALERT_DIALOG_CONTENT, 'uialert-content max-w-[min(32rem,calc(100%-2rem))] p-5 text-foreground')}>
          {(state) => (
            <>
              <div className="uialert-body flex flex-col gap-2">
                <AlertDialogTitle className="uialert-title text-lg font-semibold">{state.payload?.title ?? 'Are you sure?'}</AlertDialogTitle>
                {state.payload?.body ? <AlertDialogDescription className="uialert-desc text-sm text-muted-foreground">{state.payload.body}</AlertDialogDescription> : null}
              </div>
              <div className="uialert-acts flex justify-end gap-2">
                <AlertDialogClose className={cn(btnCls('outline'), 'uialert-btn')}>{state.payload?.cancel ?? 'Cancel'}</AlertDialogClose>
                <AlertDialogClose value="confirm" data-agent-confirm={state.payload?.confirm ?? state.payload?.title}
                  className={cn(buttonVariants({ variant: 'default', size: 'xs' }), 'uialert-btn uialert-btn-primary text-sm')}>
                  {state.payload?.ok ?? 'Continue'}
                </AlertDialogClose>
              </div>
            </>
          )}
        </AlertDialogContent>
      </AlertDialog>

      <ToastRegion
        toaster={toaster}
        side={toastSide}
        align={toastAlign}
        maxVisible={maxVisible}
        pauseOnHover
        pauseOnWindowBlur
        className="uitoast-region"
      >
        {(item) => (
          <Toast className="uitoast">
            <div className="uitoast-body">
              <ToastTitle className="uitoast-title" />
              {item.description ? <ToastDescription className="uitoast-desc" /> : null}
            </div>
            <div className="uitoast-acts">
              {item.action ? <ToastAction className="uitoast-action" /> : null}
              {item.dismissible !== false ? (
                <ToastClose className="uitoast-close" aria-label="Dismiss notification">×</ToastClose>
              ) : null}
            </div>
            <ToastProgress className="uitoast-progress" />
          </Toast>
        )}
      </ToastRegion>
    </>
  );
}
