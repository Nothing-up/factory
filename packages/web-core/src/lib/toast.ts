// Shared notification toaster for all Nothing Up apps (site, factory desktop, liberty-machine).
// Rendered by SharedOverlays (components/ui/overlays.tsx) with ToastProgress + pauseOnHover/pauseOnWindowBlur
// (@ui-sdk/react 0.1.0-beta.26). Callable from any React island or plain module.
import { createToaster } from '@ui-sdk/react/toast';

export const toaster = createToaster({ duration: 4000 });
export const notify = toaster;
