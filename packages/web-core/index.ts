// @nothingup/web-core — shared UI primitives, auth/API client, and error boundary across site, factory-ui, and liberty-machine.

export { IslandErrorBoundary, withErrorBoundary } from './src/components/IslandErrorBoundary';
export {
  PasskeySignInButton,
  formatPasskeyError,
  authMutedStyle,
  authInputStyle,
  authPrimaryBtnStyle,
  authSecondaryBtnStyle,
  authLinkBtnStyle,
} from './src/components/AuthPrimitives';
export { buttonVariants } from './src/components/ui/button-variants';
export { badgeVariants } from './src/components/ui/badge-variants';
export { toggleVariants } from './src/components/ui/toggle-variants';
export * from './src/components/ui/tabs-variants';
export * from './src/components/ui/classes';
export * from './src/components/ui/select';
export * from './src/components/ui/tooltip';
export * from './src/components/ui/modal';
export * from './src/components/ui/overlays';

export { api, ApiError, multipartPost, desktopBridge, desktopAuthHeaders, publicUrl, type DesktopBridge } from './src/lib/api';
export { useApi, useRoute, sectionProps } from './src/lib/useApi';
export * from './src/lib/login';
export * from './src/lib/passkey';
export * from './src/lib/format';
export * from './src/lib/tokens';
export * from './src/lib/ask';
export * from './src/lib/toast';
export * from './src/lib/utils';
export * from './src/lib/snapshot';
