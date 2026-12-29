import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import FactoryShell from '@nothingup/factory-ui/components/FactoryShell';
import { SharedOverlays } from '@nothingup/web-core/components/ui/overlays';
import '@nothingup/web-core/tokens-base.css';
import '@nothingup/factory-ui/desktop.css';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <FactoryShell initialTab="local" title="Nothing Up · Factory Desktop" />
    <SharedOverlays />
  </StrictMode>,
);
