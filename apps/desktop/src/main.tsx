import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import FactoryShell from '@nothingup/factory-ui/components/FactoryShell';
import { SharedOverlays } from '@nothingup/web-core/components/ui/overlays';
import '@nothingup/factory-ui/styles.css';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <FactoryShell initialTab="local" title="Nothing Up · Factory Desktop" />
    <SharedOverlays />
  </StrictMode>,
);
