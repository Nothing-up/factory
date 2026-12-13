import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { FactoryShell } from '@nothingup/factory-ui';
import '@nothingup/factory-ui/styles.css';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <FactoryShell initialTab="scratch" title="Nothing Up · Factory Desktop" />
  </StrictMode>,
);
