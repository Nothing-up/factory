// The ⓘ help: a ui-sdk Tooltip a press opens and closes, so it reads on a touch screen too, and Escape or a press
// elsewhere shuts it. It positions itself and flips away from the edge of a narrow screen. Plain text only: a tooltip
// cannot take focus, so a link inside one could not be reached (use a Popover for that).
import type { ReactNode } from 'react';
import { Tooltip, TooltipContent, TooltipTrigger } from '@ui-sdk/react/tooltip';
import { hoverCardCls } from '../../lib/ui';

export default function HelpTip({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Tooltip toggleable delay={250}>
      <TooltipTrigger className="helptip ml-1 align-middle text-blue-400 cursor-help bg-transparent border-0 p-0" aria-label={label}>ⓘ</TooltipTrigger>
      <TooltipContent side="bottom" align="start" sideOffset={6} collisionPadding={12}
        className={`helptipbody z-50 block w-80 max-w-[min(90vw,22rem)] ${hoverCardCls}`}>
        {children}
      </TooltipContent>
    </Tooltip>
  );
}
