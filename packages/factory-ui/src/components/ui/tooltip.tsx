// The site's tooltip (ui-sdk beta.24, 10 December): a hint on a button or link that shows on hover AND on keyboard
// focus, which a `title` never did, and reads the same to a screen reader and the console's model (it names an icon-only
// control, and describes one that has a name). One delay for the whole site, set here, as ui-sdk's docs suggest (there
// is no provider). Wrap the control itself: `<Tip label="…"><button …/></Tip>`; it renders no element of its own, so
// the control keeps its place, classes and handlers. An empty label renders the control alone.
//
// Not for a disabled button: a disabled control gets no hover or focus, so its tip would never show; keep `title` there,
// or use aria-disabled (ui-sdk's tooltip docs, "Disabled Buttons").
import * as React from 'react';
import { Tooltip, TooltipContent, TooltipTrigger } from '@ui-sdk/react/tooltip';

export const TIP_DELAY = 300;

type Side = 'top' | 'bottom' | 'left' | 'right' | 'inline-start' | 'inline-end';

export function Tip({ label, children, side = 'top', type }: {
  label: React.ReactNode;
  children: React.ReactElement;
  side?: Side;
  type?: 'label' | 'description';
}) {
  if (label == null || label === false || label === '') return children;
  return (
    <Tooltip delay={TIP_DELAY} type={type}>
      <TooltipTrigger render={children} />
      <TooltipContent className="uitip" side={side} sideOffset={6} collisionPadding={8}>
        {label}
      </TooltipContent>
    </Tooltip>
  );
}
