// One question that must be answered before going on, for the whole site (2 December): ui-sdk's createConfirm,
// drawn by the Overlays island the layout mounts on every page. `await ask({ title, body, ok })` is true only when
// the agreeing button closes it; Cancel, Escape and a press outside are false. Callable from React islands and from
// the string-built views alike, since every island on a page shares this one module.
import { createConfirm } from '@ui-sdk/react/alert-dialog';

export type Ask = {
  title: string;
  body?: string;
  ok?: string;
  cancel?: string;
  /** Said to a person when an agent asks to press the agreeing button (data-agent-confirm). */
  confirm?: string;
};

export const ask = createConfirm<Ask>();
