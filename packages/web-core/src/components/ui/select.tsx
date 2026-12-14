// A drop-in for the native <select>, on ui-sdk's Select (beta.24, 10 December). Callers keep their <option> and
// <optgroup> children, `value` and `onChange={(e) => … e.target.value}`; the list opens in the top layer in the site's
// wood (a sheet from the bottom on a small touch screen, as a phone's own picker would), keyboard and typeahead work
// as on a native select, and the console's model (lib/consoleAgent.ts) can read and
// set it by name, which it can't with a native one. The trigger takes the id, so a <label htmlFor> still names it.
import * as React from 'react';
import {
  Select as SelectRoot,
  SelectContent,
  SelectGroup,
  SelectGroupLabel,
  SelectItem,
  SelectList,
  SelectScrollDownArrow,
  SelectScrollUpArrow,
  SelectTrigger,
  SelectValue,
} from '@ui-sdk/react/select';
import { cn } from '../../lib/utils';

type Option = { value: string; label: string; disabled?: boolean };
type Group = { type: 'group'; label: string; items: Option[] };
type Entry = Option | Group;

/** The change a native select's onChange hands over, as far as callers here read it. */
export type SelectChange = { target: { value: string }; currentTarget: { value: string } };

type TriggerAttrs = Omit<React.ButtonHTMLAttributes<HTMLButtonElement>, 'value' | 'defaultValue' | 'onChange' | 'children' | 'type'>;

export type SelectProps = TriggerAttrs & {
  value?: string | number | null;
  defaultValue?: string | number | null;
  onChange?: (e: SelectChange) => void;
  children?: React.ReactNode;
  id?: string;
  className?: string;
  title?: string;
  disabled?: boolean;
  required?: boolean;
  name?: string;
  style?: React.CSSProperties;
  placeholder?: string;
  [data: `data-${string}`]: unknown;
};

/** The text of an option's children, as a native select would show it. */
function textOf(node: React.ReactNode): string {
  if (node == null || typeof node === 'boolean') return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(textOf).join('');
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) return textOf(node.props.children);
  return '';
}

type OptionProps = { value?: string | number; children?: React.ReactNode; disabled?: boolean; hidden?: boolean; label?: string };

/** Walks <option> and <optgroup> children, through fragments and arrays, into ui-sdk's ListData. */
export function readOptions(children: React.ReactNode): Entry[] {
  const out: Entry[] = [];
  React.Children.forEach(children, (child) => {
    if (!React.isValidElement(child)) return;
    if (child.type === React.Fragment) {
      out.push(...readOptions((child.props as { children?: React.ReactNode }).children));
    } else if (child.type === 'option') {
      const p = child.props as OptionProps;
      if (p.hidden) return;
      const label = p.label ?? textOf(p.children);
      out.push({ value: p.value != null ? String(p.value) : label, label, ...(p.disabled ? { disabled: true } : {}) });
    } else if (child.type === 'optgroup') {
      const p = child.props as { label?: string; children?: React.ReactNode };
      const items = readOptions(p.children).filter((e): e is Option => !('type' in e));
      out.push({ type: 'group', label: p.label ?? '', items });
    }
  });
  return out;
}

function Item({ o }: { o: Option }) {
  return <SelectItem value={o.value} disabled={o.disabled} className="uiselectitem">{o.label}</SelectItem>;
}

export function Select({
  value, defaultValue, onChange, children, id, className, title, disabled, required, name, style, placeholder, ...rest
}: SelectProps) {
  const entries = React.useMemo(() => readOptions(children), [children]);
  const str = (v: string | number | null | undefined) => (v == null ? v : String(v)) as string | null | undefined;
  const report = React.useCallback(
    (v: string | null) => { if (v != null) onChange?.({ target: { value: v }, currentTarget: { value: v } }); },
    [onChange],
  );
  return (
    <SelectRoot<string>
      items={entries}
      {...(value !== undefined ? { value: str(value) ?? null } : {})}
      {...(defaultValue !== undefined ? { defaultValue: str(defaultValue) ?? null } : {})}
      onValueChange={(v) => report(v as string | null)}
      disabled={disabled}
      required={required}
      name={name}
      placeholder={placeholder}
      presentation="auto"
    >
      <SelectTrigger id={id} className={cn('uiselect', className)} title={title} style={style} {...rest}>
        <SelectValue />
        <span className="uiselectcaret" aria-hidden="true">▾</span>
      </SelectTrigger>
      <SelectContent className="uiselectlist">
        <SelectScrollUpArrow className="uiselectarrow" aria-hidden="true">▴</SelectScrollUpArrow>
        <SelectList className="uiselectscroll">
          {entries.map((e, i) =>
            'type' in e ? (
              <SelectGroup key={`g${i}`}>
                <SelectGroupLabel className="uiselectgroup">{e.label}</SelectGroupLabel>
                {e.items.map((o) => <Item key={o.value} o={o} />)}
              </SelectGroup>
            ) : (
              <Item key={e.value} o={e} />
            ),
          )}
        </SelectList>
        <SelectScrollDownArrow className="uiselectarrow" aria-hidden="true">▾</SelectScrollDownArrow>
      </SelectContent>
    </SelectRoot>
  );
}
