// A spec, read as the Factory lays it out (20 November): `path → value` for the two levels a run document has,
// a top-level setting (`name`, `seed`) and a section's (`model.layers`). The fleet's specs are two-level YAML (a
// section, then its settings), so this reads that much YAML and no more: a top-level `key: value`, a section's
// `  key: value`, and a list of scalars under either. Anything deeper is skipped. Pure: no DOM, no Node.

export type HintKind = 'string' | 'number' | 'integer' | 'boolean' | 'array';

const scalar = (raw: string): unknown => {
  const s = raw.replace(/\s+#.*$/, '').trim();
  if (s === '') return undefined;
  if (s === 'true' || s === 'false') return s === 'true';
  if (s === 'null' || s === '~') return null;
  if (/^-?\d+$/.test(s)) return Number(s);
  if (/^-?(\d+\.\d*|\.\d+|\d+)(e-?\d+)?$/i.test(s)) return Number(s);
  if (/^'.*'$/.test(s)) return s.slice(1, -1).replace(/''/g, "'");
  if (/^".*"$/.test(s)) return s.slice(1, -1);
  if (/^[[{]/.test(s)) return undefined; // flow collections: skipped
  return s;
};

export const kindOf = (v: unknown): HintKind | null => {
  if (Array.isArray(v)) return 'array';
  if (typeof v === 'boolean') return 'boolean';
  if (typeof v === 'number') return Number.isInteger(v) ? 'integer' : 'number';
  if (typeof v === 'string') return 'string';
  return null;
};

/** A YAML spec as `path → value`. A list of mappings (`stages`, `departures`) is deeper than two levels: it is
 *  left out and its path put in `skipped`, so a reader can say what it did not open. */
export function flattenYaml(text: string, skipped: string[] = []): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  let section: string | null = null;
  let list: string | null = null;
  // a quoted scalar or a plain one that runs onto the following lines, still being read
  // (cast: it is set inside the helpers below, which the compiler's narrowing does not follow)
  let open = null as { path: string; quote: string; buf: string } | null;
  const closes = (s: string, q: string): boolean => {
    if (!q) return false;
    const body = s.replace(/\s+#.*$/, '').trimEnd();
    if (!body.endsWith(q)) return false;
    if (q === "'") { const run = /'+$/.exec(body)![0].length; return run % 2 === 1; } // '' is an escaped quote
    return !body.endsWith('\\' + q);
  };
  const finish = (): void => {
    if (!open) return;
    const v = scalar(open.quote ? open.buf + (open.buf.endsWith(open.quote) ? '' : open.quote) : open.buf);
    if (v !== undefined) out[open.path] = v;
    open = null;
  };
  const begin = (path: string, raw: string): boolean => {
    const r = raw.trim();
    const q = r[0] === "'" || r[0] === '"' ? r[0] : '';
    if (q && (r.length === 1 || !closes(r.slice(1), q))) { open = { path, quote: q, buf: r }; return true; }
    return false;
  };
  for (const line of text.split('\n')) {
    if (open) {
      const indented = /^\s+\S/.test(line) || line.trim() === '';
      if (open.quote || indented) {
        if (line.trim() === '') { open.buf += '\n'; continue; }
        if (!open.quote && !/^\s{3,}/.test(line) && /^\s*([A-Za-z_][\w-]*:|-\s)/.test(line)) finish();
        else {
          open.buf += (open.buf.endsWith('\n') ? '' : ' ') + line.trim();
          if (open.quote && closes(line, open.quote)) finish();
          continue;
        }
      } else finish();
    }
    if (!line.trim() || line.trimStart().startsWith('#')) continue;
    const top = /^([A-Za-z_][\w-]*):\s*(.*)$/.exec(line);
    if (top) {
      const [, key, raw] = top;
      if (begin(key, raw)) { section = null; list = null; continue; }
      const v = scalar(raw);
      section = v === undefined ? key : null;
      list = v === undefined ? key : null;
      if (v !== undefined) out[key] = v;
      continue;
    }
    const nested = /^ {2}([A-Za-z_][\w-]*):\s*(.*)$/.exec(line);
    if (nested && section) {
      const path = `${section}.${nested[1]}`;
      list = null;
      if (begin(path, nested[2])) continue;
      const v = scalar(nested[2]);
      if (v === undefined) list = path;
      else out[path] = v;
      continue;
    }
    const item = /^\s*-\s+(.*)$/.exec(line);
    if (item && list) {
      if (/^[A-Za-z_][\w-]*:(\s|$)/.test(item[1])) {
        // a list of mappings: deeper than this reader goes
        delete out[list];
        if (!skipped.includes(list)) skipped.push(list);
        if (section === list) section = null;
        list = null;
        continue;
      }
      const v = scalar(item[1]);
      if (v === undefined || typeof v === 'object') continue;
      const have = out[list];
      out[list] = Array.isArray(have) ? [...have, v] : [v];
    }
  }
  finish();
  return out;
}

/** A JSON spec as `path → value` preserving nested objects & arrays (`optim.decision_loss`, `model.deltanet`, `phases`, `rl`, `execution`) losslessly. */
export function flattenJson(doc: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(doc)) {
    if (v && typeof v === 'object' && !Array.isArray(v)) {
      for (const [k2, v2] of Object.entries(v as Record<string, unknown>)) {
        out[`${k}.${k2}`] = v2;
      }
    } else {
      out[k] = v;
    }
  }
  return out;
}

// ---- Arbitrary-depth lossless RunSpec YAML serializer & parser (zero `any`, zero external deps) ----

const NEEDS_QUOTE_KEY = /[^A-Za-z0-9_.-]/;
const NEEDS_QUOTE_STR = /(^$|^\s|\s$|[:#[\]{}&*!|>'"%@`,?]|^(true|false|null|~|-?\d+(\.\d+)?(e-?\d+)?)$)/i;

const formatKey = (k: string): string => (NEEDS_QUOTE_KEY.test(k) ? JSON.stringify(k) : k);

const formatScalar = (v: unknown): string => {
  if (v === null || v === undefined) return 'null';
  if (typeof v === 'boolean' || typeof v === 'number') return String(v);
  const s = String(v);
  return NEEDS_QUOTE_STR.test(s) ? JSON.stringify(s) : s;
};

const isPrimitive = (v: unknown): boolean =>
  v === null || typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean';

function emitNode(value: unknown, indent: number): string[] {
  const pad = ' '.repeat(indent);
  if (Array.isArray(value)) {
    if (value.length === 0) return [`${pad}[]`];
    const lines: string[] = [];
    for (const item of value) {
      if (isPrimitive(item)) {
        lines.push(`${pad}- ${formatScalar(item)}`);
      } else if (item && typeof item === 'object' && !Array.isArray(item)) {
        const entries = Object.entries(item as Record<string, unknown>).filter(([, v]) => v !== undefined);
        if (entries.length === 0) {
          lines.push(`${pad}- {}`);
          continue;
        }
        const [firstK, firstV] = entries[0];
        if (isPrimitive(firstV)) {
          lines.push(`${pad}- ${formatKey(firstK)}: ${formatScalar(firstV)}`);
        } else {
          lines.push(`${pad}- ${formatKey(firstK)}:`);
          lines.push(...emitNode(firstV, indent + 4));
        }
        for (const [rk, rv] of entries.slice(1)) {
          if (isPrimitive(rv)) {
            lines.push(`${pad}  ${formatKey(rk)}: ${formatScalar(rv)}`);
          } else if (Array.isArray(rv) && rv.length === 0) {
            lines.push(`${pad}  ${formatKey(rk)}: []`);
          } else {
            lines.push(`${pad}  ${formatKey(rk)}:`);
            lines.push(...emitNode(rv, indent + 4));
          }
        }
      } else {
        lines.push(`${pad}- ${JSON.stringify(item)}`);
      }
    }
    return lines;
  }
  if (value && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>).filter(([, v]) => v !== undefined);
    if (entries.length === 0) return [`${pad}{}`];
    const lines: string[] = [];
    for (const [k, v] of entries) {
      if (isPrimitive(v)) {
        lines.push(`${pad}${formatKey(k)}: ${formatScalar(v)}`);
      } else if (Array.isArray(v) && v.length === 0) {
        lines.push(`${pad}${formatKey(k)}: []`);
      } else if (v && typeof v === 'object' && !Array.isArray(v) && Object.keys(v as Record<string, unknown>).length === 0) {
        lines.push(`${pad}${formatKey(k)}: {}`);
      } else {
        lines.push(`${pad}${formatKey(k)}:`);
        lines.push(...emitNode(v, indent + 2));
      }
    }
    return lines;
  }
  return [`${pad}${formatScalar(value)}`];
}

/** Serialize an arbitrary-depth `RunSpec` document to clean block YAML. */
export function serializeSpecYaml(doc: Record<string, unknown>): string {
  return emitNode(doc, 0).join('\n') + '\n';
}

interface YamlLine {
  indent: number;
  text: string;
}

const stripInlineComment = (raw: string): string => {
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < raw.length; i += 1) {
    const c = raw[i];
    if (c === "'" && !inDouble) inSingle = !inSingle;
    else if (c === '"' && !inSingle && raw[i - 1] !== '\\') inDouble = !inDouble;
    else if (c === '#' && !inSingle && !inDouble && (i === 0 || /\s/.test(raw[i - 1]))) {
      return raw.slice(0, i).trimEnd();
    }
  }
  return raw.trimEnd();
};

const parseInlineValue = (raw: string): unknown => {
  const s = stripInlineComment(raw).trim();
  if (s === '') return undefined;
  if (s === 'true') return true;
  if (s === 'false') return false;
  if (s === 'null' || s === '~') return null;
  if (/^-?\d+$/.test(s)) return Number(s);
  if (/^-?(\d+\.\d*|\.\d+|\d+)(e[+-]?\d+)?$/i.test(s)) return Number(s);
  if (s.startsWith('"') && s.endsWith('"')) {
    try {
      return JSON.parse(s) as unknown;
    } catch {
      return s.slice(1, -1);
    }
  }
  if (s.startsWith("'") && s.endsWith("'")) {
    return s.slice(1, -1).replace(/''/g, "'");
  }
  if ((s.startsWith('[') && s.endsWith(']')) || (s.startsWith('{') && s.endsWith('}'))) {
    try {
      return JSON.parse(s) as unknown;
    } catch {
      if (s.startsWith('[') && s.endsWith(']')) {
        const inner = s.slice(1, -1).trim();
        if (!inner) return [];
        return inner.split(',').map((part) => parseInlineValue(part.trim()));
      }
    }
  }
  return s;
};

const splitKeyVal = (text: string): [string, string] | null => {
  if (text.startsWith('"')) {
    const endQuote = text.indexOf('":', 1);
    if (endQuote > 0) {
      const k = JSON.parse(text.slice(0, endQuote + 1)) as string;
      return [k, text.slice(endQuote + 2).trim()];
    }
  }
  const m = /^([^:#\s][^:]*?):\s*(.*)$/.exec(text);
  if (!m) return null;
  const key = m[1].trim().replace(/^'(.*)'$/, '$1');
  return [key, m[2]];
};

function parseBlock(lines: YamlLine[], startIdx: number, minIndent: number): [unknown, number] {
  if (startIdx >= lines.length || lines[startIdx].indent < minIndent) {
    return [{}, startIdx];
  }
  const baseIndent = lines[startIdx].indent;
  if (lines[startIdx].text.startsWith('- ') || lines[startIdx].text === '-') {
    const arr: unknown[] = [];
    let idx = startIdx;
    while (idx < lines.length && lines[idx].indent === baseIndent && (lines[idx].text.startsWith('- ') || lines[idx].text === '-')) {
      const rest = lines[idx].text.slice(1).trim();
      idx += 1;
      if (rest === '') {
        const [child, nextIdx] = parseBlock(lines, idx, baseIndent + 1);
        arr.push(child);
        idx = nextIdx;
        continue;
      }
      const kv = splitKeyVal(rest);
      if (kv) {
        const [k, rawV] = kv;
        const itemObj: Record<string, unknown> = {};
        if (rawV === '') {
          const [nestedVal, nextIdx] = parseBlock(lines, idx, baseIndent + 3);
          itemObj[k] = nestedVal;
          idx = nextIdx;
        } else {
          itemObj[k] = parseInlineValue(rawV);
        }
        if (idx < lines.length && lines[idx].indent > baseIndent) {
          const [moreProps, nextIdx] = parseBlock(lines, idx, baseIndent + 1);
          if (moreProps && typeof moreProps === 'object' && !Array.isArray(moreProps)) {
            Object.assign(itemObj, moreProps as Record<string, unknown>);
          }
          idx = nextIdx;
        }
        arr.push(itemObj);
      } else {
        arr.push(parseInlineValue(rest));
      }
    }
    return [arr, idx];
  }

  const obj: Record<string, unknown> = {};
  let idx = startIdx;
  while (idx < lines.length && lines[idx].indent === baseIndent) {
    const line = lines[idx];
    if (line.text.startsWith('- ') || line.text === '-') break;
    const kv = splitKeyVal(line.text);
    idx += 1;
    if (!kv) continue;
    const [k, rawV] = kv;
    if (rawV === '') {
      if (idx < lines.length && lines[idx].indent > baseIndent) {
        const [child, nextIdx] = parseBlock(lines, idx, baseIndent + 1);
        obj[k] = child;
        idx = nextIdx;
      } else {
        obj[k] = {};
      }
    } else {
      obj[k] = parseInlineValue(rawV);
    }
  }
  return [obj, idx];
}

/** Parse an arbitrary-depth `RunSpec` YAML document losslessly into a nested JS object. */
export function parseSpecYaml(text: string): Record<string, unknown> {
  const prepared: YamlLine[] = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const cleaned = stripInlineComment(rawLine);
    if (!cleaned.trim() || cleaned.trim() === '---') continue;
    const indent = cleaned.length - cleaned.trimStart().length;
    prepared.push({ indent, text: cleaned.trim() });
  }
  if (prepared.length === 0) return {};
  const [parsed] = parseBlock(prepared, 0, 0);
  return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : {};
}
