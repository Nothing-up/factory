// The run document's shape, read in the browser: dereferences Pydantic v2 `#/$defs/<Model>`
// refs, unwraps nullable `anyOf` unions, surfaces `x-backends` and `x-hashed` metadata, and
// checks every field against `backend/thorp/kernel/schemas/run.schema.json`.
// Pure: no DOM, no React, zero `any`.

export interface JsonSchema {
  $defs?: Record<string, JsonSchema>;
  $ref?: string;
  anyOf?: JsonSchema[];
  type?: string | string[];
  description?: string;
  title?: string;
  default?: unknown;
  required?: string[];
  properties?: Record<string, JsonSchema>;
  additionalProperties?: boolean | JsonSchema;
  enum?: unknown[];
  const?: unknown;
  minimum?: number;
  exclusiveMinimum?: number;
  maximum?: number;
  minLength?: number;
  pattern?: string;
  items?: JsonSchema;
  minItems?: number;
  'x-backends'?: string[];
  'x-hashed'?: boolean;
}

export interface Problem { path: string; message: string }

const isType = (value: unknown, name: string): boolean => {
  if (name === 'object') return typeof value === 'object' && value !== null && !Array.isArray(value);
  if (name === 'array') return Array.isArray(value);
  if (name === 'string') return typeof value === 'string';
  if (name === 'boolean') return typeof value === 'boolean';
  if (name === 'number') return typeof value === 'number' && Number.isFinite(value);
  if (name === 'integer') return typeof value === 'number' && Number.isInteger(value);
  if (name === 'null') return value === null;
  return true;
};

/** Resolve `#/$defs/<Name>` references and unwrap nullable `anyOf` unions while preserving outer metadata. */
export function resolveSchema(rule: JsonSchema, root: JsonSchema, seen: Set<string> = new Set()): JsonSchema {
  let cur: JsonSchema = rule;
  if (cur.$ref && cur.$ref.startsWith('#/$defs/')) {
    const defName = cur.$ref.slice('#/$defs/'.length);
    if (!seen.has(defName) && root.$defs && root.$defs[defName]) {
      const nextSeen = new Set(seen);
      nextSeen.add(defName);
      const target = resolveSchema(root.$defs[defName], root, nextSeen);
      cur = {
        ...target,
        description: cur.description ?? target.description,
        default: cur.default !== undefined ? cur.default : target.default,
        'x-backends': cur['x-backends'] ?? target['x-backends'],
        'x-hashed': cur['x-hashed'] ?? target['x-hashed'],
      };
    }
  }
  if (cur.anyOf && cur.anyOf.length > 0) {
    const nonNull = cur.anyOf.filter((b) => b.type !== 'null');
    if (nonNull.length === 1) {
      const inner = resolveSchema(nonNull[0], root, seen);
      return {
        ...inner,
        description: cur.description ?? inner.description,
        default: cur.default !== undefined ? cur.default : inner.default,
        'x-backends': cur['x-backends'] ?? inner['x-backends'],
        'x-hashed': cur['x-hashed'] ?? inner['x-hashed'],
      };
    }
  }
  return cur;
}

function check(value: unknown, rawRule: JsonSchema, root: JsonSchema, path: string, out: Problem[]): void {
  const rule = resolveSchema(rawRule, root);

  if (rule.anyOf && rule.anyOf.length > 0) {
    // Valid if ANY branch passes without problems
    const branchErrors: Problem[][] = [];
    for (const branch of rule.anyOf) {
      const errs: Problem[] = [];
      check(value, branch, root, path, errs);
      if (errs.length === 0) return;
      branchErrors.push(errs);
    }
    const nonNull = branchErrors.filter((_, idx) => rule.anyOf![idx].type !== 'null');
    const chosen = (nonNull.length > 0 ? nonNull : branchErrors).sort((a, b) => a.length - b.length)[0];
    out.push(...chosen);
    return;
  }

  if (rule.const !== undefined && value !== rule.const) {
    out.push({ path, message: `should be ${String(rule.const)}` });
    return;
  }

  if (rule.type) {
    const types = Array.isArray(rule.type) ? rule.type : [rule.type];
    if (!types.some((t) => isType(value, t))) {
      out.push({ path, message: `should be ${types.join(' or ')}` });
      return;
    }
  }
  if (rule.enum && !rule.enum.some((x) => x === value)) {
    out.push({ path, message: `should be one of ${rule.enum.join(', ')}` });
  }
  if (typeof value === 'number') {
    if (rule.minimum !== undefined && value < rule.minimum) out.push({ path, message: `should be at least ${rule.minimum}` });
    if (rule.exclusiveMinimum !== undefined && value <= rule.exclusiveMinimum) out.push({ path, message: `should be greater than ${rule.exclusiveMinimum}` });
    if (rule.maximum !== undefined && value > rule.maximum) out.push({ path, message: `should be at most ${rule.maximum}` });
  }
  if (typeof value === 'string') {
    if (rule.minLength !== undefined && value.length < rule.minLength) {
      out.push({ path, message: rule.minLength === 1 ? 'should not be empty' : `should be at least ${rule.minLength} characters` });
    }
    if (rule.pattern && !new RegExp(rule.pattern).test(value)) out.push({ path, message: `should match ${rule.pattern}` });
  }
  if (isType(value, 'object')) {
    const obj = value as Record<string, unknown>;
    for (const key of rule.required || []) {
      if (!(key in obj)) out.push({ path: path ? `${path}.${key}` : key, message: 'is required' });
    }
    const props = rule.properties || {};
    for (const [key, v] of Object.entries(obj)) {
      const at = path ? `${path}.${key}` : key;
      if (props[key]) check(v, props[key], root, at, out);
      else if (rule.additionalProperties === false) out.push({ path: at, message: 'is not a setting this shape has' });
      else if (typeof rule.additionalProperties === 'object') check(v, rule.additionalProperties, root, at, out);
    }
  }
  if (Array.isArray(value)) {
    if (rule.minItems !== undefined && value.length < rule.minItems) {
      out.push({ path, message: `should have at least ${rule.minItems} items` });
    }
    if (rule.items) value.forEach((v, i) => check(v, rule.items!, root, `${path}[${i}]`, out));
  }
}

/** Every way `doc` is not a run of this schema; empty when it is one. */
export function problems(doc: unknown, schema: JsonSchema): Problem[] {
  const out: Problem[] = [];
  check(doc, schema, schema, '', out);
  return out;
}
