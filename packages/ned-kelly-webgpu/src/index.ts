/**
 * @nothingup/ned-kelly-webgpu — Zero-dependency offline WebGPU/CPU SDK for Ned Kelly 100M.
 *
 * Runs the 64.8 MB Q4 (f16-scale) 4:1 Gated DeltaNet + Global NoPE model completely client-side
 * in browsers, Chrome extensions, Electron/Tauri apps, or Node/Vitest (CPU fallback), with
 * built-in Browser CacheStorage persistence, bounded `<think>` parsing, and MCP `<tool_call>` loops.
 */

import { ByteBpe, type ByteBpeJson } from './runtime/bytebpe';
import {
  NothingUpGDNF16CPU,
  createNothingUpGDNF16Runtime,
  type GDNBundleManifestExt,
} from './runtime/gdnF16Runtime';

export { ByteBpe, NothingUpGDNF16CPU, createNothingUpGDNF16Runtime };
export type { ByteBpeJson, GDNBundleManifestExt };

export const DEFAULT_HF_BUNDLE_URL =
  'https://huggingface.co/nothing-up/ned-kelly-100m/resolve/main/webgpu-q4/';
export const DEFAULT_CACHE_NAME = 'nothingup-ned-kelly-100m-v1';

export interface NedKellyTool {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

export interface NedKellyToolCall {
  round: number;
  name: string;
  arguments: Record<string, unknown>;
  result?: Record<string, unknown>;
}

export interface NedKellyLoadProgress {
  phase: 'download' | 'init';
  loaded: number;
  total: number;
}

export interface CreateNedKellyOptions {
  /** Base URL holding `manifest.json`, `tokenizer.json`, and `weights.bin`. Defaults to Hugging Face Hub. */
  bundleUrl?: string;
  /** Prefer WebGPU shaders when `navigator.gpu` is available (default: true). */
  preferWebGPU?: boolean;
  /** Browser CacheStorage bucket name (set to `false` to disable caching). */
  cacheName?: string | false;
  /** Download & initialization progress callback. */
  onProgress?: (progress: NedKellyLoadProgress) => void;
}

export interface NedKellyAskOptions {
  system?: string;
  tools?: NedKellyTool[];
  maxTokens?: number;
  maxToolRounds?: number;
  temperature?: number;
  topP?: number;
  thinking?: boolean;
  signal?: AbortSignal;
  onToken?: (chunk: string) => void;
  onReasoning?: (chunk: string) => void;
  executeTool?: (
    name: string,
    args: Record<string, unknown>,
    signal?: AbortSignal,
  ) => Promise<Record<string, unknown>>;
}

export interface NedKellyReply {
  answer: string;
  thinking: string;
  toolCalls: NedKellyToolCall[];
  backend: 'webgpu' | 'cpu';
}

export interface NedKellyClient {
  readonly backend: 'webgpu' | 'cpu';
  readonly manifest: GDNBundleManifestExt;
  ask(prompt: string, opts?: NedKellyAskOptions): Promise<NedKellyReply>;
  destroy(): void;
}

async function fetchCached(
  url: string,
  cacheName: string | false,
  onProgress?: (p: NedKellyLoadProgress) => void,
): Promise<Response> {
  if (cacheName && typeof caches !== 'undefined' && typeof caches.open === 'function') {
    try {
      const cache = await caches.open(cacheName);
      const hit = await cache.match(url);
      if (hit && hit.ok) return hit;
      const raw = await fetch(url);
      if (!raw.ok) throw new Error(`Ned Kelly fetch failed (${raw.status}): ${url}`);
      const res = await readProgress(raw, onProgress);
      try {
        await cache.put(url, res.clone());
      } catch {
        // private mode / storage quota
      }
      return res;
    } catch {
      // fall through to direct fetch
    }
  }
  const raw = await fetch(url);
  if (!raw.ok) throw new Error(`Ned Kelly fetch failed (${raw.status}): ${url}`);
  return readProgress(raw, onProgress);
}

async function readProgress(
  raw: Response,
  onProgress?: (p: NedKellyLoadProgress) => void,
): Promise<Response> {
  if (!onProgress || !raw.body || typeof raw.body.getReader !== 'function') return raw;
  const total = Number(raw.headers.get('content-length') || 0);
  const reader = raw.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  onProgress({ phase: 'download', loaded: 0, total });
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress({ phase: 'download', loaded, total });
    }
  }
  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return new Response(merged, { status: raw.status, statusText: raw.statusText, headers: raw.headers });
}

function sampleLogits(logits: Float32Array, temperature: number, topP: number): number {
  if (temperature <= 0.01) {
    let best = 0;
    for (let i = 1; i < logits.length; i += 1) {
      if (logits[i]! > logits[best]!) best = i;
    }
    return best;
  }
  const invT = 1 / temperature;
  let maxV = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    const v = logits[i]! * invT;
    if (v > maxV) maxV = v;
  }
  const pairs: Array<[number, number]> = [];
  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const p = Math.exp(logits[i]! * invT - maxV);
    if (p > 1e-6) {
      pairs.push([i, p]);
      sum += p;
    }
  }
  pairs.sort((a, b) => b[1] - a[1]);
  let cutoff = 0;
  let keep = 0;
  for (let i = 0; i < pairs.length; i += 1) {
    cutoff += pairs[i]![1] / sum;
    keep = i + 1;
    if (cutoff >= topP) break;
  }
  let r = Math.random() * cutoff * sum;
  for (let i = 0; i < keep; i += 1) {
    r -= pairs[i]![1];
    if (r <= 0) return pairs[i]![0];
  }
  return pairs[0]?.[0] ?? 0;
}

function renderTurnPrompt(
  prompt: string,
  opts: NedKellyAskOptions,
  toolHistory: Array<{ call: { name: string; arguments: Record<string, unknown> }; response: string }>,
): string {
  const parts: string[] = [];
  if (opts.tools?.length) {
    parts.push(`<tools>\n${JSON.stringify(opts.tools)}\n</tools>\n`);
  }
  if (opts.system?.trim()) {
    parts.push(`<system>${opts.system.trim()}</system>\n`);
  }
  parts.push(`<question>${prompt.trim()}</question>\n<answer>`);
  for (const h of toolHistory) {
    parts.push(`<tool_call>${JSON.stringify(h.call)}</tool_call><tool_response>${h.response}</tool_response>`);
  }
  return parts.join('');
}

function parseGenerated(raw: string, startedWithThink: boolean): {
  thinking: string;
  answer: string;
  toolCall: { name: string; arguments: Record<string, unknown> } | null;
} {
  let body = startedWithThink ? `<think>${raw}` : raw;
  let thinking = '';
  const thinkMatch = /<think>([\s\S]*?)<\/think>/.exec(body);
  if (thinkMatch) {
    thinking = thinkMatch[1]!.trim();
    body = body.slice(thinkMatch.index + thinkMatch[0].length);
  }
  let toolCall: { name: string; arguments: Record<string, unknown> } | null = null;
  const tcMatch = /<tool_call>([\s\S]*?)<\/tool_call>/.exec(body);
  if (tcMatch) {
    try {
      const parsed = JSON.parse(tcMatch[1]!.trim()) as {
        name?: unknown;
        arguments?: unknown;
      };
      if (typeof parsed.name === 'string') {
        toolCall = {
          name: parsed.name,
          arguments:
            parsed.arguments && typeof parsed.arguments === 'object'
              ? (parsed.arguments as Record<string, unknown>)
              : {},
        };
      }
    } catch {
      // malformed JSON tool call
    }
    body = body.replace(tcMatch[0], '');
  }
  const answer = body.replace(/<\/?(?:answer|think|tool_call|end|eos|bos)>/g, '').trim();
  return { thinking, answer, toolCall };
}

/** Load Ned Kelly 100M (64.8 MB WebGPU Q4) once and return an ergonomic client for tool-calling inference. */
export async function createNedKelly(opts: CreateNedKellyOptions = {}): Promise<NedKellyClient> {
  const rawBase = opts.bundleUrl ?? DEFAULT_HF_BUNDLE_URL;
  const base = rawBase.endsWith('/') ? rawBase : `${rawBase}/`;
  const cacheName = opts.cacheName === undefined ? DEFAULT_CACHE_NAME : opts.cacheName;

  const [manifest, tokJson, weights] = await Promise.all([
    fetchCached(`${base}manifest.json`, cacheName).then((r) => r.json() as Promise<GDNBundleManifestExt>),
    fetchCached(`${base}tokenizer.json`, cacheName).then((r) => r.json() as Promise<ByteBpeJson>),
    fetchCached(`${base}weights.bin`, cacheName, opts.onProgress).then((r) => r.arrayBuffer()),
  ]);

  opts.onProgress?.({ phase: 'init', loaded: 0, total: 1 });
  const tok = new ByteBpe(tokJson);
  const rt = await createNothingUpGDNF16Runtime(manifest, weights, {
    preferWebGPU: opts.preferWebGPU ?? true,
  });
  opts.onProgress?.({ phase: 'init', loaded: 1, total: 1 });

  const stopIds = new Set(tok.stopIds(['</answer>', '<end>', '<eos>', '<question>', '<tool_response>']));

  return {
    backend: rt.backend,
    manifest,
    async ask(prompt: string, askOpts: NedKellyAskOptions = {}): Promise<NedKellyReply> {
      const maxTokens = askOpts.maxTokens ?? 384;
      const maxRounds = askOpts.maxToolRounds ?? 4;
      const temperature = askOpts.temperature ?? 0.0;
      const topP = askOpts.topP ?? 1.0;
      const thinkingOn = askOpts.thinking !== false;
      const thinkId = tok.pieceId('<think>') ?? -1;

      const toolCalls: NedKellyToolCall[] = [];
      const history: Array<{ call: { name: string; arguments: Record<string, unknown> }; response: string }> = [];
      let combinedThinking = '';
      let finalAnswer = '';

      for (let round = 1; round <= maxRounds + 1; round += 1) {
        if (askOpts.signal?.aborted) {
          throw new DOMException('Aborted', 'AbortError');
        }
        rt.reset();
        const fullPrompt = renderTurnPrompt(prompt, askOpts, history);
        const promptIds = tok.encode(fullPrompt);
        let logits: Float32Array = new Float32Array(manifest.model.vocab_size);
        for (let i = 0; i < promptIds.length; i += 1) {
          const skipLogits = i < promptIds.length - 1;
          logits = await rt.step(promptIds[i]!, { skipLogits });
        }

        let raw = '';
        let inThink = false;
        for (let step = 0; step < maxTokens; step += 1) {
          if (askOpts.signal?.aborted) throw new DOMException('Aborted', 'AbortError');
          if (!thinkingOn && thinkId >= 0 && thinkId < logits.length) {
            logits[thinkId] = -Infinity;
          }
          const nextId = sampleLogits(logits, temperature, topP);
          if (stopIds.has(nextId)) break;
          const piece = tok.decode([nextId]);
          raw += piece;
          if (piece === '<think>') {
            inThink = true;
          } else if (piece === '</think>') {
            inThink = false;
          } else if (inThink) {
            askOpts.onReasoning?.(piece);
          } else if (!raw.includes('<tool_call>')) {
            askOpts.onToken?.(piece);
          }
          if (raw.includes('</tool_call>')) break;
          logits = await rt.step(nextId);
        }

        const parsed = parseGenerated(raw, false);
        if (parsed.thinking) {
          combinedThinking = combinedThinking ? `${combinedThinking}\n${parsed.thinking}` : parsed.thinking;
        }
        if (parsed.toolCall && askOpts.executeTool && round <= maxRounds) {
          const result = await askOpts.executeTool(
            parsed.toolCall.name,
            parsed.toolCall.arguments,
            askOpts.signal,
          );
          toolCalls.push({
            round,
            name: parsed.toolCall.name,
            arguments: parsed.toolCall.arguments,
            result,
          });
          history.push({
            call: parsed.toolCall,
            response: typeof result.output === 'string' ? result.output : JSON.stringify(result),
          });
          continue;
        }
        finalAnswer = parsed.answer;
        break;
      }

      return {
        answer: finalAnswer,
        thinking: combinedThinking,
        toolCalls,
        backend: rt.backend,
      };
    },
    destroy() {
      rt.destroy();
    },
  };
}
