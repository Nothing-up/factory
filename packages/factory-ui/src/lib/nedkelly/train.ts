/**
 * The Ned Kelly 300k, trained in the tab (18 November): the forward pass model.ts reads, with the
 * backward pass the trainer needs.
 *
 * model.ts is inference only. This file is the workshop's engine: it re-reads the same bundle, builds
 * the same block — the parallel attention + Mamba-2 mixer, SwiGLU, RMSNorm, QK-norm, RoPE, a tied
 * embedding — and derives the gradient by hand, block by block, so a student can watch the loss fall
 * on a page of their own text without a server, a GPU or an account.
 *
 * Two deliberate differences from model.ts, both stated where they are made:
 *
 * 1. The SSM runs the step-by-step recurrence, not the chunked (SSD) arrangement. The two are the same
 *    arithmetic rearranged and differ by ~1e-2 in the logits in float32; the recurrence is the form
 *    whose backward is a reverse scan a reader can check. `scripts/nedkelly-train-check.mjs` holds the
 *    two against each other on the bundle's own reference prompts.
 * 2. Everything is float32 and there is no bf16, no flash attention and no chunking. This is a 362,598
 *    parameter workshop, not the trainer on the Mac.
 *
 * The weights are not invented: the engine starts from the checkpoint in model.bin and the export
 * writes the same byte layout back, so a run can leave the browser as a bundle `model.ts` can read.
 *
 * What this is not: a record. A browser run is not bit-reproducible across GPUs, it overfits a short
 * text by design, and it does not touch the ledger. It teaches the method; the record is still taken
 * on a pinned machine with two seeds and a receipt.
 */

import type { Bundle, Hull } from "./model";
import type { Tokenizer } from "./tokenizer";

/* -------------------------------------------------------------------------------------------------
 * The graph: nodes are flat float32 buffers with a gradient the same shape, and a stack of closures
 * that push the gradient backwards. There is no dynamic shape and no broadcasting; every op is written
 * for the shapes this hull uses.
 * ---------------------------------------------------------------------------------------------- */

export class Node {
  readonly v: Float32Array;
  readonly g: Float32Array;
  readonly n: number;
  readonly name?: string;
  constructor(n: number, name?: string) {
    this.n = n;
    this.name = name;
    this.v = new Float32Array(n);
    this.g = new Float32Array(n);
  }
}

class Graph {
  private readonly ops: Array<() => void> = [];
  node(n: number, name?: string): Node {
    return new Node(n, name);
  }
  push(back: () => void): void {
    this.ops.push(back);
  }
  /** Reverse the tape. The closures were pushed in forward order, so they run last-first. */
  backward(): void {
    for (let i = this.ops.length - 1; i >= 0; i--) this.ops[i]();
    this.ops.length = 0;
  }
  clear(): void {
    this.ops.length = 0;
  }
}

/* -------------------------------------------------------------------------------------------------
 * Small maths
 * ---------------------------------------------------------------------------------------------- */

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));
const UTF8 = new TextEncoder();

/** The same silu the block uses, and its derivative (x·σ(x))' = σ(x)(1 + x(1 − σ(x))). */
const silu = (x: number): number => x * sigmoid(x);
const dsilu = (x: number): number => {
  const s = sigmoid(x);
  return s * (1 + x * (1 - s));
};

/** softplus, with the hull's threshold: above 20 the value is the input, and the derivative is 1. */
const softplus = (x: number): number => (x > 20 ? x : Math.log1p(Math.exp(x)));

/** A seeded generator, so a run can be repeated from its seed even though the floats cannot. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* -------------------------------------------------------------------------------------------------
 * The engine
 * ---------------------------------------------------------------------------------------------- */

export interface TrainSettings {
  /** learning rate */
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  weightDecay: number;
  /** global gradient-norm clip */
  clip: number;
  /** steps of linear warm-up */
  warmup: number;
  /** the floor of the cosine decay, as a fraction of lr */
  minLrRatio: number;
  seed: number;
}

export const DEFAULT_SETTINGS: TrainSettings = {
  lr: 3e-4,
  beta1: 0.9,
  beta2: 0.95,
  eps: 1e-8,
  weightDecay: 0.01,
  clip: 1,
  warmup: 20,
  minLrRatio: 0.1,
  seed: 1,
};

export interface StepReading {
  step: number;
  loss: number;
  bpb: number;
  lr: number;
  gradNorm: number;
  tokens: number;
  ms: number;
}

interface Sized {
  W: number;
  H: number;
  hd: number;
  D: number;
  V: number;
  F: number;
  layers: number;
  di: number;
  mh: number;
  P: number;
  N: number;
  K: number;
  convDim: number;
  eps: number;
  ropeBase: number;
}

export class BrowserTrainer {
  readonly bundle: Bundle;
  readonly hull: Hull;
  readonly sized: Sized;
  readonly settings: TrainSettings;
  /** every tensor the bundle carries, by name: the parameters, all of them trainable */
  /** every tensor the bundle carries, by name: the parameters, and the gradients the tape fills */
  readonly params = new Map<string, Node>();
  private readonly opt = new Map<string, { m: Float32Array; v: Float32Array }>();
  private readonly graph = new Graph();
  private readonly totalBytes: number;
  private step = 0;
  private rng: () => number;

  constructor(bundle: Bundle, weights: Float32Array, settings: Partial<TrainSettings> = {}) {
    this.bundle = bundle;
    this.hull = bundle.hull;
    this.settings = { ...DEFAULT_SETTINGS, ...settings };
    this.rng = mulberry32(this.settings.seed);
    this.sized = sizeOf(bundle.hull);
    assertThisHull(bundle.hull);

    let bytes = 0;
    for (const t of bundle.tensors) {
      const node = new Node(t.count, t.name);
      node.v.set(weights.subarray(t.offset / 4, t.offset / 4 + t.count));
      this.params.set(t.name, node);
      this.opt.set(t.name, { m: new Float32Array(t.count), v: new Float32Array(t.count) });
      bytes = Math.max(bytes, t.offset + t.count * 4);
    }
    this.totalBytes = bytes;
  }

  private w(name: string): Node {
    const node = this.params.get(name);
    if (node === undefined) throw new Error(`the bundle has no tensor ${name}`);
    return node;
  }

  get parameterCount(): number {
    let n = 0;
    for (const t of this.bundle.tensors) n += t.count;
    return n;
  }

  get steps(): number {
    return this.step;
  }

  /* -----------------------------------------------------------------------------------------------
   * The forward. One method, read top to bottom against model.ts's block().
   * -------------------------------------------------------------------------------------------- */

  /** Logits for ids[0..T), the way model.ts returns them: T rows of vocab, row-major. */
  private forward(ids: Int32Array, T: number): Node {
    const s = this.sized;
    if (T < 1) throw new Error("a run needs at least one token");
    if (T > this.hull.context) throw new Error(`${T} pieces is past the hull's ${this.hull.context}`);
    this.graph.clear();

    let x = this.embed(ids, T);
    for (let l = 0; l < s.layers; l++) x = this.block(l, x, T);

    const lnf = this.rmsnorm(x, this.w("ln_f.weight"), T, s.W, s.eps);
    // the tied head: the same matrix the embedding read
    return this.matmul(lnf, this.w("tok.weight"), T, s.W, s.V);
  }

  /** The loss and its gradient, for the window ids[0..T] (T predictions from T+1 pieces). */
  lossAndBackward(window: Int32Array, T: number, mask?: Uint8Array): { loss: number; bpb: number } {
    const s = this.sized;
    const ids = window.subarray(0, T);
    const logits = this.forward(ids, T);

    // next-token targets: position t predicts window[t+1]. A mask, when given, says which targets are
    // worth a gradient: in post-training it marks the move, so the boilerplate cannot carry the loss.
    const targets = new Int32Array(T - 1);
    for (let t = 0; t < T - 1; t++) targets[t] = window[t + 1];

    this.zeroGrad();
    logits.g.fill(0);

    let nats = 0;
    let bytes = 0;
    const V = s.V;
    // the divisor is fixed before the loop: a count that grows inside it rescales every gradient by
    // position, which is a bug the finite differences catch at once
    let count = 0;
    for (let t = 0; t < T - 1; t++) if (mask === undefined || mask[t + 1] !== 0) count++;
    if (count === 0) {
      this.graph.backward();
      return { loss: 0, bpb: 0 };
    }
    for (let t = 0; t < T - 1; t++) {
      if (mask !== undefined && mask[t + 1] === 0) continue;
      const at = t * V;
      let max = -Infinity;
      for (let v = 0; v < V; v++) if (logits.v[at + v] > max) max = logits.v[at + v];
      let sum = 0;
      for (let v = 0; v < V; v++) sum += Math.exp(logits.v[at + v] - max);
      const target = targets[t];
      nats += -(logits.v[at + target] - max - Math.log(sum));
      bytes += this.byteLength(target);
      // dL/dlogit = (softmax − onehot) / count
      for (let v = 0; v < V; v++) logits.g[at + v] = Math.exp(logits.v[at + v] - max) / sum / count;
      logits.g[at + target] -= 1 / count;
    }

    this.graph.backward();

    const loss = count > 0 ? nats / count : 0;
    const bpb = bytes > 0 ? nats / Math.LN2 / bytes : 0;
    return { loss, bpb };
  }

  /** Read-only logits, for the parity check against model.ts. */
  readLogits(ids: Int32Array, T: number): Float32Array {
    const logits = this.forward(ids, T);
    return logits.v.slice();
  }

  /* -----------------------------------------------------------------------------------------------
   * The block, and every op it is made of. Each op computes its own gradient in a closure.
   * -------------------------------------------------------------------------------------------- */

  private embed(ids: Int32Array, T: number): Node {
    const W = this.sized.W;
    const tok = this.w("tok.weight");
    const out = this.graph.node(T * W);
    for (let t = 0; t < T; t++) {
      const row = ids[t] * W;
      for (let c = 0; c < W; c++) out.v[t * W + c] = tok.v[row + c];
    }
    this.graph.push(() => {
      for (let t = 0; t < T; t++) {
        const row = ids[t] * W;
        for (let c = 0; c < W; c++) tok.g[row + c] += out.g[t * W + c];
      }
    });
    return out;
  }

  private block(l: number, x: Node, T: number): Node {
    const s = this.sized;
    const W = s.W;
    const plan = this.hull.plan[l] ?? "attn";
    const normed = this.rmsnorm(x, this.w(`layers.${l}.ln1.weight`), T, W, s.eps);

    let mixed: Node;
    if (plan === "parallel") {
      const attn = this.attentionBlock(l, normed, T);
      const ssm = this.ssmBlock(l, normed, T);
      mixed = this.add(attn, ssm, T * W);
    } else if (plan === "attn") {
      mixed = this.attentionBlock(l, normed, T);
    } else {
      mixed = this.ssmBlock(l, normed, T);
    }

    const y = this.add(x, mixed, T * W);
    if (this.hull.feed_forward === "none") return y;

    const normed2 = this.rmsnorm(y, this.w(`layers.${l}.ln2.weight`), T, W, s.eps);
    const ff = this.feedForward(l, normed2, T);
    return this.add(y, ff, T * W);
  }

  private attentionBlock(l: number, x: Node, T: number): Node {
    const s = this.sized;
    const qkvW = this.w(`layers.${l}.attn.qkv.weight`);
    const qkv = this.matmul(x, qkvW, T, s.W, 3 * s.D);

    let q = this.columns(qkv, T, 3 * s.D, 0, s.D);
    let k = this.columns(qkv, T, 3 * s.D, s.D, s.D);
    const v = this.columns(qkv, T, 3 * s.D, 2 * s.D, s.D);

    if (this.hull.qk_norm) {
      q = this.qkNorm(q, this.w(`layers.${l}.attn.q_norm.weight`), T, s.H, s.hd, s.eps);
      k = this.qkNorm(k, this.w(`layers.${l}.attn.k_norm.weight`), T, s.H, s.hd, s.eps);
    }
    if (this.hull.positions === "rope") {
      q = this.rope(q, T, s.H, s.hd, s.ropeBase);
      k = this.rope(k, T, s.H, s.hd, s.ropeBase);
    }

    const out = this.attention(q, k, v, T, s.H, s.hd, s.D);
    return this.matmul(out, this.w(`layers.${l}.attn.proj.weight`), T, s.D, s.W);
  }

  private ssmBlock(l: number, x: Node, T: number): Node {
    const s = this.sized;
    const m = this.hull.mamba;
    if (m === null) throw new Error(`layer ${l} has an SSM but the hull carries no mamba block`);
    const di = s.di;
    const convDim = s.convDim;

    const inProj = this.w(`layers.${l}.ssm.in_proj.weight`);
    const proj = this.matmul(x, inProj, T, s.W, 2 * di + 2 * s.N + s.mh);

    // the conv reads the x|B|C block, the gate reads the x block, dt reads the last mh columns
    const convIn = this.columns(proj, T, 2 * di + 2 * s.N + s.mh, di, convDim);
    const xbc = this.convSilu(convIn, this.w(`layers.${l}.ssm.conv_w`), this.w(`layers.${l}.ssm.conv_b`), T, convDim, s.K);

    const dtRaw = this.columns(proj, T, 2 * di + 2 * s.N + s.mh, 2 * di + 2 * s.N, s.mh);
    const dtBias = this.w(`layers.${l}.ssm.dt_bias`);
    const dtBiased = this.addBias(dtRaw, dtBias, T, s.mh);
    const dt = this.softplusOp(dtBiased);

    const y = this.scan(xbc, dt, this.w(`layers.${l}.ssm.A_log`), this.w(`layers.${l}.ssm.D`), T, di, s.mh, s.P, s.N, convDim);

    // y *= silu(z), z being the projection's first block; then an RMSNorm over d_inner
    const z = this.columns(proj, T, 2 * di + 2 * s.N + s.mh, 0, di);
    const gated = this.gateSilu(y, z, T * di);
    const normed = this.rmsnorm(gated, this.w(`layers.${l}.ssm.norm.weight`), T, di, s.eps);
    return this.matmul(normed, this.w(`layers.${l}.ssm.out_proj.weight`), T, di, s.W);
  }

  private feedForward(l: number, x: Node, T: number): Node {
    const s = this.sized;
    const F = s.F;
    const kind = this.hull.feed_forward;
    if (kind !== "swiglu") throw new Error(`the workshop engine is written for swiglu, not ${kind}`);
    const gate = this.matmul(x, this.w(`layers.${l}.mlp.gate.weight`), T, s.W, F);
    const up = this.matmul(x, this.w(`layers.${l}.mlp.up.weight`), T, s.W, F);
    const act = this.siluOp(gate);
    const hidden = this.mul(act, up, T * F);
    return this.matmul(hidden, this.w(`layers.${l}.mlp.down.weight`), T, F, s.W);
  }

  /* ------------------------------- the ops --------------------------------- */

  /** y[t,n] = Σ_k x[t,k] · W[n,k]. MLX stores Linear as (out, in), so W is [N, K] row-major. */
  private matmul(x: Node, w: Node, T: number, K: number, N: number): Node {
    const y = this.graph.node(T * N);
    const xv = x.v;
    const wv = w.v;
    const yv = y.v;
    for (let t = 0; t < T; t++) {
      const xr = t * K;
      const yr = t * N;
      for (let n = 0; n < N; n++) {
        const wr = n * K;
        let sum = 0;
        for (let k = 0; k < K; k++) sum += wv[wr + k] * xv[xr + k];
        yv[yr + n] = sum;
      }
    }
    this.graph.push(() => {
      const gy = y.g;
      const gx = x.g;
      const gw = w.g;
      for (let t = 0; t < T; t++) {
        const xr = t * K;
        const yr = t * N;
        for (let n = 0; n < N; n++) {
          const d = gy[yr + n];
          if (d === 0) continue;
          const wr = n * K;
          for (let k = 0; k < K; k++) {
            const xk = xr + k;
            gx[xk] += d * wv[wr + k];
            gw[wr + k] += d * xv[xk];
          }
        }
      }
    });
    return y;
  }

  /** A contiguous block of each row: out[t,i] = src[t·stride + offset + i]. */
  private columns(src: Node, T: number, stride: number, offset: number, width: number): Node {
    const out = this.graph.node(T * width);
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < width; i++) out.v[t * width + i] = src.v[t * stride + offset + i];
    }
    this.graph.push(() => {
      for (let t = 0; t < T; t++) {
        for (let i = 0; i < width; i++) src.g[t * stride + offset + i] += out.g[t * width + i];
      }
    });
    return out;
  }

  private add(a: Node, b: Node, n: number): Node {
    const out = this.graph.node(n);
    for (let i = 0; i < n; i++) out.v[i] = a.v[i] + b.v[i];
    this.graph.push(() => {
      for (let i = 0; i < n; i++) {
        a.g[i] += out.g[i];
        b.g[i] += out.g[i];
      }
    });
    return out;
  }

  private addBias(x: Node, bias: Node, T: number, N: number): Node {
    const out = this.graph.node(T * N);
    for (let t = 0; t < T; t++) for (let i = 0; i < N; i++) out.v[t * N + i] = x.v[t * N + i] + bias.v[i];
    this.graph.push(() => {
      for (let t = 0; t < T; t++) {
        for (let i = 0; i < N; i++) {
          x.g[t * N + i] += out.g[t * N + i];
          bias.g[i] += out.g[t * N + i];
        }
      }
    });
    return out;
  }

  private mul(a: Node, b: Node, n: number): Node {
    const out = this.graph.node(n);
    for (let i = 0; i < n; i++) out.v[i] = a.v[i] * b.v[i];
    this.graph.push(() => {
      for (let i = 0; i < n; i++) {
        a.g[i] += out.g[i] * b.v[i];
        b.g[i] += out.g[i] * a.v[i];
      }
    });
    return out;
  }

  private siluOp(x: Node, n = x.v.length): Node {
    const out = this.graph.node(n);
    for (let i = 0; i < n; i++) out.v[i] = silu(x.v[i]);
    this.graph.push(() => {
      for (let i = 0; i < n; i++) x.g[i] += out.g[i] * dsilu(x.v[i]);
    });
    return out;
  }

  private gateSilu(y: Node, z: Node, n: number): Node {
    const out = this.graph.node(n);
    for (let i = 0; i < n; i++) out.v[i] = y.v[i] * silu(z.v[i]);
    this.graph.push(() => {
      for (let i = 0; i < n; i++) {
        y.g[i] += out.g[i] * silu(z.v[i]);
        z.g[i] += out.g[i] * y.v[i] * dsilu(z.v[i]);
      }
    });
    return out;
  }

  private softplusOp(x: Node): Node {
    const n = x.v.length;
    const out = this.graph.node(n);
    for (let i = 0; i < n; i++) out.v[i] = softplus(x.v[i]);
    this.graph.push(() => {
      for (let i = 0; i < n; i++) {
        x.g[i] += out.g[i] * (x.v[i] > 20 ? 1 : sigmoid(x.v[i]));
      }
    });
    return out;
  }

  /** RMSNorm over rows of N, with one gain per column (shared by every row). */
  private rmsnorm(x: Node, w: Node, T: number, N: number, eps: number): Node {
    const out = this.graph.node(T * N);
    const scale = new Float32Array(T);
    for (let t = 0; t < T; t++) {
      let sum = 0;
      for (let i = 0; i < N; i++) sum += x.v[t * N + i] * x.v[t * N + i];
      const sc = 1 / Math.sqrt(sum / N + eps);
      scale[t] = sc;
      for (let i = 0; i < N; i++) out.v[t * N + i] = x.v[t * N + i] * sc * w.v[i];
    }
    this.graph.push(() => {
      for (let t = 0; t < T; t++) {
        const sc = scale[t];
        let dot = 0;
        for (let i = 0; i < N; i++) dot += out.g[t * N + i] * x.v[t * N + i] * w.v[i];
        const coef = (sc * sc * sc) / N;
        for (let i = 0; i < N; i++) {
          const at = t * N + i;
          x.g[at] += out.g[at] * sc * w.v[i] - coef * x.v[at] * dot;
          w.g[i] += out.g[at] * x.v[at] * sc;
        }
      }
    });
    return out;
  }

  /** QK-norm: an RMSNorm over each head's hd pieces, with a gain shared across heads and rows. */
  private qkNorm(x: Node, w: Node, T: number, H: number, hd: number, eps: number): Node {
    const D = H * hd;
    const out = this.graph.node(T * D);
    const scale = new Float32Array(T * H);
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < H; h++) {
        const at = t * D + h * hd;
        let sum = 0;
        for (let i = 0; i < hd; i++) sum += x.v[at + i] * x.v[at + i];
        const sc = 1 / Math.sqrt(sum / hd + eps);
        scale[t * H + h] = sc;
        for (let i = 0; i < hd; i++) out.v[at + i] = x.v[at + i] * sc * w.v[i];
      }
    }
    this.graph.push(() => {
      for (let t = 0; t < T; t++) {
        for (let h = 0; h < H; h++) {
          const at = t * D + h * hd;
          const sc = scale[t * H + h];
          let dot = 0;
          for (let i = 0; i < hd; i++) dot += out.g[at + i] * x.v[at + i] * w.v[i];
          const coef = (sc * sc * sc) / hd;
          for (let i = 0; i < hd; i++) {
            x.g[at + i] += out.g[at + i] * sc * w.v[i] - coef * x.v[at + i] * dot;
            w.g[i] += out.g[at + i] * x.v[at + i] * sc;
          }
        }
      }
    });
    return out;
  }

  /** RoPE, traditional=false: the pair i and i + hd/2 rotates by pos · base^(−2i/hd). */
  private rope(x: Node, T: number, H: number, hd: number, base: number): Node {
    const D = H * hd;
    const out = this.graph.node(T * D);
    const half = hd / 2;
    const cos = new Float32Array(T * half);
    const sin = new Float32Array(T * half);
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < half; i++) {
        const angle = t * Math.pow(base, (-2 * i) / hd);
        cos[t * half + i] = Math.cos(angle);
        sin[t * half + i] = Math.sin(angle);
      }
    }
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < H; h++) {
        const at = t * D + h * hd;
        for (let i = 0; i < half; i++) {
          const a = x.v[at + i];
          const b = x.v[at + i + half];
          const c = cos[t * half + i];
          const s = sin[t * half + i];
          out.v[at + i] = a * c - b * s;
          out.v[at + i + half] = a * s + b * c;
        }
      }
    }
    this.graph.push(() => {
      for (let t = 0; t < T; t++) {
        for (let h = 0; h < H; h++) {
          const at = t * D + h * hd;
          for (let i = 0; i < half; i++) {
            const c = cos[t * half + i];
            const s = sin[t * half + i];
            const ga = out.g[at + i];
            const gb = out.g[at + i + half];
            x.g[at + i] += ga * c + gb * s;
            x.g[at + i + half] += -ga * s + gb * c;
          }
        }
      }
    });
    return out;
  }

  /** Causal attention, one head at a time, the probabilities kept for the backward pass. */
  private attention(q: Node, k: Node, v: Node, T: number, H: number, hd: number, D: number): Node {
    const out = this.graph.node(T * D);
    const probs = new Float32Array(T * T * H);
    const scale = 1 / Math.sqrt(hd);
    for (let h = 0; h < H; h++) {
      const hb = h * hd;
      for (let t = 0; t < T; t++) {
        let max = -Infinity;
        const prow = (h * T + t) * T;
        for (let s = 0; s <= t; s++) {
          let dot = 0;
          for (let i = 0; i < hd; i++) dot += q.v[t * D + hb + i] * k.v[s * D + hb + i];
          const sc = dot * scale;
          probs[prow + s] = sc;
          if (sc > max) max = sc;
        }
        let sum = 0;
        for (let s = 0; s <= t; s++) {
          const e = Math.exp(probs[prow + s] - max);
          probs[prow + s] = e;
          sum += e;
        }
        for (let s = 0; s <= t; s++) {
          const w = (probs[prow + s] /= sum);
          if (w === 0) continue;
          for (let i = 0; i < hd; i++) out.v[t * D + hb + i] += w * v.v[s * D + hb + i];
        }
      }
    }
    this.graph.push(() => {
      const dp = new Float32Array(T);
      for (let h = 0; h < H; h++) {
        const hb = h * hd;
        for (let t = 0; t < T; t++) {
          const prow = (h * T + t) * T;
          const base = t * D + hb;
          let dotPE = 0;
          for (let s = 0; s <= t; s++) {
            let d = 0;
            for (let i = 0; i < hd; i++) d += out.g[base + i] * v.v[s * D + hb + i];
            dp[s] = d;
            dotPE += probs[prow + s] * d;
          }
          for (let s = 0; s <= t; s++) {
            const p = probs[prow + s];
            const ds = p * (dp[s] - dotPE);
            for (let i = 0; i < hd; i++) {
              v.g[s * D + hb + i] += p * out.g[base + i];
              q.g[base + i] += ds * k.v[s * D + hb + i] * scale;
              k.g[s * D + hb + i] += ds * q.v[base + i] * scale;
            }
          }
        }
      }
    });
    return out;
  }

  /** The causal short convolution over x|B|C, then silu. convW is [C, K] row-major. */
  private convSilu(x: Node, convW: Node, convB: Node, T: number, C: number, K: number): Node {
    const out = this.graph.node(T * C);
    const pre = new Float32Array(T * C);
    for (let t = 0; t < T; t++) {
      for (let c = 0; c < C; c++) {
        let sum = convB.v[c];
        for (let j = 0; j < K; j++) {
          const s = t - (K - 1) + j;
          if (s >= 0) sum += convW.v[c * K + j] * x.v[s * C + c];
        }
        pre[t * C + c] = sum;
        out.v[t * C + c] = silu(sum);
      }
    }
    this.graph.push(() => {
      const dz = new Float32Array(T * C);
      for (let t = 0; t < T; t++) {
        for (let c = 0; c < C; c++) dz[t * C + c] = out.g[t * C + c] * dsilu(pre[t * C + c]);
      }
      for (let c = 0; c < C; c++) {
        let gb = 0;
        for (let t = 0; t < T; t++) gb += dz[t * C + c];
        convB.g[c] += gb;
        for (let j = 0; j < K; j++) {
          let gw = 0;
          for (let t = 0; t < T; t++) {
            const s = t - (K - 1) + j;
            if (s >= 0) gw += dz[t * C + c] * x.v[s * C + c];
          }
          convW.g[c * K + j] += gw;
        }
        for (let t = 0; t < T; t++) {
          for (let j = 0; j < K; j++) {
            const s = t - (K - 1) + j;
            if (s >= 0) x.g[s * C + c] += dz[t * C + c] * convW.v[c * K + j];
          }
        }
      }
    });
    return out;
  }

  /**
   * Mamba-2's recurrence, step by step:
   *
   *     A = −exp(A_log)              a_t = exp(dt_t · A)
   *     X_t = x_t · dt_t             h_t = a_t ⊙ h_{t−1} + B_t ⊗ X_t
   *     y_t = C_t · h_t + D ⊙ x_t
   *
   * model.ts runs the chunked form; this is the same arithmetic, and its backward is the reverse scan
   * below. The states are kept because the backward needs h_t and h_{t−1} at every step.
   */
  private scan(xbc: Node, dt: Node, aLog: Node, dVec: Node, T: number, di: number, H: number, P: number, N: number, convDim: number): Node {
    const out = this.graph.node(T * di);
    const A = new Float32Array(H);
    for (let h = 0; h < H; h++) A[h] = -Math.exp(aLog.v[h]);
    const hs = new Float32Array(T * H * P * N);
    const bOff = di;
    const cOff = di + N;

    for (let h = 0; h < H; h++) {
      const hp = h * P * N;
      for (let t = 0; t < T; t++) {
        const dtv = dt.v[t * H + h];
        const a = Math.exp(dtv * A[h]);
        const at = (t * H + h) * P * N;
        const prev = t > 0 ? (t - 1) * H * P * N + hp : -1;
        for (let p = 0; p < P; p++) {
          const xv = xbc.v[t * convDim + h * P + p];
          const X = xv * dtv;
          const row = at + p * N;
          for (let n = 0; n < N; n++) {
            const Bn = xbc.v[t * convDim + bOff + n];
            const hprev = prev >= 0 ? hs[prev + p * N + n] : 0;
            hs[row + n] = a * hprev + Bn * X;
          }
        }
        for (let p = 0; p < P; p++) {
          const row = at + p * N;
          let sum = 0;
          for (let n = 0; n < N; n++) sum += xbc.v[t * convDim + cOff + n] * hs[row + n];
          out.v[t * di + h * P + p] = sum + dVec.v[h] * xbc.v[t * convDim + h * P + p];
        }
      }
    }

    this.graph.push(() => {
      const dh = new Float32Array(P * N);
      const dhPrev = new Float32Array(P * N);
      const dX = new Float32Array(P);
      const dB = new Float32Array(N);
      const dC = new Float32Array(N);
      for (let h = 0; h < H; h++) {
        dh.fill(0);
        let dA = 0;
        for (let t = T - 1; t >= 0; t--) {
          const at = (t * H + h) * P * N;
          const dtv = dt.v[t * H + h];
          const a = Math.exp(dtv * A[h]);

          // y_t = C_t · h_t + D ⊙ x_t
          dB.fill(0);
          dC.fill(0);
          for (let p = 0; p < P; p++) {
            const dy = out.g[t * di + h * P + p];
            const row = at + p * N;
            if (dy !== 0) {
              for (let n = 0; n < N; n++) {
                const c = xbc.v[t * convDim + cOff + n];
                dC[n] += dy * hs[row + n];
                dh[p * N + n] += c * dy;
              }
              xbc.g[t * convDim + h * P + p] += dVec.v[h] * dy;
              dVec.g[h] += dy * xbc.v[t * convDim + h * P + p];
            }
          }
          // h_t = a ⊙ h_{t−1} + B_t ⊗ X_t
          let da = 0;
          for (let p = 0; p < P; p++) {
            const xv = xbc.v[t * convDim + h * P + p];
            const X = xv * dtv;
            dX[p] = 0;
            for (let n = 0; n < N; n++) {
              const dv = dh[p * N + n];
              const hprev = t > 0 ? hs[((t - 1) * H + h) * P * N + p * N + n] : 0;
              da += dv * hprev;
              dhPrev[p * N + n] = a * dv;
              dB[n] += dv * X;
              dX[p] += dv * xbc.v[t * convDim + bOff + n];
            }
          }
          let ddt = 0;
          for (let p = 0; p < P; p++) {
            const xv = xbc.v[t * convDim + h * P + p];
            xbc.g[t * convDim + h * P + p] += dX[p] * dtv;
            ddt += dX[p] * xv;
          }
          for (let n = 0; n < N; n++) xbc.g[t * convDim + bOff + n] += dB[n];
          for (let n = 0; n < N; n++) xbc.g[t * convDim + cOff + n] += dC[n];
          ddt += da * a * A[h];
          dA += da * a * dtv;
          dt.g[t * H + h] += ddt;
          dh.set(dhPrev);
        }
        aLog.g[h] += dA * A[h];
      }
    });
    return out;
  }

  /* ------------------------------- optimiser ------------------------------- */

  private zeroGrad(): void {
    for (const node of this.params.values()) node.g.fill(0);
  }

  private lrAt(step: number): number {
    const { lr, warmup } = this.settings;
    if (warmup > 0 && step < warmup) return (lr * (step + 1)) / warmup;
    return lr;
  }

  /** One AdamW step on a window of T+1 pieces. Returns the reading before the update. */
  trainStep(window: Int32Array, T: number, mask?: Uint8Array): StepReading {
    const started = Date.now();
    const { loss, bpb } = this.lossAndBackward(window, T, mask);

    let norm = 0;
    for (const node of this.params.values()) {
      const g = node.g;
      for (let i = 0; i < g.length; i++) norm += g[i] * g[i];
    }
    norm = Math.sqrt(norm);
    const { clip, beta1, beta2, eps, weightDecay } = this.settings;
    const scale = norm > clip ? clip / norm : 1;
    const t = this.step + 1;
    const lr = this.lrAt(this.step);
    const bc1 = 1 - Math.pow(beta1, t);
    const bc2 = 1 - Math.pow(beta2, t);

    for (const [name, node] of this.params) {
      const state = this.opt.get(name);
      if (state === undefined) continue;
      const g = node.g;
      const m = state.m;
      const v = state.v;
      for (let i = 0; i < g.length; i++) {
        const gi = g[i] * scale;
        m[i] = beta1 * m[i] + (1 - beta1) * gi;
        v[i] = beta2 * v[i] + (1 - beta2) * gi * gi;
        const mh = m[i] / bc1;
        const vh = v[i] / bc2;
        node.v[i] -= lr * (mh / (Math.sqrt(vh) + eps) + weightDecay * node.v[i]);
      }
    }
    this.step = t;
    return {
      step: t,
      loss,
      bpb,
      lr,
      gradNorm: norm,
      tokens: T - 1,
      ms: Date.now() - started,
    };
  }

  /* ------------------------------- the data ------------------------------- */

  /** The byte length of a piece, for bits per byte: the same denominator the trainer reads. */
  byteLength(id: number): number {
    const tok = this.bundle.tokenizer;
    const piece = tok.pieces[id];
    if (piece === undefined) return 1;
    if (tok.types[id] === "byte") return 1;
    return UTF8.encode(piece).length;
  }

  /** A window of T+1 pieces, drawn at a seeded random offset. The stride is 1, as pretraining reads. */
  sample(ids: Int32Array, T: number): { window: Int32Array; at: number } {
    const span = ids.length - (T + 1);
    const at = span > 0 ? Math.floor(this.rng() * span) : 0;
    if (ids.length >= T + 1) return { window: ids.subarray(at, at + T + 1), at };
    // a corpus shorter than the window: repeat it so the step still has T+1 pieces
    const w = new Int32Array(T + 1);
    for (let i = 0; i < T + 1; i++) w[i] = ids[i % ids.length];
    return { window: w, at: 0 };
  }

  /* ------------------------------- the other lane ------------------------------- */

  /**
   * Lane A: your own weights. A seeded initialisation of the same hull, so two students who type the
   * same seed get the same machine and two who do not get different ones — which is the first thing a
   * pretraining run has to teach: the corpus decides, the seed only decides where you start.
   */
  static fromScratch(bundle: Bundle, settings: Partial<TrainSettings> = {}): BrowserTrainer {
    const seed = settings.seed ?? DEFAULT_SETTINGS.seed;
    return new BrowserTrainer(bundle, randomWeights(bundle, seed), settings);
  }

  /**
   * Greedy generation from a prompt, the way a watcher reads a base model: one piece at a time, no
   * sampling, no KV cache. Sixteen pieces is enough to see whether it is spelling or babbling, and the
   * cache it does not have would be code that cannot be wrong.
   */
  generate(prompt: Int32Array, maxNew: number): Int32Array {
    const out: number[] = Array.from(prompt);
    const V = this.sized.V;
    const eos = this.bundle.tokenizer.eos;
    for (let n = 0; n < maxNew; n++) {
      if (out.length >= this.hull.context) break;
      const ids = Int32Array.from(out);
      const logits = this.forward(ids, ids.length);
      const at = (ids.length - 1) * V;
      let best = 0;
      let bestVal = -Infinity;
      for (let v = 0; v < V; v++) {
        const val = logits.v[at + v];
        if (val > bestVal) {
          bestVal = val;
          best = v;
        }
      }
      out.push(best);
      if (best === eos) break;
    }
    return Int32Array.from(out);
  }

  /**
   * The reading: a few held-out asks, generated, parsed for the move. It counts the calls the model
   * makes and the ones that are right, and keeps a sample of what it said, because a score with no
   * sample is the kind of number this project exists to distrust.
   */
  read(items: Array<{ prompt: string; hours: number }>, tok: Tokenizer, maxNew = 40): Reading {
    const samples: Reading["samples"] = [];
    let calls = 0;
    let correct = 0;
    for (const item of items) {
      const prompt = Int32Array.from(tok.encode(item.prompt));
      const out = this.generate(prompt, maxNew);
      const raw = tok.decode(Array.from(out.slice(prompt.length)));
      // the first action is the move: a call before <end>, or <end> to decline. Text after the first
      // <end> is the model starting the next turn, and reading it would credit a call it never made.
      const endAt = raw.indexOf("<end>");
      const text = endAt >= 0 ? raw.slice(0, endAt + 5) : raw;
      const match = /"hours"\s*:\s*(\d+)/.exec(text);
      const madeCall = match !== null;
      const got = madeCall ? Number(match[1]) : text.includes("<end>") ? 0 : -1;
      if (madeCall) calls++;
      if (got === item.hours) correct++;
      if (samples.length < 3) samples.push({ text: text.trim(), want: item.hours, got });
    }
    return { items: items.length, calls, correct, samples };
  }

  /**
   * The router's answer (18 November): one forward, the token the model would say next. The four boxes are
   * maths, lookup, rule and decline, and the label is a single digit, so classification is one read.
   */
  classify(prompt: Int32Array): number {
    const T = prompt.length;
    if (T === 0) return -1;
    const logits = this.forward(prompt, T);
    const at = (T - 1) * this.sized.V;
    let best = 0;
    let bv = -Infinity;
    for (let v = 0; v < this.sized.V; v++) {
      const x = logits.v[at + v];
      if (x > bv) {
        bv = x;
        best = v;
      }
    }
    return best;
  }

  /**
   * Judge held-out asks by continuation (18 November): for each ask, score the six possible moves by their own
   * pieces and take the lowest. It is the classifier's own method, it costs one forward a candidate rather than
   * forty a generation, and it is what the five-question panel shows changing while post-training runs.
   *
   * One tool only: `news`, with an `hours` argument from the five-window set, or the bare `<end>` that declines.
   * That is the whole task as it is written, and the panel should not pretend otherwise.
   */
  judge(items: Array<{ prompt: string; hours: number }>, tok: Tokenizer): Judgement[] {
    const candidates = [1, 4, 8, 16, 24, 0].map((hours) => ({ hours, ids: Array.from(tok.encode(moveText(hours))) }));
    const V = this.sized.V;
    return items.map((item) => {
      const prompt = Array.from(tok.encode(item.prompt));
      let best = { hours: -1, loss: Infinity };
      for (const candidate of candidates) {
        const ids = prompt.concat(candidate.ids).slice(0, this.hull.context);
        if (ids.length <= prompt.length) continue;
        const T = ids.length;
        const logits = this.forward(Int32Array.from(ids), T);
        let total = 0;
        let count = 0;
        for (let p = prompt.length; p < T; p++) {
          const at = (p - 1) * V;
          const target = ids[p];
          let max = -Infinity;
          for (let v = 0; v < V; v++) if (logits.v[at + v] > max) max = logits.v[at + v];
          let sum = 0;
          for (let v = 0; v < V; v++) sum += Math.exp(logits.v[at + v] - max);
          total += -(logits.v[at + target] - max - Math.log(sum));
          count++;
        }
        const loss = count > 0 ? total / count : Infinity;
        if (loss < best.loss) best = { hours: candidate.hours, loss };
      }
      return {
        ask: item.prompt.split("ask: ").at(-1)?.trim() ?? item.prompt,
        want: item.hours,
        got: best.hours,
        right: best.hours === item.hours,
        loss: best.loss,
      };
    });
  }

  /**
   * The move's loss on held-out asks (18 November): the same cross-entropy the trainer would take, but only on
   * the answer's pieces, and teacher-forced — one forward a turn, no generation. It is the number that should
   * fall while post-training runs, because it is the only held-out measure of the thing the exercise teaches.
   *
   * It is deliberately not the training loss. The training loss is over the whole turn, question boilerplate
   * included, and a model can lower it by learning "place: Australia/Sydney" without learning the clock. This
   * one cannot be lowered that way.
   */
  moveLoss(items: Array<{ prompt: string; hours: number }>, tok: Tokenizer): number {
    const V = this.sized.V;
    let total = 0;
    let count = 0;
    for (const item of items) {
      const prompt = Array.from(tok.encode(item.prompt));
      const gold = Array.from(tok.encode(moveText(item.hours)));
      const ids = prompt.concat(gold).slice(0, this.hull.context);
      if (ids.length <= prompt.length) continue;
      const T = ids.length;
      const logits = this.forward(Int32Array.from(ids), T);
      for (let p = prompt.length; p < T; p++) {
        const at = (p - 1) * V;
        const target = ids[p];
        let max = -Infinity;
        for (let v = 0; v < V; v++) if (logits.v[at + v] > max) max = logits.v[at + v];
        let sum = 0;
        for (let v = 0; v < V; v++) sum += Math.exp(logits.v[at + v] - max);
        total += -(logits.v[at + target] - max - Math.log(sum));
        count++;
      }
    }
    return count > 0 ? total / count : 0;
  }

  /* ------------------------------- the checkpoint ------------------------------- */

  /** The bundle's own byte layout, so `model.ts` (and the parity script) can read the result. */
  save(): Float32Array {
    const out = new Float32Array(this.totalBytes / 4);
    for (const t of this.bundle.tensors) {
      const node = this.params.get(t.name);
      if (node === undefined) continue;
      out.set(node.v, t.offset / 4);
    }
    return out;
  }

  /** Replace the weights in place, e.g. to reload a checkpoint without rebuilding the optimiser. */
  load(weights: Float32Array): void {
    for (const t of this.bundle.tensors) {
      const node = this.params.get(t.name);
      if (node === undefined) continue;
      node.v.set(weights.subarray(t.offset / 4, t.offset / 4 + t.count));
    }
  }

  /** A plain receipt a student can keep: what this run was, and what it is not. */
  receipt(extra: Record<string, unknown> = {}): Record<string, unknown> {
    return {
      kind: "workshop-run",
      bundle: this.bundle.name,
      parameters: this.parameterCount,
      steps: this.step,
      settings: this.settings,
      hull: {
        layers: this.hull.layers,
        width: this.hull.width,
        vocab: this.hull.vocab,
        context: this.hull.context,
        block: this.hull.block,
        feed_forward: this.hull.feed_forward,
      },
      note: "A browser run. float32, one seed, not bit-reproducible across GPUs, and no ledger receipt: it teaches the method, it does not hold a record.",
      ...extra,
    };
  }
}

/** The move a turn should end with: the call, or the bare end that declines. The reading's gold answer. */
export function moveText(hours: number): string {
  return hours > 0
    ? `<tool_call>{"name": "internet.news", "arguments": {"hours": ${hours}}}</tool_call><end>`
    : "<end>";
}

export interface Judgement {
  /** the ask, without the time and place it was wrapped in */
  ask: string;
  want: number;
  got: number;
  right: boolean;
  loss: number;
}

export interface Reading {
  items: number;
  calls: number;
  correct: number;
  samples: Array<{ text: string; want: number; got: number }>;
}

/* -------------------------------------------------------------------------------------------------
 * The recipe: a hull the student chooses, and the tensors that fill it.
 *
 * It is the factory's own shape with two dials — layers and width — and everything else derived from
 * them by the rules the 300k already obeys: two attention heads at half the width each, so attention's
 * width is the model's; a state-space inner width of twice the model's, in heads of 32; sixteen state
 * channels, a four-tap convolution, and a feed-forward of about eight thirds of the width. The
 * parameter count is the sum of the tensors, not a formula, so the number on screen is the number the
 * engine will build.
 * ---------------------------------------------------------------------------------------------- */

export interface Recipe {
  layers: number;
  width: number;
}

interface RecipeShape {
  hull: Hull;
  tensors: Array<{ name: string; shape: number[]; offset: number; count: number }>;
  params: number;
}

/** The shape a recipe makes. Width must be even: attention splits it into two heads of half each. */
export function recipeShape(recipe: Recipe, vocab = 2048, context = 1024): RecipeShape {
  const layers = Math.max(1, Math.round(recipe.layers));
  const W = Math.max(16, Math.round(recipe.width / 2) * 2);
  const heads = 2;
  const hdA = W / 2;
  const D = W;
  const mh = Math.max(1, Math.round((2 * W) / 32));
  const di = mh * 32;
  const N = 16;
  const K = 4;
  const convDim = di + 2 * N;
  const F = Math.max(8, Math.round((8 * W) / 3));

  const hull: Hull = {
    layers,
    width: W,
    heads,
    head_dim: hdA,
    kv_heads: heads,
    vocab,
    context,
    norm: "rmsnorm",
    norm_eps: 1e-5,
    qk_norm: true,
    tied: true,
    positions: "rope",
    rope_base: 10000,
    feed_forward: "swiglu",
    ffn_hidden: F,
    block: "parallel",
    mamba: { d_inner: di, heads: mh, head_dim: 32, d_state: N, d_conv: K },
    plan: Array.from({ length: layers }, () => "parallel"),
  };

  const tensors: RecipeShape["tensors"] = [];
  let offset = 0;
  const add = (name: string, shape: number[]): void => {
    const count = shape.reduce((a, b) => a * b, 1);
    tensors.push({ name, shape, offset, count });
    offset += count * 4;
  };

  add("tok.weight", [vocab, W]);
  add("ln_f.weight", [W]);
  for (let l = 0; l < layers; l++) {
    add(`layers.${l}.attn.k_norm.weight`, [hdA]);
    add(`layers.${l}.attn.proj.weight`, [W, D]);
    add(`layers.${l}.attn.q_norm.weight`, [hdA]);
    add(`layers.${l}.attn.qkv.weight`, [3 * D, W]);
    add(`layers.${l}.ln1.weight`, [W]);
    add(`layers.${l}.ln2.weight`, [W]);
    add(`layers.${l}.mlp.down.weight`, [W, F]);
    add(`layers.${l}.mlp.gate.weight`, [F, W]);
    add(`layers.${l}.mlp.up.weight`, [F, W]);
    add(`layers.${l}.ssm.A_log`, [mh]);
    add(`layers.${l}.ssm.D`, [mh]);
    add(`layers.${l}.ssm.conv_b`, [convDim]);
    add(`layers.${l}.ssm.conv_w`, [convDim, K, 1]);
    add(`layers.${l}.ssm.dt_bias`, [mh]);
    add(`layers.${l}.ssm.in_proj.weight`, [2 * di + 2 * N + mh, W]);
    add(`layers.${l}.ssm.norm.weight`, [di]);
    add(`layers.${l}.ssm.out_proj.weight`, [W, di]);
  }

  return { hull, tensors, params: offset / 4 };
}

/** A bundle the workshop can train: the recipe's hull, the factory's vocabulary, no reference readings. */
export function workshopBundle(base: Bundle, recipe: Recipe): Bundle {
  const shape = recipeShape(recipe, base.hull.vocab, base.hull.context);
  return {
    name: `workshop-${shape.hull.layers}x${shape.hull.width}`,
    params: shape.params,
    hull: shape.hull,
    tensors: shape.tensors,
    tokenizer: base.tokenizer,
    reference: [],
    source: { recipe: { layers: shape.hull.layers, width: shape.hull.width }, from: base.name },
  };
}

/* -------------------------------------------------------------------------------------------------
 * Lane A's weights: a seeded initialisation of every tensor, named so a reader can see the rule.
 * ---------------------------------------------------------------------------------------------- */

/** Box–Muller over the seeded generator: a normal draw, which is what an initialisation wants. */
function normal(rng: () => number, sd: number): number {
  const u = Math.max(rng(), 1e-12);
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * sd;
}

/**
 * Every tensor the bundle carries, filled by its kind:
 *
 *   the embedding and every Linear   N(0, 0.02), the small-model convention
 *   every norm gain                  1
 *   A_log                            log(1..heads), so A = −exp(A_log) starts at −(1..heads)
 *   D                                1
 *   dt_bias                          −3 (softplus ≈ 0.049), a slow step to begin with
 *   the convolution bias             0
 *
 * The offsets are the bundle's, so the result is a `model.bin` the inference path could read.
 */
export function randomWeights(bundle: Bundle, seed: number): Float32Array {
  const rng = mulberry32(seed);
  let bytes = 0;
  for (const t of bundle.tensors) bytes = Math.max(bytes, t.offset + t.count * 4);
  const out = new Float32Array(bytes / 4);
  for (const t of bundle.tensors) {
    const at = t.offset / 4;
    const name = t.name;
    if (name.endsWith("A_log")) {
      for (let i = 0; i < t.count; i++) out[at + i] = Math.log(i + 1);
    } else if (name.endsWith("dt_bias")) {
      for (let i = 0; i < t.count; i++) out[at + i] = -3;
    } else if (name.endsWith("D")) {
      for (let i = 0; i < t.count; i++) out[at + i] = 1;
    } else if (name.endsWith("conv_b")) {
      for (let i = 0; i < t.count; i++) out[at + i] = 0;
    } else if (name.endsWith(".weight") && t.shape.length === 1) {
      for (let i = 0; i < t.count; i++) out[at + i] = 1;
    } else if (name.endsWith(".weight")) {
      for (let i = 0; i < t.count; i++) out[at + i] = normal(rng, 0.02);
    } else {
      for (let i = 0; i < t.count; i++) out[at + i] = normal(rng, 0.02);
    }
  }
  return out;
}

/* -------------------------------------------------------------------------------------------------
 * Hull sizing and the guard
 * ---------------------------------------------------------------------------------------------- */

function sizeOf(h: Hull): Sized {
  const H = h.heads;
  const hd = h.head_dim;
  return {
    W: h.width,
    H,
    hd,
    D: H * hd,
    V: h.vocab,
    F: h.ffn_hidden,
    layers: h.layers,
    di: h.mamba?.d_inner ?? 0,
    mh: h.mamba?.heads ?? 0,
    P: h.mamba?.head_dim ?? 0,
    N: h.mamba?.d_state ?? 0,
    K: h.mamba?.d_conv ?? 0,
    convDim: (h.mamba?.d_inner ?? 0) + 2 * (h.mamba?.d_state ?? 0),
    eps: h.norm_eps,
    ropeBase: h.rope_base,
  };
}

/** The workshop engine is written for one hull. Say so plainly rather than train the wrong thing. */
function assertThisHull(h: Hull): void {
  const bad: string[] = [];
  if (h.norm !== "rmsnorm") bad.push(`norm ${h.norm}`);
  if (h.positions !== "rope") bad.push(`positions ${h.positions}`);
  if (h.feed_forward !== "swiglu") bad.push(`feed_forward ${h.feed_forward}`);
  if (!h.qk_norm) bad.push("qk_norm off");
  if (!h.tied) bad.push("an untied head");
  if (h.mamba === null) bad.push("no mamba block");
  if (h.plan.some((p) => p !== "parallel" && p !== "attn" && p !== "ssm")) bad.push(`plan ${h.plan.join(",")}`);
  if (bad.length) throw new Error(`the workshop engine does not cover this hull: ${bad.join("; ")}`);
}

