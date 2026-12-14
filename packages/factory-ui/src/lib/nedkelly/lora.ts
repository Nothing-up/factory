/**
 * Real in-browser LoRA fine-tuning engine for attention-only Ned Kelly checkpoints
 * (e.g. `9m` 3.36M / 18L×120W and `1m` 1.05M / 4L×128W).
 *
 * Design:
 * - Loads a real pretrained Bundle (`model.json` + `model.bin`) and keeps all base weights frozen.
 * - Attaches rank-`r` LoRA adapters `(A, B)` to `attn.qkv`, `attn.proj`, `mlp.up`, and `mlp.down`
 *   on the top `adaptedLayers` transformer blocks (`B` zero-initialised so step 0 is identical to
 *   the base checkpoint).
 * - Uses exact Frozen Prefix Caching: because layers `0 .. L - K - 1` are frozen, their output
 *   hidden states for each training window are computed once and reused, while every training step
 *   runs exact forward + analytical backward + AdamW through the top `K` LoRA-adapted layers,
 *   final norm, and tied LM head.
 * - Supports full-model greedy / temperature sampling (Before vs. After comparison) and exports
 *   either a lightweight LoRA adapter JSON (~200 KB) or merged `model.bin` weights.
 */

import type { Bundle, Hull } from "./model";
import { Tokenizer } from "./tokenizer";
import { mulberry32 } from "./train";

export interface LoRAConfig {
  /** LoRA rank (default 8). */
  rank: number;
  /** LoRA alpha scaling (default 16 -> scale = alpha / rank = 2.0). */
  alpha: number;
  /** Number of top transformer layers to adapt (default 4, capped at hull.layers). */
  adaptedLayers: number;
  /** Sequence window length in tokens (default 48). */
  contextLen: number;
  /** AdamW learning rate (default 3e-3). */
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  clip: number;
  seed: number;
}

export const DEFAULT_LORA_CONFIG: LoRAConfig = {
  rank: 8,
  alpha: 16,
  adaptedLayers: 4,
  contextLen: 48,
  lr: 3e-3,
  beta1: 0.9,
  beta2: 0.98,
  eps: 1e-8,
  clip: 1.0,
  seed: 7,
};

export interface LoRAStepReading {
  step: number;
  totalSteps: number;
  loss: number;
  bpb: number;
  msPerStep: number;
  tokensPerSec: number;
  sample: string;
}

export interface LoRAAdapterExport {
  format: "thorp-lora-v1";
  baseModel: string;
  baseParams: number;
  trainableParams: number;
  rank: number;
  alpha: number;
  startLayer: number;
  adaptedLayers: number;
  steps: number;
  tensors: Record<string, { shape: [number, number]; values: number[] }>;
}

interface LoRAParam {
  name: string;
  v: Float32Array;
  g: Float32Array;
  m: Float32Array;
  v2: Float32Array;
}

interface LoRAPair {
  /** A: (r, inDim) */
  A: LoRAParam;
  /** B: (outDim, r) */
  B: LoRAParam;
  inDim: number;
  outDim: number;
}

interface LayerLoRA {
  layerIdx: number;
  qkv: LoRAPair;
  proj: LoRAPair;
  mlpUp: LoRAPair;
  mlpDown: LoRAPair;
}

interface CachedWindow {
  ids: Int32Array;
  /** Frozen hidden state entering `startLayer`, shape (T, W). */
  prefixHidden: Float32Array;
  T: number;
}

const UTF8 = new TextEncoder();
const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);

function geluVal(x: number): number {
  return 0.5 * x * (1 + Math.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)));
}

function geluDeriv(x: number): number {
  const c = 0.044715;
  const inner = SQRT_2_OVER_PI * (x + c * x * x * x);
  const t = Math.tanh(inner);
  const sech2 = 1 - t * t;
  const dinner = SQRT_2_OVER_PI * (1 + 3 * c * x * x);
  return 0.5 * (1 + t) + 0.5 * x * sech2 * dinner;
}

function siluVal(x: number): number {
  return x / (1 + Math.exp(-x));
}

function siluDeriv(x: number): number {
  const s = 1 / (1 + Math.exp(-x));
  return s * (1 + x * (1 - s));
}

/**
 * Attention-only LoRA fine-tuning engine.
 */
export class BrowserLoRATrainer {
  readonly bundle: Bundle;
  readonly hull: Hull;
  readonly tokenizer: Tokenizer;
  readonly config: LoRAConfig;
  readonly startLayer: number;
  readonly adaptedLayerCount: number;
  readonly baseParams: number;
  readonly trainableParams: number;

  private readonly weights: Float32Array;
  private readonly baseTensors = new Map<string, Float32Array>();
  private readonly loras: LayerLoRA[] = [];
  private readonly allLoRAParams: LoRAParam[] = [];
  private readonly tokenBytes: Uint8Array;
  private readonly ropeCos: Float32Array;
  private readonly ropeSin: Float32Array;
  private stepCount = 0;
  private stopped = false;

  constructor(bundle: Bundle, weights: Float32Array, config: Partial<LoRAConfig> = {}) {
    if (bundle.hull.mamba !== null || bundle.hull.plan.some((p) => p !== "attn")) {
      throw new Error("BrowserLoRATrainer requires an attention-only bundle (e.g. 1m or 9m)");
    }
    this.bundle = bundle;
    this.hull = bundle.hull;
    this.tokenizer = new Tokenizer(bundle.tokenizer);
    this.weights = weights;

    const adaptedLayers = Math.max(1, Math.min(config.adaptedLayers ?? DEFAULT_LORA_CONFIG.adaptedLayers, bundle.hull.layers));
    this.config = { ...DEFAULT_LORA_CONFIG, ...config, adaptedLayers };
    this.adaptedLayerCount = adaptedLayers;
    this.startLayer = bundle.hull.layers - adaptedLayers;

    let totalBase = 0;
    for (const t of bundle.tensors) {
      this.baseTensors.set(t.name, weights.subarray(t.offset / 4, t.offset / 4 + t.count));
      totalBase += t.count;
    }
    this.baseParams = totalBase;

    // Precompute UTF-8 byte lengths per vocab piece for bits-per-byte reporting.
    this.tokenBytes = new Uint8Array(bundle.hull.vocab);
    for (let id = 0; id < bundle.hull.vocab; id++) {
      const piece = bundle.tokenizer.pieces[id] ?? "";
      const type = bundle.tokenizer.types[id];
      if (type === "byte") this.tokenBytes[id] = 1;
      else if (type === "control" || type === "unknown") this.tokenBytes[id] = 0;
      else this.tokenBytes[id] = UTF8.encode(piece.replace(/\u2581/g, " ")).length;
    }

    // Precompute RoPE cos/sin tables up to context length.
    const maxT = Math.min(bundle.hull.context, 1024);
    const half = bundle.hull.head_dim / 2;
    this.ropeCos = new Float32Array(maxT * half);
    this.ropeSin = new Float32Array(maxT * half);
    for (let t = 0; t < maxT; t++) {
      for (let i = 0; i < half; i++) {
        const freq = 1 / Math.pow(bundle.hull.rope_base, (2 * i) / bundle.hull.head_dim);
        const angle = t * freq;
        this.ropeCos[t * half + i] = Math.cos(angle);
        this.ropeSin[t * half + i] = Math.sin(angle);
      }
    }

    // Initialise LoRA A (scaled Gaussian) and B (zeros) for top K layers.
    const rng = mulberry32(this.config.seed);
    const makePair = (prefix: string, outDim: number, inDim: number): LoRAPair => {
      const r = this.config.rank;
      const aArr = new Float32Array(r * inDim);
      const scale = 1 / Math.sqrt(inDim);
      for (let i = 0; i < aArr.length; i++) {
        const u1 = Math.max(1e-7, rng());
        const u2 = rng();
        aArr[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * scale;
      }
      const A: LoRAParam = {
        name: `${prefix}.lora_A`,
        v: aArr,
        g: new Float32Array(r * inDim),
        m: new Float32Array(r * inDim),
        v2: new Float32Array(r * inDim),
      };
      const B: LoRAParam = {
        name: `${prefix}.lora_B`,
        v: new Float32Array(outDim * r), // zero init -> exact base model at step 0
        g: new Float32Array(outDim * r),
        m: new Float32Array(outDim * r),
        v2: new Float32Array(outDim * r),
      };
      this.allLoRAParams.push(A, B);
      return { A, B, inDim, outDim };
    };

    const W = bundle.hull.width;
    const D = bundle.hull.heads * bundle.hull.head_dim;
    const F = bundle.hull.ffn_hidden;

    for (let l = this.startLayer; l < bundle.hull.layers; l++) {
      this.loras.push({
        layerIdx: l,
        qkv: makePair(`layers.${l}.attn.qkv`, 3 * D, W),
        proj: makePair(`layers.${l}.attn.proj`, W, D),
        mlpUp: makePair(`layers.${l}.mlp.up`, F, W),
        mlpDown: makePair(`layers.${l}.mlp.down`, W, F),
      });
    }

    let trainable = 0;
    for (const p of this.allLoRAParams) trainable += p.v.length;
    this.trainableParams = trainable;
  }

  get steps(): number {
    return this.stepCount;
  }

  get scale(): number {
    return this.config.alpha / this.config.rank;
  }

  stop(): void {
    this.stopped = true;
  }

  resetLoRA(): void {
    this.stepCount = 0;
    const rng = mulberry32(this.config.seed);
    for (const layer of this.loras) {
      for (const pair of [layer.qkv, layer.proj, layer.mlpUp, layer.mlpDown]) {
        const s = 1 / Math.sqrt(pair.inDim);
        for (let i = 0; i < pair.A.v.length; i++) {
          const u1 = Math.max(1e-7, rng());
          const u2 = rng();
          pair.A.v[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * s;
        }
        pair.A.g.fill(0);
        pair.A.m.fill(0);
        pair.A.v2.fill(0);
        pair.B.v.fill(0);
        pair.B.g.fill(0);
        pair.B.m.fill(0);
        pair.B.v2.fill(0);
      }
    }
  }

  private base(name: string): Float32Array {
    const t = this.baseTensors.get(name);
    if (!t) throw new Error(`Missing tensor ${name}`);
    return t;
  }

  /* -----------------------------------------------------------------------------------------------
   * Forward helpers (inference & frozen prefix)
   * -------------------------------------------------------------------------------------------- */

  private normForward(x: Float32Array, w: Float32Array, T: number, W: number): {
    y: Float32Array;
    invStd: Float32Array;
    mean?: Float32Array;
  } {
    const y = new Float32Array(T * W);
    const invStd = new Float32Array(T);
    const eps = this.hull.norm_eps;
    if (this.hull.norm === "layernorm") {
      const mean = new Float32Array(T);
      for (let t = 0; t < T; t++) {
        const at = t * W;
        let m = 0;
        for (let c = 0; c < W; c++) m += x[at + c];
        m /= W;
        mean[t] = m;
        let v = 0;
        for (let c = 0; c < W; c++) {
          const d = x[at + c] - m;
          v += d * d;
        }
        const inv = 1 / Math.sqrt(v / W + eps);
        invStd[t] = inv;
        for (let c = 0; c < W; c++) y[at + c] = (x[at + c] - m) * inv * w[c];
      }
      return { y, invStd, mean };
    }
    // RMSNorm
    for (let t = 0; t < T; t++) {
      const at = t * W;
      let ss = 0;
      for (let c = 0; c < W; c++) ss += x[at + c] * x[at + c];
      const inv = 1 / Math.sqrt(ss / W + eps);
      invStd[t] = inv;
      for (let c = 0; c < W; c++) y[at + c] = x[at + c] * inv * w[c];
    }
    return { y, invStd };
  }

  private normBackward(
    dy: Float32Array,
    x: Float32Array,
    w: Float32Array,
    invStd: Float32Array,
    mean: Float32Array | undefined,
    T: number,
    W: number,
  ): Float32Array {
    const dx = new Float32Array(T * W);
    if (this.hull.norm === "layernorm" && mean) {
      for (let t = 0; t < T; t++) {
        const at = t * W;
        const m = mean[t];
        const inv = invStd[t];
        let sumDyW = 0;
        let sumDyWXhat = 0;
        for (let c = 0; c < W; c++) {
          const dyw = dy[at + c] * w[c];
          const xhat = (x[at + c] - m) * inv;
          sumDyW += dyw;
          sumDyWXhat += dyw * xhat;
        }
        for (let c = 0; c < W; c++) {
          const dyw = dy[at + c] * w[c];
          const xhat = (x[at + c] - m) * inv;
          dx[at + c] = (inv / W) * (W * dyw - sumDyW - xhat * sumDyWXhat);
        }
      }
      return dx;
    }
    // RMSNorm backward
    for (let t = 0; t < T; t++) {
      const at = t * W;
      const inv = invStd[t];
      let dot = 0;
      for (let c = 0; c < W; c++) dot += dy[at + c] * w[c] * x[at + c];
      const coeff = (dot * inv * inv * inv) / W;
      for (let c = 0; c < W; c++) {
        dx[at + c] = dy[at + c] * w[c] * inv - x[at + c] * coeff;
      }
    }
    return dx;
  }

  /** Row-major matmul: Y(T, O) = X(T, I) @ W(O, I)^T */
  private linearForward(
    x: Float32Array,
    W: Float32Array,
    T: number,
    I: number,
    O: number,
    lora?: LoRAPair,
  ): { y: Float32Array; hLora?: Float32Array } {
    const y = new Float32Array(T * O);
    for (let t = 0; t < T; t++) {
      const xOff = t * I;
      const yOff = t * O;
      for (let o = 0; o < O; o++) {
        const wOff = o * I;
        let s = 0;
        for (let i = 0; i < I; i++) s += x[xOff + i] * W[wOff + i];
        y[yOff + o] = s;
      }
    }
    if (!lora) return { y };

    const r = this.config.rank;
    const sc = this.scale;
    const hLora = new Float32Array(T * r);
    const A = lora.A.v;
    const B = lora.B.v;
    for (let t = 0; t < T; t++) {
      const xOff = t * I;
      const hOff = t * r;
      for (let k = 0; k < r; k++) {
        const aOff = k * I;
        let s = 0;
        for (let i = 0; i < I; i++) s += x[xOff + i] * A[aOff + i];
        hLora[hOff + k] = s;
      }
      const yOff = t * O;
      for (let o = 0; o < O; o++) {
        const bOff = o * r;
        let s = 0;
        for (let k = 0; k < r; k++) s += hLora[hOff + k] * B[bOff + k];
        y[yOff + o] += sc * s;
      }
    }
    return { y, hLora };
  }

  /** Backward through Y = X @ W^T + scale * (X @ A^T) @ B^T. Accumulates dA, dB; returns dX. */
  private linearBackward(
    dy: Float32Array,
    x: Float32Array,
    W: Float32Array,
    T: number,
    I: number,
    O: number,
    lora?: LoRAPair,
    hLora?: Float32Array,
  ): Float32Array {
    const dx = new Float32Array(T * I);
    // dX_base = dY @ W
    for (let t = 0; t < T; t++) {
      const yOff = t * O;
      const xOff = t * I;
      for (let o = 0; o < O; o++) {
        const g = dy[yOff + o];
        if (g === 0) continue;
        const wOff = o * I;
        for (let i = 0; i < I; i++) dx[xOff + i] += g * W[wOff + i];
      }
    }

    if (lora && hLora) {
      const r = this.config.rank;
      const sc = this.scale;
      const A = lora.A.v;
      const B = lora.B.v;
      const gA = lora.A.g;
      const gB = lora.B.g;
      const dh = new Float32Array(T * r);

      // dB += scale * dY^T @ hLora ; dh = scale * dY @ B
      for (let t = 0; t < T; t++) {
        const yOff = t * O;
        const hOff = t * r;
        for (let o = 0; o < O; o++) {
          const g = dy[yOff + o] * sc;
          if (g === 0) continue;
          const bOff = o * r;
          for (let k = 0; k < r; k++) {
            gB[bOff + k] += g * hLora[hOff + k];
            dh[hOff + k] += g * B[bOff + k];
          }
        }
      }

      // dA += dh^T @ X ; dX += dh @ A
      for (let t = 0; t < T; t++) {
        const hOff = t * r;
        const xOff = t * I;
        for (let k = 0; k < r; k++) {
          const g = dh[hOff + k];
          if (g === 0) continue;
          const aOff = k * I;
          for (let i = 0; i < I; i++) {
            gA[aOff + i] += g * x[xOff + i];
            dx[xOff + i] += g * A[aOff + i];
          }
        }
      }
    }
    return dx;
  }

  private applyRopeInPlace(qkv: Float32Array, T: number, offset: number, invert = false): void {
    const H = this.hull.heads;
    const hd = this.hull.head_dim;
    const half = hd / 2;
    const stride = 3 * H * hd;
    for (let t = 0; t < T; t++) {
      const rOff = t * half;
      for (let h = 0; h < H; h++) {
        const base = t * stride + offset + h * hd;
        for (let i = 0; i < half; i++) {
          const c = this.ropeCos[rOff + i];
          const s = invert ? -this.ropeSin[rOff + i] : this.ropeSin[rOff + i];
          const x0 = qkv[base + i];
          const x1 = qkv[base + half + i];
          qkv[base + i] = x0 * c - x1 * s;
          qkv[base + half + i] = x0 * s + x1 * c;
        }
      }
    }
  }

  /** Runs a single frozen transformer layer forward (no tape). */
  private forwardLayerFrozen(l: number, x: Float32Array, T: number): Float32Array {
    const W = this.hull.width;
    const H = this.hull.heads;
    const hd = this.hull.head_dim;
    const D = H * hd;
    const F = this.hull.ffn_hidden;
    const stride = 3 * D;

    const { y: n1 } = this.normForward(x, this.base(`layers.${l}.ln1.weight`), T, W);
    const { y: qkv } = this.linearForward(n1, this.base(`layers.${l}.attn.qkv.weight`), T, W, stride);
    if (this.hull.positions === "rope") {
      this.applyRopeInPlace(qkv, T, 0, false);
      this.applyRopeInPlace(qkv, T, D, false);
    }

    const attnOut = new Float32Array(T * D);
    const invSqrtHd = 1 / Math.sqrt(hd);
    const scores = new Float32Array(T);
    for (let h = 0; h < H; h++) {
      const hOff = h * hd;
      for (let t = 0; t < T; t++) {
        const qBase = t * stride + hOff;
        let maxS = -Infinity;
        for (let s = 0; s <= t; s++) {
          const kBase = s * stride + D + hOff;
          let dot = 0;
          for (let d = 0; d < hd; d++) dot += qkv[qBase + d] * qkv[kBase + d];
          const sc = dot * invSqrtHd;
          scores[s] = sc;
          if (sc > maxS) maxS = sc;
        }
        let sum = 0;
        for (let s = 0; s <= t; s++) {
          const e = Math.exp(scores[s] - maxS);
          scores[s] = e;
          sum += e;
        }
        const inv = 1 / sum;
        const outBase = t * D + hOff;
        for (let s = 0; s <= t; s++) {
          const p = scores[s] * inv;
          const vBase = s * stride + 2 * D + hOff;
          for (let d = 0; d < hd; d++) attnOut[outBase + d] += p * qkv[vBase + d];
        }
      }
    }

    const { y: proj } = this.linearForward(attnOut, this.base(`layers.${l}.attn.proj.weight`), T, D, W);
    const x1 = new Float32Array(T * W);
    for (let i = 0; i < x1.length; i++) x1[i] = x[i] + proj[i];

    const { y: n2 } = this.normForward(x1, this.base(`layers.${l}.ln2.weight`), T, W);
    let hidden: Float32Array;
    if (this.hull.feed_forward === "swiglu") {
      const { y: g } = this.linearForward(n2, this.base(`layers.${l}.mlp.gate.weight`), T, W, F);
      const { y: u } = this.linearForward(n2, this.base(`layers.${l}.mlp.up.weight`), T, W, F);
      hidden = new Float32Array(T * F);
      for (let i = 0; i < hidden.length; i++) hidden[i] = siluVal(g[i]) * u[i];
    } else {
      const { y: u } = this.linearForward(n2, this.base(`layers.${l}.mlp.up.weight`), T, W, F);
      hidden = new Float32Array(T * F);
      for (let i = 0; i < hidden.length; i++) hidden[i] = geluVal(u[i]);
    }

    const { y: down } = this.linearForward(hidden, this.base(`layers.${l}.mlp.down.weight`), T, F, W);
    const x2 = new Float32Array(T * W);
    for (let i = 0; i < x2.length; i++) x2[i] = x1[i] + down[i];
    return x2;
  }

  private embed(ids: Int32Array | number[], T: number): Float32Array {
    const W = this.hull.width;
    const tok = this.base("tok.weight");
    const x = new Float32Array(T * W);
    for (let t = 0; t < T; t++) {
      const off = ids[t] * W;
      x.set(tok.subarray(off, off + W), t * W);
    }
    return x;
  }

  private runFrozenPrefix(ids: Int32Array, T: number): Float32Array {
    let x = this.embed(ids, T);
    for (let l = 0; l < this.startLayer; l++) {
      x = this.forwardLayerFrozen(l, x, T);
    }
    return x;
  }

  /**
   * Exact forward + backward over the top `adaptedLayers` LoRA layers + `ln_f` + tied head,
   * starting from `prefixHidden` (output of layer `startLayer - 1`).
   */
  lossAndBackwardFromPrefix(
    prefixHidden: Float32Array,
    targets: Int32Array,
    T: number,
  ): { loss: number; bpb: number } {
    const W = this.hull.width;
    const H = this.hull.heads;
    const hd = this.hull.head_dim;
    const D = H * hd;
    const F = this.hull.ffn_hidden;
    const V = this.hull.vocab;
    const stride = 3 * D;
    const invSqrtHd = 1 / Math.sqrt(hd);
    const swiglu = this.hull.feed_forward === "swiglu";

    // Zero LoRA grads
    for (const p of this.allLoRAParams) p.g.fill(0);

    // Forward cache per adapted layer
    interface LayerCache {
      lora: LayerLoRA;
      xIn: Float32Array;
      n1: Float32Array;
      n1Inv: Float32Array;
      n1Mean?: Float32Array;
      qkv: Float32Array;
      qkvLoraH: Float32Array;
      probs: Float32Array; // H * T * T
      attnOut: Float32Array;
      projLoraH: Float32Array;
      xMid: Float32Array;
      n2: Float32Array;
      n2Inv: Float32Array;
      n2Mean?: Float32Array;
      gatePre?: Float32Array;
      upPre: Float32Array;
      upLoraH: Float32Array;
      hidden: Float32Array;
      downLoraH: Float32Array;
    }

    const caches: LayerCache[] = [];
    let x = prefixHidden;

    for (const lora of this.loras) {
      const l = lora.layerIdx;
      const xIn = x;
      const ln1 = this.normForward(xIn, this.base(`layers.${l}.ln1.weight`), T, W);
      const qkvRes = this.linearForward(ln1.y, this.base(`layers.${l}.attn.qkv.weight`), T, W, stride, lora.qkv);
      const qkv = qkvRes.y;
      if (this.hull.positions === "rope") {
        this.applyRopeInPlace(qkv, T, 0, false);
        this.applyRopeInPlace(qkv, T, D, false);
      }

      const probs = new Float32Array(H * T * T);
      const attnOut = new Float32Array(T * D);
      for (let h = 0; h < H; h++) {
        const hOff = h * hd;
        const pHead = h * T * T;
        for (let t = 0; t < T; t++) {
          const qBase = t * stride + hOff;
          const pRow = pHead + t * T;
          let maxS = -Infinity;
          for (let s = 0; s <= t; s++) {
            const kBase = s * stride + D + hOff;
            let dot = 0;
            for (let d = 0; d < hd; d++) dot += qkv[qBase + d] * qkv[kBase + d];
            const sc = dot * invSqrtHd;
            probs[pRow + s] = sc;
            if (sc > maxS) maxS = sc;
          }
          let sum = 0;
          for (let s = 0; s <= t; s++) {
            const e = Math.exp(probs[pRow + s] - maxS);
            probs[pRow + s] = e;
            sum += e;
          }
          const inv = 1 / sum;
          const outBase = t * D + hOff;
          for (let s = 0; s <= t; s++) {
            const p = probs[pRow + s] * inv;
            probs[pRow + s] = p;
            const vBase = s * stride + 2 * D + hOff;
            for (let d = 0; d < hd; d++) attnOut[outBase + d] += p * qkv[vBase + d];
          }
        }
      }

      const projRes = this.linearForward(attnOut, this.base(`layers.${l}.attn.proj.weight`), T, D, W, lora.proj);
      const xMid = new Float32Array(T * W);
      for (let i = 0; i < xMid.length; i++) xMid[i] = xIn[i] + projRes.y[i];

      const ln2 = this.normForward(xMid, this.base(`layers.${l}.ln2.weight`), T, W);
      let gatePre: Float32Array | undefined;
      const upRes = this.linearForward(ln2.y, this.base(`layers.${l}.mlp.up.weight`), T, W, F, lora.mlpUp);
      const hidden = new Float32Array(T * F);
      if (swiglu) {
        gatePre = this.linearForward(ln2.y, this.base(`layers.${l}.mlp.gate.weight`), T, W, F).y;
        for (let i = 0; i < hidden.length; i++) hidden[i] = siluVal(gatePre[i]) * upRes.y[i];
      } else {
        for (let i = 0; i < hidden.length; i++) hidden[i] = geluVal(upRes.y[i]);
      }

      const downRes = this.linearForward(hidden, this.base(`layers.${l}.mlp.down.weight`), T, F, W, lora.mlpDown);
      const xOut = new Float32Array(T * W);
      for (let i = 0; i < xOut.length; i++) xOut[i] = xMid[i] + downRes.y[i];

      caches.push({
        lora,
        xIn,
        n1: ln1.y,
        n1Inv: ln1.invStd,
        n1Mean: ln1.mean,
        qkv,
        qkvLoraH: qkvRes.hLora!,
        probs,
        attnOut,
        projLoraH: projRes.hLora!,
        xMid,
        n2: ln2.y,
        n2Inv: ln2.invStd,
        n2Mean: ln2.mean,
        gatePre,
        upPre: upRes.y,
        upLoraH: upRes.hLora!,
        hidden,
        downLoraH: downRes.hLora!,
      });
      x = xOut;
    }

    // Final norm + tied head
    const lnf = this.normForward(x, this.base("ln_f.weight"), T, W);
    const tokW = this.base("tok.weight");
    const { y: logits } = this.linearForward(lnf.y, tokW, T, W, V);

    // Cross-entropy loss + dLogits
    const dLogits = new Float32Array(T * V);
    const count = T - 1;
    let nats = 0;
    let totalBytes = 0;
    for (let t = 0; t < count; t++) {
      const at = t * V;
      let maxL = -Infinity;
      for (let v = 0; v < V; v++) if (logits[at + v] > maxL) maxL = logits[at + v];
      let sum = 0;
      for (let v = 0; v < V; v++) sum += Math.exp(logits[at + v] - maxL);
      const target = targets[t];
      nats += -(logits[at + target] - maxL - Math.log(sum));
      totalBytes += Math.max(1, this.tokenBytes[target]);
      const invSum = 1 / sum;
      for (let v = 0; v < V; v++) dLogits[at + v] = (Math.exp(logits[at + v] - maxL) * invSum) / count;
      dLogits[at + target] -= 1 / count;
    }

    // Backward through tied head + ln_f
    const dLnfY = this.linearBackward(dLogits, lnf.y, tokW, T, W, V);
    let dx = this.normBackward(dLnfY, x, this.base("ln_f.weight"), lnf.invStd, lnf.mean, T, W);

    // Backward through adapted layers in reverse
    for (let ci = caches.length - 1; ci >= 0; ci--) {
      const c = caches[ci];
      const l = c.lora.layerIdx;

      // Residual 2: xOut = xMid + down
      const dHidden = this.linearBackward(
        dx,
        c.hidden,
        this.base(`layers.${l}.mlp.down.weight`),
        T,
        F,
        W,
        c.lora.mlpDown,
        c.downLoraH,
      );

      let dN2: Float32Array;
      if (swiglu && c.gatePre) {
        const dGate = new Float32Array(T * F);
        const dUp = new Float32Array(T * F);
        for (let i = 0; i < dHidden.length; i++) {
          dGate[i] = dHidden[i] * c.upPre[i] * siluDeriv(c.gatePre[i]);
          dUp[i] = dHidden[i] * siluVal(c.gatePre[i]);
        }
        const dN2Gate = this.linearBackward(dGate, c.n2, this.base(`layers.${l}.mlp.gate.weight`), T, W, F);
        const dN2Up = this.linearBackward(dUp, c.n2, this.base(`layers.${l}.mlp.up.weight`), T, W, F, c.lora.mlpUp, c.upLoraH);
        dN2 = new Float32Array(T * W);
        for (let i = 0; i < dN2.length; i++) dN2[i] = dN2Gate[i] + dN2Up[i];
      } else {
        const dUp = new Float32Array(T * F);
        for (let i = 0; i < dHidden.length; i++) dUp[i] = dHidden[i] * geluDeriv(c.upPre[i]);
        dN2 = this.linearBackward(dUp, c.n2, this.base(`layers.${l}.mlp.up.weight`), T, W, F, c.lora.mlpUp, c.upLoraH);
      }

      const dXMidFromMlp = this.normBackward(dN2, c.xMid, this.base(`layers.${l}.ln2.weight`), c.n2Inv, c.n2Mean, T, W);
      const dXMid = new Float32Array(T * W);
      for (let i = 0; i < dXMid.length; i++) dXMid[i] = dx[i] + dXMidFromMlp[i];

      // Residual 1: xMid = xIn + proj(attn)
      const dAttnOut = this.linearBackward(
        dXMid,
        c.attnOut,
        this.base(`layers.${l}.attn.proj.weight`),
        T,
        D,
        W,
        c.lora.proj,
        c.projLoraH,
      );

      // Causal attention backward
      const dQkv = new Float32Array(T * stride);
      for (let h = 0; h < H; h++) {
        const hOff = h * hd;
        const pHead = h * T * T;
        for (let t = 0; t < T; t++) {
          const outBase = t * D + hOff;
          const pRow = pHead + t * T;
          const qBase = t * stride + hOff;
          // dP[s] = sum_d dAttnOut[t,d] * V[s,d]
          let dotDP = 0;
          const dP = new Float32Array(t + 1);
          for (let s = 0; s <= t; s++) {
            const p = c.probs[pRow + s];
            const vBase = s * stride + 2 * D + hOff;
            let dp = 0;
            for (let d = 0; d < hd; d++) {
              dp += dAttnOut[outBase + d] * c.qkv[vBase + d];
              dQkv[vBase + d] += p * dAttnOut[outBase + d];
            }
            dP[s] = dp;
            dotDP += dp * p;
          }
          for (let s = 0; s <= t; s++) {
            const dScore = c.probs[pRow + s] * (dP[s] - dotDP) * invSqrtHd;
            const kBase = s * stride + D + hOff;
            for (let d = 0; d < hd; d++) {
              dQkv[qBase + d] += dScore * c.qkv[kBase + d];
              dQkv[kBase + d] += dScore * c.qkv[qBase + d];
            }
          }
        }
      }

      if (this.hull.positions === "rope") {
        this.applyRopeInPlace(dQkv, T, 0, true);
        this.applyRopeInPlace(dQkv, T, D, true);
      }

      const dN1 = this.linearBackward(
        dQkv,
        c.n1,
        this.base(`layers.${l}.attn.qkv.weight`),
        T,
        W,
        stride,
        c.lora.qkv,
        c.qkvLoraH,
      );
      const dXInFromAttn = this.normBackward(dN1, c.xIn, this.base(`layers.${l}.ln1.weight`), c.n1Inv, c.n1Mean, T, W);
      dx = new Float32Array(T * W);
      for (let i = 0; i < dx.length; i++) dx[i] = dXMid[i] + dXInFromAttn[i];
    }

    const loss = nats / count;
    const bpb = totalBytes > 0 ? nats / (totalBytes * Math.LN2) : loss / Math.LN2;
    return { loss, bpb };
  }

  /** AdamW step over LoRA A/B matrices only (with global gradient norm clip). */
  optimizerStep(): void {
    this.stepCount++;
    let normSq = 0;
    for (const p of this.allLoRAParams) {
      for (let i = 0; i < p.g.length; i++) normSq += p.g[i] * p.g[i];
    }
    const norm = Math.sqrt(normSq);
    const clipScale = norm > this.config.clip ? this.config.clip / norm : 1;

    const { lr, beta1, beta2, eps } = this.config;
    const bc1 = 1 - Math.pow(beta1, this.stepCount);
    const bc2 = 1 - Math.pow(beta2, this.stepCount);

    for (const p of this.allLoRAParams) {
      for (let i = 0; i < p.v.length; i++) {
        const g = p.g[i] * clipScale;
        const m = beta1 * p.m[i] + (1 - beta1) * g;
        const v = beta2 * p.v2[i] + (1 - beta2) * g * g;
        p.m[i] = m;
        p.v2[i] = v;
        p.v[i] -= (lr * (m / bc1)) / (Math.sqrt(v / bc2) + eps);
      }
    }
  }

  /** Full-model forward pass (all L layers, with live LoRA deltas applied) returning last-token logits. */
  forwardLastWithLoRA(ids: number[]): Float32Array {
    const T = ids.length;
    const W = this.hull.width;
    const H = this.hull.heads;
    const hd = this.hull.head_dim;
    const D = H * hd;
    const F = this.hull.ffn_hidden;
    const V = this.hull.vocab;
    const stride = 3 * D;
    const invSqrtHd = 1 / Math.sqrt(hd);
    const swiglu = this.hull.feed_forward === "swiglu";

    const idArr = Int32Array.from(ids);
    let x = this.runFrozenPrefix(idArr, T);

    for (const lora of this.loras) {
      const l = lora.layerIdx;
      const { y: n1 } = this.normForward(x, this.base(`layers.${l}.ln1.weight`), T, W);
      const { y: qkv } = this.linearForward(n1, this.base(`layers.${l}.attn.qkv.weight`), T, W, stride, lora.qkv);
      if (this.hull.positions === "rope") {
        this.applyRopeInPlace(qkv, T, 0, false);
        this.applyRopeInPlace(qkv, T, D, false);
      }

      const attnOut = new Float32Array(T * D);
      const scores = new Float32Array(T);
      for (let h = 0; h < H; h++) {
        const hOff = h * hd;
        for (let t = 0; t < T; t++) {
          const qBase = t * stride + hOff;
          let maxS = -Infinity;
          for (let s = 0; s <= t; s++) {
            const kBase = s * stride + D + hOff;
            let dot = 0;
            for (let d = 0; d < hd; d++) dot += qkv[qBase + d] * qkv[kBase + d];
            const sc = dot * invSqrtHd;
            scores[s] = sc;
            if (sc > maxS) maxS = sc;
          }
          let sum = 0;
          for (let s = 0; s <= t; s++) {
            const e = Math.exp(scores[s] - maxS);
            scores[s] = e;
            sum += e;
          }
          const inv = 1 / sum;
          const outBase = t * D + hOff;
          for (let s = 0; s <= t; s++) {
            const p = scores[s] * inv;
            const vBase = s * stride + 2 * D + hOff;
            for (let d = 0; d < hd; d++) attnOut[outBase + d] += p * qkv[vBase + d];
          }
        }
      }

      const { y: proj } = this.linearForward(attnOut, this.base(`layers.${l}.attn.proj.weight`), T, D, W, lora.proj);
      const x1 = new Float32Array(T * W);
      for (let i = 0; i < x1.length; i++) x1[i] = x[i] + proj[i];

      const { y: n2 } = this.normForward(x1, this.base(`layers.${l}.ln2.weight`), T, W);
      let hidden: Float32Array;
      if (swiglu) {
        const { y: g } = this.linearForward(n2, this.base(`layers.${l}.mlp.gate.weight`), T, W, F);
        const { y: u } = this.linearForward(n2, this.base(`layers.${l}.mlp.up.weight`), T, W, F, lora.mlpUp);
        hidden = new Float32Array(T * F);
        for (let i = 0; i < hidden.length; i++) hidden[i] = siluVal(g[i]) * u[i];
      } else {
        const { y: u } = this.linearForward(n2, this.base(`layers.${l}.mlp.up.weight`), T, W, F, lora.mlpUp);
        hidden = new Float32Array(T * F);
        for (let i = 0; i < hidden.length; i++) hidden[i] = geluVal(u[i]);
      }

      const { y: down } = this.linearForward(hidden, this.base(`layers.${l}.mlp.down.weight`), T, F, W, lora.mlpDown);
      const x2 = new Float32Array(T * W);
      for (let i = 0; i < x2.length; i++) x2[i] = x1[i] + down[i];
      x = x2;
    }

    // Norm last token only
    const lastRow = x.subarray((T - 1) * W, T * W);
    const { y: lastNormed } = this.normForward(lastRow, this.base("ln_f.weight"), 1, W);
    const tokW = this.base("tok.weight");
    const logits = new Float32Array(V);
    for (let v = 0; v < V; v++) {
      const off = v * W;
      let s = 0;
      for (let i = 0; i < W; i++) s += lastNormed[i] * tokW[off + i];
      logits[v] = s;
    }
    return logits;
  }

  /** Greedy generation from a text prompt using the live LoRA-adapted full model. */
  generateGreedy(prompt: string, maxNewTokens = 32): string {
    const ids = this.tokenizer.encode(prompt);
    if (ids.length === 0) ids.push(this.tokenizer.spec.bos || 1);
    const generated: number[] = [];
    const maxCtx = Math.min(this.hull.context - 1, 256);

    for (let i = 0; i < maxNewTokens; i++) {
      const ctx = ids.length > maxCtx ? ids.slice(ids.length - maxCtx) : ids;
      const logits = this.forwardLastWithLoRA(ctx);
      let bestId = 0;
      let bestVal = -Infinity;
      for (let v = 0; v < logits.length; v++) {
        if (logits[v] > bestVal) {
          bestVal = logits[v];
          bestId = v;
        }
      }
      ids.push(bestId);
      generated.push(bestId);
      if (bestId === this.tokenizer.spec.eos) break;
    }
    return this.tokenizer.decode(generated);
  }

  /** Build cached frozen-prefix windows from user text. */
  prepareWindows(corpusText: string): CachedWindow[] {
    const tokens = this.tokenizer.encode(corpusText.trim());
    if (tokens.length < 4) {
      throw new Error("Please provide at least a couple of sentences to fine-tune on.");
    }
    const winLen = Math.min(this.config.contextLen, tokens.length - 1);
    const stride = Math.max(8, Math.floor(winLen / 2));
    const windows: CachedWindow[] = [];

    for (let start = 0; start + winLen < tokens.length && windows.length < 24; start += stride) {
      const slice = Int32Array.from(tokens.slice(start, start + winLen + 1));
      const ids = slice.subarray(0, winLen);
      const prefixHidden = this.runFrozenPrefix(ids, winLen);
      windows.push({ ids: slice, prefixHidden, T: winLen });
    }
    if (windows.length === 0) {
      const slice = Int32Array.from(tokens);
      const T = slice.length - 1;
      const prefixHidden = this.runFrozenPrefix(slice.subarray(0, T), T);
      windows.push({ ids: slice, prefixHidden, T });
    }
    return windows;
  }

  /** Run `totalSteps` of live LoRA fine-tuning, yielding to the browser paint loop between steps. */
  async runSteps(
    corpusText: string,
    totalSteps: number,
    samplePrompt: string,
    onStep: (reading: LoRAStepReading) => void,
  ): Promise<void> {
    this.stopped = false;
    const windows = this.prepareWindows(corpusText);

    for (let step = 1; step <= totalSteps; step++) {
      if (this.stopped) break;
      const t0 = performance.now();
      const win = windows[(step - 1) % windows.length];
      const targets = win.ids.subarray(1, win.T + 1);
      const { loss, bpb } = this.lossAndBackwardFromPrefix(win.prefixHidden, targets, win.T);
      this.optimizerStep();
      const elapsedMs = Math.max(1, performance.now() - t0);

      const sample =
        step === 1 || step % 10 === 0 || step === totalSteps
          ? this.generateGreedy(samplePrompt, 28)
          : "";

      onStep({
        step,
        totalSteps,
        loss: Number(loss.toFixed(4)),
        bpb: Number(bpb.toFixed(3)),
        msPerStep: Number(elapsedMs.toFixed(1)),
        tokensPerSec: Math.round((win.T * 1000) / elapsedMs),
        sample,
      });

      await new Promise((r) => setTimeout(r, 0));
    }
  }

  /** Export the trained LoRA adapter as a lightweight JSON object (~200 KB). */
  exportAdapter(): LoRAAdapterExport {
    const tensors: Record<string, { shape: [number, number]; values: number[] }> = {};
    const r = this.config.rank;
    for (const layer of this.loras) {
      for (const pair of [layer.qkv, layer.proj, layer.mlpUp, layer.mlpDown]) {
        tensors[pair.A.name] = {
          shape: [r, pair.inDim],
          values: Array.from(pair.A.v, (x) => Number(x.toFixed(6))),
        };
        tensors[pair.B.name] = {
          shape: [pair.outDim, r],
          values: Array.from(pair.B.v, (x) => Number(x.toFixed(6))),
        };
      }
    }
    return {
      format: "thorp-lora-v1",
      baseModel: this.bundle.name,
      baseParams: this.baseParams,
      trainableParams: this.trainableParams,
      rank: this.config.rank,
      alpha: this.config.alpha,
      startLayer: this.startLayer,
      adaptedLayers: this.adaptedLayerCount,
      steps: this.stepCount,
      tensors,
    };
  }

  /** Bake `W' = W + (alpha/r) * B @ A` into a copy of `model.bin` ready for `NedKelly` / `GPUNedKelly`. */
  exportMergedWeights(): Float32Array {
    const merged = new Float32Array(this.weights);
    const r = this.config.rank;
    const sc = this.scale;
    const byName = new Map(this.bundle.tensors.map((t) => [t.name, t]));

    const mergePair = (tensorName: string, pair: LoRAPair) => {
      const ref = byName.get(tensorName);
      if (!ref) return;
      const start = ref.offset / 4;
      const A = pair.A.v;
      const B = pair.B.v;
      for (let o = 0; o < pair.outDim; o++) {
        const rowStart = start + o * pair.inDim;
        const bOff = o * r;
        for (let i = 0; i < pair.inDim; i++) {
          let delta = 0;
          for (let k = 0; k < r; k++) delta += B[bOff + k] * A[k * pair.inDim + i];
          merged[rowStart + i] += sc * delta;
        }
      }
    };

    for (const layer of this.loras) {
      const l = layer.layerIdx;
      mergePair(`layers.${l}.attn.qkv.weight`, layer.qkv);
      mergePair(`layers.${l}.attn.proj.weight`, layer.proj);
      mergePair(`layers.${l}.mlp.up.weight`, layer.mlpUp);
      mergePair(`layers.${l}.mlp.down.weight`, layer.mlpDown);
    }
    return merged;
  }
}

export interface DownloadProgress {
  loadedBytes: number;
  totalBytes: number;
  percent: number;
}

/** Fetch a public Ned Kelly bundle (`1m` or `9m`) from `/models/<id>/` with streaming progress. */
export async function loadAttentionBundle(
  modelId: "9m" | "1m",
  onProgress?: (p: DownloadProgress) => void,
): Promise<{
  bundle: Bundle;
  weights: Float32Array;
}> {
  const [metaRes, binRes] = await Promise.all([
    fetch(`/models/${modelId}/model.json`),
    fetch(`/models/${modelId}/model.bin`),
  ]);
  if (!metaRes.ok || !binRes.ok) {
    throw new Error(`Failed to load /models/${modelId} checkpoint (${metaRes.status}/${binRes.status})`);
  }
  const bundle = (await metaRes.json()) as Bundle;

  const contentLen = Number(binRes.headers.get("content-length") || 0);
  const expectedTotal = contentLen || (modelId === "9m" ? 13_442_400 : 4_198_912);

  if (binRes.body && onProgress) {
    const reader = binRes.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress({
          loadedBytes: loaded,
          totalBytes: Math.max(expectedTotal, loaded),
          percent: Math.min(100, Math.round((loaded / Math.max(expectedTotal, loaded)) * 100)),
        });
      }
    }
    const merged = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.byteLength;
    }
    return { bundle, weights: new Float32Array(merged.buffer, merged.byteOffset, merged.byteLength / 4) };
  }

  const buf = await binRes.arrayBuffer();
  onProgress?.({ loadedBytes: buf.byteLength, totalBytes: buf.byteLength, percent: 100 });
  return { bundle, weights: new Float32Array(buf) };
}
