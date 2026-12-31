/**
 * Unified browser hull inference primitives (`frontend/src/lib/runtime/hull.ts`).
 *
 * Shared across `nedkelly/model.ts` and `tiny/model.ts`: tensor table binding,
 * activations (`gelu`, `silu`), normalizations (`rmsnorm`, `rmsnormInto`, `layernorm`),
 * non-traditional half-split `rope`, and float32 `matvec`.
 */

export interface TensorSliceRef {
  name: string;
  shape: number[];
  offset: number;
  count: number;
}

/** Bind a flat float32 weight buffer to named Float32Array views from a tensor table. */
export function loadWeightTable(
  tensors: readonly TensorSliceRef[],
  weights: Float32Array,
): Map<string, Float32Array> {
  const table = new Map<string, Float32Array>();
  for (const t of tensors) {
    table.set(t.name, weights.subarray(t.offset / 4, t.offset / 4 + t.count));
  }
  return table;
}

/** MLX/PyTorch `gelu_approx` (tanh form). */
export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

/** SiLU / Swish activation: x * sigmoid(x). */
export function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

/** Numerically stable softplus: log(1 + exp(x)). */
export function softplus(x: number): number {
  return x > 20 ? x : Math.log1p(Math.exp(x));
}

/** Float16 -> Float32 lookup table (65,536 entries, cached once per process). */
let HALF_TABLE: Float32Array | null = null;
export function halfTable(): Float32Array {
  if (HALF_TABLE) return HALF_TABLE;
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    t[h] = e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
  }
  return (HALF_TABLE = t);
}

/** RMSNorm over a single row slice `x[xOff : xOff + dim]` -> `out[oOff : oOff + dim]` (`out` may alias `x`). */
export function rmsnormSlice(
  out: Float32Array,
  oOff: number,
  x: Float32Array,
  xOff: number,
  w: Float32Array,
  dim: number,
  eps: number,
): void {
  let ss = 0;
  for (let i = 0; i < dim; i++) ss += x[xOff + i] * x[xOff + i];
  const r = 1 / Math.sqrt(ss / dim + eps);
  for (let i = 0; i < dim; i++) out[oOff + i] = x[xOff + i] * r * w[i];
}

/** y[o] = sum_i W[o, i] * x[at + i], where W is row-major (out, inn). */
export function matvec(
  x: Float32Array,
  at: number,
  W: Float32Array,
  out: number,
  inn: number,
  y: Float32Array,
): void {
  for (let o = 0; o < out; o++) {
    let sum = 0;
    const row = o * inn;
    for (let i = 0; i < inn; i++) sum += W[row + i] * x[at + i];
    y[o] = sum;
  }
}

/** Row-wise RMSNorm over (T, W) -> new Float32Array(T * W). */
export function rmsnorm(
  x: Float32Array,
  T: number,
  W: number,
  weight: Float32Array,
  eps: number,
): Float32Array {
  const y = new Float32Array(T * W);
  for (let t = 0; t < T; t++) {
    let sum = 0;
    for (let c = 0; c < W; c++) sum += x[t * W + c] * x[t * W + c];
    const scale = 1 / Math.sqrt(sum / W + eps);
    for (let c = 0; c < W; c++) y[t * W + c] = x[t * W + c] * scale * weight[c];
  }
  return y;
}

/** In-place RMSNorm on a single vector slice x[at : at + n]. */
export function rmsnormInto(
  x: Float32Array,
  at: number,
  n: number,
  weight: Float32Array,
  eps: number,
): void {
  let sum = 0;
  for (let i = 0; i < n; i++) sum += x[at + i] * x[at + i];
  const scale = 1 / Math.sqrt(sum / n + eps);
  for (let i = 0; i < n; i++) x[at + i] *= scale * weight[i];
}

/** Row-wise LayerNorm (no bias, matching MLX/Thorp LayerNorm). */
export function layernorm(
  x: Float32Array,
  T: number,
  W: number,
  weight: Float32Array,
  eps: number,
): Float32Array {
  const y = new Float32Array(T * W);
  for (let t = 0; t < T; t++) {
    let mean = 0;
    for (let c = 0; c < W; c++) mean += x[t * W + c];
    mean /= W;
    let varSum = 0;
    for (let c = 0; c < W; c++) {
      const d = x[t * W + c] - mean;
      varSum += d * d;
    }
    const scale = 1 / Math.sqrt(varSum / W + eps);
    for (let c = 0; c < W; c++) y[t * W + c] = (x[t * W + c] - mean) * scale * weight[c];
  }
  return y;
}

/** Non-traditional half-split RoPE (pairs i and i + hd/2, angle = pos * base^(-2i/hd)). */
export function rope(
  x: Float32Array,
  at: number,
  hd: number,
  pos: number,
  base: number,
): void {
  const half = hd / 2;
  for (let i = 0; i < half; i++) {
    const angle = pos * Math.pow(base, (-2 * i) / hd);
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const a = x[at + i];
    const b = x[at + i + half];
    x[at + i] = a * cos - b * sin;
    x[at + i + half] = a * sin + b * cos;
  }
}

// ============================================================================ Full-sequence hull (Ned Kelly)

export interface MambaHull {
  d_inner: number;
  heads: number;
  head_dim: number;
  d_state: number;
  d_conv: number;
}

export interface Hull {
  layers: number;
  width: number;
  heads: number;
  head_dim: number;
  kv_heads: number;
  vocab: number;
  context: number;
  norm: string;
  norm_eps: number;
  qk_norm: boolean;
  tied: boolean;
  positions: string;
  rope_base: number;
  feed_forward: string;
  ffn_hidden: number;
  block: string;
  mamba: MambaHull | null;
  plan: string[];
}

export interface TensorRef {
  name: string;
  shape: number[];
  offset: number;
  count: number;
}

export interface Reading {
  prompt: string;
  ids: number[];
  last: number[];
  argmax: number[];
}

export interface Bundle {
  name: string;
  params: number;
  hull: Hull;
  tensors: TensorRef[];
  tokenizer: unknown;
  reference: Reading[];
  source: Record<string, unknown>;
}

export class FullSequenceHull {
  readonly bundle: Bundle;
  readonly hull: Hull;
  private readonly weights: Map<string, Float32Array>;

  constructor(bundle: Bundle, weights: Float32Array) {
    this.bundle = bundle;
    this.hull = bundle.hull;
    this.weights = loadWeightTable(bundle.tensors, weights);
  }

  private w(name: string): Float32Array {
    const a = this.weights.get(name);
    if (a === undefined) throw new Error(`the bundle has no tensor ${name}`);
    return a;
  }

  /** Tokens in, logits out: T rows of vocab, row-major. */
  forward(ids: number[]): Float32Array {
    const h = this.hull;
    const T = ids.length;
    const W = h.width;
    if (T === 0) return new Float32Array(0);
    if (T > h.context) throw new Error(`${T} pieces is past the architecture's ${h.context}`);

    const tok = this.w("tok.weight");
    let x: Float32Array = new Float32Array(T * W);
    for (let t = 0; t < T; t++) {
      const row = ids[t] * W;
      for (let c = 0; c < W; c++) x[t * W + c] = tok[row + c];
    }

    for (let l = 0; l < h.layers; l++) x = this.block(l, x, T);

    const lnf = this.normRows(x, T, W, this.w("ln_f.weight"));
    const V = h.vocab;
    const logits = new Float32Array(T * V);
    for (let t = 0; t < T; t++) {
      for (let v = 0; v < V; v++) {
        let sum = 0;
        const row = v * W;
        for (let c = 0; c < W; c++) sum += lnf[t * W + c] * tok[row + c];
        logits[t * V + v] = sum;
      }
    }
    return logits;
  }

  /** The hidden state after each block, and the embedding before them: the parity bisect. */
  trace(ids: number[]): Float32Array[] {
    const h = this.hull;
    const T = ids.length;
    const W = h.width;
    const tok = this.w("tok.weight");
    let x: Float32Array = new Float32Array(T * W);
    for (let t = 0; t < T; t++) {
      const row = ids[t] * W;
      for (let c = 0; c < W; c++) x[t * W + c] = tok[row + c];
    }
    const out = [x.slice()];
    for (let l = 0; l < h.layers; l++) {
      x = this.block(l, x, T);
      out.push(x.slice());
    }
    return out;
  }

  /** The last row's logits: the piece that comes next. */
  next(ids: number[]): Float32Array {
    const logits = this.forward(ids);
    const V = this.hull.vocab;
    return logits.subarray((ids.length - 1) * V, ids.length * V);
  }

  /**
   * The interval move, read the way thorp/ned_kelly/classify.py reads it: the mean loss of each
   * continuation's own pieces, the lowest wins. Returns one loss a continuation, in order.
   */
  score(head: number[], continuations: number[][]): number[] {
    const V = this.hull.vocab;
    return continuations.map((cont) => {
      if (!cont.length) return Infinity;
      const ids = [...head, ...cont];
      const logits = this.forward(ids);
      let total = 0;
      for (let i = 0; i < cont.length; i++) {
        const at = (head.length + i - 1) * V;
        const target = cont[i];
        let max = -Infinity;
        for (let v = 0; v < V; v++) if (logits[at + v] > max) max = logits[at + v];
        let sum = 0;
        for (let v = 0; v < V; v++) sum += Math.exp(logits[at + v] - max);
        total += -(logits[at + target] - max - Math.log(sum));
      }
      return total / cont.length;
    });
  }

  /** The hull's own norm for a block boundary: rmsnorm (a gain on the root mean square) or layernorm
   *  (the old hull's default, centred: a mean as well as a variance, no bias). */
  private normRows(x: Float32Array, T: number, W: number, weight: Float32Array): Float32Array {
    return this.hull.norm === "layernorm"
      ? layernorm(x, T, W, weight, this.hull.norm_eps)
      : rmsnorm(x, T, W, weight, this.hull.norm_eps);
  }

  private block(l: number, x: Float32Array, T: number): Float32Array {
    const h = this.hull;
    const W = h.width;
    const plan = h.plan[l] ?? "attn";
    const ln1 = this.w(`layers.${l}.ln1.weight`);
    const normed = this.normRows(x, T, W, ln1);
    const parts: Float32Array[] = [];
    if (plan === "attn" || plan === "parallel") parts.push(this.attention(l, normed, T));
    if (plan === "ssm" || plan === "parallel") parts.push(this.mamba(l, normed, T));
    const mixed = new Float32Array(T * W);
    if (parts.length > 1) {
      for (let i = 0; i < T * W; i++) mixed[i] = parts[0][i] + parts[1][i];
    } else {
      mixed.set(parts[0]);
    }
    const y = new Float32Array(T * W);
    for (let i = 0; i < T * W; i++) y[i] = x[i] + mixed[i];
    if (h.feed_forward !== "none") {
      const ln2 = this.w(`layers.${l}.ln2.weight`);
      const ff = this.feedForward(l, this.normRows(y, T, W, ln2), T);
      for (let i = 0; i < T * W; i++) y[i] += ff[i];
    }
    return y;
  }

  private attention(l: number, x: Float32Array, T: number): Float32Array {
    const h = this.hull;
    const W = h.width;
    const H = h.heads;
    const hd = h.head_dim;
    const D = H * hd;
    const qkv = this.w(`layers.${l}.attn.qkv.weight`);

    const q = new Float32Array(T * D);
    const k = new Float32Array(T * D);
    const v = new Float32Array(T * D);
    const vec = new Float32Array(3 * D);
    for (let t = 0; t < T; t++) {
      matvec(x, t * W, qkv, 3 * D, W, vec);
      for (let i = 0; i < D; i++) {
        q[t * D + i] = vec[i];
        k[t * D + i] = vec[D + i];
        v[t * D + i] = vec[2 * D + i];
      }
    }

    if (h.qk_norm) {
      const qw = this.w(`layers.${l}.attn.q_norm.weight`);
      const kw = this.w(`layers.${l}.attn.k_norm.weight`);
      for (let t = 0; t < T; t++) {
        for (let head = 0; head < H; head++) {
          const at = t * D + head * hd;
          rmsnormInto(q, at, hd, qw, h.norm_eps);
          rmsnormInto(k, at, hd, kw, h.norm_eps);
        }
      }
    }

    if (h.positions === "rope") {
      for (let t = 0; t < T; t++) {
        for (let head = 0; head < H; head++) {
          const at = t * D + head * hd;
          rope(q, at, hd, t, h.rope_base);
          rope(k, at, hd, t, h.rope_base);
        }
      }
    }

    const scale = 1 / Math.sqrt(hd);
    const out = new Float32Array(T * D);
    const scores = new Float32Array(T);
    for (let head = 0; head < H; head++) {
      const base = head * hd;
      for (let t = 0; t < T; t++) {
        let max = -Infinity;
        for (let s = 0; s <= t; s++) {
          let dot = 0;
          for (let i = 0; i < hd; i++) dot += q[t * D + base + i] * k[s * D + base + i];
          const sc = dot * scale;
          scores[s] = sc;
          if (sc > max) max = sc;
        }
        let sum = 0;
        for (let s = 0; s <= t; s++) {
          const e = Math.exp(scores[s] - max);
          scores[s] = e;
          sum += e;
        }
        for (let s = 0; s <= t; s++) {
          const weight = scores[s] / sum;
          if (weight === 0) continue;
          for (let i = 0; i < hd; i++) out[t * D + base + i] += weight * v[s * D + base + i];
        }
      }
    }

    const proj = this.w(`layers.${l}.attn.proj.weight`);
    const y = new Float32Array(T * W);
    const row = new Float32Array(D);
    for (let t = 0; t < T; t++) {
      row.set(out.subarray(t * D, (t + 1) * D));
      matvec(row, 0, proj, W, D, y.subarray(t * W, (t + 1) * W));
    }
    return y;
  }

  private mamba(l: number, x: Float32Array, T: number): Float32Array {
    const h = this.hull;
    const m = h.mamba;
    if (m === null) throw new Error(`layer ${l} has an SSM but the architecture carries no mamba block`);
    const W = h.width;
    const di = m.d_inner;
    const H = m.heads;
    const P = m.head_dim;
    const N = m.d_state;
    const K = m.d_conv;
    const convDim = di + 2 * N;

    const inProj = this.w(`layers.${l}.ssm.in_proj.weight`);
    const convW = this.w(`layers.${l}.ssm.conv_w`);
    const convB = this.w(`layers.${l}.ssm.conv_b`);
    const aLog = this.w(`layers.${l}.ssm.A_log`);
    const D = this.w(`layers.${l}.ssm.D`);
    const dtBias = this.w(`layers.${l}.ssm.dt_bias`);
    const normW = this.w(`layers.${l}.ssm.norm.weight`);
    const outProj = this.w(`layers.${l}.ssm.out_proj.weight`);

    const proj = new Float32Array(T * (2 * di + 2 * N + H));
    const row = new Float32Array(W);
    for (let t = 0; t < T; t++) {
      row.set(x.subarray(t * W, (t + 1) * W));
      matvec(row, 0, inProj, 2 * di + 2 * N + H, W, proj.subarray(t * (2 * di + 2 * N + H)));
    }
    const stride = 2 * di + 2 * N + H;

    // the short causal convolution over the xbc block, then silu
    const xbc = new Float32Array(T * convDim);
    for (let t = 0; t < T; t++) {
      for (let c = 0; c < convDim; c++) {
        let sum = convB[c];
        for (let j = 0; j < K; j++) {
          const s = t - (K - 1) + j;
          if (s >= 0) sum += convW[c * K + j] * proj[s * stride + di + c];
        }
        xbc[t * convDim + c] = sum / (1 + Math.exp(-sum)); // silu
      }
    }

    // softplus(dt + bias), A = -exp(A_log)
    const dt = new Float32Array(T * H);
    const A = new Float32Array(H);
    for (let i = 0; i < H; i++) A[i] = -Math.exp(aLog[i]);
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < H; i++) {
        const raw = proj[t * stride + 2 * di + 2 * N + i] + dtBias[i];
        dt[t * H + i] = raw > 20 ? raw : Math.log1p(Math.exp(raw));
      }
    }

    // the state-space scan, chunked as the training path runs it (gpt_ext.ssd, Dao and Gu 2024):
    // intra-chunk by the triangular decay, inter-chunk by the chunk states. The same arithmetic as
    // the step-by-step recurrence, but *this* arrangement is the one the checkpoint was read with,
    // and in float32 the two differ by ~1e-2 in the logits. Parity means this one.
    const Q = Math.min(64, T);
    const nc = Math.ceil(T / Q);
    const X = new Float32Array(nc * Q * H * P);
    const a = new Float32Array(H * nc * Q);
    const acs = new Float32Array(H * nc * Q);
    const Bc = new Float32Array(nc * Q * N);
    const Cc = new Float32Array(nc * Q * N);
    for (let t = 0; t < nc * Q; t++) {
      const live = t < T;
      const c = Math.floor(t / Q);
      const l = t % Q;
      for (let head = 0; head < H; head++) {
        const dtv = live ? dt[t * H + head] : 0;
        a[(head * nc + c) * Q + l] = dtv * A[head];
        for (let p = 0; p < P; p++) {
          X[((c * Q + l) * H + head) * P + p] = live ? xbc[t * convDim + head * P + p] * dtv : 0;
        }
      }
      for (let n = 0; n < N; n++) {
        Bc[(c * Q + l) * N + n] = live ? xbc[t * convDim + di + n] : 0;
        Cc[(c * Q + l) * N + n] = live ? xbc[t * convDim + di + N + n] : 0;
      }
    }
    for (let head = 0; head < H; head++) {
      for (let c = 0; c < nc; c++) {
        let run = 0;
        for (let l = 0; l < Q; l++) {
          run += a[(head * nc + c) * Q + l];
          acs[(head * nc + c) * Q + l] = run;
        }
      }
    }

    const yDiag = new Float32Array(nc * Q * H * P);
    for (let c = 0; c < nc; c++) {
      for (let head = 0; head < H; head++) {
        const acsAt = (head * nc + c) * Q;
        for (let l = 0; l < Q; l++) {
          for (let s = 0; s <= l; s++) {
            const decay = Math.exp(acs[acsAt + l] - acs[acsAt + s]);
            if (decay === 0) continue;
            let bc = 0;
            for (let n = 0; n < N; n++) bc += Cc[(c * Q + l) * N + n] * Bc[(c * Q + s) * N + n];
            const weight = decay * bc;
            if (weight === 0) continue;
            const xAt = ((c * Q + s) * H + head) * P;
            const yAt = ((c * Q + l) * H + head) * P;
            for (let p = 0; p < P; p++) yDiag[yAt + p] += weight * X[xAt + p];
          }
        }
      }
    }

    // the chunk states, and the decay from each chunk to the ones after it
    const states = new Float32Array(nc * H * P * N);
    for (let c = 0; c < nc; c++) {
      for (let head = 0; head < H; head++) {
        const acsAt = (head * nc + c) * Q;
        const last = acs[acsAt + Q - 1];
        for (let l = 0; l < Q; l++) {
          const decay = Math.exp(last - acs[acsAt + l]);
          if (decay === 0) continue;
          for (let p = 0; p < P; p++) {
            const xv = X[((c * Q + l) * H + head) * P + p];
            if (xv === 0) continue;
            const w = decay * xv;
            for (let n = 0; n < N; n++) {
              states[((c * H + head) * P + p) * N + n] += w * Bc[(c * Q + l) * N + n];
            }
          }
        }
      }
    }
    const yOff = new Float32Array(nc * Q * H * P);
    for (let head = 0; head < H; head++) {
      // cumulative last-step decay for this head, over the (nc + 1) chunk boundaries
      const cum = new Float32Array(nc + 1);
      for (let c = 0; c < nc; c++) cum[c + 1] = cum[c] + acs[(head * nc + c) * Q + Q - 1];
      for (let z = 0; z < nc; z++) {
        // states2[z] = sum over c < z of exp(cum[z] - cum[c]) * states[c - 1]
        const acc = new Float32Array(P * N);
        for (let c = 0; c <= z; c++) {
          if (c === 0) continue; // the shifted state at 0 is a zero
          const decay = Math.exp(cum[z] - cum[c]);
          if (decay === 0) continue;
          const at = ((c - 1) * H + head) * P * N;
          for (let i = 0; i < P * N; i++) acc[i] += decay * states[at + i];
        }
        for (let l = 0; l < Q; l++) {
          const gate = Math.exp(acs[(head * nc + z) * Q + l]);
          const yAt = ((z * Q + l) * H + head) * P;
          for (let p = 0; p < P; p++) {
            let accP = 0;
            for (let n = 0; n < N; n++) accP += Cc[(z * Q + l) * N + n] * acc[p * N + n];
            yOff[yAt + p] += accP * gate;
          }
        }
      }
    }

    // y = y_diag + y_off + D * x, then norm(y * silu(z))
    const y = new Float32Array(T * di);
    for (let t = 0; t < T; t++) {
      const c = Math.floor(t / Q);
      const l = t % Q;
      for (let head = 0; head < H; head++) {
        for (let p = 0; p < P; p++) {
          const at = ((c * Q + l) * H + head) * P + p;
          y[t * di + head * P + p] = yDiag[at] + yOff[at] + D[head] * xbc[t * convDim + head * P + p];
        }
      }
    }

    // norm(y * silu(z)), z being the projection's first block
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < di; i++) {
        const z = proj[t * stride + i];
        y[t * di + i] *= z / (1 + Math.exp(-z));
      }
      rmsnormInto(y, t * di, di, normW, h.norm_eps);
    }

    const out = new Float32Array(T * W);
    for (let t = 0; t < T; t++) {
      matvec(y, t * di, outProj, W, di, out.subarray(t * W, (t + 1) * W));
    }
    return out;
  }

  private feedForward(l: number, x: Float32Array, T: number): Float32Array {
    const h = this.hull;
    const W = h.width;
    const F = h.ffn_hidden;
    const kind = h.feed_forward;
    const gated = kind === "swiglu" || kind === "geglu";
    const gate = gated ? this.w(`layers.${l}.mlp.gate.weight`) : null;
    const up = this.w(`layers.${l}.mlp.up.weight`);
    const down = this.w(`layers.${l}.mlp.down.weight`);
    const hidden = new Float32Array(T * F);
    const row = new Float32Array(W);
    const a = new Float32Array(F);
    const b = new Float32Array(F);
    for (let t = 0; t < T; t++) {
      row.set(x.subarray(t * W, (t + 1) * W));
      matvec(row, 0, up, F, W, b);
      if (gate !== null) {
        matvec(row, 0, gate, F, W, a);
        for (let i = 0; i < F; i++) {
          const act = kind === "geglu" ? gelu(a[i]) : a[i] / (1 + Math.exp(-a[i]));
          hidden[t * F + i] = act * b[i];
        }
      } else if (kind === "relu2") {
        for (let i = 0; i < F; i++) hidden[t * F + i] = b[i] > 0 ? b[i] * b[i] : 0;
      } else {
        for (let i = 0; i < F; i++) hidden[t * F + i] = gelu(b[i]);
      }
    }
    const out = new Float32Array(T * W);
    for (let t = 0; t < T; t++) {
      matvec(hidden, t * F, down, W, F, out.subarray(t * W, (t + 1) * W));
    }
    return out;
  }
}

// ============================================================================ Incremental cached hull (7m / Tiny)

export interface GreedyOpts {
  stopIds?: number[];
  banIds?: number[];
  stopRepeats?: boolean;
  onToken?: (id: number) => void;
}

export interface TinyModel {
  context: number;
  eosId: number;
  encode(text: string): number[];
  decode(ids: number[]): string;
  pieceId(piece: string): number | undefined;
  greedy(ids: number[], n: number, opts?: GreedyOpts): Promise<{ ids: number[]; stopped: boolean }>;
  lastLogits(ids: number[]): Promise<Float32Array>;
}

// ------------------------------------------------------------------------------------------------ the bundle

export interface TensorEntry {
  name: string;
  shape: number[];
  offset: number;
  dtype: "f16" | "f32" | "q8";
  scale_offset?: number; // q8: the rows' float32 scales
}

export interface Manifest {
  run: string;
  step: number;
  params: number;
  parts?: string[]; // weights split into weights-0.bin, ... (the 70m)
  eos_id: number;
  marks: Record<string, number>;
  config: {
    layers: number;
    width: number;
    heads: number;
    head_dim: number;
    vocab: number;
    context: number;
    ffn_hidden: number;
    rope_base: number;
    rope_dims: number;
    qk_norm: boolean;
    norm_eps: number;
    tied: boolean;
    mixer: string;
    mamba: { d_inner: number; heads: number; head_dim: number; d_state: number; d_conv: number; norm_eps: number };
  };
  tensors: TensorEntry[];
}

export interface TokenizerSpec {
  pieces: string[];
  scores: number[];
  types: string[]; // normal, unknown, control, user, unused, byte
  byte_fallback: boolean;
  normalizer: { name: string; add_dummy_prefix: boolean; remove_extra_whitespaces: boolean; escape_whitespaces: boolean };
  unk_id: number;
  bos_id: number;
  eos_id: number;
  newline_id: number;
}

// ------------------------------------------------------------------------------------------------ the tokeniser

const SPACE = "▁";
const UNK_SURFACE = " ⁇ ";

/** A candidate merge of two neighbouring symbols (bpe_model.cc SymbolPair). */
interface Pair {
  left: number;
  right: number;
  score: number;
  size: number;
}

/** bpe_model.cc's agenda order: the higher score first; on a tie the leftmost. */
function before(a: Pair, b: Pair): boolean {
  return a.score > b.score || (a.score === b.score && a.left < b.left);
}

class Agenda {
  private h: Pair[] = [];
  get size(): number {
    return this.h.length;
  }
  push(p: Pair): void {
    const h = this.h;
    h.push(p);
    let i = h.length - 1;
    while (i > 0) {
      const up = (i - 1) >> 1;
      if (!before(h[i], h[up])) break;
      [h[i], h[up]] = [h[up], h[i]];
      i = up;
    }
  }
  pop(): Pair {
    const h = this.h;
    const top = h[0];
    const last = h.pop()!;
    if (h.length) {
      h[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let best = i;
        if (l < h.length && before(h[l], h[best])) best = l;
        if (r < h.length && before(h[r], h[best])) best = r;
        if (best === i) break;
        [h[i], h[best]] = [h[best], h[i]];
        i = best;
      }
    }
    return top;
  }
}

export class Tokenizer {
  readonly spec: TokenizerSpec;
  /** The pieces a merge may make and a symbol may be looked up as: normal, user-defined, unused (model_interface pieces_). */
  private readonly ids = new Map<string, number>();
  /** Every piece by its text, the reserved ones included (PieceToId). */
  private readonly all = new Map<string, number>();
  private readonly marks: string[];
  private readonly markStarts: Set<string>;
  private readonly byteIds = new Int32Array(256).fill(-1);
  private readonly byteOf: Int16Array;

  constructor(spec: TokenizerSpec) {
    this.spec = spec;
    const n = spec.pieces.length;
    this.byteOf = new Int16Array(n).fill(-1);
    const marks: string[] = [];
    for (let i = 0; i < n; i++) {
      const p = spec.pieces[i];
      const t = spec.types[i];
      if (!this.all.has(p)) this.all.set(p, i);
      if (t === "normal" || t === "user" || t === "unused") this.ids.set(p, i);
      if (t === "user") marks.push(p);
      if (t === "byte") {
        const b = parseInt(p.slice(3, 5), 16);
        this.byteIds[b] = i;
        this.byteOf[i] = b;
      }
    }
    if (spec.normalizer.name !== "identity") throw new Error(`tokeniser: normaliser ${spec.normalizer.name} is not built`);
    if (spec.normalizer.remove_extra_whitespaces) throw new Error("tokeniser: remove_extra_whitespaces is not built");
    this.marks = marks.sort((a, b) => b.length - a.length); // the longest match first
    this.markStarts = new Set(marks.map((m) => m[0]));
  }

  pieceId(piece: string): number | undefined {
    return this.all.get(piece);
  }

  /** thorp/tokeniser.py encode: a line at a time, the newline piece between. */
  encode(text: string): number[] {
    const out: number[] = [];
    const lines = text.split("\n");
    for (let i = 0; i < lines.length; i++) {
      if (i) out.push(this.spec.newline_id);
      if (lines[i].length) this.encodeLine(lines[i], out);
    }
    return out;
  }

  private encodeLine(line: string, out: number[]): void {
    const nz = this.spec.normalizer;
    let s = nz.escape_whitespaces ? line.replace(/ /g, SPACE) : line;
    if (nz.add_dummy_prefix && s.length) s = SPACE + s;
    // the symbols: a declared mark whole, else one code point
    const piece: string[] = [];
    const freeze: boolean[] = [];
    for (let i = 0; i < s.length; ) {
      let m = "";
      if (this.markStarts.has(s[i])) {
        for (const mark of this.marks) {
          if (s.startsWith(mark, i)) {
            m = mark;
            break;
          }
        }
      }
      if (m) {
        piece.push(m);
        freeze.push(true);
        i += m.length;
      } else {
        const cp = s.codePointAt(i)!;
        const ch = String.fromCodePoint(cp);
        piece.push(ch);
        freeze.push(false);
        i += ch.length;
      }
    }
    const n = piece.length;
    const prev = new Int32Array(n);
    const next = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      prev[i] = i - 1;
      next[i] = i + 1 < n ? i + 1 : -1;
    }
    const agenda = new Agenda();
    const scores = this.spec.scores;
    const maybe = (l: number, r: number) => {
      if (l < 0 || r < 0 || freeze[l] || freeze[r]) return;
      const joined = piece[l] + piece[r];
      const id = this.ids.get(joined);
      if (id === undefined) return;
      agenda.push({ left: l, right: r, score: scores[id], size: joined.length });
    };
    for (let i = 1; i < n; i++) maybe(i - 1, i);
    while (agenda.size) {
      const top = agenda.pop();
      const l = top.left;
      const r = top.right;
      // a stale pair: one side was merged away or has grown since it was queued
      if (!piece[l] || !piece[r] || piece[l].length + piece[r].length !== top.size) continue;
      piece[l] = piece[l] + piece[r];
      piece[r] = "";
      next[l] = next[r];
      if (next[r] >= 0) prev[next[r]] = l;
      maybe(prev[l], l);
      maybe(l, next[l]);
    }
    for (let i = 0; i < n && i >= 0; i = next[i]) {
      const p = piece[i];
      const id = this.ids.get(p);
      if (id !== undefined) {
        out.push(id);
      } else if (this.spec.byte_fallback) {
        for (const b of new TextEncoder().encode(p)) out.push(this.byteIds[b] >= 0 ? this.byteIds[b] : this.spec.unk_id);
      } else {
        out.push(this.spec.unk_id);
      }
    }
  }

  /** sentencepiece's decode: control pieces vanish, the unknown piece is " ⁇ ", a run of byte pieces is read as
   * UTF-8 (a byte that starts no valid character is U+FFFD on its own), U+2581 is a space. */
  decode(ids: number[]): string {
    let text = "";
    const bytes: number[] = [];
    const flush = () => {
      if (bytes.length) text += utf8Lenient(bytes);
      bytes.length = 0;
    };
    const { pieces, types } = this.spec;
    for (const id of ids) {
      if (id < 0 || id >= pieces.length) continue;
      const b = this.byteOf[id];
      if (b >= 0) {
        bytes.push(b);
        continue;
      }
      flush();
      const t = types[id];
      if (t === "control") continue;
      text += t === "unknown" ? UNK_SURFACE : pieces[id].replace(/▁/g, " ");
    }
    flush();
    if (this.spec.normalizer.add_dummy_prefix && text.startsWith(" ")) text = text.slice(1);
    return text;
  }
}

/** UTF-8 one character at a time; a byte that begins no well-formed character becomes U+FFFD and one byte is used. */
function utf8Lenient(b: number[]): string {
  let s = "";
  let i = 0;
  const cont = (k: number) => k < b.length && (b[k] & 0xc0) === 0x80;
  while (i < b.length) {
    const c = b[i];
    let cp = -1;
    let len = 1;
    if (c < 0x80) cp = c;
    else if (c >= 0xc2 && c <= 0xdf && cont(i + 1)) {
      cp = ((c & 0x1f) << 6) | (b[i + 1] & 0x3f);
      len = 2;
    } else if (c >= 0xe0 && c <= 0xef && cont(i + 1) && cont(i + 2)) {
      cp = ((c & 0x0f) << 12) | ((b[i + 1] & 0x3f) << 6) | (b[i + 2] & 0x3f);
      len = 3;
      if (cp < 0x800 || (cp >= 0xd800 && cp <= 0xdfff)) cp = -1;
    } else if (c >= 0xf0 && c <= 0xf4 && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
      cp = ((c & 0x07) << 18) | ((b[i + 1] & 0x3f) << 12) | ((b[i + 2] & 0x3f) << 6) | (b[i + 3] & 0x3f);
      len = 4;
      if (cp < 0x10000 || cp > 0x10ffff) cp = -1;
    }
    if (cp < 0) {
      s += "�";
      i += 1;
    } else {
      s += String.fromCodePoint(cp);
      i += len;
    }
  }
  return s;
}

// ------------------------------------------------------------------------------------------------ the maths

/** out[t, o] = sum_i x[t, i] w[o, i]: w is (m, n) row-major, as a torch/MLX Linear's weight. */
export function matmul(out: Float32Array, x: Float32Array, T: number, n: number, w: Float32Array, m: number): void {
  let o = 0;
  for (; o + 1 < m; o += 2) {
    const a = o * n;
    const b = a + n;
    for (let t = 0; t < T; t++) {
      const xo = t * n;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let i = 0; i < n; i += 2) {
        const x0 = x[xo + i];
        const x1 = x[xo + i + 1];
        s0 += w[a + i] * x0;
        s1 += w[a + i + 1] * x1;
        s2 += w[b + i] * x0;
        s3 += w[b + i + 1] * x1;
      }
      out[t * m + o] = s0 + s1;
      out[t * m + o + 1] = s2 + s3;
    }
  }
  for (; o < m; o++) {
    const a = o * n;
    for (let t = 0; t < T; t++) {
      const xo = t * n;
      let s = 0;
      for (let i = 0; i < n; i++) s += w[a + i] * x[xo + i];
      out[t * m + o] = s;
    }
  }
}

// RMSNorm, SiLU, softplus, and halfTable are imported from `../runtime/hull`.

// ------------------------------------------------------------------------------------------------ the model

interface Layer {
  ln1: Float32Array;
  qkv: Float32Array;
  qNorm: Float32Array | null;
  kNorm: Float32Array | null;
  proj: Float32Array;
  inProj: Float32Array;
  convW: Float32Array; // (conv_dim, K)
  convB: Float32Array;
  A: Float32Array; // -exp(A_log)
  dtBias: Float32Array;
  D: Float32Array;
  ssmNorm: Float32Array;
  outProj: Float32Array;
  ln2: Float32Array;
  gate: Float32Array;
  up: Float32Array;
  down: Float32Array;
}

/** What the reading has seen: the ids, the attention cache, the Mamba-2 states, the logits after the last id. */
interface State {
  ids: number[];
  cap: number;
  k: Float32Array[];
  v: Float32Array[];
  conv: Float32Array[]; // (K-1, conv_dim) per layer: the last inputs, oldest first
  ssm: Float32Array[]; // (heads, head_dim, d_state) per layer
  snaps: Map<number, { conv: Float32Array[]; ssm: Float32Array[] }>;
  logits: Float32Array | null;
}

const SNAP_EVERY = 64; // positions between kept Mamba-2 states
const CHUNK = 16; // positions read at once, between yields

export function yieldNow(): Promise<void> {
  const g = globalThis as unknown as { setImmediate?: (f: () => void) => void };
  if (typeof g.setImmediate === "function") return new Promise((r) => g.setImmediate!(r));
  if (typeof MessageChannel !== "undefined") {
    return new Promise((r) => {
      const c = new MessageChannel();
      c.port1.onmessage = () => {
        c.port1.close();
        r();
      };
      c.port2.postMessage(0);
    });
  }
  return new Promise((r) => setTimeout(r, 0));
}

/** samples.looping: how many pieces to cut when the end of `out` is a loop (8 to 48 pieces twice running, or 2 to 7
 * three times), else 0. */
export function looping(out: number[]): number {
  const n = out.length;
  for (let p = 2; p < 49; p++) {
    const reps = p < 8 ? 3 : 2;
    if (n < reps * p) continue;
    let all = true;
    for (let k = 1; k < reps && all; k++) {
      for (let j = 0; j < p; j++) {
        if (out[n - p + j] !== out[n - (k + 1) * p + j]) {
          all = false;
          break;
        }
      }
    }
    if (all) return (reps - 1) * p;
  }
  return 0;
}

export class IncrementalHull implements TinyModel {
  readonly context: number;
  readonly eosId: number;
  private readonly tok: Tokenizer;
  private readonly cfg: Manifest["config"];
  private readonly embed: Float32Array;
  private readonly lnF: Float32Array;
  private readonly layers: Layer[];
  private readonly inv: Float64Array; // the rotary frequencies
  private st: State;
  private queue: Promise<unknown> = Promise.resolve();

  constructor(manifest: Manifest, tokSpec: TokenizerSpec, weights: ArrayBuffer) {
    const c = manifest.config;
    if (c.mixer !== "parallel" || !c.tied) throw new Error("tiny: only the tied parallel attention + Mamba-2 architecture is built");
    this.cfg = c;
    this.context = c.context;
    this.eosId = manifest.eos_id;
    this.tok = new Tokenizer(tokSpec);
    const half = halfTable();
    const byName = new Map<string, Float32Array>();
    for (const t of manifest.tensors) {
      const count = t.shape.reduce((a, b) => a * b, 1);
      let a: Float32Array;
      if (t.dtype === "f32") {
        a = new Float32Array(weights.slice(t.offset, t.offset + count * 4));
      } else {
        const h = new Uint16Array(weights, t.offset, count);
        a = new Float32Array(count);
        for (let i = 0; i < count; i++) a[i] = half[h[i]];
      }
      byName.set(t.name, a);
    }
    const get = (n: string): Float32Array => {
      const a = byName.get(n);
      if (!a) throw new Error(`tiny: the bundle has no ${n}`);
      return a;
    };
    this.embed = get("tok.weight");
    this.lnF = get("ln_f.weight");
    this.layers = [];
    for (let i = 0; i < c.layers; i++) {
      const p = `layers.${i}.`;
      const Alog = get(p + "ssm.A_log");
      this.layers.push({
        ln1: get(p + "ln1.weight"),
        qkv: get(p + "attn.qkv.weight"),
        qNorm: c.qk_norm ? get(p + "attn.q_norm.weight") : null,
        kNorm: c.qk_norm ? get(p + "attn.k_norm.weight") : null,
        proj: get(p + "attn.proj.weight"),
        inProj: get(p + "ssm.in_proj.weight"),
        convW: get(p + "ssm.conv_w"),
        convB: get(p + "ssm.conv_b"),
        A: Float32Array.from(Alog, (v) => -Math.exp(v)),
        dtBias: get(p + "ssm.dt_bias"),
        D: get(p + "ssm.D"),
        ssmNorm: get(p + "ssm.norm.weight"),
        outProj: get(p + "ssm.out_proj.weight"),
        ln2: get(p + "ln2.weight"),
        gate: get(p + "mlp.gate.weight"),
        up: get(p + "mlp.up.weight"),
        down: get(p + "mlp.down.weight"),
      });
    }
    const half_d = c.rope_dims / 2;
    this.inv = new Float64Array(half_d);
    for (let i = 0; i < half_d; i++) this.inv[i] = c.rope_base ** ((-2 * i) / c.rope_dims);
    this.st = this.fresh();
  }

  encode(text: string): number[] {
    return this.tok.encode(text);
  }

  decode(ids: number[]): string {
    return this.tok.decode(ids);
  }

  pieceId(piece: string): number | undefined {
    return this.tok.pieceId(piece);
  }

  /** One call at a time: the reading's state is shared. */
  private serial<T>(f: () => Promise<T>): Promise<T> {
    const run = this.queue.then(f, f);
    this.queue = run.catch(() => undefined);
    return run;
  }

  lastLogits(ids: number[]): Promise<Float32Array> {
    return this.serial(async () => Float32Array.from(await this.read(ids)));
  }

  greedy(ids: number[], n: number, opts: GreedyOpts = {}): Promise<{ ids: number[]; stopped: boolean }> {
    return this.serial(async () => {
      const stops = new Set<number>(opts.stopIds ?? []);
      stops.add(this.eosId);
      const ban = new Set<number>(opts.banIds ?? []);
      const out: number[] = [];
      const seq = ids.slice();
      for (let step = 0; step < n; step++) {
        const lg = await this.read(seq);
        let best = -1;
        let bv = -Infinity;
        for (let i = 0; i < lg.length; i++) {
          if (lg[i] > bv && !ban.has(i)) {
            bv = lg[i];
            best = i;
          }
        }
        if (best < 0) best = 0; // every piece banned or NaN: numpy's argmax of all -inf is 0
        if (stops.has(best)) return { ids: out, stopped: true };
        out.push(best);
        seq.push(best);
        opts.onToken?.(best);
        if (opts.stopRepeats && out.length >= 6) {
          const cut = looping(out);
          if (cut) return { ids: out.slice(0, out.length - cut), stopped: true };
        }
        if (step % 4 === 3) await yieldNow();
      }
      return { ids: out, stopped: false };
    });
  }

  // -------------------------------------------------------------------------------------------- the reading

  private fresh(): State {
    const c = this.cfg;
    const m = c.mamba;
    const convDim = m.d_inner + 2 * m.d_state;
    return {
      ids: [],
      cap: 0,
      k: Array.from({ length: c.layers }, () => new Float32Array(0)),
      v: Array.from({ length: c.layers }, () => new Float32Array(0)),
      conv: Array.from({ length: c.layers }, () => new Float32Array((m.d_conv - 1) * convDim)),
      ssm: Array.from({ length: c.layers }, () => new Float32Array(m.heads * m.head_dim * m.d_state)),
      snaps: new Map(),
      logits: null,
    };
  }

  /** The logits after the last of `ids` (the reading's own array: copy it before keeping it). The prefix the last
   * reading shares with `ids` is not read again; past the context only the last `context` ids are read, from
   * scratch, as thorp's Decoder does. */
  private async read(all: number[]): Promise<Float32Array> {
    if (!all.length) throw new Error("tiny: no ids to read (start with the eos mark)");
    const ids = all.length > this.context ? all.slice(-this.context) : all;
    const st = this.st;
    let same = 0;
    const lim = Math.min(st.ids.length, ids.length);
    while (same < lim && st.ids[same] === ids[same]) same++;
    if (same === ids.length && same === st.ids.length && st.logits) return st.logits;
    // rewind to the newest kept state at or before the shared prefix (it must leave one id to read for the logits)
    let keep = st.ids.length;
    if (same < st.ids.length || same === ids.length) {
      keep = 0;
      for (const k of st.snaps.keys()) if (k <= same && k < ids.length && k > keep) keep = k;
      if (keep === 0) {
        this.st = this.fresh();
      } else {
        const s = st.snaps.get(keep)!;
        for (let l = 0; l < this.cfg.layers; l++) {
          st.conv[l].set(s.conv[l]);
          st.ssm[l].set(s.ssm[l]);
        }
        for (const k of [...st.snaps.keys()]) if (k > keep) st.snaps.delete(k);
        st.ids.length = keep;
        st.logits = null;
      }
    }
    const S = this.st;
    let pos = S.ids.length;
    while (pos < ids.length) {
      // a chunk ends at the next kept-state boundary, so the state there can be kept
      const toSnap = SNAP_EVERY - (pos % SNAP_EVERY);
      const T = Math.min(CHUNK, ids.length - pos, toSnap);
      const chunk = ids.slice(pos, pos + T);
      const last = pos + T === ids.length;
      const lg = this.forward(chunk, pos, last);
      for (const id of chunk) S.ids.push(id);
      pos += T;
      if (pos % SNAP_EVERY === 0) S.snaps.set(pos, { conv: S.conv.map((a) => a.slice()), ssm: S.ssm.map((a) => a.slice()) });
      if (last) S.logits = lg;
      if (!last) await yieldNow();
    }
    return S.logits!;
  }

  private grow(need: number): void {
    const S = this.st;
    if (need <= S.cap) return;
    let cap = Math.max(256, S.cap);
    while (cap < need) cap *= 2;
    cap = Math.min(cap, Math.max(need, this.context));
    const W = this.cfg.heads * this.cfg.head_dim;
    for (let l = 0; l < this.cfg.layers; l++) {
      const k = new Float32Array(cap * W);
      k.set(S.k[l].subarray(0, S.ids.length * W));
      const v = new Float32Array(cap * W);
      v.set(S.v[l].subarray(0, S.ids.length * W));
      S.k[l] = k;
      S.v[l] = v;
    }
    S.cap = cap;
  }

  /** Read `toks` at positions pos0.. into the state; the logits after the last one when `wantLogits`. */
  private forward(toks: number[], pos0: number, wantLogits: boolean): Float32Array {
    const c = this.cfg;
    const m = c.mamba;
    const T = toks.length;
    const W = c.width;
    const H = c.heads;
    const hd = c.head_dim;
    const AW = H * hd;
    const eps = c.norm_eps;
    const di = m.d_inner;
    const N = m.d_state;
    const K = m.d_conv;
    const SH = m.heads;
    const P = m.head_dim;
    const convDim = di + 2 * N;
    const inW = 2 * di + 2 * N + SH;
    const F = c.ffn_hidden;
    const S = this.st;
    this.grow(pos0 + T);

    const x = new Float32Array(T * W);
    for (let t = 0; t < T; t++) x.set(this.embed.subarray(toks[t] * W, toks[t] * W + W), t * W);
    const h = new Float32Array(T * W);
    const qkv = new Float32Array(T * 3 * AW);
    const y = new Float32Array(T * AW);
    const att = new Float32Array(T * W);
    const zx = new Float32Array(T * inW);
    const g = new Float32Array(T * di);
    const sOut = new Float32Array(T * W);
    const gate = new Float32Array(T * F);
    const up = new Float32Array(T * F);
    const ff = new Float32Array(T * W);
    const scores = new Float64Array(pos0 + T);
    const u = new Float32Array(convDim);
    const half = c.rope_dims / 2;
    const cos = new Float64Array(T * half);
    const sin = new Float64Array(T * half);
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < half; i++) {
        const a = (pos0 + t) * this.inv[i];
        cos[t * half + i] = Math.cos(a);
        sin[t * half + i] = Math.sin(a);
      }
    }
    const scale = 1 / Math.sqrt(hd);

    for (let l = 0; l < c.layers; l++) {
      const L = this.layers[l];
      for (let t = 0; t < T; t++) rmsnormSlice(h, t * W, x, t * W, L.ln1, W, eps);

      // ---- attention
      matmul(qkv, h, T, W, L.qkv, 3 * AW);
      const Kc = S.k[l];
      const Vc = S.v[l];
      for (let t = 0; t < T; t++) {
        const base = t * 3 * AW;
        for (let hh = 0; hh < H; hh++) {
          const qo = base + hh * hd;
          const ko = base + AW + hh * hd;
          if (L.qNorm && L.kNorm) {
            rmsnormSlice(qkv, qo, qkv, qo, L.qNorm, hd, eps);
            rmsnormSlice(qkv, ko, qkv, ko, L.kNorm, hd, eps);
          }
          for (const off of [qo, ko]) {
            for (let i = 0; i < half; i++) {
              const a = qkv[off + i];
              const b = qkv[off + i + half];
              const cc = cos[t * half + i];
              const ss = sin[t * half + i];
              qkv[off + i] = a * cc - b * ss;
              qkv[off + i + half] = a * ss + b * cc;
            }
          }
        }
        const p = pos0 + t;
        Kc.set(qkv.subarray(base + AW, base + 2 * AW), p * AW);
        Vc.set(qkv.subarray(base + 2 * AW, base + 3 * AW), p * AW);
      }
      for (let t = 0; t < T; t++) {
        const p = pos0 + t;
        for (let hh = 0; hh < H; hh++) {
          const qo = t * 3 * AW + hh * hd;
          let mx = -Infinity;
          for (let j = 0; j <= p; j++) {
            const ko = j * AW + hh * hd;
            let s = 0;
            for (let i = 0; i < hd; i++) s += qkv[qo + i] * Kc[ko + i];
            s *= scale;
            scores[j] = s;
            if (s > mx) mx = s;
          }
          let sum = 0;
          for (let j = 0; j <= p; j++) {
            const e = Math.exp(scores[j] - mx);
            scores[j] = e;
            sum += e;
          }
          const yo = t * AW + hh * hd;
          for (let i = 0; i < hd; i++) y[yo + i] = 0;
          for (let j = 0; j <= p; j++) {
            const w = scores[j] / sum;
            const vo = j * AW + hh * hd;
            for (let i = 0; i < hd; i++) y[yo + i] += w * Vc[vo + i];
          }
        }
      }
      matmul(att, y, T, AW, L.proj, W);

      // ---- Mamba-2: z | xBC | dt, a causal depthwise convolution, the state-space step, a gated RMSNorm
      matmul(zx, h, T, W, L.inProj, inW);
      const conv = S.conv[l];
      const ssm = S.ssm[l];
      for (let t = 0; t < T; t++) {
        const r = t * inW;
        // the convolution: w[c, K-1] meets this position, w[c, 0] the oldest kept one
        for (let ch = 0; ch < convDim; ch++) {
          let s = L.convB[ch];
          const wo = ch * K;
          for (let k = 0; k < K - 1; k++) s += L.convW[wo + k] * conv[k * convDim + ch];
          const cur = zx[r + di + ch];
          s += L.convW[wo + K - 1] * cur;
          u[ch] = silu(s);
        }
        // shift the kept inputs one place: drop the oldest, keep this one
        conv.copyWithin(0, convDim);
        for (let ch = 0; ch < convDim; ch++) conv[(K - 2) * convDim + ch] = zx[r + di + ch];
        const go = t * di;
        for (let sh = 0; sh < SH; sh++) {
          const dt = softplus(zx[r + 2 * di + 2 * N + sh] + L.dtBias[sh]);
          const decay = Math.exp(dt * L.A[sh]);
          for (let pp = 0; pp < P; pp++) {
            const xi = u[sh * P + pp];
            const dx = dt * xi;
            const so = (sh * P + pp) * N;
            let acc = 0;
            for (let nn = 0; nn < N; nn++) {
              const v = ssm[so + nn] * decay + dx * u[di + nn];
              ssm[so + nn] = v;
              acc += v * u[di + N + nn];
            }
            const yv = acc + L.D[sh] * xi;
            g[go + sh * P + pp] = yv * silu(zx[r + sh * P + pp]);
          }
        }
        rmsnormSlice(g, go, g, go, L.ssmNorm, di, m.norm_eps);
      }
      matmul(sOut, g, T, di, L.outProj, W);
      for (let i = 0; i < T * W; i++) x[i] += att[i] + sOut[i];

      // ---- SwiGLU
      for (let t = 0; t < T; t++) rmsnormSlice(h, t * W, x, t * W, L.ln2, W, eps);
      matmul(gate, h, T, W, L.gate, F);
      matmul(up, h, T, W, L.up, F);
      for (let i = 0; i < T * F; i++) gate[i] = silu(gate[i]) * up[i];
      matmul(ff, gate, T, F, L.down, W);
      for (let i = 0; i < T * W; i++) x[i] += ff[i];
    }
    if (!wantLogits) return new Float32Array(0);
    const hl = new Float32Array(W);
    rmsnormSlice(hl, 0, x, (T - 1) * W, this.lnF, W, eps);
    const logits = new Float32Array(c.vocab);
    matmul(logits, hl, 1, W, this.embed, c.vocab);
    return logits;
  }
}
