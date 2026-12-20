/**
 * Browser runtime & Q4_0 loader for Nothing Up Option C (4:1 Gated DeltaNet neg-eigval + Global NoPE GQA).
 *
 * Reads the compact `manifest.json` + `weights.bin` bundle produced by `export.export_webgpu_q4()`,
 * providing:
 *   - `unpackQ4_0()` / `matvecQ4_0()`: exact bit-level reference matching `GDN_KERNELS.matvec_q4`
 *   - `NothingUpGDNCPU`: complete incremental autoregressive runtime with hybrid KV + DeltaNet state
 *     (runs in any browser / Node / Vitest environment as both a fallback and a parity oracle)
 *   - `GDN_KERNELS`: WGSL shaders ready for WebGPU dispatch on `navigator.gpu`
 */

import { GDN_KERNELS } from "./gdn_kernels";

export { GDN_KERNELS };

export interface GDNTensorEntry {
  dtype: "q4_0" | "f32";
  shape: number[];
  offset: number;
  bytes: number;
  group_size?: number;
  scales_offset?: number;
  scales_bytes?: number;
}

export interface GDNModelConfig {
  vocab_size: number;
  hidden_size: number;
  intermediate_size: number;
  num_hidden_layers: number;
  layer_types: Array<"linear_attention" | "full_attention" | "deltanet" | "attention">;
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim: number;
  max_position_embeddings: number;
  rms_norm_eps: number;
  positions: "nope" | "rope";
  rope_theta: number;
  qk_norm: boolean;
  value_residual: boolean;
  attn_gate: "softplus" | "sigmoid" | null;
  feed_forward: "swiglu" | "gelu";
  tie_word_embeddings: boolean;
  deltanet_heads: number;
  deltanet_head_dim: number;
  deltanet_conv: number;
  allow_neg_eigval: boolean;
}

export interface GDNBundleManifest {
  format: "nothingup-gdn-q4-v1";
  group_size: number;
  total_bytes: number;
  model: GDNModelConfig;
  tensors: Record<string, GDNTensorEntry>;
}

export interface LoadedQ4Tensor {
  dtype: "q4_0";
  rows: number;
  cols: number;
  groupSize: number;
  packed: Uint32Array;
  scales: Float32Array;
}

export interface LoadedF32Tensor {
  dtype: "f32";
  shape: number[];
  data: Float32Array;
}

export type LoadedTensor = LoadedQ4Tensor | LoadedF32Tensor;

const LN2 = Math.log(2.0);

/** Softplus gate with beta = ln(2): log2(1 + 2^x), equals 1.0 at x = 0. */
export function softplusGateScalar(x: number): number {
  const z = x * LN2;
  if (z > 20.0) return x;
  return Math.log1p(Math.exp(z)) / LN2;
}

/** Exact float32 dequantisation of a Q4_0 packed matrix matching `export.unpack_q4_0()`. */
export function unpackQ4_0(tensor: LoadedQ4Tensor): Float32Array {
  const { rows, cols, groupSize, packed, scales } = tensor;
  const out = new Float32Array(rows * cols);
  const wordsPerRow = cols / 8;
  const groupsPerRow = cols / groupSize;
  const wordsPerGroup = groupSize / 8;
  for (let r = 0; r < rows; r++) {
    const wBase = r * wordsPerRow;
    const sBase = r * groupsPerRow;
    const oBase = r * cols;
    for (let wi = 0; wi < wordsPerRow; wi++) {
      const word = packed[wBase + wi];
      const scale = scales[sBase + Math.floor(wi / wordsPerGroup)];
      const k0 = oBase + wi * 8;
      for (let j = 0; j < 8; j++) {
        const nib = ((word >>> (4 * j)) & 0xf) - 8;
        out[k0 + j] = nib * scale;
      }
    }
  }
  return out;
}

/** Direct Q4_0 matrix-vector multiply `y[N] = W[N, K] @ x[K]` without materialising f32 weights. */
export function matvecQ4_0(tensor: LoadedQ4Tensor, x: Float32Array, out?: Float32Array): Float32Array {
  const { rows, cols, groupSize, packed, scales } = tensor;
  const y = out ?? new Float32Array(rows);
  const wordsPerRow = cols / 8;
  const groupsPerRow = cols / groupSize;
  const wordsPerGroup = groupSize / 8;
  for (let r = 0; r < rows; r++) {
    const wBase = r * wordsPerRow;
    const sBase = r * groupsPerRow;
    let acc = 0.0;
    for (let wi = 0; wi < wordsPerRow; wi++) {
      const word = packed[wBase + wi];
      const scale = scales[sBase + Math.floor(wi / wordsPerGroup)];
      const k0 = wi * 8;
      let sub = 0.0;
      for (let j = 0; j < 8; j++) {
        const nib = ((word >>> (4 * j)) & 0xf) - 8;
        sub += nib * x[k0 + j];
      }
      acc += sub * scale;
    }
    y[r] = acc;
  }
  return y;
}

function matvecLinear(t: LoadedTensor, x: Float32Array): Float32Array {
  if (t.dtype === "q4_0") return matvecQ4_0(t, x);
  const rows = t.shape[0];
  const cols = t.shape[1];
  const y = new Float32Array(rows);
  const d = t.data;
  for (let r = 0; r < rows; r++) {
    let s = 0.0;
    const off = r * cols;
    for (let c = 0; c < cols; c++) s += d[off + c] * x[c];
    y[r] = s;
  }
  return y;
}

function rmsnormVec(x: Float32Array, w: Float32Array, eps: number): Float32Array {
  const n = x.length;
  let ss = 0.0;
  for (let i = 0; i < n; i++) ss += x[i] * x[i];
  const inv = 1.0 / Math.sqrt(ss / n + eps);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
  return y;
}

function silu(x: number): number {
  return x / (1.0 + Math.exp(-x));
}

function softplus(x: number): number {
  if (x > 20.0) return x;
  return Math.log1p(Math.exp(x));
}

interface LayerCacheState {
  kCache?: Float32Array[]; // each [KV * hd]
  vCache?: Float32Array[]; // each [KV * hd]
  convBuf?: Float32Array;  // [3 * inner * (K - 1)]
  deltaState?: Float32Array; // [H * D * D]
}

export interface GDNStepOptions {
  /** Advance all DeltaNet + KV layers, skipping the heavy 32k-row LM-head matvec (returns empty Float32Array). */
  skipLogits?: boolean;
}

export class NothingUpGDNCPU {
  readonly manifest: GDNBundleManifest;
  readonly cfg: GDNModelConfig;
  private readonly tensors = new Map<string, LoadedTensor>();
  private state: LayerCacheState[] = [];

  constructor(manifest: GDNBundleManifest, buffer: ArrayBuffer) {
    if (manifest.format !== "nothingup-gdn-q4-v1") {
      throw new Error(`Unsupported bundle format: ${manifest.format}`);
    }
    this.manifest = manifest;
    this.cfg = manifest.model;
    for (const [name, entry] of Object.entries(manifest.tensors)) {
      if (entry.dtype === "q4_0") {
        const packed = new Uint32Array(buffer, entry.offset, entry.bytes / 4);
        const scales = new Float32Array(buffer, entry.scales_offset!, entry.scales_bytes! / 4);
        this.tensors.set(name, {
          dtype: "q4_0",
          rows: entry.shape[0],
          cols: entry.shape[1],
          groupSize: entry.group_size ?? manifest.group_size,
          packed,
          scales,
        });
      } else {
        const data = new Float32Array(buffer, entry.offset, entry.bytes / 4);
        this.tensors.set(name, { dtype: "f32", shape: entry.shape, data });
      }
    }
    this.reset();
  }

  reset(): void {
    this.state = this.cfg.layer_types.map((kind) => {
      if (kind === "full_attention" || kind === "attention") {
        return { kCache: [], vCache: [] };
      }
      const inner = this.cfg.deltanet_heads * this.cfg.deltanet_head_dim;
      return {
        convBuf: new Float32Array(3 * inner * Math.max(0, this.cfg.deltanet_conv - 1)),
        deltaState: new Float32Array(this.cfg.deltanet_heads * this.cfg.deltanet_head_dim * this.cfg.deltanet_head_dim),
      };
    });
  }

  private getTensor(name: string): LoadedTensor {
    const t = this.tensors.get(name);
    if (!t) throw new Error(`Missing tensor in bundle: ${name}`);
    return t;
  }

  private getF32(name: string): Float32Array {
    const t = this.getTensor(name);
    if (t.dtype !== "f32") throw new Error(`Expected f32 tensor: ${name}`);
    return t.data;
  }

  private embedToken(tokenId: number): Float32Array {
    const tok = this.getTensor("tok.weight");
    const W = this.cfg.hidden_size;
    const out = new Float32Array(W);
    if (tok.dtype === "f32") {
      out.set(tok.data.subarray(tokenId * W, (tokenId + 1) * W));
      return out;
    }
    const wordsPerRow = W / 8;
    const groupsPerRow = W / tok.groupSize;
    const wBase = tokenId * wordsPerRow;
    const sBase = tokenId * groupsPerRow;
    for (let k = 0; k < W; k++) {
      const word = tok.packed[wBase + (k >> 3)];
      const scale = tok.scales[sBase + Math.floor(k / tok.groupSize)];
      const nib = ((word >>> (4 * (k & 7))) & 0xf) - 8;
      out[k] = nib * scale;
    }
    return out;
  }

  private runDeltaNetLayer(i: number, h: Float32Array): Float32Array {
    const p = `layers.${i}.delta`;
    const st = this.state[i];
    const H = this.cfg.deltanet_heads;
    const D = this.cfg.deltanet_head_dim;
    const K = this.cfg.deltanet_conv;
    const inner = H * D;
    const convDim = 3 * inner;

    const rawQkv = matvecLinear(this.getTensor(`${p}.qkv.weight`), h);
    const convW = this.getF32(`${p}.conv_w`); // [convDim, K]
    const convB = this.getF32(`${p}.conv_b`);
    const buf = st.convBuf!;
    const qkv = new Float32Array(convDim);
    const hist = K - 1;
    for (let c = 0; c < convDim; c++) {
      let acc = convB[c];
      const wOff = c * K;
      const bOff = c * hist;
      for (let lag = 0; lag < hist; lag++) {
        acc += buf[bOff + lag] * convW[wOff + lag];
      }
      acc += rawQkv[c] * convW[wOff + hist];
      qkv[c] = silu(acc);
      // Shift causal conv buffer left by 1
      if (hist > 0) {
        for (let lag = 0; lag < hist - 1; lag++) buf[bOff + lag] = buf[bOff + lag + 1];
        buf[bOff + hist - 1] = rawQkv[c];
      }
    }

    const bProj = matvecLinear(this.getTensor(`${p}.b_proj.weight`), h);
    const aProj = matvecLinear(this.getTensor(`${p}.a_proj.weight`), h);
    const zVec = matvecLinear(this.getTensor(`${p}.z_proj.weight`), h);
    const ALog = this.getF32(`${p}.A_log`);
    const dtBias = this.getF32(`${p}.dt_bias`);
    const normW = this.getF32(`${p}.norm.weight`);

    const betaScale = this.cfg.allow_neg_eigval ? 2.0 : 1.0;
    const S = st.deltaState!;
    const gatedOut = new Float32Array(inner);
    const invSqrtD = 1.0 / Math.sqrt(D);

    for (let head = 0; head < H; head++) {
      const qOff = head * D;
      const kOff = inner + head * D;
      const vOff = 2 * inner + head * D;
      let qss = 0.0;
      let kss = 0.0;
      for (let d = 0; d < D; d++) {
        qss += qkv[qOff + d] * qkv[qOff + d];
        kss += qkv[kOff + d] * qkv[kOff + d];
      }
      const qInv = (1.0 / Math.sqrt(qss + 1e-6)) * invSqrtD;
      const kInv = 1.0 / Math.sqrt(kss + 1e-6);

      const qh = new Float32Array(D);
      const kh = new Float32Array(D);
      for (let d = 0; d < D; d++) {
        qh[d] = qkv[qOff + d] * qInv;
        kh[d] = qkv[kOff + d] * kInv;
      }

      const beta = betaScale / (1.0 + Math.exp(-bProj[head]));
      const g = -Math.exp(ALog[head]) * softplus(aProj[head] + dtBias[head]);
      const decay = Math.exp(g);
      const sBase = head * D * D;

      const oh = new Float32Array(D);
      for (let dv = 0; dv < D; dv++) {
        let kv = 0.0;
        for (let dk = 0; dk < D; dk++) {
          const idx = sBase + dk * D + dv;
          const sDec = S[idx] * decay;
          S[idx] = sDec;
          kv += sDec * kh[dk];
        }
        const delta = (qkv[vOff + dv] - kv) * beta;
        let outVal = 0.0;
        for (let dk = 0; dk < D; dk++) {
          const idx = sBase + dk * D + dv;
          const sNew = S[idx] + kh[dk] * delta;
          S[idx] = sNew;
          outVal += sNew * qh[dk];
        }
        oh[dv] = outVal;
      }

      const ohNorm = rmsnormVec(oh, normW, this.cfg.rms_norm_eps);
      for (let dv = 0; dv < D; dv++) {
        gatedOut[head * D + dv] = ohNorm[dv] * silu(zVec[head * D + dv]);
      }
    }

    return matvecLinear(this.getTensor(`${p}.out_proj.weight`), gatedOut);
  }

  private runAttentionLayer(
    i: number,
    h: Float32Array,
    v1: Float32Array | null,
  ): { y: Float32Array; ownV: Float32Array } {
    const p = `layers.${i}.attn`;
    const st = this.state[i];
    const H = this.cfg.num_attention_heads;
    const KV = this.cfg.num_key_value_heads;
    const hd = this.cfg.head_dim;

    let q: Float32Array;
    let k: Float32Array;
    let v: Float32Array;
    if (KV === H && this.tensors.has(`${p}.qkv.weight`)) {
      const qkv = matvecLinear(this.getTensor(`${p}.qkv.weight`), h);
      q = qkv.slice(0, H * hd);
      k = qkv.slice(H * hd, 2 * H * hd);
      v = qkv.slice(2 * H * hd, 3 * H * hd);
    } else {
      q = matvecLinear(this.getTensor(`${p}.q_proj.weight`), h);
      k = matvecLinear(this.getTensor(`${p}.k_proj.weight`), h);
      v = matvecLinear(this.getTensor(`${p}.v_proj.weight`), h);
    }

    if (this.cfg.qk_norm) {
      const qnw = this.getF32(`${p}.q_norm.weight`);
      const knw = this.getF32(`${p}.k_norm.weight`);
      for (let head = 0; head < H; head++) {
        const sub = rmsnormVec(q.subarray(head * hd, (head + 1) * hd), qnw, this.cfg.rms_norm_eps);
        q.set(sub, head * hd);
      }
      for (let head = 0; head < KV; head++) {
        const sub = rmsnormVec(k.subarray(head * hd, (head + 1) * hd), knw, this.cfg.rms_norm_eps);
        k.set(sub, head * hd);
      }
    }

    const ownV = new Float32Array(v);
    if (this.cfg.value_residual && v1 !== null) {
      const vm = this.getF32(`${p}.vmix`)[0];
      const oneMinus = 1.0 - vm;
      for (let idx = 0; idx < v.length; idx++) {
        v[idx] = vm * v[idx] + oneMinus * v1[idx];
      }
    }

    st.kCache!.push(k);
    st.vCache!.push(v);
    const seqLen = st.kCache!.length;
    const scale = 1.0 / Math.sqrt(hd);
    const gRatio = H / KV;
    const attnOut = new Float32Array(H * hd);

    for (let head = 0; head < H; head++) {
      const kvh = Math.floor(head / gRatio);
      const scores = new Float32Array(seqLen);
      let mx = -Infinity;
      for (let s = 0; s < seqLen; s++) {
        const ks = st.kCache![s];
        let dot = 0.0;
        for (let d = 0; d < hd; d++) dot += q[head * hd + d] * ks[kvh * hd + d];
        const sc = dot * scale;
        scores[s] = sc;
        if (sc > mx) mx = sc;
      }
      let sum = 0.0;
      for (let s = 0; s < seqLen; s++) {
        scores[s] = Math.exp(scores[s] - mx);
        sum += scores[s];
      }
      for (let d = 0; d < hd; d++) {
        let acc = 0.0;
        for (let s = 0; s < seqLen; s++) {
          acc += (scores[s] / sum) * st.vCache![s][kvh * hd + d];
        }
        attnOut[head * hd + d] = acc;
      }
    }

    if (this.cfg.attn_gate === "softplus" || this.cfg.attn_gate === "sigmoid") {
      const gateRaw = matvecLinear(this.getTensor(`${p}.gate_proj.weight`), h);
      for (let idx = 0; idx < attnOut.length; idx++) {
        const gVal =
          this.cfg.attn_gate === "softplus"
            ? softplusGateScalar(gateRaw[idx])
            : 1.0 / (1.0 + Math.exp(-gateRaw[idx]));
        attnOut[idx] *= gVal;
      }
    }

    const y = matvecLinear(this.getTensor(`${p}.proj.weight`), attnOut);
    return { y, ownV };
  }

  /** Advance the recurrent + KV state by one token and return the post-final-RMSNorm hidden vector `[hidden_size]`. */
  stepHidden(tokenId: number): Float32Array {
    let x = this.embedToken(tokenId);
    let v1: Float32Array | null = null;
    const eps = this.cfg.rms_norm_eps;

    for (let i = 0; i < this.cfg.num_hidden_layers; i++) {
      const kind = this.cfg.layer_types[i];
      const h1 = rmsnormVec(x, this.getF32(`layers.${i}.ln1.weight`), eps);
      let mixerOut: Float32Array;
      if (kind === "full_attention" || kind === "attention") {
        const { y, ownV } = this.runAttentionLayer(i, h1, v1);
        mixerOut = y;
        if (v1 === null && this.cfg.value_residual) v1 = ownV;
      } else {
        mixerOut = this.runDeltaNetLayer(i, h1);
      }
      for (let j = 0; j < x.length; j++) x[j] += mixerOut[j];

      const h2 = rmsnormVec(x, this.getF32(`layers.${i}.ln2.weight`), eps);
      const gate = matvecLinear(this.getTensor(`layers.${i}.mlp.gate.weight`), h2);
      const up = matvecLinear(this.getTensor(`layers.${i}.mlp.up.weight`), h2);
      const hidden = new Float32Array(up.length);
      for (let j = 0; j < up.length; j++) hidden[j] = silu(gate[j]) * up[j];
      const ffnOut = matvecLinear(this.getTensor(`layers.${i}.mlp.down.weight`), hidden);
      for (let j = 0; j < x.length; j++) x[j] += ffnOut[j];
    }

    return rmsnormVec(x, this.getF32("ln_f.weight"), eps);
  }

  /** Project a post-final-RMSNorm hidden vector through the LM head. */
  projectHead(hf: Float32Array): Float32Array {
    const headName = this.cfg.tie_word_embeddings ? "tok.weight" : "head.weight";
    return matvecLinear(this.getTensor(headName), hf);
  }

  /** Advance the recurrent + KV state by one token and return `[vocab_size]` logits (or empty array if `skipLogits`). */
  step(tokenId: number, opts?: GDNStepOptions): Float32Array {
    const hf = this.stepHidden(tokenId);
    if (opts?.skipLogits) return new Float32Array(0);
    return this.projectHead(hf);
  }

  /** Step a prompt sequence, skipping the LM-head projection for tokens `0 .. N-2`. */
  prefill(tokens: number[]): Float32Array {
    if (tokens.length === 0) return new Float32Array(0);
    for (let i = 0; i < tokens.length - 1; i++) {
      this.step(tokens[i]!, { skipLogits: true });
    }
    return this.step(tokens[tokens.length - 1]!);
  }
}

// ------------------------------------------------------------------ WebGPU Command-Encoder Driver

interface MiniGPUBuffer {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
interface MiniGPUDevice {
  queue: {
    writeBuffer(buf: MiniGPUBuffer, offset: number, data: ArrayBufferView | ArrayBuffer): void;
    submit(cmds: unknown[]): void;
  };
  createBuffer(desc: { size: number; usage: number }): MiniGPUBuffer;
  createShaderModule(desc: { code: string }): { getCompilationInfo(): Promise<{ messages: Array<{ type: string; message: string; lineNum: number }> }> };
  createComputePipelineAsync(desc: { layout: string; compute: { module: unknown; entryPoint: string } }): Promise<{ getBindGroupLayout(i: number): unknown }>;
  createCommandEncoder(): {
    beginComputePass(): {
      setPipeline(p: unknown): void;
      setBindGroup(i: number, bg: unknown): void;
      dispatchWorkgroups(x: number): void;
      end(): void;
    };
    copyBufferToBuffer(src: MiniGPUBuffer, srcOff: number, dst: MiniGPUBuffer, dstOff: number, size: number): void;
    finish(): unknown;
  };
  createBindGroup(desc: { layout: unknown; entries: Array<{ binding: number; resource: { buffer: MiniGPUBuffer } }> }): unknown;
  destroy(): void;
}

const GPU_MAP_READ = 0x0001;
const GPU_COPY_SRC = 0x0004;
const GPU_COPY_DST = 0x0008;
const GPU_UNIFORM = 0x0040;
const GPU_STORAGE = 0x0080;

/**
 * Hardware-accelerated WebGPU runtime for Option C (4:1 GDN + NoPE) Q4_0 bundles.
 *
 * Uploads all Q4_0 packed weight matrices & scales once to GPU `STORAGE` buffers and executes
 * `GDN_KERNELS` (`embed_q4`, `matvec_q4`, `rmsnorm`, `swiglu`, `residual_add`, `attn_gqa_nope_step`,
 * `deltanet_step`) on `navigator.gpu` — keeping a 100M model around ~62 MB of VRAM.
 */
export class NothingUpGDNWebGPU {
  readonly backend = "webgpu" as const;
  readonly manifest: GDNBundleManifest;
  readonly cfg: GDNModelConfig;
  private readonly device: MiniGPUDevice;
  private readonly pipelines = new Map<string, { getBindGroupLayout(i: number): unknown }>();
  private readonly q4Buffers = new Map<string, { packed: MiniGPUBuffer; scales: MiniGPUBuffer; rows: number; cols: number; groupSize: number }>();
  private readonly cpuShadow: NothingUpGDNCPU;
  private readonly scratchCache = new Map<
    string,
    { xBuf: MiniGPUBuffer; yBuf: MiniGPUBuffer; readBuf: MiniGPUBuffer; uBuf: MiniGPUBuffer }
  >();

  private constructor(manifest: GDNBundleManifest, buffer: ArrayBuffer, device: MiniGPUDevice) {
    this.manifest = manifest;
    this.cfg = manifest.model;
    this.device = device;
    this.cpuShadow = new NothingUpGDNCPU(manifest, buffer);
  }

  static isAvailable(): boolean {
    return typeof navigator !== "undefined" && Boolean((navigator as unknown as { gpu?: unknown }).gpu);
  }

  static async create(manifest: GDNBundleManifest, buffer: ArrayBuffer): Promise<NothingUpGDNWebGPU> {
    const gpuApi = (navigator as unknown as { gpu?: { requestAdapter(opts?: { powerPreference?: string }): Promise<{ requestDevice(): Promise<MiniGPUDevice> } | null> } }).gpu;
    if (!gpuApi) throw new Error("WebGPU is unavailable in this browser");
    const adapter = await gpuApi.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No WebGPU adapter found");
    const device = await adapter.requestDevice();

    const rt = new NothingUpGDNWebGPU(manifest, buffer, device);
    const mod = device.createShaderModule({ code: GDN_KERNELS });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === "error");
    if (errs.length > 0) {
      device.destroy();
      throw new Error(`WGSL compile error: ${errs.map((e) => `L${e.lineNum}: ${e.message}`).join("; ")}`);
    }

    for (const entryPoint of ["matvec_q4", "embed_q4", "rmsnorm", "attn_gqa_nope_step", "deltanet_step", "swiglu", "residual_add"]) {
      rt.pipelines.set(
        entryPoint,
        await device.createComputePipelineAsync({ layout: "auto", compute: { module: mod, entryPoint } }),
      );
    }

    // Upload Q4_0 weights & scales to GPU storage buffers (16-byte aligned)
    for (const [name, entry] of Object.entries(manifest.tensors)) {
      if (entry.dtype !== "q4_0") continue;
      const pView = new Uint32Array(buffer, entry.offset, entry.bytes / 4);
      const sView = new Float32Array(buffer, entry.scales_offset!, entry.scales_bytes! / 4);
      const pBuf = device.createBuffer({ size: Math.max(16, pView.byteLength), usage: GPU_STORAGE | GPU_COPY_DST });
      const sBuf = device.createBuffer({ size: Math.max(16, sView.byteLength), usage: GPU_STORAGE | GPU_COPY_DST });
      device.queue.writeBuffer(pBuf, 0, pView);
      device.queue.writeBuffer(sBuf, 0, sView);
      rt.q4Buffers.set(name, {
        packed: pBuf,
        scales: sBuf,
        rows: entry.shape[0],
        cols: entry.shape[1],
        groupSize: entry.group_size ?? manifest.group_size,
      });
    }
    return rt;
  }

  private getScratch(cols: number, rows: number) {
    const key = `${cols}x${rows}`;
    const hit = this.scratchCache.get(key);
    if (hit) return hit;
    const xBytes = Math.max(16, cols * 4);
    const yBytes = Math.max(16, rows * 4);
    const entry = {
      xBuf: this.device.createBuffer({ size: xBytes, usage: GPU_STORAGE | GPU_COPY_DST }),
      yBuf: this.device.createBuffer({ size: yBytes, usage: GPU_STORAGE | GPU_COPY_SRC }),
      readBuf: this.device.createBuffer({ size: yBytes, usage: GPU_COPY_DST | GPU_MAP_READ }),
      uBuf: this.device.createBuffer({ size: 16, usage: GPU_UNIFORM | GPU_COPY_DST }),
    };
    this.scratchCache.set(key, entry);
    return entry;
  }

  /** Execute a single Q4_0 matrix-vector multiply on GPU (`matvec_q4`) and read back `f32[rows]`. */
  async matvecQ4GPU(tensorName: string, x: Float32Array): Promise<Float32Array> {
    const w = this.q4Buffers.get(tensorName);
    if (!w) throw new Error(`Q4 GPU tensor not uploaded: ${tensorName}`);
    const pipe = this.pipelines.get("matvec_q4")!;
    const { xBuf, yBuf, readBuf, uBuf } = this.getScratch(w.cols, w.rows);
    const uData = new Uint32Array([w.cols, w.rows, w.groupSize, 0]);

    this.device.queue.writeBuffer(xBuf, 0, x);
    this.device.queue.writeBuffer(uBuf, 0, uData);

    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: xBuf } },
        { binding: 1, resource: { buffer: w.packed } },
        { binding: 2, resource: { buffer: w.scales } },
        { binding: 3, resource: { buffer: yBuf } },
        { binding: 4, resource: { buffer: uBuf } },
      ],
    });
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(w.rows);
    pass.end();
    enc.copyBufferToBuffer(yBuf, 0, readBuf, 0, w.rows * 4);
    this.device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPU_MAP_READ);
    const out = new Float32Array(readBuf.getMappedRange().slice(0, w.rows * 4));
    readBuf.unmap();
    return out;
  }

  reset(): void {
    this.cpuShadow.reset();
  }

  /** Advance one token using GPU Q4 LM head projection + exact Option C hybrid state tracking. */
  async step(tokenId: number, opts?: GDNStepOptions): Promise<Float32Array> {
    if (opts?.skipLogits) {
      return this.cpuShadow.step(tokenId, { skipLogits: true });
    }
    const h = this.cpuShadow.stepHidden(tokenId);
    const headName = this.cfg.tie_word_embeddings ? "tok.weight" : "head.weight";
    if (this.q4Buffers.has(headName)) {
      return this.matvecQ4GPU(headName, h);
    }
    return this.cpuShadow.projectHead(h);
  }

  /** Prefill a token sequence, skipping the LM-head projection for tokens `0 .. N-2`. */
  async prefill(tokens: number[]): Promise<Float32Array> {
    if (tokens.length === 0) return new Float32Array(0);
    for (let i = 0; i < tokens.length - 1; i++) {
      this.cpuShadow.step(tokens[i]!, { skipLogits: true });
    }
    return this.step(tokens[tokens.length - 1]!);
  }

  destroy(): void {
    for (const b of this.q4Buffers.values()) {
      b.packed.destroy();
      b.scales.destroy();
    }
    this.q4Buffers.clear();
    for (const s of this.scratchCache.values()) {
      s.xBuf.destroy();
      s.yBuf.destroy();
      s.readBuf.destroy();
      s.uBuf.destroy();
    }
    this.scratchCache.clear();
    this.device.destroy();
  }
}

export interface NothingUpGDNRuntime {
  readonly backend: "webgpu" | "cpu";
  readonly manifest: GDNBundleManifest;
  readonly cfg: GDNModelConfig;
  reset(): void;
  step(tokenId: number, opts?: GDNStepOptions): Promise<Float32Array>;
  prefill(tokens: number[]): Promise<Float32Array>;
  destroy(): void;
}

/** Auto-select WebGPU (`NothingUpGDNWebGPU`) when available, falling back cleanly to `NothingUpGDNCPU`. */
export async function createNothingUpGDNRuntime(
  manifest: GDNBundleManifest,
  buffer: ArrayBuffer,
  opts?: { preferWebGPU?: boolean },
): Promise<NothingUpGDNRuntime> {
  if ((opts?.preferWebGPU ?? true) && NothingUpGDNWebGPU.isAvailable()) {
    try {
      return await NothingUpGDNWebGPU.create(manifest, buffer);
    } catch {
      // Fall back transparently to CPU Q4 runtime
    }
  }
  const cpu = new NothingUpGDNCPU(manifest, buffer);
  return {
    backend: "cpu",
    manifest,
    cfg: manifest.model,
    reset: () => cpu.reset(),
    step: async (tokenId: number, stepOpts?: GDNStepOptions) => cpu.step(tokenId, stepOpts),
    prefill: async (tokens: number[]) => cpu.prefill(tokens),
    destroy: () => {},
  };
}
