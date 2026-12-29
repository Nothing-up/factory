/**
 * WebGPU & CPU Q4_0 runtime with IEEE-754 `f16`-scale and mixed per-tensor `group_size` support
 * for Nothing Up Option C (4:1 Gated DeltaNet neg-eigval + Global NoPE GQA) bundles.
 *
 * Uses WGSL built-in `unpack2x16float` on `array<u32>` (two little-endian `f16` scales per `u32`),
 * requiring NO WebGPU `shader-f16` extension while remaining 100% backward compatible with `f32`
 * scales (`bitcast<f32>`) inside the same shader and loader.
 */

import type {
  GDNBundleManifest,
  GDNModelConfig,
  GDNStepOptions,
  GDNTensorEntry,
} from './types.js';

export type GDNScaleDtype = 'f32' | 'f16';

export interface GDNTensorEntryExt extends GDNTensorEntry {
  scales_dtype?: GDNScaleDtype;
}

export interface GDNBundleManifestExt extends Omit<GDNBundleManifest, 'tensors'> {
  scales_dtype?: GDNScaleDtype;
  tensors: Record<string, GDNTensorEntryExt>;
}

/** Return true when a manifest or any of its Q4 tensors uses `f16` scales. */
export function manifestUsesF16Scales(manifest: GDNBundleManifestExt): boolean {
  if (manifest.scales_dtype === 'f16') return true;
  for (const entry of Object.values(manifest.tensors)) {
    if (entry.dtype === 'q4_0' && entry.scales_dtype === 'f16') return true;
  }
  return false;
}

/** Resolve a tensor's scale dtype (`entry.scales_dtype` -> `manifest.scales_dtype` -> `'f32'`). */
export function resolveScaleDtype(
  manifest: GDNBundleManifestExt,
  entry: GDNTensorEntryExt,
): GDNScaleDtype {
  return entry.scales_dtype ?? manifest.scales_dtype ?? 'f32';
}

/** Exact IEEE-754 binary16 (uint16 bit pattern) -> binary32 number conversion (matches WGSL `unpack2x16float`). */
export function f16ToF32(h: number): number {
  const s = (h >>> 15) & 0x1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  let val: number;
  if (e === 0) {
    if (m === 0) return s ? -0 : 0;
    val = (m / 1024) * 2 ** -14;
  } else if (e === 31) {
    return m === 0 ? (s ? -Infinity : Infinity) : NaN;
  } else {
    val = (1 + m / 1024) * 2 ** (e - 15);
  }
  return s ? -val : val;
}

const F16_LUT = new Float32Array(65536);
for (let i = 0; i < 65536; i++) {
  F16_LUT[i] = f16ToF32(i);
}

/** Decode a `Uint16Array` of IEEE-754 little-endian `f16` scales into `Float32Array`. */
export function unpackF16Scales(scalesF16: Uint16Array): Float32Array {
  const out = new Float32Array(scalesF16.length);
  for (let i = 0; i < scalesF16.length; i++) out[i] = F16_LUT[scalesF16[i]!]!;
  return out;
}

/**
 * Copy raw scale bytes from `weights.bin` into a 4-byte-aligned, >=16-byte `Uint8Array` ready for
 * WebGPU `array<u32>` storage buffer upload (safely zero-padding odd `f16` group counts).
 */
export function padScaleBytesForU32Upload(
  buffer: ArrayBuffer,
  scalesOffset: number,
  scalesBytes: number,
): Uint8Array {
  const wordCount = Math.ceil(scalesBytes / 4);
  const out = new Uint8Array(Math.max(16, wordCount * 4));
  out.set(new Uint8Array(buffer, scalesOffset, scalesBytes));
  return out;
}

export interface LoadedQ4F16Tensor {
  dtype: 'q4_0';
  rows: number;
  cols: number;
  groupSize: number;
  scalesDtype: GDNScaleDtype;
  packed: Uint32Array;
  scalesF32?: Float32Array;
  scalesF16?: Uint16Array;
}

export interface LoadedF32Tensor {
  dtype: 'f32';
  shape: number[];
  data: Float32Array;
}

export type LoadedTensorExt = LoadedQ4F16Tensor | LoadedF32Tensor;

/** Read one scale value as float32 from either `f32` or `f16` storage. */
export function readQ4Scale(tensor: LoadedQ4F16Tensor, scaleIdx: number): number {
  if (tensor.scalesDtype === 'f16') {
    return F16_LUT[tensor.scalesF16![scaleIdx]!]!;
  }
  return tensor.scalesF32![scaleIdx]!;
}

/** Exact float32 dequantisation of a Q4_0 tensor supporting both `f32` and `f16` scales. */
export function unpackQ4_0Any(tensor: LoadedQ4F16Tensor): Float32Array {
  const { rows, cols, groupSize, packed } = tensor;
  const out = new Float32Array(rows * cols);
  const wordsPerRow = cols / 8;
  const groupsPerRow = cols / groupSize;
  const wordsPerGroup = groupSize / 8;
  for (let r = 0; r < rows; r++) {
    const wBase = r * wordsPerRow;
    const sBase = r * groupsPerRow;
    const oBase = r * cols;
    for (let wi = 0; wi < wordsPerRow; wi++) {
      const word = packed[wBase + wi]!;
      const scale = readQ4Scale(tensor, sBase + Math.floor(wi / wordsPerGroup));
      const k0 = oBase + wi * 8;
      for (let j = 0; j < 8; j++) {
        const nib = ((word >>> (4 * j)) & 0xf) - 8;
        out[k0 + j] = nib * scale;
      }
    }
  }
  return out;
}

/** Direct Q4_0 matrix-vector multiply `y[N] = W[N, K] @ x[K]` supporting both `f32` and `f16` scales. */
export function matvecQ4_0Any(
  tensor: LoadedQ4F16Tensor,
  x: Float32Array,
  out?: Float32Array,
): Float32Array {
  const { rows, cols, groupSize, packed, scalesDtype, scalesF16, scalesF32 } = tensor;
  const y = out ?? new Float32Array(rows);
  const wordsPerRow = cols / 8;
  const groupsPerRow = cols / groupSize;
  const wordsPerGroup = groupSize / 8;
  for (let r = 0; r < rows; r++) {
    const wBase = r * wordsPerRow;
    const sBase = r * groupsPerRow;
    let acc = 0.0;
    for (let wi = 0; wi < wordsPerRow; wi++) {
      const word = packed[wBase + wi]!;
      const sIdx = sBase + Math.floor(wi / wordsPerGroup);
      const scale = scalesDtype === 'f16' ? F16_LUT[scalesF16![sIdx]!]! : scalesF32![sIdx]!;
      const k0 = wi * 8;
      let sub = 0.0;
      for (let j = 0; j < 8; j++) {
        const nib = ((word >>> (4 * j)) & 0xf) - 8;
        sub += nib * x[k0 + j]!;
      }
      acc += sub * scale;
    }
    y[r] = acc;
  }
  return y;
}

/**
 * WGSL compute shaders supporting per-tensor `f16` scales via `unpack2x16float` (zero `shader-f16`
 * extension required) and per-tensor `f32` scales via `bitcast<f32>`, plus mixed `group_size`.
 */
export const GDN_KERNELS_F16 = /* wgsl */ `
struct MMQ4 { K: u32, N: u32, group_size: u32, scales_is_f16: u32 };
struct EmbQ4 { token_id: u32, W: u32, group_size: u32, scales_is_f16: u32 };
struct RMSP { N: u32, eps: f32, pad0: u32, pad1: u32 };
struct AttnStep { H: u32, KV: u32, hd: u32, seq_len: u32, use_softplus: u32, pad0: u32, pad1: u32, pad2: u32 };
struct DeltaStep { H: u32, D: u32, allow_neg_eigval: u32, eps: f32 };
struct ActP { n: u32, pad0: u32, pad1: u32, pad2: u32 };
struct ConvP { conv_dim: u32, K: u32, pad0: u32, pad1: u32 };
struct PrepP { H: u32, beta_scale: f32, pad0: u32, pad1: u32 };
struct HeadNormP { n_heads: u32, hd: u32, eps: f32, pad: u32 };
struct KVP { len: u32, pos: u32, save_v1: u32, apply_vmix: u32 };

const WG: u32 = 256u;
const WG64: u32 = 64u;
const LN2: f32 = 0.6931471805599453;

// -------------------------------------------------------------------------------------------------
// matvec_q4: y[row] = sum_k x[k] * dequant_q4(W[row, k]), one workgroup per output row.
// q4_s holds either packed pairs of IEEE-754 f16 scales (scales_is_f16=1, decoded via
// unpack2x16float) or bitcast f32 scales (scales_is_f16=0).
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> q4_x: array<f32>;
@group(0) @binding(1) var<storage, read> q4_w: array<u32>;
@group(0) @binding(2) var<storage, read> q4_s: array<u32>;
@group(0) @binding(3) var<storage, read_write> q4_y: array<f32>;
@group(0) @binding(4) var<uniform> q4_p: MMQ4;

var<workgroup> q4_part: array<f32, 256>;

@compute @workgroup_size(256)
fn matvec_q4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= q4_p.N) { return; }
  let tid = lid.x;
  let words_per_row = q4_p.K / 8u;
  let groups_per_row = q4_p.K / q4_p.group_size;
  let words_per_group = q4_p.group_size / 8u;
  let w_base = row * words_per_row;
  let s_base = row * groups_per_row;

  var acc = 0.0;
  for (var wi = tid; wi < words_per_row; wi = wi + WG) {
    let packed = q4_w[w_base + wi];
    let s_idx = s_base + (wi / words_per_group);
    var scale: f32;
    if (q4_p.scales_is_f16 != 0u) {
      let pair = unpack2x16float(q4_s[s_idx >> 1u]);
      scale = select(pair.x, pair.y, (s_idx & 1u) != 0u);
    } else {
      scale = bitcast<f32>(q4_s[s_idx]);
    }
    let k0 = wi * 8u;
    var sub = 0.0;
    for (var j = 0u; j < 8u; j = j + 1u) {
      let nib = i32((packed >> (4u * j)) & 0xFu) - 8;
      sub = sub + f32(nib) * q4_x[k0 + j];
    }
    acc = acc + sub * scale;
  }
  q4_part[tid] = acc;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { q4_part[tid] = q4_part[tid] + q4_part[tid + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (tid == 0u) { q4_y[row] = q4_part[0]; }
}

// matvec_q4_64: workgroup_size(64) fast path for K <= 512 (avoids idle threads and extra barriers).
var<workgroup> q4_part64: array<f32, 64>;

@compute @workgroup_size(64)
fn matvec_q4_64(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= q4_p.N) { return; }
  let tid = lid.x;
  let words_per_row = q4_p.K / 8u;
  let groups_per_row = q4_p.K / q4_p.group_size;
  let words_per_group = q4_p.group_size / 8u;
  let w_base = row * words_per_row;
  let s_base = row * groups_per_row;

  var acc = 0.0;
  for (var wi = tid; wi < words_per_row; wi = wi + WG64) {
    let packed = q4_w[w_base + wi];
    let s_idx = s_base + (wi / words_per_group);
    var scale: f32;
    if (q4_p.scales_is_f16 != 0u) {
      let pair = unpack2x16float(q4_s[s_idx >> 1u]);
      scale = select(pair.x, pair.y, (s_idx & 1u) != 0u);
    } else {
      scale = bitcast<f32>(q4_s[s_idx]);
    }
    let k0 = wi * 8u;
    var sub = 0.0;
    for (var j = 0u; j < 8u; j = j + 1u) {
      let nib = i32((packed >> (4u * j)) & 0xFu) - 8;
      sub = sub + f32(nib) * q4_x[k0 + j];
    }
    acc = acc + sub * scale;
  }
  q4_part64[tid] = acc;
  workgroupBarrier();

  var stride = 32u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { q4_part64[tid] = q4_part64[tid] + q4_part64[tid + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (tid == 0u) { q4_y[row] = q4_part64[0]; }
}

// -------------------------------------------------------------------------------------------------
// embed_q4: dequantise one row token_id of Q4_0 tied embedding table into f32 hidden vector [W].
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> eq_w: array<u32>;
@group(0) @binding(1) var<storage, read> eq_s: array<u32>;
@group(0) @binding(2) var<storage, read_write> eq_y: array<f32>;
@group(0) @binding(3) var<uniform> eq_p: EmbQ4;

@compute @workgroup_size(256)
fn embed_q4(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= eq_p.W) { return; }
  let words_per_row = eq_p.W / 8u;
  let groups_per_row = eq_p.W / eq_p.group_size;
  let wi = k / 8u;
  let j = k % 8u;
  let packed = eq_w[eq_p.token_id * words_per_row + wi];
  let s_idx = eq_p.token_id * groups_per_row + (k / eq_p.group_size);
  var scale: f32;
  if (eq_p.scales_is_f16 != 0u) {
    let pair = unpack2x16float(eq_s[s_idx >> 1u]);
    scale = select(pair.x, pair.y, (s_idx & 1u) != 0u);
  } else {
    scale = bitcast<f32>(eq_s[s_idx]);
  }
  let nib = i32((packed >> (4u * j)) & 0xFu) - 8;
  eq_y[k] = f32(nib) * scale;
}

// -------------------------------------------------------------------------------------------------
// rmsnorm: single-row RMSNorm in f32 (matches PyTorch F.rms_norm with eps=1e-5).
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> rn_x: array<f32>;
@group(0) @binding(1) var<storage, read> rn_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> rn_y: array<f32>;
@group(0) @binding(3) var<uniform> rn_p: RMSP;

var<workgroup> rn_part: array<f32, 256>;
var<workgroup> rn_inv: f32;

@compute @workgroup_size(256)
fn rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var ss = 0.0;
  for (var i = tid; i < rn_p.N; i = i + WG) {
    let v = rn_x[i];
    ss = ss + v * v;
  }
  rn_part[tid] = ss;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { rn_part[tid] = rn_part[tid] + rn_part[tid + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (tid == 0u) { rn_inv = inverseSqrt(rn_part[0] / f32(rn_p.N) + rn_p.eps); }
  workgroupBarrier();
  for (var i = tid; i < rn_p.N; i = i + WG) {
    rn_y[i] = rn_x[i] * rn_inv * rn_w[i];
  }
}

// -------------------------------------------------------------------------------------------------
// attn_gqa_nope_step: single-token GQA NoPE attention supporting head_dim <= 128 via online
// streaming softmax (O(1) workgroup memory: ~516 B, well within WebGPU's 16 KiB default limit).
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> ag_q: array<f32>;
@group(0) @binding(1) var<storage, read> ag_kcache: array<f32>;
@group(0) @binding(2) var<storage, read> ag_vcache: array<f32>;
@group(0) @binding(3) var<storage, read> ag_gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> ag_out: array<f32>;
@group(0) @binding(5) var<uniform> ag_p: AttnStep;

var<workgroup> ag_red: array<f32, 128>;
var<workgroup> ag_score: f32;

@compute @workgroup_size(128)
fn attn_gqa_nope_step(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  if (h >= ag_p.H) { return; }
  let d = lid.x;
  let in_bounds = d < ag_p.hd;
  let g_ratio = ag_p.H / ag_p.KV;
  let kvh = h / g_ratio;
  let scale = inverseSqrt(f32(ag_p.hd));
  var q_val = 0.0;
  if (in_bounds) {
    q_val = ag_q[h * ag_p.hd + d];
  }
  let kv_stride = ag_p.KV * ag_p.hd;

  var mx = 0.0;
  var tot = 0.0;
  var acc = 0.0;

  for (var s = 0u; s < ag_p.seq_len; s = s + 1u) {
    var k_val = 0.0;
    if (in_bounds) {
      k_val = ag_kcache[s * kv_stride + kvh * ag_p.hd + d];
    }
    ag_red[d] = q_val * k_val;
    workgroupBarrier();
    var stride = 64u;
    loop {
      if (stride == 0u) { break; }
      if (d < stride) {
        ag_red[d] = ag_red[d] + ag_red[d + stride];
      }
      workgroupBarrier();
      stride = stride / 2u;
    }
    if (d == 0u) { ag_score = ag_red[0] * scale; }
    workgroupBarrier();

    let sc = ag_score;
    if (s == 0u) {
      mx = sc;
      tot = 1.0;
      if (in_bounds) {
        acc = ag_vcache[s * kv_stride + kvh * ag_p.hd + d];
      }
    } else {
      let new_mx = max(mx, sc);
      let alpha = exp(mx - new_mx);
      let w = exp(sc - new_mx);
      tot = tot * alpha + w;
      if (in_bounds) {
        let v_val = ag_vcache[s * kv_stride + kvh * ag_p.hd + d];
        acc = acc * alpha + w * v_val;
      }
      mx = new_mx;
    }
  }

  if (in_bounds) {
    var out_val = acc / tot;
    if (ag_p.use_softplus == 1u) {
      let g_in = ag_gate[h * ag_p.hd + d];
      let z = g_in * LN2;
      let sp = select(log(1.0 + exp(z)) / LN2, g_in, z > 20.0);
      out_val = out_val * sp;
    } else if (ag_p.use_softplus == 2u) {
      let g_in = ag_gate[h * ag_p.hd + d];
      out_val = out_val * (1.0 / (1.0 + exp(-g_in)));
    }
    ag_out[h * ag_p.hd + d] = out_val;
  }
}

// -------------------------------------------------------------------------------------------------
// deltanet_step: O(1)-memory Gated DeltaNet recurrent step.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> dn_qkv: array<f32>;
@group(0) @binding(1) var<storage, read> dn_beta_g: array<f32>;
@group(0) @binding(2) var<storage, read> dn_z: array<f32>;
@group(0) @binding(3) var<storage, read> dn_norm_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> dn_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> dn_out: array<f32>;
@group(0) @binding(6) var<uniform> dn_p: DeltaStep;

var<workgroup> dn_q: array<f32, 128>;
var<workgroup> dn_k: array<f32, 128>;
var<workgroup> dn_o: array<f32, 128>;
var<workgroup> dn_red: array<f32, 128>;
var<workgroup> dn_inv: f32;

@compute @workgroup_size(128)
fn deltanet_step(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  if (h >= dn_p.H) { return; }
  let d = lid.x;
  let D = dn_p.D;
  let in_bounds = d < D;
  let inner = dn_p.H * D;
  var q_raw = 0.0;
  var k_raw = 0.0;
  var v_val = 0.0;
  if (in_bounds) {
    q_raw = dn_qkv[h * D + d];
    k_raw = dn_qkv[inner + h * D + d];
    v_val = dn_qkv[2u * inner + h * D + d];
  }

  dn_red[d] = q_raw * q_raw;
  workgroupBarrier();
  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride) { dn_red[d] = dn_red[d] + dn_red[d + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (d == 0u) { dn_inv = inverseSqrt(dn_red[0] + 1e-6) * inverseSqrt(f32(D)); }
  workgroupBarrier();
  if (in_bounds) { dn_q[d] = q_raw * dn_inv; }

  dn_red[d] = k_raw * k_raw;
  workgroupBarrier();
  stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride) { dn_red[d] = dn_red[d] + dn_red[d + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (d == 0u) { dn_inv = inverseSqrt(dn_red[0] + 1e-6); }
  workgroupBarrier();
  if (in_bounds) { dn_k[d] = k_raw * dn_inv; }
  workgroupBarrier();

  var out_d = 0.0;
  if (in_bounds) {
    let beta = dn_beta_g[h];
    let decay = dn_beta_g[dn_p.H + h];
    let s_base = h * D * D;

    var kv = 0.0;
    for (var dk = 0u; dk < D; dk = dk + 1u) {
      let s_dec = dn_state[s_base + dk * D + d] * decay;
      dn_state[s_base + dk * D + d] = s_dec;
      kv = kv + s_dec * dn_k[dk];
    }
    let delta_d = (v_val - kv) * beta;
    for (var dk = 0u; dk < D; dk = dk + 1u) {
      let s_new = dn_state[s_base + dk * D + d] + dn_k[dk] * delta_d;
      dn_state[s_base + dk * D + d] = s_new;
      out_d = out_d + s_new * dn_q[dk];
    }
  }
  dn_o[d] = out_d;
  dn_red[d] = out_d * out_d;
  workgroupBarrier();

  stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride) { dn_red[d] = dn_red[d] + dn_red[d + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (d == 0u) { dn_inv = inverseSqrt(dn_red[0] / f32(D) + dn_p.eps); }
  workgroupBarrier();

  if (in_bounds) {
    let z_val = dn_z[h * D + d];
    let silu_z = z_val / (1.0 + exp(-z_val));
    dn_out[h * D + d] = (dn_o[d] * dn_inv * dn_norm_w[d]) * silu_z;
  }
}

@group(0) @binding(0) var<storage, read> sg_g: array<f32>;
@group(0) @binding(1) var<storage, read> sg_u: array<f32>;
@group(0) @binding(2) var<storage, read_write> sg_y: array<f32>;
@group(0) @binding(3) var<uniform> sg_p: ActP;

@compute @workgroup_size(256)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= sg_p.n) { return; }
  let g = sg_g[i];
  sg_y[i] = (g / (1.0 + exp(-g))) * sg_u[i];
}

@group(0) @binding(0) var<storage, read_write> ra_x: array<f32>;
@group(0) @binding(1) var<storage, read> ra_y: array<f32>;
@group(0) @binding(2) var<uniform> ra_p: ActP;

@compute @workgroup_size(256)
fn residual_add(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= ra_p.n) { return; }
  ra_x[i] = ra_x[i] + ra_y[i];
}

@group(0) @binding(0) var<storage, read> cv_in: array<f32>;
@group(0) @binding(1) var<storage, read> cv_w: array<f32>;
@group(0) @binding(2) var<storage, read> cv_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> cv_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> cv_out: array<f32>;
@group(0) @binding(5) var<uniform> cv_p: ConvP;

@compute @workgroup_size(256)
fn conv1d_silu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= cv_p.conv_dim) { return; }
  let K = cv_p.K;
  let hist = select(0u, K - 1u, K > 1u);
  var acc = cv_b[c];
  let w_off = c * K;
  let b_off = c * hist;
  for (var lag = 0u; lag < hist; lag = lag + 1u) {
    acc = acc + cv_buf[b_off + lag] * cv_w[w_off + lag];
  }
  let cur = cv_in[c];
  acc = acc + cur * cv_w[w_off + hist];
  cv_out[c] = acc / (1.0 + exp(-acc));
  if (hist > 0u) {
    for (var lag = 0u; lag < hist - 1u; lag = lag + 1u) {
      cv_buf[b_off + lag] = cv_buf[b_off + lag + 1u];
    }
    cv_buf[b_off + hist - 1u] = cur;
  }
}

@group(0) @binding(0) var<storage, read> dp_b: array<f32>;
@group(0) @binding(1) var<storage, read> dp_a: array<f32>;
@group(0) @binding(2) var<storage, read> dp_alog: array<f32>;
@group(0) @binding(3) var<storage, read> dp_dt: array<f32>;
@group(0) @binding(4) var<storage, read_write> dp_out: array<f32>;
@group(0) @binding(5) var<uniform> dp_p: PrepP;

@compute @workgroup_size(64)
fn deltanet_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = gid.x;
  if (h >= dp_p.H) { return; }
  let beta = dp_p.beta_scale / (1.0 + exp(-dp_b[h]));
  let x = dp_a[h] + dp_dt[h];
  let sp = select(log(1.0 + exp(x)), x, x > 20.0);
  let decay = exp(-exp(dp_alog[h]) * sp);
  dp_out[h] = beta;
  dp_out[dp_p.H + h] = decay;
}

@group(0) @binding(0) var<storage, read_write> rnh_x: array<f32>;
@group(0) @binding(1) var<storage, read> rnh_w: array<f32>;
@group(0) @binding(2) var<uniform> rnh_p: HeadNormP;

var<workgroup> rnh_red: array<f32, 128>;
var<workgroup> rnh_inv: f32;

@compute @workgroup_size(128)
fn rmsnorm_heads(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  if (h >= rnh_p.n_heads) { return; }
  let d = lid.x;
  let in_bounds = d < rnh_p.hd;
  let idx = h * rnh_p.hd + d;
  var v = 0.0;
  if (in_bounds) {
    v = rnh_x[idx];
  }
  rnh_red[d] = v * v;
  workgroupBarrier();
  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride) {
      rnh_red[d] = rnh_red[d] + rnh_red[d + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (d == 0u) { rnh_inv = inverseSqrt(rnh_red[0] / f32(rnh_p.hd) + rnh_p.eps); }
  workgroupBarrier();
  if (in_bounds) {
    rnh_x[idx] = v * rnh_inv * rnh_w[d];
  }
}

@group(0) @binding(0) var<storage, read> kv_k: array<f32>;
@group(0) @binding(1) var<storage, read> kv_v: array<f32>;
@group(0) @binding(2) var<storage, read> kv_vmix: array<f32>;
@group(0) @binding(3) var<storage, read_write> kv_v1: array<f32>;
@group(0) @binding(4) var<storage, read_write> kv_kcache: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_vcache: array<f32>;
@group(0) @binding(6) var<uniform> kv_p: KVP;

@compute @workgroup_size(256)
fn kv_append_vmix(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= kv_p.len) { return; }
  let dst = kv_p.pos * kv_p.len + i;
  kv_kcache[dst] = kv_k[i];
  var vv = kv_v[i];
  if (kv_p.save_v1 != 0u) {
    kv_v1[i] = vv;
  } else if (kv_p.apply_vmix != 0u) {
    let vm = kv_vmix[0];
    vv = vm * vv + (1.0 - vm) * kv_v1[i];
  }
  kv_vcache[dst] = vv;
}
`;

const LN2 = Math.log(2.0);

function softplusGateScalar(x: number): number {
  const z = x * LN2;
  if (z > 20.0) return x;
  return Math.log1p(Math.exp(z)) / LN2;
}

function matvecLinear(t: LoadedTensorExt, x: Float32Array): Float32Array {
  if (t.dtype === 'q4_0') return matvecQ4_0Any(t, x);
  const rows = t.shape[0]!;
  const cols = t.shape[1]!;
  const y = new Float32Array(rows);
  const d = t.data;
  for (let r = 0; r < rows; r++) {
    let s = 0.0;
    const off = r * cols;
    for (let c = 0; c < cols; c++) s += d[off + c]! * x[c]!;
    y[r] = s;
  }
  return y;
}

function rmsnormVec(x: Float32Array, w: Float32Array, eps: number): Float32Array {
  const n = x.length;
  let ss = 0.0;
  for (let i = 0; i < n; i++) ss += x[i]! * x[i]!;
  const inv = 1.0 / Math.sqrt(ss / n + eps);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = x[i]! * inv * w[i]!;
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
  kCache?: Float32Array[];
  vCache?: Float32Array[];
  convBuf?: Float32Array;
  deltaState?: Float32Array;
}

export interface GDNCPUSnapshot {
  readonly backend: 'cpu';
  readonly seqPos: number;
  readonly layers: LayerCacheState[];
  destroy(): void;
}

export interface GDNWebGPUSnapshot {
  readonly backend: 'webgpu';
  readonly seqPos: number;
  readonly stateBuffers: Array<{ dst: MiniGPUBuffer; copy: MiniGPUBuffer; bytes: number }>;
  readonly kvBuffers: Array<{ dst: MiniGPUBuffer; copy: MiniGPUBuffer; bytes: number }>;
  readonly cpuShadowSnap?: GDNCPUSnapshot;
  destroyed: boolean;
  destroy(): void;
}

export type GDNStateSnapshot = GDNCPUSnapshot | GDNWebGPUSnapshot;

/**
 * CPU reference runtime for Q4_0 Option C bundles supporting both `f16` and `f32` scales
 * (and mixed per-tensor `group_size`). Mirrors `NothingUpGDNCPU` identically.
 */
export class NothingUpGDNF16CPU {
  readonly manifest: GDNBundleManifestExt;
  readonly cfg: GDNModelConfig;
  private readonly tensors = new Map<string, LoadedTensorExt>();
  private state: LayerCacheState[] = [];

  constructor(manifest: GDNBundleManifestExt, buffer: ArrayBuffer) {
    if (manifest.format !== 'nothingup-gdn-q4-v1') {
      throw new Error(`Unsupported bundle format: ${manifest.format}`);
    }
    this.manifest = manifest;
    this.cfg = manifest.model;
    for (const [name, entry] of Object.entries(manifest.tensors)) {
      if (entry.dtype === 'q4_0') {
        const packed = new Uint32Array(buffer, entry.offset, entry.bytes / 4);
        const scalesDtype = resolveScaleDtype(manifest, entry);
        const loaded: LoadedQ4F16Tensor = {
          dtype: 'q4_0',
          rows: entry.shape[0]!,
          cols: entry.shape[1]!,
          groupSize: entry.group_size ?? manifest.group_size,
          scalesDtype,
          packed,
        };
        if (scalesDtype === 'f16') {
          loaded.scalesF16 = new Uint16Array(buffer, entry.scales_offset!, entry.scales_bytes! / 2);
        } else {
          loaded.scalesF32 = new Float32Array(buffer, entry.scales_offset!, entry.scales_bytes! / 4);
        }
        this.tensors.set(name, loaded);
      } else {
        const data = new Float32Array(buffer, entry.offset, entry.bytes / 4);
        this.tensors.set(name, { dtype: 'f32', shape: entry.shape, data });
      }
    }
    this.reset();
  }

  reset(): void {
    this.state = this.cfg.layer_types.map((kind) => {
      if (kind === 'full_attention' || kind === 'attention') {
        return { kCache: [], vCache: [] };
      }
      const inner = this.cfg.deltanet_heads * this.cfg.deltanet_head_dim;
      return {
        convBuf: new Float32Array(3 * inner * Math.max(0, this.cfg.deltanet_conv - 1)),
        deltaState: new Float32Array(
          this.cfg.deltanet_heads * this.cfg.deltanet_head_dim * this.cfg.deltanet_head_dim,
        ),
      };
    });
  }

  snapshot(): GDNCPUSnapshot {
    let seqPos = 0;
    const layers: LayerCacheState[] = this.state.map((st) => {
      if (st.kCache && st.vCache) {
        seqPos = st.kCache.length;
        return { kCache: st.kCache.slice(), vCache: st.vCache.slice() };
      }
      return {
        convBuf: st.convBuf ? new Float32Array(st.convBuf) : undefined,
        deltaState: st.deltaState ? new Float32Array(st.deltaState) : undefined,
      };
    });
    return { backend: 'cpu', seqPos, layers, destroy: () => {} };
  }

  restore(snap: GDNStateSnapshot): void {
    if (snap.backend !== 'cpu') {
      throw new Error(`Cannot restore ${snap.backend} snapshot into CPU runtime`);
    }
    for (let i = 0; i < this.state.length; i++) {
      const dst = this.state[i]!;
      const src = snap.layers[i]!;
      if (src.kCache && src.vCache) {
        dst.kCache = src.kCache.slice();
        dst.vCache = src.vCache.slice();
      } else {
        if (src.convBuf && dst.convBuf) dst.convBuf.set(src.convBuf);
        if (src.deltaState && dst.deltaState) dst.deltaState.set(src.deltaState);
      }
    }
  }

  getLoadedTensor(name: string): LoadedTensorExt | undefined {
    return this.tensors.get(name);
  }

  private getTensor(name: string): LoadedTensorExt {
    const t = this.tensors.get(name);
    if (!t) throw new Error(`Missing tensor in bundle: ${name}`);
    return t;
  }

  private getF32(name: string): Float32Array {
    const t = this.getTensor(name);
    if (t.dtype !== 'f32') throw new Error(`Expected f32 tensor: ${name}`);
    return t.data;
  }

  private embedToken(tokenId: number): Float32Array {
    const tok = this.getTensor('tok.weight');
    const W = this.cfg.hidden_size;
    const out = new Float32Array(W);
    if (tok.dtype === 'f32') {
      out.set(tok.data.subarray(tokenId * W, (tokenId + 1) * W));
      return out;
    }
    const wordsPerRow = W / 8;
    const groupsPerRow = W / tok.groupSize;
    const wBase = tokenId * wordsPerRow;
    const sBase = tokenId * groupsPerRow;
    for (let k = 0; k < W; k++) {
      const word = tok.packed[wBase + (k >> 3)]!;
      const scale = readQ4Scale(tok, sBase + Math.floor(k / tok.groupSize));
      const nib = ((word >>> (4 * (k & 7))) & 0xf) - 8;
      out[k] = nib * scale;
    }
    return out;
  }

  private runDeltaNetLayer(i: number, h: Float32Array): Float32Array {
    const p = `layers.${i}.delta`;
    const st = this.state[i]!;
    const H = this.cfg.deltanet_heads;
    const D = this.cfg.deltanet_head_dim;
    const K = this.cfg.deltanet_conv;
    const inner = H * D;
    const convDim = 3 * inner;

    const rawQkv = matvecLinear(this.getTensor(`${p}.qkv.weight`), h);
    const convW = this.getF32(`${p}.conv_w`);
    const convB = this.getF32(`${p}.conv_b`);
    const buf = st.convBuf!;
    const qkv = new Float32Array(convDim);
    const hist = K - 1;
    for (let c = 0; c < convDim; c++) {
      let acc = convB[c]!;
      const wOff = c * K;
      const bOff = c * hist;
      for (let lag = 0; lag < hist; lag++) acc += buf[bOff + lag]! * convW[wOff + lag]!;
      acc += rawQkv[c]! * convW[wOff + hist]!;
      qkv[c] = silu(acc);
      if (hist > 0) {
        for (let lag = 0; lag < hist - 1; lag++) buf[bOff + lag] = buf[bOff + lag + 1]!;
        buf[bOff + hist - 1] = rawQkv[c]!;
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
        qss += qkv[qOff + d]! * qkv[qOff + d]!;
        kss += qkv[kOff + d]! * qkv[kOff + d]!;
      }
      const qInv = (1.0 / Math.sqrt(qss + 1e-6)) * invSqrtD;
      const kInv = 1.0 / Math.sqrt(kss + 1e-6);

      const qh = new Float32Array(D);
      const kh = new Float32Array(D);
      for (let d = 0; d < D; d++) {
        qh[d] = qkv[qOff + d]! * qInv;
        kh[d] = qkv[kOff + d]! * kInv;
      }

      const beta = betaScale / (1.0 + Math.exp(-bProj[head]!));
      const g = -Math.exp(ALog[head]!) * softplus(aProj[head]! + dtBias[head]!);
      const decay = Math.exp(g);
      const sBase = head * D * D;

      const oh = new Float32Array(D);
      for (let dv = 0; dv < D; dv++) {
        let kv = 0.0;
        for (let dk = 0; dk < D; dk++) {
          const idx = sBase + dk * D + dv;
          const sDec = S[idx]! * decay;
          S[idx] = sDec;
          kv += sDec * kh[dk]!;
        }
        const delta = (qkv[vOff + dv]! - kv) * beta;
        let outVal = 0.0;
        for (let dk = 0; dk < D; dk++) {
          const idx = sBase + dk * D + dv;
          const sNew = S[idx]! + kh[dk]! * delta;
          S[idx] = sNew;
          outVal += sNew * qh[dk]!;
        }
        oh[dv] = outVal;
      }

      const ohNorm = rmsnormVec(oh, normW, this.cfg.rms_norm_eps);
      for (let dv = 0; dv < D; dv++) {
        gatedOut[head * D + dv] = ohNorm[dv]! * silu(zVec[head * D + dv]!);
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
    const st = this.state[i]!;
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
      const vm = this.getF32(`${p}.vmix`)[0]!;
      const oneMinus = 1.0 - vm;
      for (let idx = 0; idx < v.length; idx++) {
        v[idx] = vm * v[idx]! + oneMinus * v1[idx]!;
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
        const ks = st.kCache![s]!;
        let dot = 0.0;
        for (let d = 0; d < hd; d++) dot += q[head * hd + d]! * ks[kvh * hd + d]!;
        const sc = dot * scale;
        scores[s] = sc;
        if (sc > mx) mx = sc;
      }
      let sum = 0.0;
      for (let s = 0; s < seqLen; s++) {
        scores[s] = Math.exp(scores[s]! - mx);
        sum += scores[s]!;
      }
      for (let d = 0; d < hd; d++) {
        let acc = 0.0;
        for (let s = 0; s < seqLen; s++) {
          acc += (scores[s]! / sum) * st.vCache![s]![kvh * hd + d]!;
        }
        attnOut[head * hd + d] = acc;
      }
    }

    if (this.cfg.attn_gate === 'softplus' || this.cfg.attn_gate === 'sigmoid') {
      const gateRaw = matvecLinear(this.getTensor(`${p}.gate_proj.weight`), h);
      for (let idx = 0; idx < attnOut.length; idx++) {
        const gVal =
          this.cfg.attn_gate === 'softplus'
            ? softplusGateScalar(gateRaw[idx]!)
            : 1.0 / (1.0 + Math.exp(-gateRaw[idx]!));
        attnOut[idx] = attnOut[idx]! * gVal;
      }
    }

    const y = matvecLinear(this.getTensor(`${p}.proj.weight`), attnOut);
    return { y, ownV };
  }

  stepHidden(tokenId: number): Float32Array {
    let x = this.embedToken(tokenId);
    let v1: Float32Array | null = null;
    const eps = this.cfg.rms_norm_eps;

    for (let i = 0; i < this.cfg.num_hidden_layers; i++) {
      const kind = this.cfg.layer_types[i];
      const h1 = rmsnormVec(x, this.getF32(`layers.${i}.ln1.weight`), eps);
      let mixerOut: Float32Array;
      if (kind === 'full_attention' || kind === 'attention') {
        const { y, ownV } = this.runAttentionLayer(i, h1, v1);
        mixerOut = y;
        if (v1 === null && this.cfg.value_residual) v1 = ownV;
      } else {
        mixerOut = this.runDeltaNetLayer(i, h1);
      }
      for (let j = 0; j < x.length; j++) x[j] = x[j]! + mixerOut[j]!;

      const h2 = rmsnormVec(x, this.getF32(`layers.${i}.ln2.weight`), eps);
      const gate = matvecLinear(this.getTensor(`layers.${i}.mlp.gate.weight`), h2);
      const up = matvecLinear(this.getTensor(`layers.${i}.mlp.up.weight`), h2);
      const hidden = new Float32Array(up.length);
      for (let j = 0; j < up.length; j++) hidden[j] = silu(gate[j]!) * up[j]!;
      const ffnOut = matvecLinear(this.getTensor(`layers.${i}.mlp.down.weight`), hidden);
      for (let j = 0; j < x.length; j++) x[j] = x[j]! + ffnOut[j]!;
    }

    return rmsnormVec(x, this.getF32('ln_f.weight'), eps);
  }

  projectHead(hf: Float32Array): Float32Array {
    const headName = this.cfg.tie_word_embeddings ? 'tok.weight' : 'head.weight';
    return matvecLinear(this.getTensor(headName), hf);
  }

  step(tokenId: number, opts?: GDNStepOptions): Float32Array {
    const hf = this.stepHidden(tokenId);
    if (opts?.skipLogits) return new Float32Array(0);
    return this.projectHead(hf);
  }

  prefill(tokens: number[]): Float32Array {
    if (tokens.length === 0) return new Float32Array(0);
    for (let i = 0; i < tokens.length - 1; i++) {
      this.step(tokens[i]!, { skipLogits: true });
    }
    return this.step(tokens[tokens.length - 1]!);
  }
}

// ------------------------------------------------------------------ WebGPU Driver (f16 + f32 scales)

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
  createShaderModule(desc: { code: string }): {
    getCompilationInfo(): Promise<{ messages: Array<{ type: string; message: string; lineNum: number }> }>;
  };
  createComputePipelineAsync(desc: {
    layout: string;
    compute: { module: unknown; entryPoint: string };
  }): Promise<{ getBindGroupLayout(i: number): unknown }>;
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
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: MiniGPUBuffer } }>;
  }): unknown;
  destroy(): void;
}

const GPU_MAP_READ = 0x0001;
const GPU_COPY_SRC = 0x0004;
const GPU_COPY_DST = 0x0008;
const GPU_UNIFORM = 0x0040;
const GPU_STORAGE = 0x0080;

interface GPURecordedStep {
  pipeline: string;
  bindGroup: unknown;
  workgroups: number;
}

interface GPUCopyOp {
  src: MiniGPUBuffer;
  srcOffset: number;
  dst: MiniGPUBuffer;
  dstOffset: number;
  size: number;
}

type GPUOp = GPURecordedStep | { copy: GPUCopyOp };

export class NothingUpGDNF16WebGPU {
  readonly backend = 'webgpu' as const;
  readonly manifest: GDNBundleManifestExt;
  readonly cfg: GDNModelConfig;
  private _gpuFullPass = false;
  get gpuFullPass(): boolean {
    return this._gpuFullPass;
  }
  private readonly device: MiniGPUDevice;
  private readonly pipelines = new Map<string, { getBindGroupLayout(i: number): unknown }>();
  private readonly q4Buffers = new Map<
    string,
    { packed: MiniGPUBuffer; scales: MiniGPUBuffer; rows: number; cols: number; groupSize: number; scalesIsF16: number }
  >();
  private readonly f32Buffers = new Map<string, { buffer: MiniGPUBuffer; length: number }>();
  private readonly ownedBuffers: MiniGPUBuffer[] = [];
  private readonly layerStateZeros: Array<{ buf: MiniGPUBuffer; bytes: number }> = [];
  private readonly kvCacheBuffers: MiniGPUBuffer[] = [];
  private readonly activeSnapshots = new Set<GDNWebGPUSnapshot>();
  private readonly layerOps: GPUOp[] = [];
  private readonly lmHeadOps: GPURecordedStep[] = [];
  private embedOp: GPURecordedStep | null = null;
  private finalNormOp: GPURecordedStep | null = null;
  private uEmbed: MiniGPUBuffer | null = null;
  private uAttn: MiniGPUBuffer | null = null;
  private readonly uKvLayers: Array<{ buf: MiniGPUBuffer; saveV1: number; applyVmix: number }> = [];
  private logitsBuf: MiniGPUBuffer | null = null;
  private logitsReadBuf: MiniGPUBuffer | null = null;
  private readonly cpuShadow: NothingUpGDNF16CPU;
  private readonly scratchCache = new Map<
    string,
    { xBuf: MiniGPUBuffer; yBuf: MiniGPUBuffer; readBuf: MiniGPUBuffer; uBuf: MiniGPUBuffer }
  >();
  private seqPos = 0;

  private constructor(manifest: GDNBundleManifestExt, buffer: ArrayBuffer, device: MiniGPUDevice) {
    this.manifest = manifest;
    this.cfg = manifest.model;
    this.device = device;
    this.cpuShadow = new NothingUpGDNF16CPU(manifest, buffer);
  }

  static isAvailable(): boolean {
    return typeof navigator !== 'undefined' && Boolean((navigator as unknown as { gpu?: unknown }).gpu);
  }

  private alloc(size: number, usage: number): MiniGPUBuffer {
    const buf = this.device.createBuffer({ size: Math.max(16, size), usage });
    this.ownedBuffers.push(buf);
    return buf;
  }

  private allocUniform(data: Uint32Array | Float32Array): MiniGPUBuffer {
    const byteLen = Math.max(16, data.byteLength);
    const padded = new Uint8Array(byteLen);
    padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    const buf = this.alloc(byteLen, GPU_UNIFORM | GPU_COPY_DST);
    this.device.queue.writeBuffer(buf, 0, padded);
    return buf;
  }

  private makeStep(pipeline: string, buffers: MiniGPUBuffer[], workgroups: number): GPURecordedStep {
    const pipe = this.pipelines.get(pipeline)!;
    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return { pipeline, bindGroup: bg, workgroups };
  }

  private canBuildFullPass(): boolean {
    const c = this.cfg;
    if (c.max_position_embeddings > 8192) return false;
    if (c.head_dim > 128 || c.deltanet_head_dim > 128 || c.deltanet_heads > 64) return false;
    if (c.feed_forward !== 'swiglu' || c.positions !== 'nope') return false;
    if (!this.q4Buffers.has('tok.weight') || !this.f32Buffers.has('ln_f.weight')) return false;
    const headName = c.tie_word_embeddings ? 'tok.weight' : 'head.weight';
    if (!this.q4Buffers.has(headName)) return false;

    for (let i = 0; i < c.num_hidden_layers; i++) {
      const kind = c.layer_types[i];
      if (!this.f32Buffers.has(`layers.${i}.ln1.weight`) || !this.f32Buffers.has(`layers.${i}.ln2.weight`)) return false;
      for (const part of ['gate', 'up', 'down']) {
        if (!this.q4Buffers.has(`layers.${i}.mlp.${part}.weight`)) return false;
      }
      if (kind === 'full_attention' || kind === 'attention') {
        const p = `layers.${i}.attn`;
        const fused = c.num_key_value_heads === c.num_attention_heads && this.q4Buffers.has(`${p}.qkv.weight`);
        if (!fused) {
          for (const part of ['q_proj', 'k_proj', 'v_proj']) {
            if (!this.q4Buffers.has(`${p}.${part}.weight`)) return false;
          }
        }
        if (!this.q4Buffers.has(`${p}.proj.weight`)) return false;
        if (c.qk_norm && (!this.f32Buffers.has(`${p}.q_norm.weight`) || !this.f32Buffers.has(`${p}.k_norm.weight`))) {
          return false;
        }
        if (c.attn_gate && !this.q4Buffers.has(`${p}.gate_proj.weight`)) return false;
      } else {
        const p = `layers.${i}.delta`;
        for (const part of ['qkv', 'b_proj', 'a_proj', 'z_proj', 'out_proj']) {
          if (!this.q4Buffers.has(`${p}.${part}.weight`)) return false;
        }
        for (const part of ['conv_w', 'conv_b', 'A_log', 'dt_bias', 'norm.weight']) {
          if (!this.f32Buffers.has(`${p}.${part}`)) return false;
        }
      }
    }
    return true;
  }

  private buildFullPassGraph(): boolean {
    if (!this.canBuildFullPass()) return false;
    const c = this.cfg;
    const W = c.hidden_size;
    const F = c.intermediate_size;
    const V = c.vocab_size;
    const H = c.num_attention_heads;
    const KV = c.num_key_value_heads;
    const hd = c.head_dim;
    const dH = c.deltanet_heads;
    const dD = c.deltanet_head_dim;
    const dK = c.deltanet_conv;
    const dInner = dH * dD;
    const convDim = 3 * dInner;
    const eps = c.rms_norm_eps;
    const maxPos = Math.max(1, c.max_position_embeddings);
    const tok = this.q4Buffers.get('tok.weight')!;
    const headName = c.tie_word_embeddings ? 'tok.weight' : 'head.weight';
    const head = this.q4Buffers.get(headName)!;

    const rw = GPU_STORAGE | GPU_COPY_SRC | GPU_COPY_DST;
    const xBuf = this.alloc(W * 4, rw);
    const hNorm = this.alloc(W * 4, rw);
    const mixerOut = this.alloc(W * 4, rw);
    const mlpGate = this.alloc(F * 4, rw);
    const mlpUp = this.alloc(F * 4, rw);
    const mlpHidden = this.alloc(F * 4, rw);
    const ffnOut = this.alloc(W * 4, rw);
    const dummy = this.alloc(Math.max(4, H * hd, KV * hd) * 4, rw);

    const dnRawQkv = this.alloc(Math.max(1, convDim) * 4, rw);
    const dnQkv = this.alloc(Math.max(1, convDim) * 4, rw);
    const dnB = this.alloc(Math.max(1, dH) * 4, rw);
    const dnA = this.alloc(Math.max(1, dH) * 4, rw);
    const dnBetaG = this.alloc(Math.max(1, 2 * dH) * 4, rw);
    const dnZ = this.alloc(Math.max(1, dInner) * 4, rw);
    const dnOut = this.alloc(Math.max(1, dInner) * 4, rw);

    const aQkvFused = this.alloc(Math.max(1, 3 * H * hd) * 4, rw);
    const aQ = this.alloc(Math.max(1, H * hd) * 4, rw);
    const aK = this.alloc(Math.max(1, KV * hd) * 4, rw);
    const aV = this.alloc(Math.max(1, KV * hd) * 4, rw);
    const aV1 = this.alloc(Math.max(1, KV * hd) * 4, rw);
    const aGate = this.alloc(Math.max(1, H * hd) * 4, rw);
    const aOut = this.alloc(Math.max(1, H * hd) * 4, rw);

    const logitsBuf = this.alloc(V * 4, GPU_STORAGE | GPU_COPY_SRC);
    const logitsReadBuf = this.alloc(V * 4, GPU_COPY_DST | GPU_MAP_READ);

    const uEmbed = this.allocUniform(new Uint32Array([0, W, tok.groupSize, tok.scalesIsF16]));
    const uRmsWData = new ArrayBuffer(16);
    new Uint32Array(uRmsWData)[0] = W;
    new Float32Array(uRmsWData)[1] = eps;
    const uRmsW = this.allocUniform(new Uint32Array(uRmsWData));
    const uActW = this.allocUniform(new Uint32Array([W, 0, 0, 0]));
    const uActF = this.allocUniform(new Uint32Array([F, 0, 0, 0]));
    const uAttn = this.allocUniform(
      new Uint32Array([H, KV, hd, 1, c.attn_gate === 'softplus' ? 1 : c.attn_gate === 'sigmoid' ? 2 : 0, 0, 0, 0]),
    );
    const uConv = this.allocUniform(new Uint32Array([convDim, dK, 0, 0]));
    const uPrepBufData = new ArrayBuffer(16);
    new Uint32Array(uPrepBufData)[0] = dH;
    new Float32Array(uPrepBufData)[1] = c.allow_neg_eigval ? 2.0 : 1.0;
    const uPrep = this.allocUniform(new Uint32Array(uPrepBufData));
    const uDeltaBufData = new ArrayBuffer(16);
    new Uint32Array(uDeltaBufData)[0] = dH;
    new Uint32Array(uDeltaBufData)[1] = dD;
    new Uint32Array(uDeltaBufData)[2] = c.allow_neg_eigval ? 1 : 0;
    new Float32Array(uDeltaBufData)[3] = eps;
    const uDelta = this.allocUniform(new Uint32Array(uDeltaBufData));
    const uQNormData = new ArrayBuffer(16);
    new Uint32Array(uQNormData)[0] = H;
    new Uint32Array(uQNormData)[1] = hd;
    new Float32Array(uQNormData)[2] = eps;
    const uQNorm = this.allocUniform(new Uint32Array(uQNormData));
    const uKNormData = new ArrayBuffer(16);
    new Uint32Array(uKNormData)[0] = KV;
    new Uint32Array(uKNormData)[1] = hd;
    new Float32Array(uKNormData)[2] = eps;
    const uKNorm = this.allocUniform(new Uint32Array(uKNormData));

    const mmCache = new Map<string, MiniGPUBuffer>();
    const uMM = (w: { cols: number; rows: number; groupSize: number; scalesIsF16: number }): MiniGPUBuffer => {
      const key = `${w.cols}x${w.rows}x${w.groupSize}x${w.scalesIsF16}`;
      let u = mmCache.get(key);
      if (!u) {
        u = this.allocUniform(new Uint32Array([w.cols, w.rows, w.groupSize, w.scalesIsF16]));
        mmCache.set(key, u);
      }
      return u;
    };

    const pushMM = (name: string, x: MiniGPUBuffer, y: MiniGPUBuffer) => {
      const w = this.q4Buffers.get(name)!;
      const entryPoint = w.cols <= 512 ? 'matvec_q4_64' : 'matvec_q4';
      this.layerOps.push(this.makeStep(entryPoint, [x, w.packed, w.scales, y, uMM(w)], w.rows));
    };

    this.embedOp = this.makeStep('embed_q4', [tok.packed, tok.scales, xBuf, uEmbed], Math.max(1, Math.ceil(W / 256)));
    this.uEmbed = uEmbed;
    this.uAttn = uAttn;
    this.logitsBuf = logitsBuf;
    this.logitsReadBuf = logitsReadBuf;

    let seenFirstAttn = false;
    for (let i = 0; i < c.num_hidden_layers; i++) {
      const kind = c.layer_types[i];
      const ln1 = this.f32Buffers.get(`layers.${i}.ln1.weight`)!.buffer;
      this.layerOps.push(this.makeStep('rmsnorm', [xBuf, ln1, hNorm, uRmsW], 1));

      if (kind === 'full_attention' || kind === 'attention') {
        const p = `layers.${i}.attn`;
        const fused = KV === H && this.q4Buffers.has(`${p}.qkv.weight`);
        if (fused) {
          pushMM(`${p}.qkv.weight`, hNorm, aQkvFused);
          const chunk = H * hd * 4;
          this.layerOps.push({ copy: { src: aQkvFused, srcOffset: 0, dst: aQ, dstOffset: 0, size: chunk } });
          this.layerOps.push({ copy: { src: aQkvFused, srcOffset: chunk, dst: aK, dstOffset: 0, size: chunk } });
          this.layerOps.push({ copy: { src: aQkvFused, srcOffset: chunk * 2, dst: aV, dstOffset: 0, size: chunk } });
        } else {
          pushMM(`${p}.q_proj.weight`, hNorm, aQ);
          pushMM(`${p}.k_proj.weight`, hNorm, aK);
          pushMM(`${p}.v_proj.weight`, hNorm, aV);
        }
        if (c.qk_norm) {
          this.layerOps.push(
            this.makeStep('rmsnorm_heads', [aQ, this.f32Buffers.get(`${p}.q_norm.weight`)!.buffer, uQNorm], H),
          );
          this.layerOps.push(
            this.makeStep('rmsnorm_heads', [aK, this.f32Buffers.get(`${p}.k_norm.weight`)!.buffer, uKNorm], KV),
          );
        }
        const kvBytes = Math.max(16, maxPos * KV * hd * 4);
        const kCache = this.alloc(kvBytes, rw);
        const vCache = this.alloc(kvBytes, rw);
        this.kvCacheBuffers.push(kCache, vCache);
        const vmixEntry = this.f32Buffers.get(`${p}.vmix`);
        const saveV1 = c.value_residual && !seenFirstAttn ? 1 : 0;
        const applyVmix = c.value_residual && seenFirstAttn && vmixEntry ? 1 : 0;
        seenFirstAttn = true;
        const uKv = this.allocUniform(new Uint32Array([KV * hd, 0, saveV1, applyVmix]));
        this.uKvLayers.push({ buf: uKv, saveV1, applyVmix });
        this.layerOps.push(
          this.makeStep(
            'kv_append_vmix',
            [aK, aV, vmixEntry ? vmixEntry.buffer : dummy, aV1, kCache, vCache, uKv],
            Math.max(1, Math.ceil((KV * hd) / 256)),
          ),
        );
        if (c.attn_gate) {
          pushMM(`${p}.gate_proj.weight`, hNorm, aGate);
        }
        this.layerOps.push(
          this.makeStep('attn_gqa_nope_step', [aQ, kCache, vCache, c.attn_gate ? aGate : dummy, aOut, uAttn], H),
        );
        pushMM(`${p}.proj.weight`, aOut, mixerOut);
      } else {
        const p = `layers.${i}.delta`;
        const convBytes = Math.max(16, convDim * Math.max(0, dK - 1) * 4);
        const stateBytes = Math.max(16, dH * dD * dD * 4);
        const convBuf = this.alloc(convBytes, rw);
        const deltaState = this.alloc(stateBytes, rw);
        this.layerStateZeros.push({ buf: convBuf, bytes: convBytes });
        this.layerStateZeros.push({ buf: deltaState, bytes: stateBytes });
        pushMM(`${p}.qkv.weight`, hNorm, dnRawQkv);
        this.layerOps.push(
          this.makeStep(
            'conv1d_silu',
            [
              dnRawQkv,
              this.f32Buffers.get(`${p}.conv_w`)!.buffer,
              this.f32Buffers.get(`${p}.conv_b`)!.buffer,
              convBuf,
              dnQkv,
              uConv,
            ],
            Math.max(1, Math.ceil(convDim / 256)),
          ),
        );
        pushMM(`${p}.b_proj.weight`, hNorm, dnB);
        pushMM(`${p}.a_proj.weight`, hNorm, dnA);
        pushMM(`${p}.z_proj.weight`, hNorm, dnZ);
        this.layerOps.push(
          this.makeStep(
            'deltanet_prep',
            [
              dnB,
              dnA,
              this.f32Buffers.get(`${p}.A_log`)!.buffer,
              this.f32Buffers.get(`${p}.dt_bias`)!.buffer,
              dnBetaG,
              uPrep,
            ],
            Math.max(1, Math.ceil(dH / 64)),
          ),
        );
        this.layerOps.push(
          this.makeStep(
            'deltanet_step',
            [dnQkv, dnBetaG, dnZ, this.f32Buffers.get(`${p}.norm.weight`)!.buffer, deltaState, dnOut, uDelta],
            dH,
          ),
        );
        pushMM(`${p}.out_proj.weight`, dnOut, mixerOut);
      }

      this.layerOps.push(this.makeStep('residual_add', [xBuf, mixerOut, uActW], Math.max(1, Math.ceil(W / 256))));
      const ln2 = this.f32Buffers.get(`layers.${i}.ln2.weight`)!.buffer;
      this.layerOps.push(this.makeStep('rmsnorm', [xBuf, ln2, hNorm, uRmsW], 1));
      pushMM(`layers.${i}.mlp.gate.weight`, hNorm, mlpGate);
      pushMM(`layers.${i}.mlp.up.weight`, hNorm, mlpUp);
      this.layerOps.push(this.makeStep('swiglu', [mlpGate, mlpUp, mlpHidden, uActF], Math.max(1, Math.ceil(F / 256))));
      pushMM(`layers.${i}.mlp.down.weight`, mlpHidden, ffnOut);
      this.layerOps.push(this.makeStep('residual_add', [xBuf, ffnOut, uActW], Math.max(1, Math.ceil(W / 256))));
    }

    const lnF = this.f32Buffers.get('ln_f.weight')!.buffer;
    this.finalNormOp = this.makeStep('rmsnorm', [xBuf, lnF, hNorm, uRmsW], 1);
    const lmEntry = head.cols <= 512 ? 'matvec_q4_64' : 'matvec_q4';
    this.lmHeadOps.push(this.makeStep(lmEntry, [hNorm, head.packed, head.scales, logitsBuf, uMM(head)], head.rows));
    this._gpuFullPass = true;
    return true;
  }

  static async create(manifest: GDNBundleManifestExt, buffer: ArrayBuffer): Promise<NothingUpGDNF16WebGPU> {
    const gpuApi = (
      navigator as unknown as {
        gpu?: { requestAdapter(opts?: { powerPreference?: string }): Promise<{ requestDevice(): Promise<MiniGPUDevice> } | null> };
      }
    ).gpu;
    if (!gpuApi) throw new Error('WebGPU is unavailable in this browser');
    const adapter = await gpuApi.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter found');
    const device = await adapter.requestDevice();

    const rt = new NothingUpGDNF16WebGPU(manifest, buffer, device);
    try {
      const mod = device.createShaderModule({ code: GDN_KERNELS_F16 });
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length > 0) {
        throw new Error(`WGSL compile error: ${errs.map((e) => `L${e.lineNum}: ${e.message}`).join('; ')}`);
      }

      for (const entryPoint of [
        'matvec_q4',
        'matvec_q4_64',
        'embed_q4',
        'rmsnorm',
        'rmsnorm_heads',
        'conv1d_silu',
        'deltanet_prep',
        'deltanet_step',
        'kv_append_vmix',
        'attn_gqa_nope_step',
        'swiglu',
        'residual_add',
      ]) {
        rt.pipelines.set(
          entryPoint,
          await device.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint } }),
        );
      }

      for (const [name, entry] of Object.entries(manifest.tensors)) {
        if (entry.dtype === 'q4_0') {
          const pView = new Uint32Array(buffer, entry.offset, entry.bytes / 4);
          const sPadded = padScaleBytesForU32Upload(buffer, entry.scales_offset!, entry.scales_bytes!);
          const pBuf = device.createBuffer({ size: Math.max(16, pView.byteLength), usage: GPU_STORAGE | GPU_COPY_DST });
          const sBuf = device.createBuffer({ size: sPadded.byteLength, usage: GPU_STORAGE | GPU_COPY_DST });
          device.queue.writeBuffer(pBuf, 0, pView);
          device.queue.writeBuffer(sBuf, 0, sPadded);
          const scalesIsF16 = resolveScaleDtype(manifest, entry) === 'f16' ? 1 : 0;
          rt.q4Buffers.set(name, {
            packed: pBuf,
            scales: sBuf,
            rows: entry.shape[0]!,
            cols: entry.shape[1]!,
            groupSize: entry.group_size ?? manifest.group_size,
            scalesIsF16,
          });
        } else {
          const fView = new Float32Array(buffer, entry.offset, entry.bytes / 4);
          const fBuf = device.createBuffer({ size: Math.max(16, fView.byteLength), usage: GPU_STORAGE | GPU_COPY_DST });
          device.queue.writeBuffer(fBuf, 0, fView);
          rt.f32Buffers.set(name, { buffer: fBuf, length: fView.length });
        }
      }

      rt.buildFullPassGraph();
      return rt;
    } catch (err) {
      rt.destroy();
      throw err;
    }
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

  async matvecQ4GPU(tensorName: string, x: Float32Array): Promise<Float32Array> {
    const w = this.q4Buffers.get(tensorName);
    if (!w) throw new Error(`Q4 GPU tensor not uploaded: ${tensorName}`);
    const pipe = this.pipelines.get(w.cols <= 512 ? 'matvec_q4_64' : 'matvec_q4')!;
    const { xBuf, yBuf, readBuf, uBuf } = this.getScratch(w.cols, w.rows);
    const uData = new Uint32Array([w.cols, w.rows, w.groupSize, w.scalesIsF16]);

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
    this.seqPos = 0;
    this.cpuShadow.reset();
    for (const st of this.layerStateZeros) {
      this.device.queue.writeBuffer(st.buf, 0, new Uint8Array(st.bytes));
    }
  }

  snapshot(): GDNWebGPUSnapshot {
    if (!this._gpuFullPass) {
      const snap: GDNWebGPUSnapshot = {
        backend: 'webgpu',
        seqPos: this.seqPos,
        stateBuffers: [],
        kvBuffers: [],
        cpuShadowSnap: this.cpuShadow.snapshot(),
        destroyed: false,
        destroy: () => {
          snap.destroyed = true;
          this.activeSnapshots.delete(snap);
        },
      };
      this.activeSnapshots.add(snap);
      return snap;
    }

    const stateBuffers: Array<{ dst: MiniGPUBuffer; copy: MiniGPUBuffer; bytes: number }> = [];
    const kvBuffers: Array<{ dst: MiniGPUBuffer; copy: MiniGPUBuffer; bytes: number }> = [];
    const enc = this.device.createCommandEncoder();

    for (const st of this.layerStateZeros) {
      const copy = this.device.createBuffer({
        size: Math.max(16, st.bytes),
        usage: GPU_COPY_SRC | GPU_COPY_DST,
      });
      enc.copyBufferToBuffer(st.buf, 0, copy, 0, st.bytes);
      stateBuffers.push({ dst: st.buf, copy, bytes: st.bytes });
    }

    const kvUsedBytes = this.seqPos * this.cfg.num_key_value_heads * this.cfg.head_dim * 4;
    if (kvUsedBytes > 0) {
      for (const kvBuf of this.kvCacheBuffers) {
        const copy = this.device.createBuffer({
          size: Math.max(16, kvUsedBytes),
          usage: GPU_COPY_SRC | GPU_COPY_DST,
        });
        enc.copyBufferToBuffer(kvBuf, 0, copy, 0, kvUsedBytes);
        kvBuffers.push({ dst: kvBuf, copy, bytes: kvUsedBytes });
      }
    }

    this.device.queue.submit([enc.finish()]);
    const snap: GDNWebGPUSnapshot = {
      backend: 'webgpu',
      seqPos: this.seqPos,
      stateBuffers,
      kvBuffers,
      destroyed: false,
      destroy: () => {
        if (snap.destroyed) return;
        snap.destroyed = true;
        for (const s of snap.stateBuffers) s.copy.destroy();
        for (const k of snap.kvBuffers) k.copy.destroy();
        snap.stateBuffers.length = 0;
        snap.kvBuffers.length = 0;
        this.activeSnapshots.delete(snap);
      },
    };
    this.activeSnapshots.add(snap);
    return snap;
  }

  restore(snap: GDNStateSnapshot): void {
    if (snap.backend !== 'webgpu') {
      throw new Error(`Cannot restore ${snap.backend} snapshot into WebGPU runtime`);
    }
    if (snap.destroyed) {
      throw new Error('Cannot restore a destroyed WebGPU snapshot');
    }
    this.seqPos = snap.seqPos;
    if (!this._gpuFullPass) {
      if (snap.cpuShadowSnap) this.cpuShadow.restore(snap.cpuShadowSnap);
      return;
    }
    const enc = this.device.createCommandEncoder();
    for (const st of snap.stateBuffers) {
      enc.copyBufferToBuffer(st.copy, 0, st.dst, 0, st.bytes);
    }
    for (const kv of snap.kvBuffers) {
      enc.copyBufferToBuffer(kv.copy, 0, kv.dst, 0, kv.bytes);
    }
    this.device.queue.submit([enc.finish()]);
  }

  async step(tokenId: number, opts?: GDNStepOptions): Promise<Float32Array> {
    if (
      !this.gpuFullPass ||
      !this.embedOp ||
      !this.finalNormOp ||
      !this.uEmbed ||
      !this.uAttn ||
      !this.logitsBuf ||
      !this.logitsReadBuf
    ) {
      if (opts?.skipLogits) return this.cpuShadow.step(tokenId, { skipLogits: true });
      const h = this.cpuShadow.stepHidden(tokenId);
      const headName = this.cfg.tie_word_embeddings ? 'tok.weight' : 'head.weight';
      if (this.q4Buffers.has(headName)) return this.matvecQ4GPU(headName, h);
      return this.cpuShadow.projectHead(h);
    }

    const pos = this.seqPos;
    const maxPos = Math.max(1, this.cfg.max_position_embeddings);
    if (pos >= maxPos) throw new Error(`Context length exceeded: ${pos} >= ${maxPos}`);
    const seqLen = pos + 1;
    const c = this.cfg;
    const tok = this.q4Buffers.get('tok.weight')!;
    this.device.queue.writeBuffer(
      this.uEmbed,
      0,
      new Uint32Array([tokenId, c.hidden_size, tok.groupSize, tok.scalesIsF16]),
    );
    this.device.queue.writeBuffer(
      this.uAttn,
      0,
      new Uint32Array([
        c.num_attention_heads,
        c.num_key_value_heads,
        c.head_dim,
        seqLen,
        c.attn_gate === 'softplus' ? 1 : c.attn_gate === 'sigmoid' ? 2 : 0,
        0,
        0,
        0,
      ]),
    );
    const kvLen = c.num_key_value_heads * c.head_dim;
    for (const entry of this.uKvLayers) {
      this.device.queue.writeBuffer(entry.buf, 0, new Uint32Array([kvLen, pos, entry.saveV1, entry.applyVmix]));
    }

    const enc = this.device.createCommandEncoder();
    let pass = enc.beginComputePass();
    const dispatch = (op: GPURecordedStep) => {
      pass.setPipeline(this.pipelines.get(op.pipeline)!);
      pass.setBindGroup(0, op.bindGroup);
      pass.dispatchWorkgroups(op.workgroups);
    };

    dispatch(this.embedOp);
    for (const op of this.layerOps) {
      if ('copy' in op) {
        pass.end();
        enc.copyBufferToBuffer(op.copy.src, op.copy.srcOffset, op.copy.dst, op.copy.dstOffset, op.copy.size);
        pass = enc.beginComputePass();
      } else {
        dispatch(op);
      }
    }
    dispatch(this.finalNormOp);
    if (!opts?.skipLogits) {
      for (const op of this.lmHeadOps) dispatch(op);
    }
    pass.end();

    if (!opts?.skipLogits) {
      enc.copyBufferToBuffer(this.logitsBuf, 0, this.logitsReadBuf, 0, c.vocab_size * 4);
    }
    this.device.queue.submit([enc.finish()]);
    this.seqPos = seqLen;

    if (opts?.skipLogits) return new Float32Array(0);
    await this.logitsReadBuf.mapAsync(GPU_MAP_READ);
    const out = new Float32Array(this.logitsReadBuf.getMappedRange().slice(0, c.vocab_size * 4));
    this.logitsReadBuf.unmap();
    return out;
  }

  async prefill(tokens: number[]): Promise<Float32Array> {
    if (tokens.length === 0) return new Float32Array(0);
    for (let i = 0; i < tokens.length - 1; i++) await this.step(tokens[i]!, { skipLogits: true });
    return this.step(tokens[tokens.length - 1]!);
  }

  destroy(): void {
    for (const snap of [...this.activeSnapshots]) snap.destroy();
    this.activeSnapshots.clear();
    for (const b of this.q4Buffers.values()) {
      b.packed.destroy();
      b.scales.destroy();
    }
    this.q4Buffers.clear();
    for (const f of this.f32Buffers.values()) f.buffer.destroy();
    this.f32Buffers.clear();
    for (const b of this.ownedBuffers) b.destroy();
    this.ownedBuffers.length = 0;
    this.layerStateZeros.length = 0;
    this.kvCacheBuffers.length = 0;
    this.layerOps.length = 0;
    this.lmHeadOps.length = 0;
    this.uKvLayers.length = 0;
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

export async function createNothingUpGDNF16Runtime(
  manifest: GDNBundleManifestExt,
  buffer: ArrayBuffer,
  opts?: { preferWebGPU?: boolean },
) {
  if ((opts?.preferWebGPU ?? true) && NothingUpGDNF16WebGPU.isAvailable()) {
    try {
      return await NothingUpGDNF16WebGPU.create(manifest, buffer);
    } catch (err) {
      // Log visibly so WebGPU regressions never silently degrade to pure-JS CPU
      console.warn('[ned-kelly] WebGPU initialization failed; falling back to CPU:', err);
    }
  }
  const cpu = new NothingUpGDNF16CPU(manifest, buffer);
  return {
    backend: 'cpu' as const,
    manifest,
    cfg: manifest.model,
    reset: () => cpu.reset(),
    step: async (tokenId: number, stepOpts?: GDNStepOptions) => cpu.step(tokenId, stepOpts),
    prefill: async (tokens: number[]) => cpu.prefill(tokens),
    snapshot: () => cpu.snapshot(),
    restore: (snap: GDNStateSnapshot) => cpu.restore(snap),
    destroy: () => {},
  };
}
