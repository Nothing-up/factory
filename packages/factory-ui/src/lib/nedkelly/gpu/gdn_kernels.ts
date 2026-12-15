/**
 * WebGPU WGSL compute kernels for Nothing Up Option C (4:1 Gated DeltaNet neg-eigval + Global NoPE GQA,
 * Value Residual, Softplus Attention Gate, QK-Norm, SwiGLU) using symmetric group-32 Q4_0 packed weights.
 *
 * Weight layout matches `export.export_webgpu_q4()` (`format: "nothingup-gdn-q4-v1"`):
 *   - 2D weights (N, K) with K % 32 == 0: `packed` is array<u32> of length N * (K / 8), where each u32 holds
 *     8 unsigned 4-bit nibbles `u = q + 8` (`q in [-8, 7]`); `scales` is array<f32> of length N * (K / 32).
 *   - 1D norms, biases, conv_w/conv_b, A_log, dt_bias, vmix stay f32.
 *
 * Designed for 100M (~60 MB Q4) single-token autoregressive decoding and prefill well inside WebGPU's
 * 128 MiB storage-buffer limit (even on mobile Safari / iOS).
 */
export const GDN_KERNELS = /* wgsl */ `
struct MMQ4 { K: u32, N: u32, group_size: u32, pad: u32 };
struct EmbQ4 { token_id: u32, W: u32, group_size: u32, pad: u32 };
struct RMSP { N: u32, eps: f32, pad0: u32, pad1: u32 };
struct AttnStep { H: u32, KV: u32, hd: u32, seq_len: u32, use_softplus: u32, pad0: u32, pad1: u32, pad2: u32 };
struct DeltaStep { H: u32, D: u32, allow_neg_eigval: u32, eps: f32 };
struct ActP { n: u32, pad0: u32, pad1: u32, pad2: u32 };

const WG: u32 = 256u;
const LN2: f32 = 0.6931471805599453;

// -------------------------------------------------------------------------------------------------
// matvec_q4: y[row] = sum_k x[k] * dequant_q4(W[row, k]), one workgroup per output row.
// Handles both linear projections (W=512, F=1408, QKV=1536) and tied LM head logits (V=32768).
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> q4_x: array<f32>;
@group(0) @binding(1) var<storage, read> q4_w: array<u32>;
@group(0) @binding(2) var<storage, read> q4_s: array<f32>;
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
    let scale = q4_s[s_base + (wi / words_per_group)];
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

// -------------------------------------------------------------------------------------------------
// embed_q4: dequantise one row token_id of Q4_0 tied embedding table into f32 hidden vector [W].
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> eq_w: array<u32>;
@group(0) @binding(1) var<storage, read> eq_s: array<f32>;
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
  let scale = eq_s[eq_p.token_id * groups_per_row + (k / eq_p.group_size)];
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
// attn_gqa_nope_step: single-token GQA NoPE attention supporting head_dim <= 128, optional softplus
// output gate log2(1 + 2^g), reading pre-normed Q [H, hd] and cached K/V [seq_len, KV, hd].
// One workgroup per query head (wid.x = h), 128 threads (lid.x = d).
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> ag_q: array<f32>;
@group(0) @binding(1) var<storage, read> ag_kcache: array<f32>;
@group(0) @binding(2) var<storage, read> ag_vcache: array<f32>;
@group(0) @binding(3) var<storage, read> ag_gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> ag_out: array<f32>;
@group(0) @binding(5) var<uniform> ag_p: AttnStep;

var<workgroup> ag_red: array<f32, 128>;
var<workgroup> ag_scores: array<f32, 8192>;
var<workgroup> ag_sum: f32;

@compute @workgroup_size(128)
fn attn_gqa_nope_step(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let d = lid.x;
  if (h >= ag_p.H || d >= ag_p.hd) { return; }
  let g_ratio = ag_p.H / ag_p.KV;
  let kvh = h / g_ratio;
  let scale = inverseSqrt(f32(ag_p.hd));
  let q_val = ag_q[h * ag_p.hd + d];
  let kv_stride = ag_p.KV * ag_p.hd;

  for (var s = 0u; s < ag_p.seq_len; s = s + 1u) {
    let k_val = ag_kcache[s * kv_stride + kvh * ag_p.hd + d];
    ag_red[d] = q_val * k_val;
    workgroupBarrier();
    var stride = 64u;
    loop {
      if (stride == 0u) { break; }
      if (d < stride && (d + stride) < ag_p.hd) {
        ag_red[d] = ag_red[d] + ag_red[d + stride];
      }
      workgroupBarrier();
      stride = stride / 2u;
    }
    if (d == 0u) { ag_scores[s] = ag_red[0] * scale; }
    workgroupBarrier();
  }

  if (d == 0u) {
    var mx = -1e30;
    for (var s = 0u; s < ag_p.seq_len; s = s + 1u) { mx = max(mx, ag_scores[s]); }
    var tot = 0.0;
    for (var s = 0u; s < ag_p.seq_len; s = s + 1u) {
      ag_scores[s] = exp(ag_scores[s] - mx);
      tot = tot + ag_scores[s];
    }
    ag_sum = tot;
  }
  workgroupBarrier();

  var acc = 0.0;
  for (var s = 0u; s < ag_p.seq_len; s = s + 1u) {
    let prob = ag_scores[s] / ag_sum;
    acc = acc + prob * ag_vcache[s * kv_stride + kvh * ag_p.hd + d];
  }
  if (ag_p.use_softplus != 0u) {
    let g_in = ag_gate[h * ag_p.hd + d];
    let sp = log(1.0 + exp(g_in * LN2)) / LN2;
    acc = acc * sp;
  }
  ag_out[h * ag_p.hd + d] = acc;
}

// -------------------------------------------------------------------------------------------------
// deltanet_step: O(1)-memory Gated DeltaNet recurrent step (supports allow_neg_eigval => beta_scale=2.0).
// One workgroup per head (wid.x = h), 128 threads (lid.x = d, where D <= 128).
// Updates state S[h, dk, dv] in place and writes RMSNorm(o) * SiLU(z) to out[h, dv].
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> dn_qkv: array<f32>;     // [3 * H * D] post-conv SiLU(q|k|v)
@group(0) @binding(1) var<storage, read> dn_beta_g: array<f32>;  // [2 * H]: beta[0..H), decay_exp[H..2H)
@group(0) @binding(2) var<storage, read> dn_z: array<f32>;       // [H * D]
@group(0) @binding(3) var<storage, read> dn_norm_w: array<f32>;  // [D]
@group(0) @binding(4) var<storage, read_write> dn_state: array<f32>; // [H * D * D]
@group(0) @binding(5) var<storage, read_write> dn_out: array<f32>;   // [H * D]
@group(0) @binding(6) var<uniform> dn_p: DeltaStep;

var<workgroup> dn_q: array<f32, 128>;
var<workgroup> dn_k: array<f32, 128>;
var<workgroup> dn_o: array<f32, 128>;
var<workgroup> dn_red: array<f32, 128>;
var<workgroup> dn_inv: f32;

@compute @workgroup_size(128)
fn deltanet_step(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let d = lid.x;
  let D = dn_p.D;
  if (h >= dn_p.H || d >= D) { return; }
  let inner = dn_p.H * D;
  let q_raw = dn_qkv[h * D + d];
  let k_raw = dn_qkv[inner + h * D + d];
  let v_val = dn_qkv[2u * inner + h * D + d];

  // L2 norm Q (scaled by 1/sqrt(D)) and K
  dn_red[d] = q_raw * q_raw;
  workgroupBarrier();
  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride && (d + stride) < D) { dn_red[d] = dn_red[d] + dn_red[d + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (d == 0u) { dn_inv = inverseSqrt(dn_red[0] + 1e-6) * inverseSqrt(f32(D)); }
  workgroupBarrier();
  dn_q[d] = q_raw * dn_inv;

  dn_red[d] = k_raw * k_raw;
  workgroupBarrier();
  stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride && (d + stride) < D) { dn_red[d] = dn_red[d] + dn_red[d + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (d == 0u) { dn_inv = inverseSqrt(dn_red[0] + 1e-6); }
  workgroupBarrier();
  dn_k[d] = k_raw * dn_inv;
  workgroupBarrier();

  let beta = dn_beta_g[h];
  let decay = dn_beta_g[dn_p.H + h];
  let s_base = h * D * D;

  // Thread d owns output column dv = d across all dk = 0..D-1
  var kv = 0.0;
  for (var dk = 0u; dk < D; dk = dk + 1u) {
    let s_dec = dn_state[s_base + dk * D + d] * decay;
    dn_state[s_base + dk * D + d] = s_dec;
    kv = kv + s_dec * dn_k[dk];
  }
  let delta_d = (v_val - kv) * beta;
  var out_d = 0.0;
  for (var dk = 0u; dk < D; dk = dk + 1u) {
    let s_new = dn_state[s_base + dk * D + d] + dn_k[dk] * delta_d;
    dn_state[s_base + dk * D + d] = s_new;
    out_d = out_d + s_new * dn_q[dk];
  }
  dn_o[d] = out_d;
  dn_red[d] = out_d * out_d;
  workgroupBarrier();

  stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride && (d + stride) < D) { dn_red[d] = dn_red[d] + dn_red[d + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (d == 0u) { dn_inv = inverseSqrt(dn_red[0] / f32(D) + dn_p.eps); }
  workgroupBarrier();

  let z_val = dn_z[h * D + d];
  let silu_z = z_val / (1.0 + exp(-z_val));
  dn_out[h * D + d] = (dn_o[d] * dn_inv * dn_norm_w[d]) * silu_z;
}

// -------------------------------------------------------------------------------------------------
// swiglu & residual add
// -------------------------------------------------------------------------------------------------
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
`;
