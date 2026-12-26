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
struct ConvP { conv_dim: u32, K: u32, pad0: u32, pad1: u32 };
struct PrepP { H: u32, beta_scale: f32, pad0: u32, pad1: u32 };
struct HeadNormP { n_heads: u32, hd: u32, eps: f32, pad: u32 };
struct KVP { len: u32, pos: u32, save_v1: u32, apply_vmix: u32 };

const WG: u32 = 256u;
const WG64: u32 = 64u;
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
    let scale = q4_s[s_base + (wi / words_per_group)];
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
// Uses online streaming softmax (~516 B workgroup memory, well under WebGPU's 16 KiB default limit).
// One workgroup per query head (wid.x = h), 128 threads (lid.x = d).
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

  // L2 norm Q (scaled by 1/sqrt(D)) and K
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

  // Thread d owns output column dv = d across all dk = 0..D-1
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

// -------------------------------------------------------------------------------------------------
// conv1d_silu: short causal depthwise conv1d + SiLU, shifting persistent convBuf [convDim * (K - 1)]
// in place. One thread per channel c in [0, conv_dim).
// -------------------------------------------------------------------------------------------------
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

// -------------------------------------------------------------------------------------------------
// deltanet_prep: compute beta[h] = beta_scale * sigmoid(b_proj[h]) and
// decay[h] = exp(-exp(A_log[h]) * softplus(a_proj[h] + dt_bias[h])) into beta_g [2 * H].
// -------------------------------------------------------------------------------------------------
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

// -------------------------------------------------------------------------------------------------
// rmsnorm_heads: per-head in-place RMSNorm for Q/K (one workgroup per head, hd <= 128).
// -------------------------------------------------------------------------------------------------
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

// -------------------------------------------------------------------------------------------------
// kv_append_vmix: append k -> kcache[pos], apply optional value residual mix with v1,
// optionally save ownV -> v1, and append final v -> vcache[pos].
// -------------------------------------------------------------------------------------------------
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
