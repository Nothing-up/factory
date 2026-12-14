/**
 * The WebGPU kernels for a standard Ned Kelly block (attention + SwiGLU/GELU).
 *
 * This is the 250m hull's block: RMSNorm or LayerNorm, QKV, optional QK-norm, RoPE, causal
 * attention, a SwiGLU (or GELU) feed-forward, and a tied embedding read as the output head. It does
 * not cover the Mamba-2 mixer of the 300k/1m hybrid bundles; those need a scan kernel of their own.
 *
 * Everything is f32 in, f32 out. The matmul keeps one weight row in workgroup memory and reads it
 * once for all T tokens, which is the right shape for the Ned Kelly turn: ~60 pieces, six
 * continuations, one prompt read. A 250m model at f32 is 1 GB of weights; the memory-safe version
 * is a Q8/Q4 export of the same tensors, which is the next step, not this one.
 *
 * Shapes, following `model.ts`:
 *   x        [T, W]         hidden state, row per token
 *   qkv      [T, 3D]        D = heads * head_dim; q | k | v
 *   attn     [T, D]
 *   mlp      [T, F]         F = ffn_hidden
 *   tok      [V, W]         tied embedding, read as the head
 */
export const KERNELS = /* wgsl */ `
struct MM { T: u32, K: u32, N: u32, pad: u32 };
struct Norm { rows: u32, N: u32, eps: f32, kind: u32, offset: u32, pad0: u32, pad1: u32, pad2: u32 };
struct QK { T: u32, H: u32, hd: u32, offset: u32, stride: u32, eps: f32, pad0: u32, pad1: u32 };
struct Rope { T: u32, H: u32, hd: u32, offset: u32, stride: u32, base: f32, pad0: u32, pad1: u32 };
struct Attn { T: u32, H: u32, hd: u32, D: u32, stride: u32, pad0: u32, pad1: u32, pad2: u32 };
struct Act { n: u32, kind: u32, pad0: u32, pad1: u32 };
struct EW { n: u32, pad0: u32, pad1: u32, pad2: u32 };
struct Emb { T: u32, W: u32, pad0: u32, pad1: u32 };
struct Logits { T: u32, K: u32, V: u32, row: u32 };

const WG: u32 = 256u;

// -------------------------------------------------------------------------------------------------
// matmul: one workgroup per output row; the weight row is loaded once into workgroup memory and
// reused for all T tokens. K <= 3072 so the row fits in 12 KiB of shared memory.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> mm_x: array<f32>;
@group(0) @binding(1) var<storage, read> mm_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> mm_y: array<f32>;
@group(0) @binding(3) var<uniform> mm_p: MM;

var<workgroup> mm_row: array<f32, 3072>;
var<workgroup> mm_part: array<f32, 256>;

@compute @workgroup_size(256)
fn matmul(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= mm_p.N) { return; }
  let tid = lid.x;
  let wb = row * mm_p.K;
  for (var k = tid; k < mm_p.K; k = k + WG) {
    mm_row[k] = mm_w[wb + k];
  }
  workgroupBarrier();
  for (var t = 0u; t < mm_p.T; t = t + 1u) {
    let xb = t * mm_p.K;
    var sum = 0.0;
    for (var k = tid; k < mm_p.K; k = k + WG) {
      sum = sum + mm_row[k] * mm_x[xb + k];
    }
    mm_part[tid] = sum;
    workgroupBarrier();
    var stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) { mm_part[tid] = mm_part[tid] + mm_part[tid + stride]; }
      workgroupBarrier();
      stride = stride / 2u;
    }
    if (tid == 0u) { mm_y[t * mm_p.N + row] = mm_part[0]; }
    workgroupBarrier();
  }
}

// -------------------------------------------------------------------------------------------------
// norm: one workgroup per row. kind 0 = RMSNorm, 1 = LayerNorm (centred). offset selects the first
// row, so the final norm can read only the last row of x.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> n_x: array<f32>;
@group(0) @binding(1) var<storage, read> n_gain: array<f32>;
@group(0) @binding(2) var<storage, read_write> n_y: array<f32>;
@group(0) @binding(3) var<uniform> n_p: Norm;

var<workgroup> n_part: array<f32, 256>;
var<workgroup> n_mean: f32;
var<workgroup> n_scale: f32;

@compute @workgroup_size(256)
fn norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = wid.x;
  if (r >= n_p.rows) { return; }
  let tid = lid.x;
  let base = (n_p.offset + r) * n_p.N;

  if (n_p.kind == 1u) {
    var sum = 0.0;
    for (var i = tid; i < n_p.N; i = i + WG) { sum = sum + n_x[base + i]; }
    n_part[tid] = sum;
    workgroupBarrier();
    var stride = 128u;
    loop {
      if (stride == 0u) { break; }
      if (tid < stride) { n_part[tid] = n_part[tid] + n_part[tid + stride]; }
      workgroupBarrier();
      stride = stride / 2u;
    }
    if (tid == 0u) { n_mean = n_part[0] / f32(n_p.N); }
    workgroupBarrier();
  } else {
    if (tid == 0u) { n_mean = 0.0; }
    workgroupBarrier();
  }

  var sumsq = 0.0;
  for (var i = tid; i < n_p.N; i = i + WG) {
    let v = n_x[base + i] - n_mean;
    sumsq = sumsq + v * v;
  }
  n_part[tid] = sumsq;
  workgroupBarrier();
  var stride2 = 128u;
  loop {
    if (stride2 == 0u) { break; }
    if (tid < stride2) { n_part[tid] = n_part[tid] + n_part[tid + stride2]; }
    workgroupBarrier();
    stride2 = stride2 / 2u;
  }
  if (tid == 0u) { n_scale = 1.0 / sqrt(n_part[0] / f32(n_p.N) + n_p.eps); }
  workgroupBarrier();

  for (var i = tid; i < n_p.N; i = i + WG) {
    n_y[base + i] = (n_x[base + i] - n_mean) * n_scale * n_gain[i];
  }
}

// -------------------------------------------------------------------------------------------------
// qk_norm: per-head RMSNorm over hd pieces of q or k, in place in the qkv buffer. offset = 0 for q,
// D for k. hd <= 64.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read_write> qk_x: array<f32>;
@group(0) @binding(1) var<storage, read> qk_gain: array<f32>;
@group(0) @binding(2) var<uniform> qk_p: QK;

var<workgroup> qk_part: array<f32, 64>;

@compute @workgroup_size(64)
fn qk_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = wid.x;
  let t = idx / qk_p.H;
  let h = idx % qk_p.H;
  if (t >= qk_p.T) { return; }
  let d = lid.x;
  let base = t * qk_p.stride + qk_p.offset + h * qk_p.hd;
  var v = 0.0;
  if (d < qk_p.hd) { v = qk_x[base + d]; }
  qk_part[d] = v * v;
  workgroupBarrier();
  var stride = 32u;
  loop {
    if (stride == 0u) { break; }
    if (d < stride) { qk_part[d] = qk_part[d] + qk_part[d + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (d == 0u) { qk_part[0] = 1.0 / sqrt(qk_part[0] / f32(qk_p.hd) + qk_p.eps); }
  workgroupBarrier();
  if (d < qk_p.hd) { qk_x[base + d] = v * qk_part[0] * qk_gain[d]; }
}

// -------------------------------------------------------------------------------------------------
// rope: one thread per (token, head, pair). offset = 0 for q, D for k.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read_write> rope_x: array<f32>;
@group(0) @binding(1) var<uniform> rope_p: Rope;

@compute @workgroup_size(256)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half = rope_p.hd / 2u;
  let total = rope_p.T * rope_p.H * half;
  let idx = gid.x;
  if (idx >= total) { return; }
  let pair = idx % half;
  let h = (idx / half) % rope_p.H;
  let t = idx / (rope_p.H * half);
  let at = t * rope_p.stride + rope_p.offset + h * rope_p.hd;
  let angle = f32(t) * pow(rope_p.base, -2.0 * f32(pair) / f32(rope_p.hd));
  let c = cos(angle);
  let s = sin(angle);
  let a = rope_x[at + pair];
  let b = rope_x[at + pair + half];
  rope_x[at + pair] = a * c - b * s;
  rope_x[at + pair + half] = a * s + b * c;
}

// -------------------------------------------------------------------------------------------------
// attention: one workgroup per (token, head), hd threads. The query is loaded once; each key's
// score is a workgroup reduction; the softmax is over the scores in workgroup memory; the value
// accumulation is one output piece per thread. hd <= 64, T <= 1024.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> at_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> at_y: array<f32>;
@group(0) @binding(2) var<uniform> at_p: Attn;

var<workgroup> at_q: array<f32, 64>;
var<workgroup> at_red: array<f32, 64>;
var<workgroup> at_scores: array<f32, 1024>;
var<workgroup> at_sum: f32;

@compute @workgroup_size(64)
fn attention(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = wid.x;
  let t = idx / at_p.H;
  let h = idx % at_p.H;
  if (t >= at_p.T) { return; }
  let d = lid.x;
  let base = t * at_p.stride + h * at_p.hd;
  var qv = 0.0;
  if (d < at_p.hd) { qv = at_x[base + d]; }
  at_q[d] = qv;
  workgroupBarrier();

  let scale = 1.0 / sqrt(f32(at_p.hd));
  for (var s = 0u; s <= t; s = s + 1u) {
    let kb = s * at_p.stride + at_p.D + h * at_p.hd;
    var prod = 0.0;
    if (d < at_p.hd) { prod = at_q[d] * at_x[kb + d]; }
    at_red[d] = prod;
    workgroupBarrier();
    var stride = 32u;
    loop {
      if (stride == 0u) { break; }
      if (d < stride) { at_red[d] = at_red[d] + at_red[d + stride]; }
      workgroupBarrier();
      stride = stride / 2u;
    }
    if (d == 0u) { at_scores[s] = at_red[0] * scale; }
    workgroupBarrier();
  }

  if (d == 0u) {
    var mx = -1e30;
    for (var s = 0u; s <= t; s = s + 1u) { mx = max(mx, at_scores[s]); }
    var sum = 0.0;
    for (var s = 0u; s <= t; s = s + 1u) {
      at_scores[s] = exp(at_scores[s] - mx);
      sum = sum + at_scores[s];
    }
    at_sum = sum;
  }
  workgroupBarrier();

  var acc = 0.0;
  for (var s = 0u; s <= t; s = s + 1u) {
    let prob = at_scores[s] / at_sum;
    let vb = s * at_p.stride + 2u * at_p.D + h * at_p.hd;
    acc = acc + prob * at_x[vb + d];
  }
  if (d < at_p.hd) { at_y[t * at_p.D + h * at_p.hd + d] = acc; }
}

// -------------------------------------------------------------------------------------------------
// act: SwiGLU (kind 0) or GELU (kind 1), elementwise.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> act_g: array<f32>;
@group(0) @binding(1) var<storage, read> act_u: array<f32>;
@group(0) @binding(2) var<storage, read_write> act_y: array<f32>;
@group(0) @binding(3) var<uniform> act_p: Act;

@compute @workgroup_size(256)
fn act(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= act_p.n) { return; }
  if (act_p.kind == 0u) {
    let g = act_g[i];
    act_y[i] = (g / (1.0 + exp(-g))) * act_u[i];
  } else {
    let x = act_u[i];
    act_y[i] = 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
  }
}

// -------------------------------------------------------------------------------------------------
// add: x += y.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read_write> add_x: array<f32>;
@group(0) @binding(1) var<storage, read> add_y: array<f32>;
@group(0) @binding(2) var<uniform> add_p: EW;

@compute @workgroup_size(256)
fn add(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= add_p.n) { return; }
  add_x[i] = add_x[i] + add_y[i];
}

// -------------------------------------------------------------------------------------------------
// embed: gather tok.weight rows for the token ids.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> emb_ids: array<u32>;
@group(0) @binding(1) var<storage, read> emb_tok: array<f32>;
@group(0) @binding(2) var<storage, read_write> emb_y: array<f32>;
@group(0) @binding(3) var<uniform> emb_p: Emb;

@compute @workgroup_size(256)
fn embed(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= emb_p.T * emb_p.W) { return; }
  let t = i / emb_p.W;
  let w = i % emb_p.W;
  emb_y[i] = emb_tok[emb_ids[t] * emb_p.W + w];
}

// -------------------------------------------------------------------------------------------------
// logits: the final head read for one row. One workgroup per vocabulary row; K <= 1024. The whole
// vocabulary is written, so the caller can read back V floats rather than T*V.
// -------------------------------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> lg_x: array<f32>;
@group(0) @binding(1) var<storage, read> lg_tok: array<f32>;
@group(0) @binding(2) var<storage, read_write> lg_y: array<f32>;
@group(0) @binding(3) var<uniform> lg_p: Logits;

var<workgroup> lg_part: array<f32, 256>;

@compute @workgroup_size(256)
fn logits(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= lg_p.V) { return; }
  let tid = lid.x;
  let xb = lg_p.row * lg_p.K;
  let wb = row * lg_p.K;
  var sum = 0.0;
  for (var k = tid; k < lg_p.K; k = k + WG) {
    sum = sum + lg_x[xb + k] * lg_tok[wb + k];
  }
  lg_part[tid] = sum;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { lg_part[tid] = lg_part[tid] + lg_part[tid + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (tid == 0u) { lg_y[row] = lg_part[0]; }
}
`;
