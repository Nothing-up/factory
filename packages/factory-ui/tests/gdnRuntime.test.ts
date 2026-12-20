import { describe, expect, it } from "vitest";
import {
  GDN_KERNELS,
  NothingUpGDNCPU,
  NothingUpGDNWebGPU,
  createNothingUpGDNRuntime,
  matvecQ4_0,
  softplusGateScalar,
  unpackQ4_0,
  type GDNBundleManifest,
  type LoadedQ4Tensor,
} from "../src/lib/nedkelly/gpu/gdn_runtime";

function packQ4_0JS(mat: Float32Array, rows: number, cols: number, groupSize = 32): LoadedQ4Tensor {
  const wordsPerRow = cols / 8;
  const groupsPerRow = cols / groupSize;
  const packed = new Uint32Array(rows * wordsPerRow);
  const scales = new Float32Array(rows * groupsPerRow);

  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < groupsPerRow; g++) {
      let maxAbs = 0;
      const base = r * cols + g * groupSize;
      for (let k = 0; k < groupSize; k++) {
        const a = Math.abs(mat[base + k]);
        if (a > maxAbs) maxAbs = a;
      }
      const scale = maxAbs / 7.0;
      scales[r * groupsPerRow + g] = scale;
      const inv = scale > 0 ? 1.0 / scale : 0.0;
      for (let k = 0; k < groupSize; k += 8) {
        let word = 0;
        for (let j = 0; j < 8; j++) {
          const q = Math.max(-8, Math.min(7, Math.round(mat[base + k + j] * inv)));
          const u = (q + 8) & 0xf;
          word |= u << (4 * j);
        }
        packed[r * wordsPerRow + (g * groupSize + k) / 8] = word >>> 0;
      }
    }
  }
  return { dtype: "q4_0", rows, cols, groupSize, packed, scales };
}

describe("Option C Q4_0 & Gated DeltaNet browser runtime", () => {
  it("matches f32 matvec against dequantised Q4_0 weights to float32 precision", () => {
    const rows = 16;
    const cols = 64;
    const w = new Float32Array(rows * cols);
    for (let i = 0; i < w.length; i++) w[i] = Math.sin(i * 0.37) * 0.5;
    const x = new Float32Array(cols);
    for (let i = 0; i < cols; i++) x[i] = Math.cos(i * 0.19);

    const q4 = packQ4_0JS(w, rows, cols, 32);
    const deq = unpackQ4_0(q4);
    const yQ4 = matvecQ4_0(q4, x);

    for (let r = 0; r < rows; r++) {
      let expected = 0;
      for (let c = 0; c < cols; c++) expected += deq[r * cols + c] * x[c];
      expect(Math.abs(yQ4[r] - expected)).toBeLessThan(1e-4);
    }
  });

  it("computes softplus gate = 1.0 at x=0 and matches log2(1 + 2^x)", () => {
    expect(softplusGateScalar(0)).toBeCloseTo(1.0, 6);
    expect(softplusGateScalar(1)).toBeCloseTo(Math.log2(3), 6);
    expect(softplusGateScalar(-2)).toBeCloseTo(Math.log2(1.25), 6);
  });

  it("exposes all required Option C WGSL shader entry points", () => {
    for (const fn of [
      "fn matvec_q4",
      "fn embed_q4",
      "fn rmsnorm",
      "fn rmsnorm_heads",
      "fn conv1d_silu",
      "fn deltanet_prep",
      "fn attn_gqa_nope_step",
      "fn deltanet_step",
      "fn kv_append_vmix",
      "fn swiglu",
      "fn residual_add",
    ]) {
      expect(GDN_KERNELS).toContain(fn);
    }
  });

  it("runs a multi-token autoregressive forward pass on a Q4_0 Option C hybrid (GDN + NoPE GQA) bundle", () => {
    const V = 64;
    const W = 32;
    const F = 64;
    const H = 2;
    const KV = 1;
    const hd = 16;
    const D = 16;
    const K = 4;
    const layerTypes: Array<"linear_attention" | "full_attention"> = [
      "linear_attention",
      "full_attention",
      "linear_attention",
      "full_attention",
    ];

    const chunks: Uint8Array[] = [];
    const tensors: GDNBundleManifest["tensors"] = {};
    let offset = 0;

    const pushAligned = (bytes: Uint8Array): number => {
      const pad = (16 - (offset % 16)) % 16;
      if (pad > 0) {
        chunks.push(new Uint8Array(pad));
        offset += pad;
      }
      const start = offset;
      chunks.push(bytes);
      offset += bytes.byteLength;
      return start;
    };

    const addF32 = (name: string, shape: number[], fill: (i: number) => number) => {
      const size = shape.reduce((a, b) => a * b, 1);
      const arr = new Float32Array(size);
      for (let i = 0; i < size; i++) arr[i] = fill(i);
      const off = pushAligned(new Uint8Array(arr.buffer));
      tensors[name] = { dtype: "f32", shape, offset: off, bytes: arr.byteLength };
    };

    const addQ4 = (name: string, rows: number, cols: number, seed: number) => {
      const mat = new Float32Array(rows * cols);
      for (let i = 0; i < mat.length; i++) mat[i] = Math.sin((i + 1) * 0.13 + seed) * 0.12;
      const q4 = packQ4_0JS(mat, rows, cols, 32);
      const pOff = pushAligned(new Uint8Array(q4.packed.buffer));
      const sOff = pushAligned(new Uint8Array(q4.scales.buffer));
      tensors[name] = {
        dtype: "q4_0",
        shape: [rows, cols],
        group_size: 32,
        offset: pOff,
        bytes: q4.packed.byteLength,
        scales_offset: sOff,
        scales_bytes: q4.scales.byteLength,
      };
    };

    addQ4("tok.weight", V, W, 1);
    addF32("ln_f.weight", [W], () => 1.0);

    layerTypes.forEach((kind, i) => {
      addF32(`layers.${i}.ln1.weight`, [W], () => 1.0);
      addF32(`layers.${i}.ln2.weight`, [W], () => 1.0);
      addQ4(`layers.${i}.mlp.gate.weight`, F, W, 10 + i);
      addQ4(`layers.${i}.mlp.up.weight`, F, W, 20 + i);
      addQ4(`layers.${i}.mlp.down.weight`, W, F, 30 + i);
      if (kind === "linear_attention") {
        const inner = H * D;
        addQ4(`layers.${i}.delta.qkv.weight`, 3 * inner, W, 40 + i);
        addQ4(`layers.${i}.delta.b_proj.weight`, H, W, 50 + i);
        addQ4(`layers.${i}.delta.a_proj.weight`, H, W, 60 + i);
        addQ4(`layers.${i}.delta.z_proj.weight`, inner, W, 70 + i);
        addQ4(`layers.${i}.delta.out_proj.weight`, W, inner, 80 + i);
        addF32(`layers.${i}.delta.conv_w`, [3 * inner, K, 1], (k) => (k % K === K - 1 ? 0.5 : 0.1));
        addF32(`layers.${i}.delta.conv_b`, [3 * inner], () => 0.0);
        addF32(`layers.${i}.delta.A_log`, [H], () => 0.2);
        addF32(`layers.${i}.delta.dt_bias`, [H], () => -1.5);
        addF32(`layers.${i}.delta.norm.weight`, [D], () => 1.0);
      } else {
        addQ4(`layers.${i}.attn.q_proj.weight`, H * hd, W, 90 + i);
        addQ4(`layers.${i}.attn.k_proj.weight`, KV * hd, W, 100 + i);
        addQ4(`layers.${i}.attn.v_proj.weight`, KV * hd, W, 110 + i);
        addQ4(`layers.${i}.attn.proj.weight`, W, H * hd, 120 + i);
        addQ4(`layers.${i}.attn.gate_proj.weight`, H * hd, W, 130 + i);
        addF32(`layers.${i}.attn.q_norm.weight`, [hd], () => 1.0);
        addF32(`layers.${i}.attn.k_norm.weight`, [hd], () => 1.0);
        addF32(`layers.${i}.attn.vmix`, [1], () => 0.4);
      }
    });

    const buf = new ArrayBuffer(offset);
    const view = new Uint8Array(buf);
    let pos = 0;
    for (const c of chunks) {
      view.set(c, pos);
      pos += c.byteLength;
    }

    const manifest: GDNBundleManifest = {
      format: "nothingup-gdn-q4-v1",
      group_size: 32,
      total_bytes: offset,
      model: {
        vocab_size: V,
        hidden_size: W,
        intermediate_size: F,
        num_hidden_layers: layerTypes.length,
        layer_types: layerTypes,
        num_attention_heads: H,
        num_key_value_heads: KV,
        head_dim: hd,
        max_position_embeddings: 256,
        rms_norm_eps: 1e-5,
        positions: "nope",
        rope_theta: 10000,
        qk_norm: true,
        value_residual: true,
        attn_gate: "softplus",
        feed_forward: "swiglu",
        tie_word_embeddings: true,
        deltanet_heads: H,
        deltanet_head_dim: D,
        deltanet_conv: K,
        allow_neg_eigval: true,
      },
      tensors,
    };

    const rt = new NothingUpGDNCPU(manifest, buf);
    const l0 = rt.step(1);
    const l1 = rt.step(7);
    const l2 = rt.step(19);
    expect(l0.length).toBe(V);
    expect(Array.from(l2).every((v) => Number.isFinite(v))).toBe(true);
    // Statefulness: stepping token 7 after 1 should differ from stepping 7 from clean reset
    rt.reset();
    const lFresh7 = rt.step(7);
    let diff = 0;
    for (let i = 0; i < V; i++) diff += Math.abs(l1[i] - lFresh7[i]);
    expect(diff).toBeGreaterThan(1e-3);

    // skipLogits: true returns empty Float32Array and matches full step() state exactly
    rt.reset();
    const skipped0 = rt.step(1, { skipLogits: true });
    const skipped1 = rt.step(7, { skipLogits: true });
    const afterSkip = rt.step(19);
    expect(skipped0.length).toBe(0);
    expect(skipped1.length).toBe(0);
    expect(afterSkip.length).toBe(V);
    for (let i = 0; i < V; i++) expect(afterSkip[i]).toBeCloseTo(l2[i], 6);

    // stepHidden + projectHead matches step() exactly
    rt.reset();
    rt.step(1, { skipLogits: true });
    const h1 = rt.stepHidden(7);
    expect(h1.length).toBe(W);
    const proj1 = rt.projectHead(h1);
    for (let i = 0; i < V; i++) expect(proj1[i]).toBeCloseTo(l1[i], 6);

    // prefill matches stepping sequentially
    rt.reset();
    const pf = rt.prefill([1, 7, 19]);
    for (let i = 0; i < V; i++) expect(pf[i]).toBeCloseTo(l2[i], 6);
    expect(rt.prefill([]).length).toBe(0);
  });

  it("reuses WebGPU scratch buffers, skips GPU LM head on skipLogits, and destroys buffers cleanly", async () => {
    const V = 32;
    const W = 32;
    const F = 32;
    const H = 2;
    const KV = 1;
    const hd = 16;
    const D = 16;
    const K = 4;
    const layerTypes: Array<"linear_attention" | "full_attention"> = ["linear_attention", "full_attention"];

    const chunks: Uint8Array[] = [];
    const tensors: GDNBundleManifest["tensors"] = {};
    let offset = 0;
    const pushAligned = (bytes: Uint8Array): number => {
      const pad = (16 - (offset % 16)) % 16;
      if (pad > 0) {
        chunks.push(new Uint8Array(pad));
        offset += pad;
      }
      const start = offset;
      chunks.push(bytes);
      offset += bytes.byteLength;
      return start;
    };
    const addF32 = (name: string, shape: number[], val: number) => {
      const size = shape.reduce((a, b) => a * b, 1);
      const arr = new Float32Array(size).fill(val);
      const off = pushAligned(new Uint8Array(arr.buffer));
      tensors[name] = { dtype: "f32", shape, offset: off, bytes: arr.byteLength };
    };
    const addQ4 = (name: string, rows: number, cols: number, seed: number) => {
      const mat = new Float32Array(rows * cols);
      for (let i = 0; i < mat.length; i++) mat[i] = Math.sin((i + 1) * 0.17 + seed) * 0.1;
      const q4 = packQ4_0JS(mat, rows, cols, 32);
      const pOff = pushAligned(new Uint8Array(q4.packed.buffer));
      const sOff = pushAligned(new Uint8Array(q4.scales.buffer));
      tensors[name] = {
        dtype: "q4_0",
        shape: [rows, cols],
        group_size: 32,
        offset: pOff,
        bytes: q4.packed.byteLength,
        scales_offset: sOff,
        scales_bytes: q4.scales.byteLength,
      };
    };

    addQ4("tok.weight", V, W, 1);
    addF32("ln_f.weight", [W], 1.0);
    layerTypes.forEach((kind, i) => {
      addF32(`layers.${i}.ln1.weight`, [W], 1.0);
      addF32(`layers.${i}.ln2.weight`, [W], 1.0);
      addQ4(`layers.${i}.mlp.gate.weight`, F, W, 10 + i);
      addQ4(`layers.${i}.mlp.up.weight`, F, W, 20 + i);
      addQ4(`layers.${i}.mlp.down.weight`, W, F, 30 + i);
      if (kind === "linear_attention") {
        const inner = H * D;
        addQ4(`layers.${i}.delta.qkv.weight`, 3 * inner, W, 40 + i);
        addQ4(`layers.${i}.delta.b_proj.weight`, H, W, 50 + i);
        addQ4(`layers.${i}.delta.a_proj.weight`, H, W, 60 + i);
        addQ4(`layers.${i}.delta.z_proj.weight`, inner, W, 70 + i);
        addQ4(`layers.${i}.delta.out_proj.weight`, W, inner, 80 + i);
        addF32(`layers.${i}.delta.conv_w`, [3 * inner, K, 1], 0.25);
        addF32(`layers.${i}.delta.conv_b`, [3 * inner], 0.0);
        addF32(`layers.${i}.delta.A_log`, [H], 0.2);
        addF32(`layers.${i}.delta.dt_bias`, [H], -1.0);
        addF32(`layers.${i}.delta.norm.weight`, [D], 1.0);
      } else {
        addQ4(`layers.${i}.attn.q_proj.weight`, H * hd, W, 90 + i);
        addQ4(`layers.${i}.attn.k_proj.weight`, KV * hd, W, 100 + i);
        addQ4(`layers.${i}.attn.v_proj.weight`, KV * hd, W, 110 + i);
        addQ4(`layers.${i}.attn.proj.weight`, W, H * hd, 120 + i);
        addQ4(`layers.${i}.attn.gate_proj.weight`, H * hd, W, 130 + i);
        addF32(`layers.${i}.attn.q_norm.weight`, [hd], 1.0);
        addF32(`layers.${i}.attn.k_norm.weight`, [hd], 1.0);
        addF32(`layers.${i}.attn.vmix`, [1], 0.5);
      }
    });

    const buf = new ArrayBuffer(offset);
    const view = new Uint8Array(buf);
    let pos = 0;
    for (const c of chunks) {
      view.set(c, pos);
      pos += c.byteLength;
    }

    const manifest: GDNBundleManifest = {
      format: "nothingup-gdn-q4-v1",
      group_size: 32,
      total_bytes: offset,
      model: {
        vocab_size: V,
        hidden_size: W,
        intermediate_size: F,
        num_hidden_layers: 2,
        layer_types: layerTypes,
        num_attention_heads: H,
        num_key_value_heads: KV,
        head_dim: hd,
        max_position_embeddings: 64,
        rms_norm_eps: 1e-5,
        positions: "nope",
        rope_theta: 10000,
        qk_norm: true,
        value_residual: true,
        attn_gate: "softplus",
        feed_forward: "swiglu",
        tie_word_embeddings: true,
        deltanet_heads: H,
        deltanet_head_dim: D,
        deltanet_conv: K,
        allow_neg_eigval: true,
      },
      tensors,
    };

    const createdBuffers: Array<{ destroyed: boolean; size: number }> = [];
    const writeCalls: number[] = [];
    let submitCount = 0;
    let deviceDestroyed = false;
    const mockDevice = {
      queue: {
        writeBuffer: (_buf: unknown, _off: number, data: ArrayBufferView | ArrayBuffer) => {
          writeCalls.push("byteLength" in data ? data.byteLength : 0);
        },
        submit: () => {
          submitCount += 1;
        },
      },
      createBuffer: (desc: { size: number; usage: number }) => {
        const backing = new ArrayBuffer(desc.size);
        const rec = { destroyed: false, size: desc.size };
        createdBuffers.push(rec);
        return {
          mapAsync: async () => {},
          getMappedRange: () => backing,
          unmap: () => {},
          destroy: () => {
            rec.destroyed = true;
          },
        };
      },
      createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
      createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
      createCommandEncoder: () => ({
        beginComputePass: () => ({
          setPipeline: () => {},
          setBindGroup: () => {},
          dispatchWorkgroups: () => {},
          end: () => {},
        }),
        copyBufferToBuffer: () => {},
        finish: () => ({}),
      }),
      createBindGroup: () => ({}),
      destroy: () => {
        deviceDestroyed = true;
      },
    };

    const prevNav = (globalThis as { navigator?: unknown }).navigator;
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: {
        gpu: {
          requestAdapter: async () => ({
            requestDevice: async () => mockDevice,
          }),
        },
      },
    });
    try {
      const rt = await createNothingUpGDNRuntime(manifest, buf, { preferWebGPU: true });
      expect(rt.backend).toBe("webgpu");
      expect(rt).toBeInstanceOf(NothingUpGDNWebGPU);
      const gpuRt = rt as NothingUpGDNWebGPU;
      expect(gpuRt.gpuFullPass).toBe(true);

      const allocatedAtCreate = createdBuffers.length;
      expect(allocatedAtCreate).toBeGreaterThan(0);

      // Full-layer single-encoder step with skipLogits skips LM head and allocates zero buffers
      const skipped = await gpuRt.step(1, { skipLogits: true });
      expect(skipped.length).toBe(0);
      expect(submitCount).toBe(1);
      const opsSkipped = gpuRt.lastEncodedOps;
      expect(opsSkipped).toBeGreaterThan(10);
      expect(createdBuffers.length).toBe(allocatedAtCreate);

      // Full-layer single-encoder step WITH logits adds exactly 1 LM-head dispatch and zero buffer allocs
      const first = await gpuRt.step(2);
      expect(first.length).toBe(V);
      expect(submitCount).toBe(2);
      expect(gpuRt.lastEncodedOps).toBe(opsSkipped + 1);
      expect(createdBuffers.length).toBe(allocatedAtCreate);

      // Second step reuses every persistent activation, state, KV, and uniform buffer
      const second = await gpuRt.step(3);
      expect(second.length).toBe(V);
      expect(submitCount).toBe(3);
      expect(createdBuffers.length).toBe(allocatedAtCreate);

      // reset() zeroes persistent GPU state buffers without allocating
      const writesBeforeReset = writeCalls.length;
      gpuRt.reset();
      expect(writeCalls.length).toBeGreaterThan(writesBeforeReset);
      expect(createdBuffers.length).toBe(allocatedAtCreate);

      // prefill([1, 2, 3]) submits 3 single-encoder steps (first 2 skip logits)
      const pf = await gpuRt.prefill([1, 2, 3]);
      expect(pf.length).toBe(V);
      expect(submitCount).toBe(6);
      expect(createdBuffers.length).toBe(allocatedAtCreate);

      // destroy() cleans up every created buffer and the device
      gpuRt.destroy();
      expect(deviceDestroyed).toBe(true);
      expect(createdBuffers.every((b) => b.destroyed)).toBe(true);
    } finally {
      Object.defineProperty(globalThis, "navigator", { configurable: true, value: prevNav });
    }
  });
});
