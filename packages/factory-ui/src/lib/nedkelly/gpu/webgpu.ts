/**
 * The WebGPU runtime for an attention-only Ned Kelly block (the 250m hull's shape).
 *
 * It is deliberately small: one pipeline per kernel, one workgroup per output row for the matmuls,
 * one workgroup per (token, head) for attention. The weights are uploaded once as f32; a forward
 * reads only the last row's vocabulary logits, which is what the Ned Kelly reading needs.
 *
 * It is not a general transformer runtime and it does not cover the Mamba-2 mixer of the 300k/1m
 * hybrid bundles. A 250m f32 checkpoint is 1 GB of weights: this is the correctness path, and the
 * Q8/Q4 export is the memory path.
 */

import type { Bundle, Hull } from "../model";
import { KERNELS } from "./kernels";

interface WebGPUBuffer {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface WebGPUBindGroupLayout {}
interface WebGPUBindGroup {}

interface WebGPUCompilationMessage {
  type: string;
  lineNum: number;
  linePos: number;
  message: string;
}

interface WebGPUShaderModule {
  getCompilationInfo(): Promise<{ messages: WebGPUCompilationMessage[] }>;
}

interface WebGPUComputePipeline {
  getBindGroupLayout(index: number): WebGPUBindGroupLayout;
}

interface WebGPUComputePass {
  setPipeline(pipeline: WebGPUComputePipeline): void;
  setBindGroup(index: number, bindGroup: WebGPUBindGroup): void;
  dispatchWorkgroups(workgroupCountX: number): void;
  end(): void;
}

interface WebGPUCommandBuffer {}

interface WebGPUCommandEncoder {
  beginComputePass(): WebGPUComputePass;
  copyBufferToBuffer(source: WebGPUBuffer, sourceOffset: number, destination: WebGPUBuffer, destinationOffset: number, size: number): void;
  finish(): WebGPUCommandBuffer;
}

interface WebGPUQueue {
  writeBuffer(buffer: WebGPUBuffer, bufferOffset: number, data: ArrayBuffer | ArrayBufferView): void;
  submit(commandBuffers: WebGPUCommandBuffer[]): void;
}

interface WebGPUDevice {
  limits: {
    maxComputeInvocationsPerWorkgroup: number;
    maxStorageBufferBindingSize: number;
  };
  queue: WebGPUQueue;
  createBuffer(descriptor: { size: number; usage: number }): WebGPUBuffer;
  createShaderModule(descriptor: { code: string }): WebGPUShaderModule;
  createComputePipelineAsync(descriptor: { layout: string; compute: { module: WebGPUShaderModule; entryPoint: string } }): Promise<WebGPUComputePipeline>;
  createCommandEncoder(): WebGPUCommandEncoder;
  createBindGroup(descriptor: {
    layout: WebGPUBindGroupLayout;
    entries: Array<{ binding: number; resource: { buffer: WebGPUBuffer } }>;
  }): WebGPUBindGroup;
  destroy(): void;
}

interface WebGPUAdapter {
  requestDevice(): Promise<WebGPUDevice>;
}

interface WebGPUApi {
  requestAdapter(options?: { powerPreference?: string }): Promise<WebGPUAdapter | null>;
}

const COPY_SRC = 0x0004;
const COPY_DST = 0x0008;
const UNIFORM = 0x0040;
const STORAGE = 0x0080;
const MAP_READ = 0x0001;
const WG = 256;

const bytesOf = (n: number): number => Math.max(16, Math.ceil((n * 4) / 4) * 4);

export interface GPUVerdict {
  exact: boolean;
  maxAbs: number;
  mine: number[];
  theirs: number[];
}

export class GPUNedKelly {
  readonly bundle: Bundle;
  readonly hull: Hull;
  private readonly device: WebGPUDevice;
  private readonly tensors = new Map<string, WebGPUBuffer>();
  private readonly pipelines = new Map<string, WebGPUComputePipeline>();
  private readonly uniformTrash: WebGPUBuffer[] = [];

  private constructor(bundle: Bundle, device: WebGPUDevice) {
    this.bundle = bundle;
    this.hull = bundle.hull;
    this.device = device;
  }

  static async create(bundle: Bundle, weights: Float32Array): Promise<GPUNedKelly> {
    const gpu = (navigator as unknown as { gpu?: WebGPUApi })?.gpu;
    if (!gpu) throw new Error("WebGPU is not available in this browser");
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("WebGPU has no adapter");
    const device = await adapter.requestDevice();
    if (device.limits.maxComputeInvocationsPerWorkgroup < WG) {
      throw new Error(`this device allows ${device.limits.maxComputeInvocationsPerWorkgroup} invocations, not ${WG}`);
    }

    const gpuModel = new GPUNedKelly(bundle, device);
    for (const t of bundle.tensors) {
      const bytes = t.count * 4;
      if (bytes > device.limits.maxStorageBufferBindingSize) {
        throw new Error(
          `${t.name} is ${(bytes / 1e6).toFixed(1)} MB, past this device's ` +
            `${(device.limits.maxStorageBufferBindingSize / 1e6).toFixed(1)} MB storage-buffer binding limit; ` +
            "this needs the Q8/Q4 export, not the f32 one",
        );
      }
      const buffer = device.createBuffer({ size: Math.max(16, bytes), usage: STORAGE | COPY_DST });
      if (bytes > 0) {
        device.queue.writeBuffer(buffer, 0, weights.subarray(t.offset / 4, t.offset / 4 + t.count));
      }
      gpuModel.tensors.set(t.name, buffer);
    }

    const module = device.createShaderModule({ code: KERNELS });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) {
      throw new Error(`WGSL did not compile:\n${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n")}`);
    }
    for (const entry of ["matmul", "norm", "qk_norm", "rope", "attention", "act", "add", "embed", "logits"]) {
      gpuModel.pipelines.set(
        entry,
        await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: entry } }),
      );
    }
    return gpuModel;
  }

  /** The last token's logits: the piece that comes next. */
  async forwardLast(ids: number[]): Promise<Float32Array> {
    const { width: W, heads: H, head_dim: hd, vocab: V, ffn_hidden: F, plan, mamba } = this.hull;
    const T = ids.length;
    if (T < 1) throw new Error("a run needs at least one token");
    if (T > this.hull.context) throw new Error(`${T} pieces is past the hull's ${this.hull.context}`);
    if (mamba !== null || plan.some((p) => p !== "attn")) {
      throw new Error("the WebGPU path covers attention-only blocks; this hull has a mixer it does not implement");
    }
    if (this.hull.norm !== "rmsnorm" && this.hull.norm !== "layernorm") {
      throw new Error(`the WebGPU path does not cover norm ${this.hull.norm}`);
    }
    if (this.hull.feed_forward !== "swiglu" && this.hull.feed_forward !== "gelu") {
      throw new Error(`the WebGPU path does not cover feed_forward ${this.hull.feed_forward}`);
    }
    if (this.hull.qk_norm && (hd > 64 || H * hd !== this.hull.heads * this.hull.head_dim)) {
      throw new Error("qk_norm needs head_dim <= 64 and a consistent heads * head_dim");
    }
    const D = H * hd;
    const stride = 3 * D;
    if (W > 3072 || D > 3072 || F > 3072) {
      throw new Error(
        `this kernel path caches one weight row in 3072 floats; W=${W}, D=${D}, F=${F} needs the tiled matmul`,
      );
    }
    const normKind = this.hull.norm === "layernorm" ? 1 : 0;
    const swiglu = this.hull.feed_forward === "swiglu";
    const eps = this.hull.norm_eps;
    const trash: WebGPUBuffer[] = [];
    const alloc = (count: number, usage: number): WebGPUBuffer => {
      const b = this.device.createBuffer({ size: bytesOf(count), usage });
      trash.push(b);
      return b;
    };
    const activation = (count: number): WebGPUBuffer => alloc(count, STORAGE | COPY_DST | COPY_SRC);
    const uniform = (bytes: ArrayBuffer): WebGPUBuffer => {
      const b = this.device.createBuffer({ size: Math.max(16, Math.ceil(bytes.byteLength / 16) * 16), usage: UNIFORM | COPY_DST });
      this.device.queue.writeBuffer(b, 0, bytes);
      this.uniformTrash.push(b);
      return b;
    };
    const u32 = (...values: number[]): ArrayBuffer => {
      const b = new ArrayBuffer(values.length * 4);
      const v = new DataView(b);
      values.forEach((n, i) => v.setUint32(i * 4, n >>> 0, true));
      return b;
    };
    const normParams = (rows: number, N: number, kind: number, offset: number): ArrayBuffer => {
      const b = new ArrayBuffer(32);
      const v = new DataView(b);
      v.setUint32(0, rows, true);
      v.setUint32(4, N, true);
      v.setFloat32(8, eps, true);
      v.setUint32(12, kind, true);
      v.setUint32(16, offset, true);
      return b;
    };
    const qkParams = (offset: number): ArrayBuffer => {
      const b = new ArrayBuffer(32);
      const v = new DataView(b);
      [T, H, hd, offset, stride].forEach((n, i) => v.setUint32(i * 4, n >>> 0, true));
      v.setFloat32(20, eps, true);
      return b;
    };
    const ropeParams = (offset: number): ArrayBuffer => {
      const b = new ArrayBuffer(32);
      const v = new DataView(b);
      [T, H, hd, offset, stride].forEach((n, i) => v.setUint32(i * 4, n >>> 0, true));
      v.setFloat32(20, this.hull.rope_base, true);
      return b;
    };
    const attnParams = (): ArrayBuffer => u32(T, H, hd, D, stride);

    const idsBuf = alloc(T, STORAGE | COPY_DST);
    this.device.queue.writeBuffer(idsBuf, 0, Uint32Array.from(ids));
    const x = activation(T * W);
    const tmp = activation(T * W);
    const norm = activation(T * W);
    const qkv = activation(T * stride);
    const attn = activation(T * D);
    const gate = activation(T * F);
    const up = activation(T * F);
    const hidden = activation(T * F);
    const logits = activation(V);
    const read = alloc(V, MAP_READ | COPY_DST);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();

    const run = (name: string, buffers: WebGPUBuffer[], params: ArrayBuffer, workgroups: number): void => {
      const pipeline = this.pipelines.get(name);
      if (!pipeline) throw new Error(`no pipeline ${name}`);
      const ub = uniform(params);
      const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }));
      entries.push({ binding: buffers.length, resource: { buffer: ub } });
      const bg = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(workgroups);
    };

    run("embed", [idsBuf, this.tensor("tok.weight"), x], u32(T, W), Math.ceil((T * W) / WG));

    for (let l = 0; l < this.hull.layers; l++) {
      const ln1 = this.tensor(`layers.${l}.ln1.weight`);
      const qkvW = this.tensor(`layers.${l}.attn.qkv.weight`);
      const projW = this.tensor(`layers.${l}.attn.proj.weight`);
      const ln2 = this.tensor(`layers.${l}.ln2.weight`);

      run("norm", [x, ln1, norm], normParams(T, W, normKind, 0), T);
      run("matmul", [norm, qkvW, qkv], u32(T, W, stride), stride);

      if (this.hull.qk_norm) {
        const qn = this.tensor(`layers.${l}.attn.q_norm.weight`);
        const kn = this.tensor(`layers.${l}.attn.k_norm.weight`);
        run("qk_norm", [qkv, qn], qkParams(0), T * H);
        run("qk_norm", [qkv, kn], qkParams(D), T * H);
      }
      if (this.hull.positions === "rope") {
        const half = hd / 2;
        run("rope", [qkv], ropeParams(0), Math.ceil((T * H * half) / WG));
        run("rope", [qkv], ropeParams(D), Math.ceil((T * H * half) / WG));
      }

      run("attention", [qkv, attn], attnParams(), T * H);
      run("matmul", [attn, projW, tmp], u32(T, D, W), W);
      run("add", [x, tmp], u32(T * W), Math.ceil((T * W) / WG));

      run("norm", [x, ln2, norm], normParams(T, W, normKind, 0), T);
      if (swiglu) {
        run("matmul", [norm, this.tensor(`layers.${l}.mlp.gate.weight`), gate], u32(T, W, F), F);
        run("matmul", [norm, this.tensor(`layers.${l}.mlp.up.weight`), up], u32(T, W, F), F);
        run("act", [gate, up, hidden], u32(T * F, 0), Math.ceil((T * F) / WG));
      } else {
        run("matmul", [norm, this.tensor(`layers.${l}.mlp.up.weight`), up], u32(T, W, F), F);
        run("act", [up, up, hidden], u32(T * F, 1), Math.ceil((T * F) / WG));
      }
      run("matmul", [hidden, this.tensor(`layers.${l}.mlp.down.weight`), tmp], u32(T, F, W), W);
      run("add", [x, tmp], u32(T * W), Math.ceil((T * W) / WG));
    }

    // The final norm and the tied head: only the last row is written and read.
    run("norm", [x, this.tensor("ln_f.weight"), norm], normParams(1, W, normKind, T - 1), 1);
    const last = activation(W);
    pass.end();
    encoder.copyBufferToBuffer(norm, (T - 1) * W * 4, last, 0, W * 4);
    this.device.queue.submit([encoder.finish()]);

    // The logits dispatch needs the last row; it is a second, tiny pass so the copy above can feed it.
    const encoder2 = this.device.createCommandEncoder();
    const pass2 = encoder2.beginComputePass();
    const pipeline = this.pipelines.get("logits");
    if (!pipeline) throw new Error("no pipeline logits");
    const ub = uniform(u32(1, W, V, 0));
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: last } },
        { binding: 1, resource: { buffer: this.tensor("tok.weight") } },
        { binding: 2, resource: { buffer: logits } },
        { binding: 3, resource: { buffer: ub } },
      ],
    });
    pass2.setPipeline(pipeline);
    pass2.setBindGroup(0, bg);
    pass2.dispatchWorkgroups(V);
    pass2.end();
    encoder2.copyBufferToBuffer(logits, 0, read, 0, V * 4);
    this.device.queue.submit([encoder2.finish()]);

    await read.mapAsync(MAP_READ);
    const out = new Float32Array(read.getMappedRange()).slice();
    read.unmap();
    for (const b of trash) b.destroy();
    for (const b of this.uniformTrash.splice(0)) b.destroy();
    return out;
  }

  /** The Ned Kelly reading: each continuation's own pieces, mean loss, lowest wins. */
  async score(head: number[], continuations: number[][]): Promise<number[]> {
    const headLogits = await this.forwardLast(head);
    const losses: number[] = [];
    for (const cont of continuations) {
      if (cont.length === 0) {
        losses.push(Number.POSITIVE_INFINITY);
        continue;
      }
      let total = -logSoftmax(headLogits, cont[0]);
      let prefix = [...head];
      for (let i = 1; i < cont.length; i++) {
        prefix = [...prefix, cont[i - 1]];
        const logits = await this.forwardLast(prefix);
        total += -logSoftmax(logits, cont[i]);
      }
      losses.push(total / cont.length);
    }
    return losses;
  }

  dispose(): void {
    for (const b of this.tensors.values()) b.destroy();
    this.tensors.clear();
    this.device.destroy();
  }

  private tensor(name: string): WebGPUBuffer {
    const t = this.tensors.get(name);
    if (!t) throw new Error(`the bundle has no tensor ${name}`);
    return t;
  }
}

function logSoftmax(logits: Float32Array, target: number): number {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - max);
  return logits[target] - max - Math.log(sum);
}
