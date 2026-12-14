# The WebGPU kernels

The WebGPU forward pass for an attention-only Ned Kelly block — the shape of the 250m hull:

```
x = x + attn(ln1 x)                 RMSNorm or LayerNorm, QKV, optional QK-norm, RoPE, causal attention
x = x + swiglu(ln2 x)               or GELU for the older 1m/9m hulls
logits = rmsnorm(x) @ tok.weightᵀ   the tied embedding read as the head
```

It does **not** cover the Mamba-2 mixer of the 300k hybrid hull. That needs a scan kernel of its
own; the 250m is attention-only, so it is not on this path.

## The files

- `kernels.ts` — the WGSL: embedding gather, row norm, QKV/MLP matmuls, QK-norm, RoPE, attention,
  SwiGLU/GELU, residual add, and the final vocabulary read.
- `webgpu.ts` — the runtime: device, pipelines, weight upload, one command pass per forward, and the
  Ned Kelly `score` reading.
- `frontend/scripts/gpu-test-entry.ts` — the parity test page entry.
- `frontend/public/gpu-test.html` + `gpu-test.js` — the page and its bundled entry.

## Design

- **Matmul:** one workgroup per output row. The weight row (K ≤ 3072) is loaded once into 12 KiB of
  workgroup memory, then reused for all T tokens. That is the right shape for a Ned Kelly turn —
  ~60 pieces, six continuations — and it keeps the weight traffic to one pass per matrix.
- **Norm:** one workgroup per row; RMSNorm or centred LayerNorm; the final norm can read one row.
- **Attention:** one workgroup per (token, head), 64 threads. The query is loaded once; each key's
  score is a workgroup reduction; the softmax is over scores in workgroup memory; the value
  accumulation is one output piece per thread. Covers `head_dim` ≤ 64 and `T` ≤ 1024.
- **Logits:** one workgroup per vocabulary row, reading only the last token's normed row. The
  caller reads back V floats, not T × V.

Everything is f32. That is the correctness path; the memory path is Q8/Q4 (below).

## Parity, 18 November 2026

Headless Chrome 158, Apple Metal 3, on this Mac. `NedKelly.forward` (CPU) versus
`GPUNedKelly.forwardLast` (GPU), same prompt, last-row logits:

| bundle | tokens | argmax | max abs diff | score max abs | GPU | CPU |
|---|---:|---|---:|---:|---:|---:|
| 300k, rewritten to attention-only (RMSNorm, QK-norm, SwiGLU, `head_dim` 24) | 51 | same | 6.2e-6 | 1.6e-6 | 10.4 ms | 14.5 ms |
| 1m (LayerNorm, GELU, `head_dim` 32) | 51 | same | 4.1e-6 | 1.0e-6 | 8.2 ms | 39.9 ms |
| synthetic `head_dim` 64 (the 250m head shape) | 10 | same | 1.9e-9 | — | 2.4 ms | 2.3 ms |

The GPU times are the first forward in a page, including buffer setup; they are not a benchmark.
The parity is the point: the kernels compute the same model as `model.ts`, to f32 noise.

## Run the test

```sh
cd frontend
./node_modules/.bin/esbuild scripts/gpu-test-entry.ts --bundle --format=esm --platform=browser --outfile=public/gpu-test.js
python3 -m http.server 8123 --bind 127.0.0.1 --directory public
# open http://127.0.0.1:8123/gpu-test.html in a browser with WebGPU
```

For headless Chrome on macOS:

```sh
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless=new --no-sandbox --user-data-dir=/tmp/chrome-gpu \
  --enable-unsafe-webgpu --use-angle=metal \
  --virtual-time-budget=60000 --dump-dom \
  http://127.0.0.1:8123/gpu-test.html
```

The page writes its reading into `#out` and the console. The `300k` case rewrites the hull to an
attention-only plan so the block matches the 250m shape; the `1m` case exercises LayerNorm/GELU; the
synthetic case exercises `head_dim` 64.

## The 250m reality

The kernels cover the 250m **block**, but the f32 **bundle** is 1 GB: 20 layers × 1024 width, a
32768 × 1024 tied embedding (128 MiB alone), and 2731-wide MLP. That does not fit an iPhone tab
(1–1.5 GB, with models over ~800 MB often crashing), and the tied embedding is exactly at the
128 MiB storage-buffer binding limit.

The memory path is a **Q8 or Q4 export**:

- Q8: one int8 per weight plus a per-row scale, ~250 MB for 250m.
- Q4: eight nibbles per u32 plus a per-row scale, ~125 MB.
- The matmul is the only kernel that needs a packed variant; norms, attention and activations stay
  f32. `matmul_q8`/`logits_q8` are the next kernels, and they need the export to write packed
  weights rather than the current fp32 `model.bin`.
- The Mamba scan is not covered; the 250m has no Mamba.

On a desktop this f32 path is a correctness reference and a benchmark harness. On an iPhone it is
not deployable until the Q8/Q4 export exists.

This is a workshop implementation, not a record: one device, one browser, one forward, no claim of
bit-reproducibility.
