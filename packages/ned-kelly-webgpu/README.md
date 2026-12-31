# `@nothingup/ned-kelly-webgpu`

Drop a **64.8 MB offline MCP tool-calling AI** into any web app, Chrome extension, Electron, or Tauri app in 5 lines of TypeScript — **zero runtime dependencies, zero cloud LLM API calls**.

Powered by **Ned Kelly 100M** (`102.6M` unique parameters, 20 Gated DeltaNet + 5 Global NoPE layers, trained on `1–4×` rented RTX 5090s for **US$131.68 direct / US$229.84 all-in R&D (~AU$203 direct)**, **9–0 Queensberry MCP record** across the Sub-400M division — built for offline tool routing & strict JSON, not closed-book trivia).

## Install

```bash
npm install @nothingup/ned-kelly-webgpu
# or
pnpm add @nothingup/ned-kelly-webgpu
```

## 5-Line Browser Quickstart

```ts
import { createNedKelly } from '@nothingup/ned-kelly-webgpu';

const ned = await createNedKelly({
  onProgress: ({ phase, loaded, total }) => {
    if (phase === 'download' && total > 0) {
      console.log(`Caching Ned Kelly 100M: ${Math.round((loaded / total) * 100)}%`);
    }
  },
});

const res = await ned.ask('Compute 37 * 41 + 1901 using js.eval', {
  tools: [
    {
      name: 'js.eval',
      description: 'Evaluate a JavaScript arithmetic expression.',
      parameters: {
        type: 'object',
        properties: { code: { type: 'string' } },
        required: ['code'],
      },
    },
  ],
  executeTool: async (_name, args) => ({
    ok: true,
    result: mySafeEvaluator(String(args.code)),
  }),
});

console.log({ backend: res.backend, thinking: res.thinking, toolCalls: res.toolCalls, answer: res.answer });
```

## Features

- **64.8 MB one-time download** (`q4_0 g=32` base + `10` layers `g=8`, `f16` scales; `tok.weight` is `q4_0 g=32`) cached in Browser `CacheStorage` (repeat visits boot offline in `<1s`).
- **WebGPU accelerated** via custom WGSL shaders (`matvec_q4` + `matvec_q4_64` fast path) with automatic **zero-config CPU fallback** on browsers without WebGPU.
- **Native `<think>` + `<tool_call>` loop** compatible with any MCP `tools/list` JSON schema, with cumulative UTF-8 streaming decode.
- **Serialized concurrency & clean lifecycle** — concurrent `ask()` calls are queued safely on the single runtime instance; pass `signal?: AbortSignal` to `createNedKelly()` or `ask()` to cancel downloads/generation, and call `ned.destroy()` when unmounting to release GPU buffers.
- **Apache-2.0 licensed** — free for personal, open-source, and commercial browser apps & extensions.

## Lifecycle & Cancellation

```ts
const controller = new AbortController();
const ned = await createNedKelly({ signal: controller.signal });

try {
  const reply = await ned.ask('Hello', { signal: controller.signal });
  console.log(reply.answer);
} finally {
  ned.destroy(); // Releases WebGPU buffers; subsequent ask() calls reject.
}
```

## Links

- Live browser playground: [nothingup.org/try](https://nothingup.org/try)
- 9–0 Queensberry Fight Card & Receipts: [nothingup.org/models/ned-kelly/leaderboard](https://nothingup.org/models/ned-kelly/leaderboard)
- Open Cost Calculator & Primary Source Ledger: [nothingup.org/press/verify](https://nothingup.org/press/verify)
- Weights on Hugging Face: [huggingface.co/nothing-up/ned-kelly-100m](https://huggingface.co/nothing-up/ned-kelly-100m)
- Open 100M–7B Factory: [nothingup.org/factory](https://nothingup.org/factory)
