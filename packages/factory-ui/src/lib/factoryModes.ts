// The Factory's five intent-based surfaces (/factory):
//   1. Run locally (/factory) — default landing: Mac (MLX), Windows (CUDA), and `nothingup-tui` for $0 local compute.
//   2. Train from scratch (/factory/scratch) — Simple | Advanced full sovereign pretrain over shared draft/spec.
//   3. Fine-tune (/factory/finetune) — Simple | Advanced over Nothing Up bases + open Hugging Face models.
//   4. Inference (/factory/inference) — NVIDIA OpenShell sandboxed inference packages (mandatory deny-by-default isolation).
//   5. Pipelines (/factory/pipelines) — right-aligned Visual | pipeline.yaml data & shard builder.
// Experiments was its own surface until 18 December 2026; its hard-capped bake-offs now sit under "Screen first" in
// the run they decide: the hull, data-mix, tokeniser and LR screens in Train from scratch, the post-training
// bake-off in Fine-tune.

export type FactoryMode = 'local' | 'scratch' | 'finetune' | 'inference' | 'pipelines';

export interface FactoryModeInfo {
  id: FactoryMode;
  label: string;
  href: string;
  summary: string;
  built: boolean;
  utility?: boolean;
}

export function factoryModes(): FactoryModeInfo[] {
  return [
    {
      id: 'local',
      label: 'Run locally',
      href: '/factory',
      summary: 'Train locally on Mac (MLX), Windows (CUDA), or Linux/SSH for $0.',
      built: true,
    },
    {
      id: 'scratch',
      label: 'Train from scratch',
      href: '/factory/scratch',
      summary: 'Build a sovereign model from random weights with Simple or Advanced controls, audited licences, and custom architectures; screen architectures, data mixes, tokenisers or learning rates first on a capped run.',
      built: true,
    },
    {
      id: 'finetune',
      label: 'Fine-tune',
      href: '/factory/finetune',
      summary: 'Specialise or repair a Nothing Up verified base or any open Hugging Face model, with Simple or Advanced post-training; bake off post-training recipes first on a capped run.',
      built: true,
    },
    {
      id: 'inference',
      label: 'Inference',
      href: '/factory/inference',
      summary: 'Package and deploy verified models inside mandatory NVIDIA OpenShell sandboxes — deny-by-default isolation, brokered credentials, and signed Passports.',
      built: true,
    },
    {
      id: 'pipelines',
      label: 'Pipelines',
      href: '/factory/pipelines',
      summary: 'Visual or declarative pipeline.yaml data connectors producing licence-audited canonical datasets and auto-tokenised shards.',
      built: true,
      utility: true,
    },
  ];
}
