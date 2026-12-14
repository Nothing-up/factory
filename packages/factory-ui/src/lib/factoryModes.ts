// The Factory's six intent-based surfaces (/factory):
//   1. Run locally (/factory) — default landing: Mac (MLX), Windows (CUDA), and `nothingup-tui` for $0 local compute.
//   2. Experiments (/factory/experiments) — $4–$25 hard-capped multi-arm bake-offs (Hull Screen, Tokeniser, Data Mix, LR).
//   3. Train from scratch (/factory/scratch) — Simple | Advanced full sovereign pretrain over shared draft/spec.
//   4. Fine-tune (/factory/finetune) — Simple | Advanced over Nothing Up bases + open Hugging Face models.
//   5. Inference (/factory/inference) — NVIDIA OpenShell sandboxed inference packages (mandatory deny-by-default isolation).
//   6. Pipelines (/factory/pipelines) — right-aligned Visual | pipeline.yaml data & shard builder.

export type FactoryMode = 'local' | 'experiments' | 'scratch' | 'finetune' | 'inference' | 'pipelines';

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
      summary: 'Run the Factory locally on Apple Silicon (MLX), Windows PC (CUDA), or Linux/SSH with nothingup-tui — $0 local compute.',
      built: true,
    },
    {
      id: 'experiments',
      label: 'Experiments',
      href: '/factory/experiments',
      summary: 'Run hard-capped Cloud GPU bake-offs across custom Hull, Data-Mix, Tokeniser, LR, or Post-Training combinations before a full run.',
      built: true,
    },
    {
      id: 'scratch',
      label: 'Train from scratch',
      href: '/factory/scratch',
      summary: 'Build a sovereign model from random weights with Simple or Advanced controls, audited licences, and custom hulls.',
      built: true,
    },
    {
      id: 'finetune',
      label: 'Fine-tune',
      href: '/factory/finetune',
      summary: 'Specialise or repair a Nothing Up verified base or any open Hugging Face model, with Simple or Advanced post-training.',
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
