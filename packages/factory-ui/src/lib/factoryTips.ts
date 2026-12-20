import type { ConceptTip } from './factoryGlossary';

export interface LibraryLink {
  label: string;
  href: string;
  tip: ConceptTip;
}

export const CANONICAL_WING_KEYS = ['english', 'knowledge', 'skills', 'conversation', 'character'] as const;
export type CanonicalWingKey = (typeof CANONICAL_WING_KEYS)[number];

export const LIBRARY_WING_LINKS: Record<string, LibraryLink> = {
  english: {
    label: 'English',
    href: '/library/wings/english',
    tip: {
      title: 'English Wing (/library/wings/english)',
      summary: 'Clean English prose, Australian literature, classic books, essays, and long-form writing forming the linguistic foundation.',
      why: 'Click to inspect every room, collection, and token share in the English wing.',
    },
  },
  knowledge: {
    label: 'Knowledge',
    href: '/library/wings/knowledge',
    tip: {
      title: 'Knowledge Wing (/library/wings/knowledge)',
      summary: 'History, science & health, society, Australian law & Hansard, technology, and encyclopaedic reference.',
      why: 'Click to browse the Knowledge wing and its rooms.',
    },
  },
  skills: {
    label: 'Skills',
    href: '/library/wings/skills',
    tip: {
      title: 'Skills Wing (/library/wings/skills)',
      summary: 'Code, mathematics, reasoning, V8 JS traces, Ontology v2 (18 tools), and 4-way When2Call restraint.',
      why: 'Heavily upweighted in Stage 2 (Mid-Train) with shuffled inline JSON schemas.',
    },
  },
  conversation: {
    label: 'Conversation',
    href: '/library/wings/conversation',
    tip: {
      title: 'Conversation Wing (/library/wings/conversation)',
      summary: 'Multi-turn dialogue, Q&A, clarification turns, and assistant-masked chat voices.',
      why: 'Shapes concise, natural multi-turn responses without verbose `<think>` drift.',
    },
  },
  character: {
    label: 'Character',
    href: '/library/wings/character',
    tip: {
      title: 'Character Wing (/library/wings/character)',
      summary: 'Who she is, voice/persona, refusals, evil & ethics, and balanced 7-tier Australian Classification (`<G>..<RC>`) training.',
      why: 'Paired with `<rate>` ordinal EMD loss in Stage 2 to eliminate `<G>` majority-class collapse.',
    },
  },
  all_library: {
    label: 'All Wings & Voices →',
    href: '/library/wings',
    tip: {
      title: 'Full Library & Voices Index (/library/wings)',
      summary: 'Opens the complete Library index showing all five canonical wings (English, Knowledge, Skills, Conversation, Character) and their rooms.',
    },
  },
};

export const FIELD_TIPS: Record<string, ConceptTip> = {
  'model.layers': {
    title: 'Layers (Depth)',
    summary: 'Total number of transformer / hybrid blocks in the stack.',
    why: '10 layers = 2 cycles of 4:1 GDN+NoPE; 12 layers = 3 cycles of 3:1 Mamba-2 or SWA.',
  },
  'model.width': {
    title: 'Model Width (d_model)',
    summary: 'Residual stream dimension shared between layers.',
    why: 'Olmicro pairs a narrower residual trunk (512) with wider head_dim (128) and wider SwiGLU FFN (4.75×) for stronger associative memory per parameter.',
  },
  'model.heads': {
    title: 'Query / Recurrent Heads',
    summary: 'Number of attention query heads and Gated DeltaNet recurrent heads.',
    why: '8 heads × 128 head_dim = 1,024 inner mixer width.',
  },
  'model.kv_heads': {
    title: 'KV Heads (GQA)',
    summary: 'Key/Value head count for Grouped-Query Attention.',
    why: '2 KV heads (4:1 GQA) cuts attention KV cache memory by 4× during long-context inference and RL rollouts.',
  },
  'model.head_dim': {
    title: 'Decoupled Head Dimension',
    summary: 'Width of each individual head, independent of `width / heads`.',
    why: 'Fixed at 128 so every DeltaNet head gets a 128×128 state matrix and hits optimal GPU Tensor Core tile sizes.',
  },
  'model.ffn_ratio': {
    title: 'SwiGLU FFN Ratio',
    summary: 'Feed-forward hidden dimension as a multiple of `width`.',
    why: 'Chosen so `width × ffn_ratio` is a multiple of 64 (e.g. 512 × 4.75 = 2,432), eliminating Base A’s unaligned 1,707 FP8 bottleneck.',
  },
  'model.pattern': {
    title: 'Block-Pattern DSL',
    summary: 'Concise string expression repeated across the stack, e.g. `4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)`.',
    why: 'Compiles identically on PyTorch (CUDA) and MLX (Apple Silicon).',
  },
  // 3 December 2026: the CUDA architecture plan's parts (docs/specs/cuda-architecture-methods-plan-2026-12-03.md).
  // All are built for CUDA only; the Mac refuses them by name.
  'model.moe': {
    title: 'Mixture of Experts',
    summary: 'Many small feed-forwards; a router sends each piece to a few of them (top_k of experts).',
    why: 'More knowledge for the same compute a piece. `balance: bias` or `quantile` keeps the experts evenly used without an extra loss; `latent` runs the experts at a narrower width so there can be more of them.',
  },
  'model.attn_sink': {
    title: 'Learned Attention Sinks',
    summary: 'One learned number a head: a place the head can put its attention when nothing in view matters.',
    why: 'gpt-oss pairs sinks with sliding windows. On a docked ship, start it low (-4) so it barely changes her at first.',
  },
  'model.attn_res': {
    title: 'Block Attention Residuals',
    summary: 'Each layer chooses how much of each earlier block of layers to read, instead of one running sum: {block: layers in a block}.',
    why: 'Kimi K3 uses blocks of 12 of its 93 layers; about 8 blocks in all is the rule of thumb.',
  },
  'model.mla': {
    title: 'Multi-Head Latent Attention (mixer: mla)',
    summary: 'Attention that remembers one compressed note a piece (kv_rank wide) and one position key, not full keys and values for every head.',
    why: 'Shrinks the memory a long conversation needs (DeepSeek). It changes what is kept, not what the model can read.',
  },
  'model.attn_gate': {
    title: 'Attention Output Gate',
    summary: 'A learned gate on each channel of the attention output: softplus (starts as the base) or sigmoid (gated MLA, starts at one half).',
    why: 'Lets a head turn itself down where it has nothing useful to add.',
  },
  'model.sparse_attn': {
    title: 'Sparse Attention',
    summary: 'A cheap scorer picks which earlier pieces (token: DeepSeek) or blocks (block: MiniMax) each piece may read; it learns by copying where the full attention looks.',
    why: 'Saves nothing at 4k; it earns its place from about 16k of context. Warm the scorer first with a phase `sparse: warm`, then `sparse: on`.',
  },
  'model.context': {
    title: 'Context Length (Tokens)',
    summary: 'Maximum sequence window the model attends across in a single pass.',
    why: 'With the 3-Stage Curriculum on, Base B pretrains fast at 2,048 (Stage 1), anneals at 4,096 (Stage 2), and extends to 8,192+ (Stage 3).',
  },
  'phases.enabled': {
    title: '3-Stage Olmicro Curriculum DAG',
    summary: 'Splits training into (1) Bulk Pretrain at 2k, (2) High-Purity AIMS/Tools Mid-Train at 4k, and (3) Long-Context Extension at 8k+.',
    why: 'Pins every phase-boundary checkpoint automatically so you can branch multi-seed cooldowns and FP32 `thorp soup` without re-pretraining.',
  },
  'phases.pretrain': {
    title: 'Stage 1 · Bulk Pretrain (0% → 80%)',
    summary: 'Fast 2,048-token pretraining on clean English, Knowledge, and foundational Code/Math with `wsd-slope` and auto FP8.',
    why: 'Training at 2k instead of 4k cuts attention cost in half during the first 80% of tokens.',
  },
  'phases.midtrain': {
    title: 'Stage 2 · High-Purity Mid-Train (80% → 92%)',
    summary: 'Dolmino-style anneal mixing 50% fresh replay with 50% assistant-masked verified tool schemas, 4-way restraint, math, and balanced 7-tier AU ratings.',
    why: 'Turns off FP8 for precision recovery and activates assistant-only loss masking.',
  },
  'phases.long_context': {
    title: 'Stage 3 · Long-Context Extension (92% → 100%)',
    summary: 'Extends context to 8k–16k with ≥40% contiguous long documents (books, Hansard, multi-turn chains) and optional DroPE/NoPE.',
    why: 'Directly fixes Base A’s 0.0 NIAH recall at 3,500 tokens.',
  },
  'execution.kernels': {
    title: 'Auto Kernel Registry',
    summary: 'Automatically negotiates FlashAttention varlen, Liger FLCE, fla-core BF16 Mamba-2 & DeltaNet, fused `<eos>` causal_conv, and MXFP8/FP8.',
    why: 'Fixes the old BF16 vs FP32 tolerance bug that disqualified fla-core on 100% of Base A runs. Non-hashed (never changes run_id).',
  },
  'execution.dist_strategy': {
    title: 'ZeRO-1 Sharded Optimizer',
    summary: 'Shards FP32 master weights and AdamW/Muon states across GPUs whenever `world_size > 1`.',
    why: 'Halves optimizer HBM on 2× RTX 5090 with 100% identical checkpoint binary format.',
  },
  'execution.grad_comm_dtype': {
    title: 'BF16 Gradient Comms',
    summary: 'All-reduces gradients between GPUs in BF16 instead of FP32.',
    why: 'Cuts inter-GPU communication bandwidth in half on PCIe Vast boxes.',
  },
  'execution.ema_device': {
    title: 'Pinned-CPU Async EMA',
    summary: 'Offloads EMA shadow weights and Sieves snapshots to pinned CPU RAM updated on a non-blocking CUDA copy stream.',
    why: 'Reclaims 8 bytes/param of GPU HBM and eliminates the 15% late-voyage throughput drop seen on Base A.',
  },
  'execution.defer_generative_evals': {
    title: 'Off-Box Async Generative Evals',
    summary: 'Runs only fast tensor-loss readings (<10 s) on the GPU box while queueing slow generative evals (`bfcl`, `when2call`, `ontology_v2`, `niah`) off-box.',
    why: 'Prevents multi-GPU boxes from idling for 39 minutes per eval reading.',
  },
  'execution.tensor_core_align': {
    title: 'Tensor Core Width Alignment',
    summary: 'Enforces every large linear layer in `layers.*` to be a multiple of 64 (70M) or 128 (500M+).',
    why: 'Fails fast at preflight before hiring a GPU if a SwiGLU width like 1,707 would silently drop out of FP8.',
  },
  'decision_loss.enabled': {
    title: '<rate> StructuredDecisionLoss (Ordinal EMD)',
    summary: 'Computes class-balanced CE + squared Earth-Mover Distance (cumulative CDF L2 loss) specifically on `<rate>` trigger positions.',
    why: 'Near-zero compute overhead and stops majority-class `<G>` collapse on skewed safety corpora.',
  },
  'decision_loss.emd_weight': {
    title: 'EMD Weight',
    summary: 'Weight on the ordinal Earth-Mover Distance penalty relative to class-balanced cross-entropy.',
    why: '0.25 gives strong ordinal ordering (`G < PG < M < MA15+ < R18+ < X18+ < RC`) without hurting sharp top-1 calibration.',
  },
  'decision_loss.label_smoothing': {
    title: 'Label Smoothing',
    summary: 'Prevents overconfident logits on borderline ratings (`PG`/`M` and `R18+`/`RC`).',
    why: 'Keeps probability distributions calibrated for conservative runtime risk escalation (`P(>= MA15+) > 0.25`).',
  },
  'decay.section': {
    title: 'Decay & Soup (Stage 2/3 Cooldown + FP32 Averaging)',
    summary: 'Branches from an existing Base checkpoint to run a high-purity cooldown with assistant-only loss masking and `<rate>` EMD, then averages 2+ seeds in FP32 via `thorp soup`.',
    why: 'Produces the clean `*-soup` checkpoint that Rocket RLVR branches from — without re-pretraining the Base.',
  },
  'decay.seeded_from': {
    title: 'Seeded From (`seeded_from.run`)',
    summary: 'Checkpoint or run code to branch from (e.g. `70m@c29` for Base A or `70m@c30` for Base B).',
    why: 'Lets you iterate on post-training recipes independently of the expensive 70B–80B Base run.',
  },
  'decay.mode': {
    title: 'Init Mode (`seeded_from.mode`)',
    summary: '`weights` loads model weights with a fresh optimizer for a clean cooldown; `resume` restores optimizer state too.',
    why: '`weights` is standard for Decay & Soup so the new high-purity mix doesn’t inherit stale pretraining momentum.',
  },
  'decay.lr_scale': {
    title: 'LR Scale (`seeded_from.lr_scale`)',
    summary: 'Multiplier on the learning rate when branching from the base checkpoint (default `0.2`).',
    why: 'Keeps cooldown updates gentle so the ship retains its general English & knowledge while sharpening tools and ratings.',
  },
  'decay.lr': {
    title: 'Cooldown Learning Rate (`optim.lr`)',
    summary: 'Peak learning rate for the Decay cooldown leg (default `0.0003` vs `0.001` in pretraining).',
    why: 'Lower LR prevents catastrophic forgetting during high-purity AIMS & long-context annealing.',
  },
  'decay.loss_mask': {
    title: 'Assistant-Only Loss Mask (`optim.loss_mask`)',
    summary: 'Computes cross-entropy loss only on assistant responses and tool calls, masking out user prompts and tool outputs.',
    why: 'Stops the model from wasting capacity memorising prompt boilerplate and sharpens turn-taking.',
  },
  'decay.soup': {
    title: 'FP32 Model Soup (`thorp soup`)',
    summary: 'Averages weights across 2+ independently seeded Decay cooldown runs in FP32 to smooth variance and lift held-out accuracy.',
    why: 'Consistently beats any single seed and creates a much stronger starting point for Rocket RLVR.',
  },
  'rl.enabled': {
    title: 'Chartered Rocket RLVR (Path B)',
    summary: 'Runs preemption-safe RLVR under `thorp charter sail` with step-level checkpoints (weights, FP32 optimizer, prompt cursor, RNG state).',
    why: 'Unlocks Olmicro’s 400–800 step post-soup reasoning & tool-calling jump with full AutoRL fault monitoring.',
  },
  'rl.mode': {
    title: 'RL Mode',
    summary: '`rft_then_grpo` runs cold-start Rejection-Sampling FT where `pass@1 < 0.15`, then Dr.GRPO/DAPO; or run `grpo` / `simpo` directly.',
    why: 'Prevents zero-signal cold-start collapse on hard multi-turn tool chains.',
  },
  'rl.steps': {
    title: 'RL Steps',
    summary: 'Number of Rocket RLVR policy update steps (Olmicro sweet spot: 400–800 steps).',
    why: '600 steps takes ~2.5 hours on 2× RTX 5090 at 70M.',
  },
  'rl.group_size': {
    title: 'Group Size (G)',
    summary: 'Number of completions sampled per prompt in one shared-prefill KV/state batch.',
    why: 'G=16 gives low-variance Dr.GRPO advantages while sharing prompt prefill cost across all 16 rollouts.',
  },
  'rl.clip_eps_high': {
    title: 'DAPO Asymmetric Clip-Higher',
    summary: 'Upper PPO ratio clip (0.28 vs lower 0.20) so low-probability good tokens can rise faster without collapsing entropy.',
    why: 'Prevents premature entropy collapse during 600-step RLVR sprints.',
  },
  'rl.filter_zero_var': {
    title: 'Dynamic Zero-Variance Group Filter',
    summary: 'Drops groups where all G rollouts got the exact same reward (`std < 1e-6`) BEFORE running `ref_logps` or backward.',
    why: 'Saves wasted compute on solved or impossible prompts and pairs with difficulty-weighted queue refill.',
  },
  'rl.tis_cap': {
    title: 'Truncated Importance Sampling Cap',
    summary: 'Caps `exp(learner_logp - sampler_logp)` at `tis_cap` (4.0) to correct any sampler–learner numerical drift.',
    why: 'Eliminates redundant epoch-0 `old_logps` forward pass while keeping async/bounded-staleness updates stable.',
  },
  'rl.verifiers': {
    title: 'Parallel Async Verifiers',
    summary: 'Sandboxed tool & reward verifiers executed in parallel across a worker pool.',
    why: 'Covers V8 JS/math (`browser.js`), all 18 Ontology v2 tools + RBAC roles, JSON schema AST, When2Call restraint, and 7-tier AU ratings.',
  },
  'eval.section': {
    title: 'Scoring & Evals Schedule',
    summary: 'Choose which held-out tests the ship is graded against (`eval.evaluators`) and how often readings fire during the voyage (`eval.every_steps`, `eval.light`, and `score_aboard_every`).',
    why: 'Fast tensor-loss probes (`fast`) run on-box in seconds; generative writers (`gen`) defer off-box automatically when `Defer Generative Evals Off-Box` is enabled in Section 3.',
  },
  'eval.every_steps': {
    title: 'Full Eval Cadence (`eval.every_steps`)',
    summary: 'Number of training steps between full evaluation readings across every selected test.',
    why: '5,000 steps on Ned Kelly 100M pretraining gives ~24 readings across 100B tokens without bloating total runtime.',
  },
  'eval.light_every_steps': {
    title: 'Light Pulse Cadence (`eval.light.every_steps`)',
    summary: 'Optional higher-frequency `ce_bpb` pulse between full evaluations to catch loss spikes or phase-boundary cliffs early.',
    why: 'Set to 0 or toggle off to run full readings only.',
  },
  'eval.sets': {
    title: 'Held-Out Eval Set (`eval.sets`)',
    summary: 'Held-out document manifest used by `ce_bpb`, `bpb_split`, and loss-based probes. Strictly excluded from training by the pre-quote leak gate.',
    why: '`hole-cards-unseen` is the canonical unseen validation set across English, Code, and Australian prose.',
  },
  'eval.score_aboard_every': {
    title: 'On-Box Writer Thinning (`score_aboard_every`)',
    summary: 'When generative writers are kept aboard the GPU box, runs them only on every Nth full reading (and always at the final step). Non-hashed (`x-hashed: false`).',
    why: 'Thinning heavy writers to every 4th reading saved ~23 hours on 2× RTX 5090 while keeping `ce_bpb` at every reading.',
  },
  'eval.evaluators': {
    title: 'Selected Evaluators (`eval.evaluators`)',
    summary: 'Toggle individual benchmarks or pick a suite preset. `fast` tests run in a single forward pass; `gen` tests decode text.',
    why: '`ce_bpb` stays in the loop as the core milestone score; generative tests respect your Section 3 off-box deferral setting.',
  },
  'preflight.params': {
    title: 'Meta-Device Parameter Count',
    summary: 'Exact total and non-embedding parameter count computed in <30 ms on PyTorch `meta` device (0 GPU memory).',
    why: 'Guarantees strict equal-parameter parity (±2%) when comparing Base A vs Base B.',
  },
  'preflight.fp8': {
    title: 'FP8 Linear Coverage',
    summary: 'Percentage of layer matmul weights eligible for FP8 Tensor Core acceleration (both dimensions divisible by 16).',
    why: 'Target ≥99%; Base A’s 1,707 SwiGLU width dropped coverage to ~29%.',
  },
  'preflight.run_id': {
    title: 'Scientific Run ID (SHA-1)',
    summary: 'Content-addressed hash of scientific spec fields. Hardware `execution.*` settings are excluded (`x-hashed: false`).',
    why: 'Auto-tuning kernels, ZeRO-1, or CPU EMA never creates duplicate scientific runs.',
  },
};
